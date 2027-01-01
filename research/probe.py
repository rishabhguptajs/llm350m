"""Short CPU-only probes. Run from the repo with Python 3.12 and PyTorch 2.15."""
import json, os, resource, statistics, subprocess, sys, threading, time, re, math
from pathlib import Path

def guard():
    stats = subprocess.check_output(['/usr/bin/vm_stat'],text=True)
    page=int(re.search(r'page size of (\d+)',stats)[1])
    spare=sum(int(re.search('^'+key+r':\s+(\d+)',stats,re.M)[1])
              for key in ('Pages free','File-backed pages','Pages speculative'))*page
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if spare < 3*2**30 or peak > 1200*2**20 or time.monotonic()-started > 120:
        print('Stopped by memory or time guard',file=sys.stderr,flush=True)
        os._exit(3)

def watch():
    while True:
        time.sleep(.4)
        guard()

started=time.monotonic()
if __name__=='__main__':
    guard()
    threading.Thread(target=watch,daemon=True).start()
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import LM, PRESETS, Block, ModelConfig, apply_rope, build_rope_cache
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

class GQA(nn.Module):
    def __init__(self,cfg,kv):
        super().__init__()
        h,d=cfg.n_head,cfg.d_model
        assert h%kv==0 and d%h==0
        self.h,self.kv,self.hd=h,kv,d//h
        self.qkv=nn.Linear(d,d+2*kv*self.hd,bias=False)
        self.proj=nn.Linear(d,d,bias=False)
        self.proj.RESIDUAL_SCALE=True

    def forward(self,x,c,s):
        b,t,d=x.shape
        q,k,v=self.qkv(x).split([d,self.kv*self.hd,self.kv*self.hd],-1)
        q,k,v=[a.view(b,t,-1,self.hd).transpose(1,2) for a in (q,k,v)]
        y=F.scaled_dot_product_attention(apply_rope(q,c,s),apply_rope(k,c,s),v,
                                        is_causal=True,enable_gqa=True)
        return self.proj(y.transpose(1,2).reshape(b,t,d))

class Packed(nn.Module):
    def __init__(self,old):
        super().__init__()
        h,d=old.gate.weight.shape
        self.both=nn.Linear(d,h*2,bias=False)
        with torch.no_grad():
            self.both.weight.copy_(torch.cat((old.gate.weight,old.up.weight)))
        self.down=old.down

    def forward(self,x):
        g,u=self.both(x).chunk(2,-1)
        return self.down(F.silu(g)*u)

def make_block(cfg,kv,packed=False):
    layer=Block(cfg)
    if kv!=cfg.n_head:
        layer.attn=GQA(cfg,kv)
    if packed:
        layer.ffn=Packed(layer.ffn)
    return layer

def timing(fn,n=7):
    for _ in range(2):
        fn()
    times=[]
    for _ in range(n):
        t=time.perf_counter()
        fn()
        times.append(round((time.perf_counter()-t)*1000,3))
    return {'median_ms':statistics.median(times),'times_ms':times}

def blocks(length=128):
    res={}
    for name,l,d,h,k,f in [('current',24,1024,16,16,2688),('packed',24,1024,16,16,2688),
                            ('GQA_only',24,1024,16,4,2688), ('GQA_28',28,1024,16,4,2624),
                            ('GQA_32',32,960,15,5,2432)]:
        guard()
        cfg=ModelConfig(d_model=d,n_head=h,ffn_hidden=f,n_layer=l)
        torch.manual_seed(758)
        layer=make_block(cfg,k,name=='packed')
        p=sum(a.numel() for a in layer.parameters())
        c,s=build_rope_cache(length,d//h,10000)
        x=torch.randn(1,length,d,requires_grad=True)
        def step():
            layer.zero_grad(set_to_none=True)
            x.grad=None
            layer(x,c,s).square().mean().backward()
        out=timing(step,9 if length==128 else 5)
        assert all(a.grad is not None and torch.isfinite(a.grad.norm()) for a in layer.parameters())
        res[name]=dict(params=p*l+50304*d+d,kv_MiB_1024_bf16=2*2*l*1024*k*(d//h)/2**20,
                       block_grad_norm=x.grad.norm().item(),**out)
    return res

def tiny(mode):
    guard()
    torch.manual_seed(123)
    cfg=PRESETS['tiny'] if mode!='v32' else ModelConfig(**{**PRESETS['tiny'].to_dict(),'vocab_size':32768})
    m=LM(cfg)
    opt=m.configure_optimizer(0.0006,.1,(.9,.95),'cpu')
    x=torch.randint(0,min(50257,cfg.vocab_size),(4,128))
    y=torch.randint(0,min(50257,cfg.vocab_size),(4,128))
    chunk=mode=='chunk'
    if mode=='packed':
        for layer in m.blocks:
            layer.ffn=Packed(layer.ffn)
        opt=m.configure_optimizer(0.0006,.1,(.9,.95),'cpu')
    def step():
        opt.zero_grad(set_to_none=True)
        if chunk:
            a=m.embed(x)
            for layer in m.blocks:
                a=layer(a,m.rope_cos,m.rope_sin)
            loss=F.linear_cross_entropy(m.norm(a).flatten(0,1),m.lm_head.weight,y.flatten(),
                                        options=nn.LinearCrossEntropyOptions(batch_chunk_size=128))
        elif mode=='accum':
            losses=[]
            for xx,yy in zip(x.chunk(2),y.chunk(2)):
                small=m(xx,yy)[1]/2
                small.backward()
                losses.append(small.detach())
            loss=sum(losses)
        else:
            logits,loss=m(x,y)
        if mode!='accum':
            loss.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        return [loss.item(),norm.item()]
    initial=step()
    out=timing(step)
    last=step()
    assert all(map(math.isfinite,initial+last)) and last[0]<initial[0]
    return dict(start=initial,end=last,tokens_s=round(512000/out['median_ms']),**out)

def check():
    torch.manual_seed(4)
    inputs=torch.randn(512,128,requires_grad=True)
    weight=torch.randn(4096,128,requires_grad=True)
    y=torch.randint(0,4096,(512,))
    loss=F.cross_entropy(inputs@weight.T,y)
    chunk=F.linear_cross_entropy(inputs,weight,y,options=nn.LinearCrossEntropyOptions(batch_chunk_size=64))
    a=torch.autograd.grad(loss,(inputs,weight))
    b=torch.autograd.grad(chunk,(inputs,weight))
    diffs={}
    for name,aa,bb in zip(['loss','x','w'],(loss,*a),(chunk,*b)):
        torch.testing.assert_close(aa,bb,atol=1e-6,rtol=1e-5)
        diffs[name]=(aa-bb).detach().abs().max().item()
    cfg=PRESETS['tiny']
    base=Block(cfg)
    fast=Packed(base.ffn)
    def test(x,y,label):
        torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
        diffs[label]=(x-y).detach().abs().max().item()
    test(base.ffn(inputs.view(-1,256)),fast(inputs.view(-1,256)),'packed')
    gqa=GQA(cfg,1)
    x=torch.randn(1,128,256)
    c,s=build_rope_cache(128,64,10000)
    q,k,v=[a.view(1,128,-1,64).transpose(1,2) for a in gqa.qkv(x).split([256,64,64],-1)]
    z=F.scaled_dot_product_attention(apply_rope(q,c,s),apply_rope(k,c,s).expand(-1,4,-1,-1),
                                     v.expand(-1,4,-1,-1),is_causal=True)
    test(gqa(x,c,s),gqa.proj(z.transpose(1,2).reshape(1,128,256)),'GQA')
    return diffs

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ['check','blocks','long','baseline','chunk','packed','accum','v32']
    if mode=='check':
        result=check()
    elif mode in ('blocks','long'):
        result=blocks(1024 if mode=='long' else 128)
    else:
        result=tiny(mode)
    print(json.dumps(dict(torch=torch.__version__,threads=torch.get_num_threads(),mode=mode,result=result,
                          peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20),indent=2))
