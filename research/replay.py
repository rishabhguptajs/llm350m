"""Test all gradients on CPU using deterministic layer replay and one shared embedding.
Run from research/. Does not time throughput, save weights or take optimizer steps.
"""
import sys, threading, json, resource, math
from types import SimpleNamespace
from probe import guard, watch, torch, nn, F, LM, ModelConfig, PRESETS, make_block, build_rope_cache
from model import RMSNorm

def replay(cfg,kv,verify=False):
    state=SimpleNamespace(cfg=cfg)
    def layer(i):
        torch.manual_seed(1337+i)
        block=make_block(cfg,kv)
        block.apply(lambda part: LM._init_weights(state,part))
        return block

    torch.manual_seed(900)
    raw=torch.randint(0,min(cfg.vocab_size,50257),(1,33))
    x,y=raw[:,:-1],raw[:,1:]
    w=nn.Parameter(torch.randn(cfg.vocab_size,cfg.d_model)*.02)
    c,s=build_rope_cache(32,cfg.d_model//cfg.n_head,cfg.rope_theta)
    norm=RMSNorm(cfg.d_model,cfg.norm_eps)
    # Compare to the unchanged project forward and backward for a small model.
    if verify:
        ref=LM(cfg)
        with torch.no_grad():
            ref.embed.weight.copy_(w)
            for i,block in enumerate(ref.blocks):
                block.load_state_dict(layer(i).state_dict())
        _,ref_loss=ref(x,y)
        ref_loss.backward()
    with torch.no_grad():
        values=[F.embedding(x,w)]
        for i in range(cfg.n_layer):
            values.append(layer(i)(values[-1],c,s))
    z=values[-1].requires_grad_()
    pred=F.linear(norm(z),w)
    loss=F.cross_entropy(pred.flatten(0,1),y.flatten())
    loss.backward()
    grad=z.grad
    if verify:
        torch.testing.assert_close(loss,ref_loss)
        torch.testing.assert_close(norm.weight.grad,ref.norm.weight.grad)
    count=w.numel()+norm.weight.numel()
    squared=norm.weight.grad.norm().item()**2
    for i in reversed(range(cfg.n_layer)):
        block=layer(i)
        inp=values[i].requires_grad_()
        act=block(inp,c,s)
        torch.testing.assert_close(act,values[i+1],atol=0,rtol=0)
        act.backward(grad)
        grad=inp.grad
        for name,p in block.named_parameters():
            g=p.grad.norm().item()
            assert math.isfinite(g) and g>0
            count+=p.numel()
            squared+=g*g
            if verify:
                torch.testing.assert_close(p.grad,ref.blocks[i].get_parameter(name).grad)
        del act,block,p
    # Add the lookup path to the output head's tied weight gradient.
    w.grad.index_add_(0,x.flatten(),grad.flatten(0,1))
    if verify:
        torch.testing.assert_close(w.grad,ref.embed.weight.grad)
    squared+=w.grad.norm().item()**2
    assert math.isfinite(squared) and math.isfinite(loss.item())
    return dict(count=count,loss=loss.item(),grad_norm=math.sqrt(squared),
                peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)

if __name__=='__main__':
    guard()
    threading.Thread(target=watch,daemon=True).start()
    configs={'tiny':(PRESETS['tiny'],4,True),'current':(PRESETS['350m'],16),
             'GQA_28':(ModelConfig(n_layer=28,ffn_hidden=2624),4),
             'GQA_29_32k':(ModelConfig(n_layer=29,vocab_size=32768),4),
             'GQA_32':(ModelConfig(n_layer=32,n_head=15,d_model=960,ffn_hidden=2432),5)}
    name=sys.argv[1]
    print(json.dumps({name:replay(*configs[name])},indent=2))
