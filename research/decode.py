"""Measure repeated prefix work during greedy generation on the original tiny model."""
import json, threading, resource
from probe import guard, watch, torch, F, LM, PRESETS, apply_rope, timing

@torch.no_grad()
def generate(m,prompt,cached):
    ids=prompt
    memory=[]
    trace=[]
    for pos in range(64):
        if not cached:
            logits=m(ids)[0][:,-1]
        else:
            x=m.embed(ids if pos==0 else ids[:,-1:])
            start=ids.size(1)-x.size(1)
            for i,block in enumerate(m.blocks):
                layer=block.attn
                q,k,v=[a.view(1,x.size(1),layer.n_head,layer.head_dim).transpose(1,2)
                       for a in layer.qkv(block.attn_norm(x)).chunk(3,-1)]
                q,k=[apply_rope(t,m.rope_cos[start:],m.rope_sin[start:]) for t in (q,k)]
                if pos:
                    k=torch.cat([memory[i][0],k],2)
                    v=torch.cat([memory[i][1],v],2)
                    memory[i]=(k,v)
                else:
                    memory.append((k,v))
                a=F.scaled_dot_product_attention(q,k,v,is_causal=pos==0)
                x=x+layer.proj(a.transpose(1,2).reshape_as(x))
                x=x+block.ffn(block.ffn_norm(x))
            logits=m.lm_head(m.norm(x[:,-1]))
        valid=logits[:,:50257]
        trace.append(valid)
        ids=torch.cat((ids,valid.argmax(-1,keepdim=True)),1)
    return ids,torch.cat(trace)

if __name__=='__main__':
    guard()
    threading.Thread(target=watch,daemon=True).start()
    torch.manual_seed(852)
    m=LM(PRESETS['tiny']).eval()
    prompt=torch.randint(0,50257,(1,128))
    a,x=generate(m,prompt,False)
    b,y=generate(m,prompt,True)
    assert torch.equal(a,b)
    torch.testing.assert_close(x,y,atol=1e-5,rtol=1e-5)
    out={'same_ids':True,'max_abs_logit_diff':(x-y).abs().max().item()}
    for cached in (False,True):
        out['cached' if cached else 'original']=timing(lambda:generate(m,prompt,cached),5)
    out['peak_rss_MiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    print(json.dumps(out,indent=2))
