"""Isolate the full-width output projection plus loss and backward pass."""
import json, threading, resource, sys
from probe import guard, watch, torch, F, timing
if __name__=='__main__':
    guard()
    threading.Thread(target=watch,daemon=True).start()
    v=int(sys.argv[1])
    assert v in (32768,50304)
    torch.manual_seed(130)
    x=torch.randn(256,1024,requires_grad=True)
    y=torch.randint(0,32768,(256,))
    w=torch.empty(v,1024).normal_(std=.02).requires_grad_()
    def step():
        x.grad=w.grad=None
        F.cross_entropy(F.linear(x,w),y).backward()
    results=timing(step)
    assert torch.isfinite(x.grad.norm()) and torch.isfinite(w.grad.norm())
    print(json.dumps(dict(vocab=v,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,**results),indent=2))
