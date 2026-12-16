"""EDM data prediction, UniPC bh1. Coefficients depend only on the grid."""
from functools import lru_cache
import math
import torch
import numpy as np

@lru_cache(None)
def coefficients(nodes, order, correct):
    out=[]
    for i in range(1,len(nodes)):
        k=min(order,i,len(nodes)-i)
        s,t=nodes[i-1:i+1]
        z=math.log(t/s)  # -h
        r=[math.log(nodes[i-1-j]/s)/z for j in range(1,k)]
        R=np.vander(r+[1.],k,increasing=True).T
        phi=math.expm1(z)/z-1
        b=[]
        for j in range(1,k+1):
            b.append(phi*math.factorial(j)/z)
            phi=phi/z-1/math.factorial(j+1)
        p=[] if k==1 else ([.5] if k==2 else np.linalg.solve(R[:-1,:-1],b[:-1]))
        c=None
        if correct and i<len(nodes)-1:
            c=[.5] if k==1 else np.linalg.solve(R,b)
        out.append((t/s,z,r,p,c))
    return out

def unipc_sampler(net,latents,class_labels=None,randn_like=None,num_steps=14,
                  order=2,corrector=True,rho=7,sigma_min=.002,sigma_max=80):
    # num_steps positive-to-positive transitions plus one terminal evaluation
    assert num_steps>=order and order in (2,3)
    lo,hi=max(sigma_min,net.sigma_min),min(sigma_max,net.sigma_max)
    a=torch.arange(num_steps+1,dtype=torch.float64)
    grid=net.round_sigma((hi**(1/rho)+a/num_steps*(lo**(1/rho)-hi**(1/rho)))**rho)
    coeff=coefficients(tuple(grid.tolist()),order,corrector)
    grid=grid.to(latents.device)
    x=latents.double()*grid[0]
    def D(v,i):
        return net(v,grid[i],class_labels).double()
    history=[D(x,0)]
    for i,(ratio,z,r,p,c) in enumerate(coeff,1):
        m=history[-1]
        diffs=[(history[-2-j]-m)/rk for j,rk in enumerate(r)]
        base=ratio*x-math.expm1(z)*m
        x=base-z*sum(float(w)*d for w,d in zip(p,diffs))
        if i==num_steps:
            return D(x,i)
        # Cache the prediction at the provisional state, as in upstream UniPC.
        new=D(x,i)
        if c is not None:
            x=base-z*(sum(float(w)*d for w,d in zip(c,diffs))+float(c[-1])*(new-m))
        history=(history+[new])[-order:]
