import contextlib,io,torch
from UniPC.uni_pc import UniPC
from sampler import unipc_sampler
class Schedule:
    marginal_log_mean_coeff=staticmethod(torch.zeros_like)
    marginal_lambda=staticmethod(lambda t:-t.log())
    marginal_std=staticmethod(lambda t:t)
class Toy:
    sigma_min=.002
    sigma_max=80
    def round_sigma(self,g):
        self.grid=g
        return g
    def __call__(self,x,t,y=None):
        self.trace.append(x)
        return torch.tanh(x/(1+t))*.7
torch.set_default_dtype(torch.float64)
torch.manual_seed(1)
z=torch.randn(2,3,32,32)
for order,c in [(2,True),(3,True),(2,False)]:
    for steps in (8,14,20,34):
        net=Toy()
        net.trace=[]
        result=unipc_sampler(net,z,num_steps=steps,order=order,corrector=c)
        trace,net.trace=net.trace,[]
        ref=UniPC(net,Schedule(),variant='bh1')
        ref.model_fn=net
        ts=net.grid.reshape(-1,1)
        x=z*ts[0]
        hist=[net(x,ts[0])]
        for i in range(1,steps+1):
            with contextlib.redirect_stdout(io.StringIO()):
                x,m=ref.multistep_uni_pc_update(x,hist,list(ts[:i]),ts[i],min(i,steps+1-i,order),use_corrector=c and i<steps)
            hist.append(net(x,ts[i]) if m is None else m)
        assert len(trace)==len(net.trace)==steps+1
        err=max((a-b).abs().max().item() for a,b in zip(trace,net.trace))
        torch.testing.assert_close(result,hist[-1],atol=1e-10,rtol=0)
        assert err<1e-10
        print(order,c,steps,err)
