import os,sys,csv,time,pickle,hashlib,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,'edm')
import torch
from PIL import Image
import generate
from sampler import unipc_sampler
MiB=2**20
rows=list(csv.DictReader(open('matrix.csv')))
def guard():
    free,total=torch.cuda.mem_get_info()
    if free+torch.cuda.memory_reserved()<4608*MiB or free<1536*MiB:
        raise RuntimeError(f'Insufficient dedicated GPU headroom: {free//MiB} MiB free')
    if Path('STOP').exists(): raise SystemExit('STOP requested')

def setup():
    torch.cuda.set_per_process_memory_fraction(3072*MiB/torch.cuda.get_device_properties(0).total_memory)
    guard()

def network():
    with open('resources/edm-cifar10-32x32-cond-vp.pkl','rb') as f:
        return pickle.load(f)['ema'].eval().requires_grad_(False).cuda()

def inputs(net,seeds):
    rnd=generate.StackedRandomGenerator(torch.device('cuda'),seeds)
    z=rnd.randn([len(seeds),3,32,32],device='cuda')
    y=torch.eye(net.label_dim,device='cuda')[rnd.randint(net.label_dim,size=[len(seeds)],device='cuda')]
    return z,y,rnd

def sample(net,row,args):
    z,y,rnd=args
    opts=dict(num_steps=int(row['steps']),randn_like=rnd.randn_like)
    if row['method']=='Heun': return generate.edm_sampler(net,z,y,**opts)
    return unipc_sampler(net,z,y,order=int(row['order']),corrector=row['corrector']=='yes',**opts)

def pixels(x):
    if not torch.isfinite(x).all(): raise ValueError('nonfinite output')
    return (x*127.5+128).clip(0,255).to(torch.uint8).permute(0,2,3,1).cpu().numpy()

def stats():
    return dict(reserved_MiB=torch.cuda.max_memory_reserved()//MiB,free_MiB=torch.cuda.mem_get_info()[0]//MiB)

