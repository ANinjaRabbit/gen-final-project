from runner import *
import shutil,subprocess
from time import perf_counter as clock
B=128
def log(**d):
    line=json.dumps(dict(timestamp=time.strftime('%F %T'),**d))
    print(line,flush=True)
    with open('events.jsonl','a') as f: print(line,file=f)

@torch.no_grad()
def generate_set(net,row,phase):
    name=row['id']
    start,count=(61000,1000) if phase=='pilot' else (0,int(row['images']))
    folder=Path('outputs',phase,name)
    folder.mkdir(exist_ok=True,parents=True)
    metadata=json.dumps([row,start,count,B,hashlib.sha256(Path('sampler.py').read_bytes()).hexdigest()])
    config=folder.parent/(name+'.json')
    if config.exists() and config.read_text()!=metadata: raise RuntimeError('config changed')
    config.write_text(metadata)
    done=folder.parent/(name+'.done')
    if done.exists(): return
    torch.cuda.reset_peak_memory_stats()
    begin=clock()
    generated=0
    pure=0
    log(stage=phase,id=name,event='begin',**stats())
    for idx in range(start,start+count,B):
        guard()
        if shutil.disk_usage('.').free<5*2**30: raise RuntimeError('low disk')
        seeds=list(range(idx,min(start+count,idx+B)))
        paths=[folder/f'{i:06}.png' for i in seeds]
        if all(p.exists() for p in paths): continue
        args=inputs(net,seeds)
        torch.cuda.synchronize()
        t=clock()
        images=sample(net,row,args)
        bad=~torch.isfinite(images).flatten(1).all(1)
        if bad.any():
            pos=bad.nonzero().flatten().tolist()
            retry=[seeds[j] for j in pos]
            print('FP32_RETRY',name,retry,flush=True)
            net.use_fp16=False
            try:
                for k in range(0,len(pos),32):
                    images[pos[k:k+32]]=sample(net,row,inputs(net,retry[k:k+32]))
            finally:
                net.use_fp16=True
            with open('retry.csv','a') as out:
                for seed in retry: print(name,seed,sep=',',file=out)
        torch.cuda.synchronize()
        dt=clock()-t; pure+=dt; print("TIME",name,idx,len(seeds),dt,flush=True)
        data=pixels(images)
        for p,im in zip(paths,data):
            tmp=p.with_suffix('.part')
            Image.fromarray(im).save(tmp,format='PNG')
            tmp.replace(p)
        generated+=len(seeds)
        if generated==B or generated%640==0:
            log(stage=phase,id=name,completed=seeds[-1]-start+1,rate=generated/(clock()-begin),**stats())
    assert {p.stem for p in folder.glob('*.png')}=={f'{i:06}' for i in range(start,start+count)}
    record=dict(stage=phase,id=name,event='finished',generated=generated,elapsed=clock()-begin,sampler_s=pure,**stats())
    log(**record)
    done.write_text(json.dumps(record))

if __name__=='__main__':
    setup()
    row=next(r for r in rows if r['id']==sys.argv[1])
    net=network()
    net.use_fp16=True
    generate_set(net,row,'pilot' if '--pilot' in sys.argv else 'formal')
