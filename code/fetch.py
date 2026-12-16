from concurrent.futures import ThreadPoolExecutor
import sys
sys.path.insert(0,'edm')
import dnnlib, requests, pathlib, shutil
pathlib.Path('resources').mkdir(exist_ok=True)
root='https://nvlabs-fi-cdn.nvidia.com/edm/'
def fetch(url):
    name=url.split('/')[-1]
    if 'inception' in name:
        with dnnlib.util.open_url(url) as f: print(name, len(f.read()),flush=True)
        return
    p=pathlib.Path('resources',name)
    if p.exists(): return
    with requests.get(url,stream=True,timeout=60) as r:
        print(name,r.status_code,r.headers.get('Content-Type'),flush=True)
        r.raise_for_status()
        with p.with_suffix('.part').open('wb') as f: shutil.copyfileobj(r.raw,f)
        p.with_suffix('.part').replace(p)
with ThreadPoolExecutor(3) as pool:
    for t in [pool.submit(fetch,u) for u in [root+'pretrained/edm-cifar10-32x32-cond-vp.pkl', root+'fid-refs/cifar10-32x32.npz','https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl']]:
        try: t.result()
        except Exception: raise
