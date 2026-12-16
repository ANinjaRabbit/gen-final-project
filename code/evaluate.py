from runner import *
import numpy as np
import fid

class CheckedLoader(torch.utils.data.DataLoader):
    def __iter__(self):
        for batch in super().__iter__():
            guard()
            yield batch

if __name__=='__main__':
    os.environ.update(USE_LIBUV='0',MASTER_ADDR='127.0.0.1')
    setup()
    torch.utils.data.DataLoader=CheckedLoader
    fid.dist.init()
    try:
        name=sys.argv[1]
        root=Path('outputs/formal')
        count=next(int(r['images']) for r in rows if r['id']==name)
        with np.load('resources/cifar10-32x32.npz') as ref:
            mu,sigma=fid.calculate_inception_stats(image_path=str(root/name),num_expected=count,max_batch_size=64,num_workers=2)
            score=fid.calculate_fid_from_inception_stats(mu,sigma,ref['mu'],ref['sigma'])
        if not np.isfinite(score): raise ValueError('invalid FID')
        print(name,score,stats())
        tmp=root/(name+'.tmp')
        tmp.write_text(str(score))
        tmp.replace(root/(name+'.fid'))
    finally:
        torch.distributed.destroy_process_group()
