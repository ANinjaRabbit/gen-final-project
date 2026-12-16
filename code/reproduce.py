import csv,sys,subprocess,statistics,json,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
root=Path('outputs/formal')
if root.exists() and any(root.iterdir()):
    raise SystemExit('Use a fresh directory for an independent timing run.')
with open('measurements.csv','w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['id','nfe','fid','median_ms_image','speedup','generation_s'])
    for row in csv.DictReader(open('matrix.csv')):
        k=row['id']
        with open(k+'.log','w') as log:
            subprocess.run([sys.executable,'-u','experiment.py',k],stdout=log,check=True)
        subprocess.run([sys.executable,'evaluate.py',k],check=True)
        t=[float(s.split()[4])*1000/128 for s in Path(k+'.log').read_text().splitlines() if s.startswith('TIME ') and s.split()[3]=='128'][5:]
        assert len(t)==385
        ms=statistics.median(t)
        if k=='H35': baseline=ms
        w.writerow([k,row['nfe'],float((root/(k+'.fid')).read_text()),ms,baseline/ms,json.loads((root/(k+'.done')).read_text())['elapsed']])
        out.flush()
