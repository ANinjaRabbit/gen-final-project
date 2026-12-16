from pathlib import Path
import csv,zipfile,statistics,math
import sys
base=Path('data')
archives=Path(sys.argv[1]) if len(sys.argv)>1 else None
for r in csv.DictReader((base/'results.csv').open()):
 k=r['id']
 if archives:
  with zipfile.ZipFile(archives/(k+'.zip')) as z:
   assert len(z.namelist())==50000 and set(z.namelist())=={f'{i:06}.png' for i in range(50000)}
   assert z.testzip() is None
 lines=[s.split() for s in (base/(k+'.log')).read_text().splitlines() if s.startswith('TIME ')]
 assert [int(l[2]) for l in lines]==list(range(0,50000,128))
 vals=[float(l[4])*1000/128 for l in lines if l[3]=='128'][5:]
 assert len(vals)==385 and math.isclose(statistics.median(vals),float(r['median_ms_image']))
 assert float((base/(k+'.fid')).read_text())==float(r['fid'])
 print(k,'OK',len(vals),flush=True)
