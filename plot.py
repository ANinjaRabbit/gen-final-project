import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,zipfile,io
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
D=Path('figures')
r={x['id']:x for x in csv.DictReader(open('data/results.csv'))}
fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
for ax,field,title in zip(axes,['nfe','median_ms_image'],['Network evaluations (NFE)','Sampling time (ms/image)']):
 for code,name,c,marker in [('H','Heun','#c05435','s'),('U','UniPC-2','#007a75','o')]:
  a=[r[code+n] for n in ['09','15','21','35']]
  x=[float(i[field]) for i in a]; y=[float(i['fid']) for i in a]
  if field!='nfe': x,y=x[1:],y[1:]
  ax.plot(x,y,color=c,marker=marker,lw=2,label=name)
  for i,j in zip(x,y):
   if field=='nfe' or 1.7<j<5: ax.annotate(f'{j:.2f}',(i,j),xytext=((12 if code=='H' else -8) if i<25 else 0,9 if code=='H' else -15),textcoords='offset points',ha='center',bbox=dict(facecolor='white',alpha=.86,edgecolor='none',pad=.3),color=c,fontsize=9)
 ax.set_xlabel(title);ax.set_ylabel('FID');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
 if field=='nfe':
  ax.set_yscale('log'); ax.set_ylim(1.25,55);ax.set_xticks([9,15,21,35]);ax.set_yticks([2,4,10,20,40],['2','4','10','20','40']);ax.set_xlim(7,38);ax.legend(frameon=False)
 else:
  ax.set_xlim(10,32);ax.set_ylim(1.45,4.9);ax.axhspan(1.84767,2.04767,color='#d8efea');ax.legend(frameon=False)
fig.savefig(D/'tradeoff.png',dpi=220)
def load_font(size=25):
 for candidate in ('C:/Windows/Fonts/arialbd.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf'):
  try:
   return ImageFont.truetype(candidate, size)
  except OSError:
   pass
 return ImageFont.load_default()

font=load_font(25)
for start in [0,8]:
 ids=['H35','U35','H21','U21','H15','U15','A15','P15','H09','U09']
 pic=Image.new('RGB',(1140,1380),'white');d=ImageDraw.Draw(pic)
 for j in range(8):d.text((160+130*j,21),str(j+start),font=font,fill='#304b61',anchor='mm')
 for i,k in enumerate(ids):
  y=48+130*i+8*(i//2)
  d.text((5,y+60),k,font=font,fill='#007a75' if k.startswith('U') else '#304b61',anchor='lm')
  if True:
   for j in range(8):
    im=Image.open(Path('samples')/k/f'{start+j:06}.png')
    pic.paste(im.resize((124,124),Image.Resampling.NEAREST),(98+130*j,y))
 pic.save(D/f'samples{start}.png')
