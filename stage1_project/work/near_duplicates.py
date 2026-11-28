from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from collections import defaultdict
import numpy as np
import json,hashlib
root=Path.home()/'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691'
rows=json.loads((root/'labels.json').read_text())['records']
arrays=[]; hashes=[]; exact=defaultdict(list)
cos=np.cos(np.pi/32*(np.arange(32)+0.5)*np.arange(8)[:,None])
for r in rows:
 with Image.open(root/r['image_path']) as src:
  im=ImageOps.exif_transpose(src).convert('RGB')
  exact[(im.size,hashlib.sha256(im.tobytes()).digest())].append(r['key'])
  rgb=np.asarray(im.resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
  arrays.append(rgb)
  hashes.append([(v>np.median(v)) for gray in [rgb.mean(2),rgb.mean(2)[:,::-1]] for v in [(cos@gray@cos.T).flatten()[1:]]])
rgb=np.array(arrays)
hashes=np.array(hashes)
gray=rgb.mean(3).reshape(len(rows),-1)
gray-=gray.mean(1,keepdims=True)
gray/=np.maximum(np.linalg.norm(gray,axis=1,keepdims=True),1e-6)
corr=gray@gray.T
mirrored=gray.reshape(-1,32,32)[:,:,::-1].reshape(-1,1024)
corr=np.maximum(corr,gray@mirrored.T)
pairs=[]
for i in range(len(rows)-1):
 a=rgb[i+1:]; b=rgb[i]
 mae=np.minimum(abs(a-b).mean((1,2,3)),abs(a-b[:,::-1]).mean((1,2,3)))
 ph=(hashes[i+1:]!=hashes[i,0]).sum(2).min(1)
 for offset in np.flatnonzero((corr[i,i+1:]>.81)|(ph<=14)):
  j=i+1+int(offset)
  pairs.append((i,j,int(ph[offset]),float(mae[offset])))
pairs.sort(key=lambda p:-corr[p[0],p[1]])
print('exact', [v for v in exact.values() if len(v)>1], 'candidates',len(pairs))
Path('work/near-pairs.json').write_text(json.dumps(pairs))
for n in range(0,len(pairs),24):
 batch=pairs[n:n+24]
 sheet=Image.new('RGB',(1040,176*((len(batch)+3)//4)),'white')
 d=ImageDraw.Draw(sheet)
 for idx,(i,j,h,m) in enumerate(batch):
  x=(idx%4)*260;y=(idx//4)*176
  for k,off in [(i,0),(j,130)]:
   with Image.open(root/rows[k]['image_path']) as src:
    im=ImageOps.exif_transpose(src).convert('RGB')
    im.thumbnail((128,139))
    sheet.paste(im,(x+off+(128-im.width)//2,y))
   d.text((x+off+3,y+141),rows[k]['key'],fill='black')
  d.text((x+3,y+155),f'#{n+idx}  {h} / {m:.1f}',fill='black')
 sheet.save(f'work/duplicates-sheet-{n//24}.jpg')
