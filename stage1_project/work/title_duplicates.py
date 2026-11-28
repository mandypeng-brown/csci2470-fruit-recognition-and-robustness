from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from collections import defaultdict
import numpy as np
import json,hashlib
root=Path.home()/'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691'
rows=json.loads((root/'labels.json').read_text())['records']
from itertools import combinations
g=defaultdict(list)
for i,r in enumerate(rows):
 if r.get('title'):g[r['title'].casefold().strip()].append(i)
pairs=[(i,j,0,0) for v in g.values() for i,j in combinations(v,2)]
idx={r['key']:i for i,r in enumerate(rows)}
pairs += [(idx['test:86'],idx['test:99'],0,0)]
print(len(pairs))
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
 sheet.save(f'work/title-sheet-{n//24}.jpg')
