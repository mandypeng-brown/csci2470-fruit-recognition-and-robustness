from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
import json
root=Path.home()/'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691'
rows={r['key']:r for r in json.loads((root/'labels.json').read_text())['records']}
def sheet(groups,out,cell=310):
 canvas=Image.new('RGB',(cell*max(map(len,groups)),(cell+25)*len(groups)),'#f2f2f2')
 draw=ImageDraw.Draw(canvas)
 for y,group in enumerate(groups):
  for x,key in enumerate(group):
   with Image.open(root/rows[key]['image_path']) as src:
    im=ImageOps.exif_transpose(src).convert('RGB')
    im.thumbnail((cell-12,cell-12))
    canvas.paste(im,(cell*x+(cell-im.width)//2,(cell+25)*y+(cell-im.height)//2))
   draw.text((cell*x+10,(cell+25)*y+cell),key,fill='black')
 canvas.save(out,quality=90)
if __name__=='__main__':
 sheet([['test:325','train:2679'],['train:3786','train:3787'],['train:1972','train:2303','train:2555'],['test:86','test:99','train:791'],['train:3770','train:3789'],['train:3875','train:3890']],'work/detail.jpg',340)
