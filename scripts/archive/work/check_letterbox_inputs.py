import csv,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageOps,ImageFont
from transformers import AutoProcessor
import timm
sys.path.insert(0,str(Path('outputs').resolve()))
from run_stage1 import CHECKPOINTS,REVISIONS,INPUT_SIZE,letterbox

dataset=Path.home()/'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691'
with (dataset/'stage1/splits.csv').open() as f:
 rows=list(csv.DictReader(f))
modes={}
for name in ('clip','siglip2'):
 p=AutoProcessor.from_pretrained(CHECKPOINTS[name],revision=REVISIONS[name],use_fast=False).image_processor
 def transform(image, processor=p):
  out=processor(images=[image],return_tensors='pt')['pixel_values'][0]
  return out
 modes[name]=(transform,p.image_mean,p.image_std)
name='dinov3'
model=timm.create_model(f"hf-hub:{CHECKPOINTS[name]}@{REVISIONS[name]}",pretrained=False,num_classes=0)
config=timm.data.resolve_model_data_config(model)
modes[name]=(timm.data.create_transform(**config,is_training=False),config['mean'],config['std'])
ratios=[]
for row in rows:
 if row['split']!='validation':continue
 with Image.open(dataset/row['image_path']) as im:
  im=ImageOps.exif_transpose(im)
  ratios.append((im.width/im.height,row))
wide=max(ratios,key=lambda r:r[0])[1]
tall=min(ratios,key=lambda r:r[0])[1]
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf',18)
board=Image.new('RGB',(1080,1280),'#eef3ef')
draw=ImageDraw.Draw(board)
draw.text((15,8),'实际输入张量  默认预处理与等比补边',font=font,fill='#142c21')

def invert(t,m,s):
 a=t.numpy().transpose(1,2,0)*np.array(s)+np.array(m)
 return Image.fromarray(np.uint8(np.clip(a*255,0,255).round()))

for i,row in enumerate([wide,tall]):
 with Image.open(dataset/row['image_path']) as im:
  rgb=ImageOps.exif_transpose(im).convert('RGB')
 y0=35+615*i
 draw.text((15,y0),f"{row['key']}   原图 {rgb.width} × {rgb.height}",font=font,fill='#142c21')
 for j,(name,(transform,mean,std)) in enumerate(modes.items()):
  size=INPUT_SIZE[name]
  padded=letterbox(rgb,size)
  t=transform(padded)
  assert tuple(t.shape)==(3,size,size)
  restored=invert(t,mean,std)
  np.testing.assert_array_equal(np.asarray(restored),np.asarray(padded))
  before=invert(transform(rgb),mean,std)
  x=360*j+16
  draw.text((x,y0+28),name,font=font,fill='#142c21')
  for k,(tag,im) in enumerate([('默认',before),('等比补边',restored)]):
   yy=y0+54+k*273
   draw.text((x,yy),tag,font=font,fill='#142c21')
   board.paste(im,(x,yy+24))
  print(row['key'],name,tuple(t.shape),'verified no second crop or resize')
out=Path('outputs/stage1_letterbox')
out.mkdir(exist_ok=True)
board.save(out/'input_previews.jpg',quality=92)
