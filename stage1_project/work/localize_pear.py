import csv,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont,ImageOps
from transformers import AutoModel,AutoProcessor
sys.path.insert(0,str(Path("outputs").resolve()))
from run_stage1 import CHECKPOINTS,REVISIONS
dataset=Path.home()/'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691'
def rows(path):
 with path.open() as file:return list(csv.DictReader(file))
paths={r['key']:r['image_path'] for r in rows(Path('outputs/stage1/splits.csv'))}
pred=rows(Path('outputs/stage1/siglip2_linear/validation_predictions.csv'))
fp=sorted((r for r in pred if r['label_pear']=='0' and r['prediction_pear']=='1'),key=lambda r:-float(r['score_pear']))
tp=max((r for r in pred if r['label_pear']=='1' and r['prediction_pear']=='1'),key=lambda r:float(r['score_pear']))
device='mps' if torch.backends.mps.is_available() else 'cpu'
torch.set_num_threads(4)
ckpt=CHECKPOINTS['siglip2']; rev=REVISIONS['siglip2']
model=AutoModel.from_pretrained(ckpt,revision=rev,use_safetensors=True).to(device).eval()
prep=AutoProcessor.from_pretrained(ckpt,revision=rev,use_fast=False)
head={k:v.to(device) for k,v in torch.load('outputs/stage1/siglip2_linear/head.pt',map_location='cpu',weights_only=True).items()}
@torch.inference_mode()
def score(x):
 f=model.vision_model(pixel_values=x.to(device)).pooler_output
 return torch.nn.functional.linear(torch.nn.functional.normalize(f,dim=1),head['weight'],head['bias'])[:,1].cpu().numpy()

cell=470; image_h=330; stride=365
board=Image.new('RGB',(cell*2,stride*4+78),'#f1f4f2')
draw=ImageDraw.Draw(board)
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf',19)
title=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Unicode.ttf',25)
draw.text((15,11),'梨的定位诊断 · SigLIP 2 Linear Probe',font=title,fill='#183328')
draw.text((15,46),'左：原图    右：遮挡后分数下降的区域（红色越深，降幅越大）',font=font,fill='#183328')
for i,row in enumerate([*fp[:3],tp]):
 key=row['key']
 with Image.open(dataset/paths[key]) as src: im=ImageOps.exif_transpose(src).convert('RGB')
 x=prep(images=[im],return_tensors='pt')['pixel_values']
 base=float(score(x)[0])
 assert abs(base-float(row['score_pear']))<0.003,(key,base,row['score_pear'])
 n=7; size=48; dims=x.shape[-1]
 edges=np.linspace(0,dims-size,n,dtype=int)
 tiles=[]
 for top in edges:
  for left in edges:
   a=x.clone()
   a[:,:,top:top+size,left:left+size]=0
   tiles.append(a)
 drops=base-np.concatenate([score(torch.cat(tiles[j:j+16])) for j in range(0,len(tiles),16)])
 heat=np.zeros((dims,dims),dtype='f');weight=np.zeros_like(heat)
 for delta,(top,left) in zip(drops,[(a,b) for a in edges for b in edges],strict=True):
  heat[top:top+size,left:left+size]+=max(0,float(delta))
  weight[top:top+size,left:left+size]+=1
 heat/=np.maximum(weight,1)
 peak=float(heat.max())
 heat/=max(1e-6,peak)
 im.thumbnail((cell-20,image_h-24))
 alpha=Image.fromarray(np.uint8(heat*170)).resize(im.size,Image.Resampling.BILINEAR)
 hot=Image.composite(Image.new('RGB',im.size,'#ff371e'),im,alpha)
 y=78+i*stride
 for j,picture in enumerate([im,hot]):
  board.paste(picture,(j*cell+(cell-im.width)//2,y+(image_h-im.height)//2))
 tag='误报' if row['label_pear']=='0' else '正确检出'
 draw.text((15,y+image_h),f'{key}  ·  {tag}  ·  原始梨分数 {base:.2f}  ·  最大单块遮挡降分 {max(drops):.2f}',font=font,fill='#183328')
 print(key,tag,round(base,3),round(float(max(drops)),3),flush=True)
board.save('outputs/梨预测定位对照.jpg',quality=90)
