import base64
import csv
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from transformers import AutoProcessor

sys.path.insert(0,str(Path('outputs').resolve()))
from run_stage1 import CHECKPOINTS, REVISIONS, CLASSES, choose_thresholds, load_split

dataset=Path.home()/'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691'
stage=Path('outputs/stage1')
out=Path('outputs/stage1_audit')
out.mkdir(exist_ok=True)
rows,labels,sha=load_split(dataset)
merged=json.loads((dataset/'labels_reviewed.json').read_text())
assert list(CLASSES)==merged['class_order']
mapping=json.loads((dataset/'stage1/class_mapping.json').read_text())
assert mapping==dict(zip(CLASSES,range(5),strict=True))
by_id={r['key']:r for r in merged['records']}
assert len(rows)==len(by_id)==691
for i,r in enumerate(rows):
 assert r['image_path']==by_id[r['key']]['image_path']
 assert labels[i].tolist()==by_id[r['key']]['targets']
masks={name:np.array([r['split']==name for r in rows]) for name in ('train','validation','test')}
assert [sum(mask) for mask in masks.values()]==[494,120,77]

def read_csv(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))

def write_csv(path, header, data):
 with path.open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(data)

variants=[('clip','zero','CLIP Zero-shot'),('clip','linear','CLIP Linear Probe'),('siglip2','zero','SigLIP 2 Zero-shot'),
          ('siglip2','linear','SigLIP 2 Linear Probe'),('dinov3','linear','DINOv3 Linear Probe')]
macro=[]; detail=[]; error=[]; score_sets={}
for model,method,name in variants:
 archive=np.load(f'work/audit-{model}.npz')
 scores=archive[method]
 assert scores.shape==labels.shape and np.isfinite(scores).all()
 assert archive['split_sha'].item()==sha
 folder=stage/f'{model}_{"zero_shot" if method=="zero" else "linear"}'
 metrics=json.loads((folder/'metrics.json').read_text())
 assert metrics['split_sha256']==sha and metrics['checkpoint_revision']==archive['revision'].item()
 stored={}
 for split in ('validation','test'):
  items=read_csv(folder/f'{split}_predictions.csv')
  mask=masks[split]
  assert [x['key'] for x in items]==[row['key'] for idx,row in enumerate(rows) if mask[idx]]
  for c_idx,c in enumerate(CLASSES):
   assert [int(x[f'label_{c}']) for x in items]==labels[mask,c_idx].tolist()
  stored[split]=np.array([[float(x[f'score_{c}']) for c in CLASSES] for x in items],dtype='float32')
  np.testing.assert_allclose(scores[mask],stored[split],atol=0.004,rtol=0.002)
  scores[mask]=stored[split]
 thresholds=np.array([metrics['classes'][c]['threshold'] for c in CLASSES])
 np.testing.assert_array_equal(choose_thresholds(labels[masks['validation']],stored['validation']),thresholds)
 decisions=scores>=thresholds
 for split,mask in masks.items():
  ds=labels[mask]
  ss=scores[mask]
  pp=decisions[mask]
  ap=average_precision_score(ds,ss,average=None)
  precision,recall,f1,n=precision_recall_fscore_support(ds,pp,average=None,zero_division=0)
  macro.append([name,split,len(ds),ap.mean(),f1.mean()])
  if split=='test':
   np.testing.assert_allclose([ap.mean(),f1.mean()],[metrics['mAP'],metrics['macro_f1']])
  for j,c in enumerate(CLASSES):
   tp=int(np.sum((ds[:,j]==1)&pp[:,j])); fp=int(np.sum((ds[:,j]==0)&pp[:,j])); fn=int(n[j]-tp)
   detail.append([name,split,c,n[j],precision[j],recall[j],f1[j],ap[j],tp,fp,fn,thresholds[j]])
   if split in ('validation','test'):
    for tag,t,p in [('FP',0,1),('FN',1,0)]:
     ix=np.flatnonzero(mask&(labels[:,j]==t)&(decisions[:,j]==p))
     ix=sorted(ix,key=lambda i:float(scores[i,j])*(1 if p==0 else -1))[:3]
     error.extend([name,split,c,tag,rank,rows[i]['key'],rows[i]['image_path'],scores[i,j],thresholds[j]]
                  for rank,i in enumerate(ix,1))
 score_sets[name]=scores
write_csv(out/'split_metrics.csv',['baseline','split','images','mAP','macro_F1'],macro)
write_csv(out/'per_class_metrics.csv',['baseline','split','fruit','positives','precision','recall','F1','AP','TP','FP','FN','threshold'],detail)
write_csv(out/'ranked_errors.csv',['baseline','split','fruit','type','rank','image_id','image_path','logit','threshold'],error)

zh=dict(zip(CLASSES,['苹果','梨','桃','葡萄','柠檬']))
clip=AutoProcessor.from_pretrained(CHECKPOINTS['clip'],revision=REVISIONS['clip'],use_fast=False).image_processor
sig=AutoProcessor.from_pretrained(CHECKPOINTS['siglip2'],revision=REVISIONS['siglip2'],use_fast=False).image_processor
dino_model=timm.create_model(f"hf-hub:{CHECKPOINTS['dinov3']}@{REVISIONS['dinov3']}",pretrained=False,num_classes=0)
dc=timm.data.resolve_model_data_config(dino_model)
dino=timm.data.create_transform(**dc,is_training=False)
print('INPUT',clip.size,clip.crop_size,sig.size,dc)
E=html.escape

def open_image(key):
 with Image.open(dataset/by_id[key]['image_path']) as im:return ImageOps.exif_transpose(im).convert('RGB')

def to_image(arr,mean,std):
 arr=arr.numpy().transpose(1,2,0)
 return Image.fromarray(np.uint8(np.clip((arr*np.array(std)+np.array(mean))*255,0,255).round()))

def encode_url(img):
 img=img.copy();img.thumbnail((450,370))
 b=io.BytesIO();img.save(b,'JPEG',quality=83)
 return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()

def preview(key,all_models):
 im=open_image(key)
 images=[('原图',im)]
 for name,transform in ([('CLIP',clip),('SigLIP 2',sig)] if all_models else [('SigLIP 2',sig)]):
  arr=transform(images=[im],return_tensors='pt')['pixel_values'][0]
  images.append((name,to_image(arr,transform.image_mean,transform.image_std)))
 if all_models:images.append(('DINOv3',to_image(dino(im),dc['mean'],dc['std'])))
 return '<div class="pictures">'+''.join(f'<figure><img loading="lazy" src="{encode_url(pic)}" alt="{E(name)}"><figcaption>{name} · {pic.width} × {pic.height}</figcaption></figure>' for name,pic in images)+'</div>'

def table(columns,items):
 return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{E(str(x))}</th>' for x in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{E(str(x))}</td>' for x in row)+'</tr>' for row in items)+'</tbody></table></div>'

parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 1 冻结基线诊断</title><style>
*{box-sizing:border-box}body{background:#edf2ee;color:#1b3028;font:16px/1.55 system-ui,sans-serif;margin:0}main{max-width:1250px;margin:auto;padding:20px}h1,h2{line-height:1.2}h2{margin-top:30px}.scroll{overflow:auto}table{border-collapse:collapse;background:white;width:100%;margin-bottom:12px}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #d4e0d8;white-space:nowrap}th{background:#205843;color:white}article,details{padding:14px;background:white;border:1px solid #d4e0d8;border-radius:10px;margin:10px 0}summary{cursor:pointer;font-weight:650}.pictures{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,175px),1fr));gap:10px}figure{margin:0}img{background:#15221c;width:100%;height:230px;object-fit:contain;display:block;border-radius:6px}figcaption{padding-top:5px}a{color:#205843}</style><main><h1>Stage 1 冻结基线诊断</h1><p>494 张训练图、120 张验证图、77 张测试图。这里使用微调前的模型和已冻结的阈值。Train 的 Linear Probe 指训练内表现。</p>
<nav><a href="#splits">分区指标</a> · <a href="#classes">每类指标</a> · <a href="#inputs">实际输入</a> · <a href="#errors">误报与漏报</a></nav>
<h2 id="splits">三个分区的表现</h2>''']
parts.append(table(['模型','分区','图片数','mAP','Macro-F1'],([n,s,k,f'{a:.3f}',f'{f:.3f}'] for n,s,k,a,f in macro)))
parts.append('<h2 id="classes">每类指标</h2><p>正样本数、精确率、召回率、F1、AP，以及误报和漏报张数。</p>')
for _,_,name in variants:
 parts.append(f'<details {"open" if name=="SigLIP 2 Linear Probe" else ""}><summary>{E(name)}</summary>')
 parts.append(table(['分区','水果','正样本','Precision','Recall','F1','AP','误报','漏报'],
                     ([s,zh[c],n,*[f'{v:.3f}' for v in (p,r,f,a)],fp,fn] for b,s,c,n,p,r,f,a,tp,fp,fn,t in detail if b==name)))
 parts.append('</details>')
parts.append('<h2 id="inputs">实际送进模型的图</h2><p>将输入张量反归一化还原。可直接看出缩放、裁切或形变。选取三张比例不同的验证图，供比较。</p>')
valids=[r['key'] for r in rows if r['split']=='validation']
ratios={}
for k in valids:
 with Image.open(dataset/by_id[k]['image_path']) as src:
  im=ImageOps.exif_transpose(src);ratios[k]=im.width/im.height
for key in dict.fromkeys([max(ratios,key=ratios.get),min(ratios,key=ratios.get),'train:3953']):
 parts.append(f'<article><strong>{key}</strong>{preview(key,True)}</article>')
parts.append('<h2 id="errors">高分误报和低分漏报</h2><p>这里展示原冻结版 SigLIP 2 Linear Probe 的验证集及测试集每类各一张。高分误报按分数从高到低，低分漏报按分数从低到高。测试错例用于诊断。</p>')
for split in ('validation','test'):
 parts.append(f'<details {"open" if split=="validation" else ""}><summary>{split} 错例</summary>')
 for name,s,c,tag,rank,key,path,sc,th in error:
  if name!='SigLIP 2 Linear Probe' or split!=s or rank!=1:continue
  vals=by_id[key]['targets']
  positive='、'.join(zh[k] for k,v in zip(CLASSES,vals) if v) or '五类均无'
  parts.append(f'<article><strong>{zh[c]}{"误报" if tag=="FP" else "漏报"} · {key}</strong><p>复核标签 {positive} · 分数 {sc:.3f} · 阈值 {th:.3f}</p>{preview(key,False)}</article>')
 parts.append('</details>')
parts.append('</main></html>')
(out/'diagnostics.html').write_text(''.join(parts),encoding='utf-8')
print('MACRO',macro)
print('SIG TEST',[r for r in detail if r[0]=='SigLIP 2 Linear Probe' and r[1]=='test'])
print('SIG ERRORS',[r[:7] for r in error if r[0]=='SigLIP 2 Linear Probe' and r[4]==1])
