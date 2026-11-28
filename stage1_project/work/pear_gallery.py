import base64,csv,html,json
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageOps
p=Path('/Users/pengyitong/Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness/data/processed/fruit_691')
o=Path('outputs/stage1/siglip2_linear')
def records(name):
 return {r['key']:r for r in json.loads((p/name).read_text())['records']}
orig=records('labels.json')
rev=records('labels_reviewed.json')
names=dict(apple='苹果',pear='梨',peach='桃子',grapes='葡萄',lemon='柠檬')
def caption(items):
 return '、'.join(names[c] for c in names if c in items) or '五类均无'
cards=[]
counts={}
threshold=json.loads((o/'metrics.json').read_text())['classes']['pear']['threshold']
for split in ('test','validation'):
 rows=list(csv.DictReader((o/f'{split}_predictions.csv').open()))
 for kind in ('误报','漏报'):
  errors=[r for r in rows if r['prediction_pear']!=r['label_pear'] and (r['prediction_pear']=='1')==(kind=='误报')]
  counts[split,kind]=len(errors)
  for r in sorted(errors,key=lambda r:float(r['score_pear']),reverse=kind=='误报'):
   key=r['key']; a=orig[key]; b=rev[key]
   assert all(int(r['label_'+c])==b['reviewed_labels'][c] for c in names)
   assert (float(r['score_pear'])>=threshold)==(kind=='误报')
   with Image.open(p/b['image_path']) as im:
    im=ImageOps.exif_transpose(im).convert('RGB'); buf=BytesIO(); im.save(buf,format='JPEG',quality=91)
   src=base64.b64encode(buf.getvalue()).decode()
   cards.append(f'''<article data-s="{split}" data-k="{kind}"><img loading="lazy" alt="{key} 原画" src="data:image/jpeg;base64,{src}"><section><h2>{key} · {kind}</h2><small>{'测试集' if split=='test' else '验证集'}　梨分数 {float(r['score_pear']):.3f}</small><p>原始标注　{caption(a['labels'])}<br>人工复核　{caption(b['labels'])}<br>模型预测　{caption([c for c in names if r['prediction_'+c]=='1'])}</p></section></article>''')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>梨预测错误图集</title><style>*{box-sizing:border-box}body{margin:24px auto;padding:0 20px;max-width:1400px;font:16px/1.6 system-ui;color:#242d26;background:#f7f6f0}h1,h2,p{margin:.45em 0}label{display:inline-block;margin:8px 15px 10px 0}select{font:inherit}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr));gap:16px}article{background:white;border:1px solid #ccc;border-radius:8px;overflow:hidden}img{width:100%;height:320px;object-fit:contain;background:#222}section{padding:0 16px 12px}[hidden]{display:none}</style><h1>梨预测错误图集</h1><p>SigLIP2 Linear · 224 默认预处理。以最终人工复核为准。误报指人工无梨、模型报有；漏报指人工有梨、模型报无。标签列出五类中判为存在的水果。</p><label>数据集 <select id="s"><option value="test">测试集</option><option value="validation">验证集</option><option value="">全部</option></select></label><label>错误类型 <select id="k"><option value="">全部错误</option><option>误报</option><option>漏报</option></select></label><strong id="count"></strong><main>'''+''.join(cards)+'''</main><script>const s=document.querySelector('#s'),k=document.querySelector('#k');function filter(){let n=0;for(const a of document.querySelectorAll('article')){a.hidden=!!((s.value&&s.value!==a.dataset.s)||(k.value&&k.value!==a.dataset.k));if(!a.hidden)n++}document.querySelector('#count').textContent=n+' 张'}s.onchange=k.onchange=filter;filter()</script></html>'''
out=Path('outputs/梨预测错误图集.html');out.write_text(page);assert out.read_text().count('data:image/jpeg;base64,')==sum(counts.values());print(counts)
