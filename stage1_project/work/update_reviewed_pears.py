from pathlib import Path
import json,csv,io,sys
root=Path('/Users/pengyitong/Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness')
data=root/'data/processed/fruit_691'
ids={'test:392','test:18','test:339','test:324','test:319'}
out=Path('outputs/stage1_updated_pear')
source=data/'labels_reviewed.json'
split=data/'stage1/splits.csv'
def replace(path,content):
 tmp=path.with_suffix(path.suffix+'.pear.tmp')
 tmp.write_bytes(content)
 tmp.replace(path)
if len(sys.argv)==1:
 assert source.read_bytes()==Path('outputs/labels_reviewed.json').read_bytes()
 obj=json.loads(source.read_bytes()); classes=obj['class_order']
 found=set()
 for r in obj['records']:
  if r['key'] in ids:
   i=classes.index('pear'); assert r['targets'][i]==r['reviewed_labels']['pear']==0
   r['targets'][i]=r['reviewed_labels']['pear']=1
   r['labels']=[c for c,v in zip(classes,r['targets']) if v]
   found.add(r['key'])
 assert found==ids
 out.mkdir(exist_ok=True)
 for f in (source,split): (out/('before_'+f.name)).write_bytes(f.read_bytes())
 content=(json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode()
 replace(Path('outputs/labels_reviewed.json'),content)
 rows=list(csv.DictReader(split.open()))
 for r in rows:
  if r['key'] in ids: assert r['split']=='test' and r['pear']=='0';r['pear']='1'
 assert {r['key'] for r in rows}=={r['key'] for r in obj['records']}
 for r,b in zip(rows,obj['records']):
  assert r['key']==b['key'] and [int(r[c]) for c in classes]==b['targets']
 buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (out/'splits.csv').write_bytes(buf.getvalue().encode())
else:
 for f in (source,split): assert f.read_bytes()==(out/('before_'+f.name)).read_bytes()
 replace(source,Path('outputs/labels_reviewed.json').read_bytes())
 replace(split,(out/'splits.csv').read_bytes())
