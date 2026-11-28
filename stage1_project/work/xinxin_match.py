from detail_duplicates import root,rows,sheet
import json,subprocess,numpy as np
from PIL import Image,ImageOps
doc=json.loads(subprocess.check_output(['git','-C',str(root.parents[2]),'show','origin/main:stage1_project/docs/reviews/Xinxin_uncertain_replaced.json']))
ids=[r['key'] for r in doc['records']]
def vec(key):
 out=[]
 with Image.open(root/rows[key]['image_path']) as im:
  im=ImageOps.exif_transpose(im).convert('L')
  for cut in (0,.04,.08,.12,.17,.22):
   w,h=im.size
   a=np.asarray(im.crop((w*cut,h*cut,w*(1-cut),h*(1-cut))).resize((32,32),Image.Resampling.LANCZOS),dtype='f')
   for v in (a,a[:,::-1]):
    u=v.ravel()-v.mean()
    out.append(u/max(np.linalg.norm(u),1e-5))
 return np.stack(out)
target=np.concatenate([vec('test:99'),vec('train:791')])
rank=sorted([(float((target@vec(k).T).max()),k) for k in ids],reverse=True)
print('test:86 owner Xinxin:', 'test:86' in ids)
print([(round(s,3),k,rows[k]['title']) for s,k in rank[:15]])
sheet([['test:99','train:791','test:86'],*[ [k for _,k in rank[i:i+3]] for i in range(0,12,3)]],'work/xinxin-candidates.jpg',275)
