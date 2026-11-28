import base64
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path.home() / 'Documents/Brown/2470/finalproject/csci2470-fruit-recognition-and-robustness'
dataset = root / 'data/processed/fruit_691'
data = json.loads((dataset / 'labels.json').read_text())
classes = ['apple', 'pear', 'peach', 'grapes', 'lemon']
assert data['class_order'] == classes
original = {row['key']: row for row in data['records']}
items = []
paths = {}
person = 'Yitong'
review = json.loads((root / 'data/review_by_person/Yitong/review.json').read_text())
assert review['reviewer'] == person
for row in review['records']:
    key = row['key']
    base = original[key]
    old = base['targets']
    new = [row['reviewed_labels'][fruit] for fruit in classes]
    conflicts = sum(value in (0, 1) and value != before for before, value in zip(old, new, strict=True))
    uncertain = new.count(2)
    if not (conflicts or uncertain):
        continue
    paths[key] = dataset / base['image_path']
    items.append(dict(id=f'{person}/{key}', person=person, key=key, original=old, review=new,
                      conflicts=conflicts, uncertain=uncertain))
assert len({item['id'] for item in items}) == len(items)
items.sort(key=lambda item: (-item['conflicts'], -item['uncertain'], not item['key'].startswith('test:'),
                             item['person'], int(item['key'].split(':')[1])))
cache = Path('work/meeting_images')
cache.mkdir(exist_ok=True)
def load(pair):
    key, source = pair
    assert source.is_file(), source
    out = cache / (key.replace(':', '_') + '.jpg')
    if not out.is_file():
        subprocess.run(['/usr/bin/sips', '-s','format','jpeg','-s','formatOptions','72','-Z','1280', str(source), '--out',str(out)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    image = out.read_bytes()
    assert image.startswith(b'\xff\xd8')
    return key, 'data:image/jpeg;base64,' + base64.b64encode(image).decode('ascii')
with ThreadPoolExecutor(max_workers=8) as pool:
    photos = dict(pool.map(load, paths.items()))
for item in items:
    item['photo'] = photos[item['key']]
payload = dict(items=items, fruits=['苹果', '梨', '桃', '葡萄', '柠檬'])
template = Path('work/meeting.html').read_text()
page = Path('outputs/水果标签会议复核.html')
page.write_text(template.replace('__DATASET__', json.dumps(payload, ensure_ascii=False).replace('<','\\u003c')), encoding='utf-8')
print('Per reviewer:', Counter(item['person'] for item in items))
print('With conflict:', sum(bool(item['conflicts']) for item in items))
print('Images:',len(photos),'Size:',page.stat().st_size)
