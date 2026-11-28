const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const html = fs.readFileSync('outputs/水果标签会议复核.html', 'utf8');
const data = html.match(/<script id="dataset" type="application\/json">([\s\S]+?)<\/script>/)[1];
const script = html.match(/<script>\n([\s\S]+?)<\/script>/)[1];
const elements = new Map();
class Element {
  constructor() { this.value = ''; this.options = []; }
  add(o) { this.options.push(o); }
  replaceChildren(...children) { this.children = children; }
  insertCell() { const cell = new Element(); (this.cells ||= []).push(cell); return cell; }
  append(child) { this.child = child; }
  setAttribute() {}
  click() { this.clicked = true; }
}
function element(id) {
  if (!elements.has(id)) elements.set(id,new Element());
  return elements.get(id);
}
element('dataset').textContent = data;
element('queue').value = 'all';
const storage = new Map();
let exported;
vm.runInNewContext(script,{document:{getElementById:element,createElement:()=>new Element(),addEventListener:()=>{}},
  Option:Element, localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
  URL:{createObjectURL:blob=>{exported=blob;return 'blob:meeting';},revokeObjectURL:()=>{}},
  Blob,setTimeout:()=>{}});
assert.equal(element('counter').textContent,'1 / 69 张');
assert.match(element('photo').src,/^data:image\/jpeg;base64,/);
assert.equal(element('labels').children.length,5);
const first = element('key').textContent;
const row = element('labels').children[0];
assert.equal(row.cells.length,5);
const initial = row.cells[4].child.value;
const edited = initial === '1' ? '0' : '1';
row.cells[4].child.value = edited;
row.cells[4].child.onchange();
element('decision').value='待定';
element('decision').onchange();
element('note').value='核对桃标签';
element('note').oninput();
element('next').onclick();
assert.equal(element('counter').textContent,'2 / 69 张');
element('prev').onclick();
assert.equal(element('note').value,'核对桃标签');
assert.equal(element('labels').children[0].cells[4].child.value,edited);
element('search').value=first;
element('search').oninput();
assert.equal(element('key').textContent,first);
element('search').value='';
element('queue').value='all';
element('queue').onchange();
assert.equal(element('counter').textContent,'1 / 69 张');
element('queue').value='unsure';
element('queue').onchange();
assert.equal(element('counter').textContent,'1 / 33 张');
element('pick').value='32';
element('pick').onchange();
assert.equal(element('counter').textContent,'33 / 33 张');
element('export').onclick();
exported.text().then(csv=>{assert.match(csv,/待定.*核对桃标签/);assert.match(csv,/苹果最终/);assert.equal(csv.split("\r\n")[1].split(",")[6],JSON.stringify(edited));console.log('Verified dataset, navigation, filters, notes, and CSV export.');});
