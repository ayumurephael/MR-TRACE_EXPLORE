// Smoke-test embedded script and every record. This is a DOM stub, not a layout test.
const assert=require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm');
const page=fs.readFileSync(__dirname+'/index.html','utf8'),nodes={};
for(const [,id] of page.matchAll(/ id="([^"]+)"/g)){
    assert(!nodes[id],id);
    nodes[id]={value:'',replaceChildren(...options){this.options=options;this.value=options[0]?.value||''}};
}
nodes.data.textContent=page.split('<script id="data" type="application/json">')[1].split('</script>')[0];
const env={assert,console,document:{getElementById:id=>nodes[id],querySelectorAll:()=>[]},
   Option:class{constructor(t,v){this.value=v;this.text=t}}};
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0]+String.raw`
assert.equal(current.id,'788');
assert.equal(shown.length,350);
for(const rec of records){
  direct(rec.id);
  assert.equal(current.file,rec.file);
  for(const action of ['zoom','mode','mode']){
    el(action).onclick();
    assert.equal((el('curves').innerHTML.match(/polyline/g)||[]).length,3);
    assert(!/NaN|Infinity|undefined/.test(el('curves').innerHTML));
    assert(!/NaN|Infinity|undefined/.test(el('caseGlobal').textContent));
  }
}
el('src').value='Exathlon';refresh();assert.equal(shown.length,30);
move(-1);assert.equal(current.id,shown[29].id);move(1);assert.equal(current.id,shown[0].id);
el('search').value='Impossible';refresh();assert(el('card').hidden);
el('order').value='mr';direct('534');assert.equal(current.id,'534');
console.log('Checked 350 case views, 1050 SVG changes, navigation and filters.');
`,env);
