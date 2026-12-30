// Offline logic tests for the case view. These checks do not test browser layout.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const page=fs.readFileSync(__dirname+'/index.html','utf8');
const nodes={},noop=()=>{},finite=(...x)=>x.forEach(n=>assert(Number.isFinite(n)));
const ctx={scale:finite,fillRect:finite,moveTo:finite,lineTo:finite,setLineDash:noop,beginPath:noop,stroke:noop,fillText(t,...x){assert(!/NaN|undefined/.test(t));finite(...x)}};
for(const [,id] of page.matchAll(/ id="([^"]+)"/g))nodes[id]={value:'',classList:{toggle:noop},clientWidth:1000,scrollIntoView:noop,getContext:()=>ctx,replaceChildren(...options){this.options=options;this.selectedIndex=options.length?0:-1}};
nodes.data.textContent=page.split('<script id="data" type="application/json">')[1].split('</script>')[0];
Object.defineProperty(nodes.seq,'value',{get(){return this.options[this.selectedIndex]?.value},set(x){this.selectedIndex=this.options.findIndex(o=>o.value===x)}});
nodes.sort.value='gain';nodes.axis.value='each';
const environment={assert,atob,location:{hash:''},document:{getElementById:id=>nodes[id],querySelectorAll:()=>[]},window:{addEventListener:noop,devicePixelRatio:1},Option:class{constructor(t,v){this.value=v;this.text=t}}};
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0]+
String.raw`
assert.equal(shown.length,530); assert.equal(current.id,'U806');
for(let i=0;i<530;i++){
 Q('seq').selectedIndex=i;show();assert.equal(current.id,shown[i].id);
 Q('zoom').onclick();Q('canvas').onpointermove({offsetX:230});
 assert(!/NaN|undefined/.test(Q('tip').textContent))
}
Q('canvas').clientWidth=320;Q('axis').value='shared';goto('M043');
assert.equal(current.id,'M043');Q('next').onclick();Q('prev').onclick();assert.equal(current.id,'M043');
goto(null,'GHL','M');assert.equal(shown.length,23);
Q('q').value='neverfound';filter();assert.equal(shown.length,0);
goto('U140');assert.equal(current.id,'U140');Q('why').value='spreading';Q('split').value='U';filter();assert.equal(shown.length,20);
`,environment);
console.log('PASS 530 case views, 530 event views, selection, empty state, filters and finite chart coordinates');
