'use strict';
const Q=id=>document.getElementById(id), store=JSON.parse(Q('data').textContent), records=store.rows, traces=store.traces;
const pct=n=>(n*100).toFixed(2), pp=n=>(n>0?'+':'')+pct(n), label={short:'方差缩放',mild:'背景扣减',strong:'强校准'}, whyNames={resample:'加入粗尺度与逐格填充',spreading:'12d 最大恢复',correction:'校准'};
const lanes=['1×','32×','六路逐格','六路 12d','六路校准'], ink=['#496475','#9b6741','#5b64a5','#147872','#153f6a'];
const tips={U806:'唯一异常点在 893。12d 后，745 的正常峰反超该点。支持度把它拉回第一。',U140:'事件覆盖 [630,751)。加入 16× 后大量正常点排到异常区间前面。支持度救回了最高点，仍未救回区间。',M043:'GHL 的强校准成功例。多倍率简单均值仍低于 3%，校正背景后超过 84%。',M050:'强校准同样会损害排名。在该文件上，逐格填充到最大恢复上升，校准后又回落。',M193:'六路校准接近满分，加入局部支持度反而引入负增益。',U838:'单变量本身就能受益。M 182 中存在完全相同的通道和真值，但两者使用不同评分容差。',M175:'本页使用冻结缓存。重新关闭 GW-SRSA 时，强校准触发量从 0.893 变为 1.667，见第 06 节。'};
let current,view='full',shown=[],geom;
function options(id,items){Q(id).replaceChildren(...items.map(([v,s])=>new Option(s,v)))}
options('source',[['','全部来源'],...[...new Set(records.map(r=>r.source))].sort().map(s=>[s,s])]);
function filter(wanted){
  const value=k=>Q(k).value, k=value('sort'), key=k.replace('-',''), direction=k.startsWith('-')?-1:1;
  shown=records.filter(r=>(!value('split')||r.task===value('split'))&&(!value('source')||r.source===value('source'))&&(!value('sign')||r.sign===value('sign'))&&(!value('why')||r.largest_drop===value('why'))&&r.file.toLowerCase().includes(value('q').trim().toLowerCase()));
  shown.sort((a,b)=>direction*(a[key]-b[key])||a.id.localeCompare(b.id));
  options('seq',shown.map(r=>[r.id,r.task+' · '+r.file+'　Δ '+pp(r.gain)]));
  Q('panel').hidden=!shown.length;Q('matches').textContent=shown.length?'匹配 '+shown.length+' / 530　·　Δ 为校准后六路相对 1× 的分差':'无匹配，请更改筛选条件';
  Q('seq').disabled=!shown.length;
  if(shown.some(r=>r.id===wanted))Q('seq').value=wanted;
  show();
}
function show(){
  const i=Q('seq').selectedIndex;current=shown[i];Q('prev').disabled=i<1;Q('next').disabled=i<0||i>=shown.length-1;
  if(!current)return;
  const r=current;
  Q('caseTitle').textContent=r.file;
  Q('caseInfo').textContent=['TSB-AD-'+r.task, r.n.toLocaleString()+' 点',r.channels+' 通道', r.events+' 起事件','时长中位数 '+r.median,'容差参数 '+r.period,label[r.branch]].join('　·　');
  const cols=[['1×',r.one],['逐格填充',r.box],['线性插值',r.linear],['12d 均值',r.six],['六路校准',r.cal],['1× + 支持',r.one_sp_sup6],['六路校准 + 支持',r.cal_sup6]];
  Q('caseScores').innerHTML='<table><thead><tr><th>VUS-PR ↑</th>'+cols.map(c=>'<th>'+c[0]+'</th>').join('')+'</tr></thead><tbody><tr><td>得分 %</td>'+cols.map(c=>'<td>'+pct(c[1])+'</td>').join('')+'</tr></tbody></table>';
  Q('comment').textContent='主对照 '+pp(r.gain)+' 点，固定六倍率支持度 '+pp(r.supported_gain)+' 点。'+(r.largest_drop?'最大损失步骤为'+whyNames[r.largest_drop]+'。':'')+(tips[r.id]||'');
  setView('full');
}
function setView(v){view=v;Q('zoom').classList.toggle('on',v==='zoom');Q('whole').classList.toggle('on',v==='full');paint()}
function fmt(n){return n===0?'0':n>=.01?String(+n.toPrecision(3)):n.toExponential(1)}
function paint(){
  if(!current)return;
  const pack=traces[current.file],[lo,hi,sc,b64]=pack[view], bytes=Uint8Array.from(atob(b64),s=>s.charCodeAt(0)),k=bytes.length/11;
  const el=Q('canvas'),w=el.clientWidth,h=500,ratio=Math.min(window.devicePixelRatio||1,2),left=w<550?85:132,W=w-left-12,row=84;
  if(W<1)return;
  el.width=Math.round(w*ratio);el.height=h*ratio;
  const ctx=el.getContext('2d');ctx.scale(ratio,ratio);
  const x=i=>left+i*W/k;
  function text(s,a,b,align='right',col='#536469',weight=400){ctx.textAlign=align;ctx.fillStyle=col;ctx.font=weight+' '+(w<550?11:13)+'px system-ui';ctx.fillText(s,a,b)}
  function line(y,color,dash=[]){ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(left+W,y);ctx.stroke();ctx.setLineDash([])}
  text('真实标签',left-9,25);
  for(let i=0;i<k;i++)if(bytes[10*k+i]){ctx.fillStyle='#b24843';ctx.fillRect(x(i),13,Math.max(1,W/k),13);ctx.fillStyle='rgba(190,63,54,.10)';ctx.fillRect(x(i),28,Math.max(1,W/k),422)}
  const topAll=Math.max(...sc.map(s=>s[0]));
  for(let j=0;j<5;j++){
    const top=Q('axis').value==='shared'?topAll:sc[j][0],base=105+j*row;
    line(base,'#aebfc2');line(base-59,'#e0e7e5');
    text(lanes[j],left-9,base-22,'right',ink[j],700);text(fmt(top),left-9,base-52);text('0',left-9,base+3);
    if(sc[j][1]<=top)line(base-59*sc[j][1]/top,'#899896',[4,4]);
    for(let l=0;l<2;l++){
      ctx.beginPath();ctx.lineWidth=l?1.65:1;ctx.strokeStyle=ink[j];ctx.globalAlpha=l?1:.42;
      for(let i=0;i<k;i++){const y=base-59*bytes[(2*j+l)*k+i]/255*sc[j][0]/top;if(i===0)ctx.moveTo(x(i+.5),y);else ctx.lineTo(x(i+.5),y)}
      ctx.stroke();ctx.globalAlpha=1;ctx.lineWidth=1;
    }
  }
  const ticks=w<600?2:5;
  for(let i=0;i<=ticks;i++)text(Math.round(lo+(hi-1-lo)*i/ticks).toLocaleString(),x(k*i/ticks),470,!i?'left':i===ticks?'right':'center');
  text('时间点',left-9,470);geom={lo,hi,sc,bytes,k,left,W};
  Q('tip').textContent='典型事件 ['+pack.event.join(', ')+')　·　指向曲线可查看每个时间桶的近似峰值。';
}
Q('canvas').onpointermove=e=>{
  if(!geom||!current)return;
  const {lo,hi,sc,bytes,k,left,W}=geom,i=Math.floor((e.offsetX-left)*k/W);if(i<0||i>=k)return;
  const edge=j=>lo+Math.floor(j*(hi-lo)/k);
  Q('tip').textContent='['+edge(i)+', '+edge(i+1)+')　'+(bytes[10*k+i]?'包含异常':'正常')+'　'+lanes.map((s,j)=>s+' '+fmt(bytes[2*j*k+i]/255*sc[j][0])).join('　');
};
for(const c of ['split','source','sign','sort','why'])Q(c).onchange=()=>filter();
Q('q').oninput=()=>filter();Q('axis').onchange=paint;Q('whole').onclick=()=>setView('full');Q('zoom').onclick=()=>setView('zoom');
Q('seq').onchange=show;
for(const [id,d] of [['prev',-1],['next',1]])Q(id).onclick=()=>{Q('seq').selectedIndex+=d;show()};
function goto(id,source,task){
  for(const k of ['q','sign','why'])Q(k).value='';Q('split').value=task||'';Q('source').value=source||'';Q('sort').value='gain';
  filter(id);Q('casePanel').scrollIntoView();
}
document.querySelectorAll('.jump').forEach(a=>a.onclick=e=>{e.preventDefault();const id=a.hash.slice(1);goto(id,a.dataset.source,a.dataset.task);if(id)try{history.replaceState(null,'','#'+id)}catch{}});
window.addEventListener('resize',paint);
const initial=location.hash.slice(1);
if(records.some(r=>r.id===initial))goto(initial);else filter('U806');