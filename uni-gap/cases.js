'use strict';
const records=JSON.parse(document.getElementById('data').textContent);
const el=k=>document.getElementById(k), pct=v=>v.toFixed(2);
let shown=[],current,zoom=true,rank=false;
const sources=Array.from(new Set(records.map(u=>u.src))).sort();
el('src').replaceChildren(new Option('所有来源',''),...sources.map(x=>new Option(x,x)));
function pick(d){
 current=d;el('file').value=d.id;
 const gap=d.tr-d.mr;
 el('name').textContent=d.file;
 el('brief').textContent=d.n.toLocaleString('en-US')+' 个点  ·  '+d.ev+' 起事件  ·  时长中位数 '+d.med+'  ·  周期 '+d.period;
 el('caseMr').textContent=pct(d.mr);el('caseTr').textContent=pct(d.tr);
 el('caseDiff').textContent=(gap>0?'+':'')+pct(gap);
 el('caseLong').textContent=pct(d.long);
 el('caseGlobal').textContent=pct(d.global_iqr);
 el('caseMulti').textContent=pct(d.multi);
 el('caseAtf').textContent=pct(d.atf);
 el('caseText').textContent='5% 正常点误报预算下，MR-TRACE 覆盖 '+pct(d.cov)+'%，Time-RCD 覆盖 '+pct(d.tc)+'%。'+
   (d.dense?'存在异常占至少一半的短窗。':'所有短窗中异常均少于一半。')+
   ' 当前事件为 ['+d.a+', '+d.b+')，共 '+(d.b-d.a)+' 点。';
 draw();
}
function refresh(id){
 const s=el('src').value,word=el('search').value.trim().toUpperCase(),order=el('order').value;
 let matches=records.filter(d=>(!s||d.src===s)&&d.file.toUpperCase().includes(word));
 matches.sort((a,b)=>order==='id'?a.file.localeCompare(b.file):order==='both'?Math.max(a.mr,a.tr)-Math.max(b.mr,b.tr):
    ((b.tr-b.mr)-(a.tr-a.mr))*(order==='mr'?-1:1));
 shown=matches;
 el('num').textContent=matches.length+' / 350';el('card').hidden=!matches.length;
 el('file').replaceChildren(...matches.map(d=>new Option(d.file+'    Δ '+(d.tr-d.mr).toFixed(2),d.id)));
 el('prev').disabled=el('next').disabled=matches.length<2;
 if(matches.length)pick(matches.find(d=>d.id===id)||matches[0]);
}
function direct(id){
 el('search').value='';el('src').value='';zoom=true;rank=false;refresh(id);
}
function move(by){
 if(shown.length)pick(shown[(shown.indexOf(current)+by+shown.length)%shown.length]);
}
function draw(){
 const d=current;if(!d)return;
 el('zoom').textContent=zoom?'切换到全序列':'查看事件细节';el('mode').textContent=rank?'查看原分数':'查看正常分位';
 const lo=zoom?d.l:0,hi=zoom?d.h:d.n,series=zoom?d.zoom:d.full;
 const w=1040,x=113,right=1027,W=right-x, H=392;
 const at=t=>x+(t-lo)/(hi-lo)*W;
 let svg='<rect width="1040" height="392" fill="white"/>';
 const label=(a,b,s,anchor='end',color='#334d62',size=13)=>'<text x="'+a+'" y="'+b+'" fill="'+color+'" font-size="'+size+'" text-anchor="'+anchor+'">'+s+'</text>';
 for(const [l,h] of d.runs){
   if(l>=hi||h<=lo)continue;
   svg+='<rect x="'+at(Math.max(l,lo))+'" y="12" width="'+Math.max(.95,at(Math.min(h,hi))-at(Math.max(l,lo)))+'" height="345" fill="#ffdccc" opacity=".64"/>';
 }
 svg+=label(x-8,26,'异常区间');
 for(const [l,h] of d.runs){
   if(l>=hi||h<=lo)continue;
   svg+='<rect x="'+at(Math.max(l,lo))+'" y="15" width="'+Math.max(1,at(Math.min(h,hi))-at(Math.max(l,lo)))+'" height="10" fill="#c25933"/>';
 }
 for(let i=0;i<3;i++){
   const v=(rank&&i)?d.ranks[i-1].map(z=>z/1000):series[i],c=['#52677a','#006e70','#6a4a9a'][i];
   const low=(rank&&i)?0:Math.min(...v),high=(rank&&i)?1:Math.max(...v);
   const top=47+i*110,f=z=>top+81-(high===low ? .5:(z-low)/(high-low))*81;
   svg+=label(x-8,top+44,['观测 z','MR 1×','Time-RCD'][i],'end',c,14);
   for(const z of [high,low]){
     svg+=label(x-8,f(z)+4,Number(z.toPrecision(4)), 'end','#607789',12);
     svg+='<path stroke="#d0dbde" stroke-dasharray="3 4" d="M '+x+' '+f(z)+' H '+right+'"/>';
   }
   if(rank&&i)svg+='<path stroke="#b05030" stroke-dasharray="6 4" d="M '+x+' '+f(.95)+' H '+right+'"/>';
   const points=v.map((z,j)=>(x+(j+.5)*W/v.length).toFixed(2)+','+f(z).toFixed(2)).join(' ');
   svg+='<polyline points="'+points+'" stroke="'+c+'" stroke-width="1.65" stroke-linejoin="round" fill="none"/>';
 }
 for(let i=0;i<5;i++)svg+=label(x+i*W/4,380,Math.round(lo+(hi-lo)*i/4),i===0?'start':i===4?'end':'middle');
 el('curves').innerHTML=svg;
 el('chartnote').textContent=(rank?'全序列中每个分箱取正常点经验分位的最大值，虚线为 95%。分位只用于诊断，长分箱易接近 1。':'MR 为原始 logit，Time-RCD 为类别 1 概率，纵轴各自标值。两条线绝对高度不可直接比较。')+
 ' 观测仅作展示，整条序列标准化。浅橙为真实异常。分数与观测的普通视图最多 360 格取均值，窄峰可能变矮。评测使用原始逐点值。';
}
el('file').onchange=()=>pick(shown.find(d=>d.id===el('file').value));
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);
el('search').oninput=()=>refresh();el('order').onchange=()=>refresh();el('src').onchange=()=>refresh();
el('zoom').onclick=()=>{zoom=!zoom;rank=false;draw()};
el('mode').onclick=()=>{rank=!rank;zoom=false;draw()};
document.querySelectorAll('[data-case]').forEach(b=>b.onclick=()=>direct(b.dataset.case));
direct('788');
