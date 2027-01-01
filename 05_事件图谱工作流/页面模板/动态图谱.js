// 只从当前筛选结果派生图。每个实体节点对应一个事件的一条角色关系。
let disposeGraph, requestedEvent=''
function stopGraph(){if(disposeGraph)disposeGraph();disposeGraph=null}
$('list').addEventListener('click',e=>{
 const link=e.target.closest('.toGraph')
 if(!link)return
 requestedEvent=link.dataset.event
 $('person').value=requestedEvent.split('-E')[0]
 tabs[3].click()
 scrollTo(0,0)
})
function mountGraph(name,rows){
 const jump=requestedEvent
 requestedEvent=''
 let current=Math.max(0,rows.findIndex(e=>e.id===jump)),focus=!!jump,chosen=-1
 const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches
 let moving=!reduce
 const gold='#f6cc80',blue='#88ccff',jade='#65e6c6',red='#ff977e',violet='#c8acff'
 const year=e=>e.start?e.start.slice(0,4):'未定'
 const date=e=>!e.start?'时间未定':e.start+(e.end&&e.start!==e.end?' 至 '+e.end:e.granularity==='open'?' 起':'')
 const groups=new Map()
 rows.forEach((e,i)=>{const k=year(e);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(i)})
 const len=rows.length, total=rows.reduce((s,e)=>s+e.links.length,0)
 $('list').innerHTML=`<div id="atlas"><div id="sky">
 <div class="barhead"><div class="switch"><button id="wide">全景图谱</button><button id="single">事件展开</button></div>
 <div class="legend"><span style="--c:${gold}">工匠</span><span style="--c:${blue}">时间</span><span style="--c:${red}">事件</span><span style="--c:${jade}">实体</span></div>
 <button id="expand">全屏 ⛶</button></div>
 <div id="field"><svg id="web" viewBox="0 0 860 620" aria-label="工匠时间事件实体关系图">
 <defs><clipPath id="maskPhoto"><circle r="36"/></clipPath>
 <radialGradient id="aura"><stop stop-color="#e8be74" stop-opacity=".32"/><stop offset="1" stop-color="#e8be74" stop-opacity="0"/></radialGradient>
 <pattern id="stars" width="253" height="199" patternUnits="userSpaceOnUse">${Array.from({length:26},(_,j)=>'<circle cx="'+(j*83%251)+'" cy="'+(j*j*27%197)+'" r="'+(j%4===0?1:.55)+'" fill="#9ecbff" opacity="'+(.17+j%6*.068)+'"/>').join('')}</pattern></defs>
 <rect width="860" height="620" fill="url(#stars)"/><g id="scene"></g></svg>
 <span id="hint"></span><div id="tip" hidden></div>
 <div class="scale"><button id="motion" title="切换环境动效"></button><button id="minus" aria-label="缩小">−</button><button id="plus" aria-label="放大">＋</button><button id="homeGraph">复位</button></div></div>
 <div class="scrub"><button id="prev" aria-label="上一件">‹ 上一件</button><span id="where"></span><button id="next" aria-label="下一件">下一件 ›</button>
 <input type="range" id="step" min="0" max="${len-1}" aria-label="定位事件"><span id="position"></span></div>
 </div><div id="facts"></div></div>`
 const svg=$('web'),scene=$('scene'),facts=$('facts'),tip=$('tip')
 const polar=(a,x,y)=>[430+Math.sin(a)*x,310-Math.cos(a)*y]
 const text=(x,y,v,c,size=14,anchor='middle')=>`<text x="${x}" y="${y}" fill="${c}" font-size="${size}" text-anchor="${anchor}">${esc(v)}</text>`
 const dot=(r,c,hot)=>`<circle r="${r*2.4}" fill="${c}" opacity="${hot?.12:.065}"/><circle class="body" r="${r}" fill="${c}" stroke="${hot?'#fff5da':c}" stroke-width="${hot?1.6:.4}"/><circle cx="${-r*.25}" cy="${-r*.3}" r="${r*.37}" fill="#fff" opacity=".38"/>`
 const clip=(s,n)=>s.length>n?s.slice(0,n-1)+'…':s
 let labels=[]
 function node(pos,kind,i,j,label,body){
   const [x,y]=pos,w=({root:58,year:22,event:14,entity:7})[kind]
   const b={x,y,kind,w,h:kind==="year"?14:w};lookup.set(pos,b);bodies.push(b)
   const id=labels.push(label)-1
   return `<g class="point" data-label="${id}" data-kind="${kind}" data-i="${i}" data-j="${j}" transform="translate(${x} ${y})" tabindex="0" role="button" aria-label="${esc(label).replaceAll('"','&quot;')}"><circle fill="transparent" r="13"/>${body}</g>`
 }
 function edge(a,b,c,hot,bend=0){
   const id=springs.push({from:a,to:b,bend,hot})-1
   const trail=hot||(!focus&&id%9===0)
   return `<path class="thread" data-edge="${id}" stroke="${c}" stroke-width="${hot?1.85:1.05}" opacity="${hot?.92:.5}" fill="none"/>`+
   (trail&&!reduce?`<circle class="spark" r="${hot?2.6:1.5}" fill="${hot?'#fff8db':c}"/>`:'')
 }
 function root(p){
  return node(p,'root',current,-1,name+' · '+profile(name)[1],
   '<circle r="89" fill="url(#aura)"/><circle class="halo" r="47" fill="none" stroke="'+gold+'" stroke-opacity=".54"/><circle class="body" r="38" fill="#193450" stroke="'+gold+'" stroke-width="2"/>'+
   (photo(name)?'<image href="'+photo(name)+'" x="-36" y="-36" width="72" height="72" preserveAspectRatio="xMidYMin slice" clip-path="url(#maskPhoto)"/>':text(0,10,name[0],gold,32))+
   text(0,69,name,gold,21))
 }
 function panorama(){
  let links='',points='',times='',start=0
  const base=[430,310]
  // 固定种子让同一档案重新打开时形状一致。年份扇区按事件和实体数量分配空间。
  let seed=Array.from(name).reduce((h,c)=>h*31+c.charCodeAt(0),7)>>>0
  const rnd=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)
  const weight=e=>1+Math.sqrt(e.links.length)*.45
  const unit=Math.PI*2/(rows.reduce((s,e)=>s+weight(e),0)+groups.size*.8)
  for(const [k,ids] of groups){
    const span=ids.reduce((s,i)=>s+weight(rows[i]),0)*unit
    const angle=start+span/2+(rnd()-.5)*.08
    const reach=.65+rnd()*.65
    const p=polar(angle,183*reach,132*reach)
    const hot=ids.includes(current),color=k==='未定'?violet:blue
    links+=edge(base,p,color,hot,Math.sin(angle*3+.6)*15)
    times+=node(p,'year',ids[0],-1,k+' · '+ids.length+' 条事件',dot(hot?8:5,color,hot)+text(0,-12,k,hot?'#fff':color,hot?17:14))
    for(const i of ids){
      const e=rows[i],sector=weight(e)*unit,active=i===current
      const a=start+sector/2+(rnd()-.5)*Math.min(.15,sector*.4)
      const depth=.74+rnd()*.42
      const ep=polar(a+.12*Math.sin(angle*3),294*depth,202*depth)
      links+=edge(p,ep,red,active,(rnd()-.5)*22)
      const spread=Math.min(1.4,sector*1.24)
      e.links.forEach((l,m)=>{
        const theta=a+.16*Math.sin(angle*3)+spread*((m+.32+rnd()*.36)/e.links.length-.5)
        const radius=.7+rnd()*.36
        const q=polar(theta,390*radius,274*radius)
        links+=edge(ep,q,jade,active,(rnd()-.5)*14)
        points+=node(q,'entity',i,m,l.role+' · '+l.value,dot(active?5:3.2,jade,active))
      })
      const side=Math.sin(a)>0?-1:1
      points+=node(ep,'event',i,-1,date(e)+' · '+e.title,dot(active?10:6.3,red,active)+(active||len<=9?text(17*side,5,e.type.replace('事件',''),active?'#fff':red,15,side>0?'start':'end'):''))
      start+=sector
    }
    start+=.8*unit
  }
  return links+points+times+root(base)
 }
 function detail(){
  const e=rows[current],a=[87,310],b=[253,310],p=[432,310],n=e.links.length
  let links=edge(a,b,blue,true,-18)+edge(b,p,red,true,18)
  let points=root(a)+node(b,'year',current,-1,date(e),dot(14,e.start?blue:violet,true)+text(0,44,date(e),blue,16))+
   node(p,'event',current,-1,e.title,dot(19,red,true)+text(0,49,e.type,red,19)+text(0,76,clip(e.title,14),'#f1e6d8',14))
  e.links.forEach((l,j)=>{
    const v=(j-(n-1)/2)*Math.min(102,438/Math.max(n-1,1)),x=646-Math.pow(v/260,2)*46
    const q=[x,310+v],active=chosen===j
    links+=edge(p,q,jade,active||chosen<0,v*.18)
    points+=node(q,'entity',current,j,l.role+' · '+l.value,dot(active?12:7,jade,active)+text(18,-4,clip(l.value,12),active?'#fff':'#d6f6f2',15,'start')+text(18,15,l.role+' · '+l.label,jade,12,'start'))
  })
  return links+points+(n?'':text(650,315,'此事件未挂载额外实体','#acbed3',16))
 }
 // 以节点的静止位置为参考，弹簧传递相对位移。固定步长避免高刷新率改变手感。
 let bodies=[],springs=[],lookup=new Map(),frame=0,last=0,acc=0,phase=0
 const clamp=(v,a,b)=>Math.max(a,Math.min(b,v))
 function connect(){
   const els=scene.querySelectorAll('.point')
   for(const el of els){
     const b=bodies[+el.dataset.label]
     b.el=el
     b.neighbors=[]
   }
   for(const path of scene.querySelectorAll('.thread')){
     const s=springs[+path.dataset.edge]
     s.path=path;s.a=lookup.get(s.from);s.b=lookup.get(s.to)
     s.a.neighbors.push(s.b);s.b.neighbors.push(s.a)
     s.spark=path.nextElementSibling?.classList.contains('spark')?path.nextElementSibling:null
   }
   // 只在全景初始化时疏开相邻节点，保留分支的年份顺序。
   if(!focus)for(let pass=0;pass<14;pass++){
     for(let i=0;i<bodies.length;i++){
       const a=bodies[i]
       for(let j=0;j<i;j++){
         const b=bodies[j],x=a.x-b.x,y=a.y-b.y
         const rx=a.w+b.w,ry=a.h+b.h
         if(Math.abs(x)>=rx||Math.abs(y)>=ry)continue
         const d=Math.hypot(x/rx,y/ry)||.001,k=(1-d)*.49/d
         if(k<=0)continue
         if(a.kind!=='root'){a.x+=x*k;a.y+=y*k}
         if(b.kind!=='root'){b.x-=x*k;b.y-=y*k}
       }
       a.x=clamp(a.x,26,834);a.y=clamp(a.y,40,580)
     }
   }
   for(const b of bodies){
     b.mass=b.kind==='root'?2.4:b.kind==='year'?1.35:1
     b.u=b.v=b.vx=b.vy=0
     b.phase=b.x*.033+b.y*.021
   }
   paint()
   wake()
 }
 function stepPhysics(dt){
   for(const b of bodies){
     if(drag?.body===b&&blocked)continue
     let ax=0,ay=0
     for(const n of b.neighbors){
       ax+=n.u-b.u;ay+=n.v-b.v
     }
     const coupling=148/Math.sqrt(Math.max(1,b.neighbors.length))
     const drift=moving&&!reduce?(focus?1.6:b.kind==='entity'?9:b.kind==='event'?6:3):0
     const fx=Math.sin(phase*.68+b.phase)*drift,fy=Math.cos(phase*.52+b.phase)*drift
     const k=reduce?175:68,damper=reduce?31:8.8
     b.vx+=dt*((coupling*ax+k*(fx-b.u))/b.mass-damper*b.vx)
     b.vy+=dt*((coupling*ay+k*(fy-b.v))/b.mass-damper*b.vy)
   }
   for(const b of bodies){
     if(drag?.body===b&&blocked)continue
     b.u+=b.vx*dt;b.v+=b.vy*dt
   }
 }
 function paint(){
   for(const b of bodies){
     b.X=b.x+b.u;b.Y=b.y+b.v
     b.el.setAttribute('transform','translate('+b.X.toFixed(2)+' '+b.Y.toFixed(2)+')')
   }
   for(const {a,b,path,bend,spark,hot} of springs){
     const x=b.X-a.X,y=b.Y-a.Y,r=Math.hypot(x,y)||1
     const strain=Math.hypot(b.u-a.u,b.v-a.v)
     const tension=(bend+.013*((b.vy-a.vy)*x-(b.vx-a.vx)*y)/r)/(1+strain*.018)
     const cx=a.X+x/2-y*tension/r,cy=a.Y+y/2+x*tension/r
     path.setAttribute('d','M'+a.X+' '+a.Y+' Q'+cx+' '+cy+' '+b.X+' '+b.Y)
     if(spark){
       const t=(phase*(hot?.38:.17)+b.phase)%1,s=1-t
       spark.setAttribute('cx',s*s*a.X+2*s*t*cx+t*t*b.X)
       spark.setAttribute('cy',s*s*a.Y+2*s*t*cy+t*t*b.Y)
     }
   }
 }
 function tick(now){
   frame=0
   const elapsed=Math.min(.05,(now-last)*.001)
   if(elapsed<.015){frame=requestAnimationFrame(tick);return}
   last=now;acc+=elapsed
   while(acc>=1/120){
     if(moving&&!reduce)phase+=1/120
     stepPhysics(1/120);acc-=1/120
   }
   paint()
   if(moving||drag||bodies.some(b=>Math.abs(b.vx)+Math.abs(b.vy)+Math.abs(b.u)+Math.abs(b.v)>.045))frame=requestAnimationFrame(tick)
 }
 function wake(){if(!frame){last=performance.now();frame=requestAnimationFrame(tick)}}
 function release(){
   if(drag?.body){
     const b=drag.body
     if(performance.now()-drag.time>80||reduce)b.vx=b.vy=0
     b.el.classList.remove('held')
   }
   drag=null
 }
 let scale=1,dx=0,dy=0,drag=null,blocked=false
 function transform(){scene.setAttribute('transform','translate('+dx+' '+dy+') scale('+scale+')')}
 function reset(){scale=1;dx=dy=0;transform()}
 function zoom(f,x=430,y=310){
   const s=Math.max(.55,Math.min(scale*f,5))
   dx=x-(x-dx)*s/scale;dy=y-(y-dy)*s/scale;scale=s;transform()
 }
 function local(e){return new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse())}
 svg.onwheel=e=>{if(e.ctrlKey||e.shiftKey){e.preventDefault();const p=local(e);zoom(e.deltaY<0?1.18:1/1.18,p.x,p.y)}}
 svg.onpointerdown=e=>{
   if(e.button!==0||drag)return
   const point=e.target.closest('.point'),body=point?bodies[+point.dataset.label]:null
   blocked=false
   drag={p:local(e),dx,dy,id:e.pointerId,body,u:body?.u,v:body?.v,time:performance.now()}
 }
 svg.onpointermove=e=>{
   if(drag&&drag.id===e.pointerId){
     const p=local(e),x=p.x-drag.p.x,y=p.y-drag.p.y
     if(Math.hypot(x,y)>4||blocked){
       if(!blocked){
         svg.setPointerCapture(e.pointerId)
         drag.body?.el.classList.add('held')
         blocked=true;tip.hidden=true
       }
       const b=drag.body
       if(b){
         const now=performance.now(),dt=Math.max(.008,(now-drag.time)*.001)
         const u=drag.u+x/scale,v=drag.v+y/scale
         b.vx=clamp((u-b.u)/dt,-680,680);b.vy=clamp((v-b.v)/dt,-680,680)
         b.u=u;b.v=v;drag.time=now;wake()
       }else{dx=drag.dx+x;dy=drag.dy+y;transform()}
     }
     return
   }
   const point=e.target.closest('.point')
   tip.hidden=!point
   if(point){
     tip.textContent=labels[point.dataset.label]
     const r=$('field').getBoundingClientRect()
     tip.style.left=Math.max(4,Math.min(e.clientX-r.left+14,r.width-tip.offsetWidth-6))+'px'
     tip.style.top=Math.max(3,e.clientY-r.top-tip.offsetHeight-12)+'px'
   }
 }
 svg.onpointerup=svg.onpointercancel=svg.onlostpointercapture=release
 svg.onpointerleave=()=>{tip.hidden=true;if(!blocked)release()}
 $('plus').onclick=()=>zoom(1.25)
 $('minus').onclick=()=>zoom(.8)
 $('homeGraph').onclick=reset
 function syncMotion(){
   wake()
   svg.querySelectorAll('.halo').forEach(x=>x.style.animationPlayState=moving?'running':'paused')
   $('motion').textContent=moving?'静止':'浮动'
   $('motion').hidden=reduce
 }
 $('motion').onclick=()=>{moving=!moving;syncMotion()}
 function draw(){
   release();tip.hidden=true;labels=[];bodies=[];lookup.clear();springs=[]
   const e=rows[current]
   $('wide').classList.toggle('active',!focus)
   $('single').classList.toggle('active',focus)
   $('position').textContent=(current+1)+' / '+len
   $('step').value=current;$('where').textContent=date(e)
   $('prev').disabled=current===0;$('next').disabled=current===len-1
   $('hint').textContent=focus?(e.links.length?'选择实体查看来源 · ':'')+'拖动节点 · 点击人物返回全景':groups.size+' 组时间 · '+len+' 件事 · '+total+' 条关系　拖拽节点 · 点击展开'
   scene.innerHTML='<g class="appear">'+(focus?detail():panorama())+'</g>'
   connect();syncMotion()
   const link=e.links[chosen],refs=Object.entries(e.sources)
   if(link)refs.sort(([a],[b])=>Number(link.refs.includes(b))-Number(link.refs.includes(a)))
   facts.innerHTML='<div class="pair"><h2>'+avatar(name)+esc(name)+'</h2><small>'+esc(profile(name)[1])+'</small></div>'+
    '<h3>'+esc(date(e))+'</h3><span class="graphType" style="color:'+tone(e.type)+'">'+esc(e.type)+'</span>　<small>'+esc(e.id)+'</small>'+
    '<h4>'+esc(e.title)+'</h4>'+e.notes.map(t=>'<p><small>'+esc(t)+'</small></p>').join('')+
    '<h5>实体关系 · '+e.links.length+'</h5>'+
    (e.links.map((l,j)=>'<button class="rel '+(chosen===j?'chosen':'')+'" data-link="'+j+'"><span>'+esc(l.role)+'</span>'+esc(l.value)+'</button>').join('')||'<small>原记录未挂载额外实体</small>')+
    '<details '+(link?'open':'')+'><summary>原文与时间依据 · '+refs.length+' 条来源</summary>'+
    refs.map(([r,t])=>'<p class="'+(link&&link.refs.includes(r)?'selectedSource':'')+'"><small>'+esc(r)+'</small><br>'+esc(t)+'</p>').join('')+
    e.records.map(r=>'<p><small>'+esc(r.id)+' · '+esc(r.expression||'时间未定')+'</small><br>'+esc(r.reason||r.title)+'</p>').join('')+
    '</details><div class="factNav"><button id="toggleView">'+(focus?'返回全景':'展开关系')+'</button><button id="goRecord">定位到档案 ↗</button></div>'
   facts.scrollTop=0
   if(link)facts.querySelector('details').scrollIntoView({block:'nearest'})
   $('toggleView').onclick=()=>select(current,!focus)
   $('goRecord').onclick=()=>{
     const id=e.id
     tabs[0].click()
     const el=[...$('list').querySelectorAll('.toGraph')].find(x=>x.dataset.event===id)
     if(el){el.closest('section').scrollIntoView({block:'center'});el.focus({preventScroll:true})}
   }
 }
 function select(i,f=focus,j=-1){
   if(f!==focus)reset()
   current=i;focus=f;chosen=j;draw()
 }
 function activate(ev){
   const p=ev.target.closest('.point')
   if(!p||blocked&&ev.type==='click')return
   const {kind,i,j}=p.dataset
   if(kind==='root'){select(current,false);reset();return}
   select(+i,true,+j)
 }
 svg.onclick=activate
 svg.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate(e)}}
 facts.onclick=e=>{const btn=e.target.closest('[data-link]');if(btn)select(current,true,chosen===+btn.dataset.link?-1:+btn.dataset.link)}
 $('wide').onclick=()=>select(current,false)
 $('single').onclick=()=>select(current,true)
 $('step').oninput=e=>select(+e.target.value)
 $('prev').onclick=()=>select(Math.max(0,current-1))
 $('next').onclick=()=>select(Math.min(len-1,current+1))
 $('expand').hidden=!document.fullscreenEnabled
 $('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('atlas').requestFullscreen()
 $('atlas').onfullscreenchange=()=>$('expand').textContent=document.fullscreenElement?'退出全屏':'全屏 ⛶'
 disposeGraph=()=>{cancelAnimationFrame(frame);release();if(document.fullscreenElement===$('atlas'))document.exitFullscreen()}
 draw()
}


