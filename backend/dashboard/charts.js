(function(g){
"use strict";
const $=id=>document.getElementById(id),clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const ORANGE="#ff6b28",WHITE="#ebeae8",GRAY="#c2bfba",MONO=' Consolas,monospace';
const ticks=["Delta","Theta","Alpha","Beta","Gamma"];
function time(s,fraction=true){
 const n=Math.round(s*100),mins=Math.floor(n/6000),seconds=Math.floor(n/100)%60;
 return String(mins).padStart(fraction?2:1,"0")+":"+String(seconds).padStart(2,"0")+(fraction?"."+String(n%100).padStart(2,"0"):"");
}
function canvas(id){
 const c=$(id),w=c.clientWidth,h=c.clientHeight,ratio=Math.min(devicePixelRatio||1,2);
 if(!w||!h)return {};
 if(c.width!==Math.round(w*ratio)||c.height!==Math.round(h*ratio)){c.width=Math.round(w*ratio);c.height=Math.round(h*ratio)}
 const k=c.getContext("2d");k.setTransform(ratio,0,0,ratio,0,0);k.clearRect(0,0,w,h);
 return {k,w,h};
}
function line(k,x,y,x2,y2,color,width=1){
 k.beginPath();k.lineWidth=width;k.strokeStyle=color;k.moveTo(x,y);k.lineTo(x2,y2);k.stroke();
}
function pickChannels(all,key){
 const display=["Fp1","Fp2","C3","C4","P3","P4","O1","O2"];
 if(!display.includes(key))display[2]=key;
 return display.filter(k=>all.includes(k));
}
function spectrum(trace,rate){
 // Hann-tapered 2s DFT. Bin groups preserve the five physical frequency intervals.
 const N=trace.length,groups=[[],[],[],[],[]],band=[.5,4,8,13,30,40.01];
 const data=trace.map((v,i)=>v*.5*(1-Math.cos(2*Math.PI*i/(N-1))));
 for(let i=1;i<=Math.floor(40*N/rate);i++){
  const f=i*rate/N,bin=band.findIndex(x=>x>f)-1;if(bin<0)continue;
  const step=2*Math.PI*i/N,cs=Math.cos(step),sn=Math.sin(step);
  let a=0,b=0,X=1,Y=0;
  for(const v of data){a+=v*X;b+=v*Y;const tmp=X*cs-Y*sn;Y=Y*cs+X*sn;X=tmp}
  groups[bin].push((a*a+b*b)*2/(N*N));
 }
 return groups.map(group=>Array.from({length:7},(_,j)=>{
  const start=Math.floor(j*group.length/7),end=Math.floor((j+1)*group.length/7);
  return group.slice(start,end).reduce((a,b)=>a+b,0)/Math.max(1,end-start)
 }));
}
function extremaFrom(input){
 return input.map(row=>{const points=[],step=Math.ceil(row.length/1800);for(let j=0;j<row.length;j+=step){
  const chunk=row.slice(j,j+step);points.push([Math.min(...chunk),Math.max(...chunk)]);
 }return points});
}
function create(state,onChannel,onSeek){
 let mouse=null,windowZoom=1,railStart=0,railSpan=0,down=false,preview=null,grid,overview=null;
 let lastPulse=0,activeSpectrum=null,specId=null,specCh=null;
 const sig=$("signals"),rail=$("timeline");
 function scope(){
  const f=state.frame;if(!f)return;
  const {k,w,h}=canvas("signals");if(!k)return;
  const rec=f.research_data,filtered=state.filtered,source=filtered?rec.filtered_eeg:rec.raw_eeg;
  const names=pickChannels(rec.channels,state.channel);
  const l=w<420?39:45,r=w-8,top=5,bottom=h-29,step=(bottom-top)/names.length,W=r-l;
  grid={names,l,r,top,bottom,step};
  const size=clamp(Math.floor(w*.025),12,17);
  k.font=(size-1)+"px"+MONO;
  for(let j=0;j<=40;j++){
   const x=l+W*j/40;
   line(k,x,top,x,bottom,j%5===0?"#4c4b49":"#2d2c2b",j%5===0?1:.8);
   if(j%5===0){
    line(k,x,bottom,x,bottom+5,"#999");
    if(w<480&&j%10!==0)continue;
    k.textAlign=j===40?"right":"center";k.fillStyle=WHITE;
    k.fillText((j/20).toFixed(2)+(j===40?" s":""),j===40?w-1:x,bottom+21);
   }
  }
  let sampleValue=0;
  names.forEach((name,i)=>{
   const y=top+step*(i+.5),row=source[rec.channels.indexOf(name)],selected=state.channel===name;
   const mean=row.reduce((a,b)=>a+b,0)/row.length;
   const sd=Math.sqrt(row.reduce((a,b)=>a+(b-mean)**2,0)/row.length)||1;
   const amp=step*.146*state.gain/(filtered?1:sd),ink=selected?ORANGE:WHITE;
   k.fillStyle=ink;k.font=(selected?"bold ":"")+size+"px Segoe UI,Arial";k.textAlign="left";
   k.fillText(name,1,y+size*.34);line(k,l,top+i*step,r,top+i*step,"#383736");
   k.save();k.beginPath();k.rect(l,top+i*step,W,step);k.clip();
   k.beginPath();k.strokeStyle=ink;k.lineWidth=selected?1.65:1.18;k.lineJoin="round";
   for(let j=0;j<row.length;j++){
    const x=l+j*W/(row.length-1),yv=y-(row[j]-mean)*amp;
    if(!j)k.moveTo(x,yv);else k.lineTo(x,yv);
   }k.stroke();k.restore();
   if(selected)sampleValue=Math.abs((row[Math.floor(row.length*.575)]-mean)/sd);
  });
  lastPulse=sampleValue;line(k,l,bottom,r,bottom,"#95928c");
  let u=.575;
  if(mouse&&mouse.x>=l&&mouse.x<=r&&mouse.y>=top&&mouse.y<bottom){
   const name=names[Math.floor((mouse.y-top)/step)],trace=source[rec.channels.indexOf(name)];
   u=(mouse.x-l)/W;const j=Math.round(u*(trace.length-1));
   const tip=$("readout");tip.hidden=false;tip.textContent=name+" · "+(j/f.playback.rate).toFixed(3)+" s · "+trace[j].toFixed(2)+(filtered?" SD":" raw");
   tip.style.left=clamp(mouse.x+12,0,Math.max(0,w-tip.offsetWidth))+"px";tip.style.top=Math.max(0,mouse.y-37)+"px";
  }else $("readout").hidden=true;
  line(k,l+W*u,top,l+W*u,bottom,"#fffefacc",1.7);
 }
 function power(){
  const f=state.frame;if(!f)return;
  const {k,w,h}=canvas("bands");if(!k||h<15)return;
  const data=f.research_data;
  if(f!==specId||specCh!==state.channel){
   activeSpectrum=spectrum(data.filtered_eeg[data.channels.indexOf(state.channel)],f.playback.rate);
   specId=f;specCh=state.channel;
  }
  const arr=activeSpectrum.flat(),max=Math.max(...arr,1e-12),group=w/5,unit=group/8,base=h-19;
  const main=activeSpectrum.map(b=>Math.max(...b)).indexOf(max);
  line(k,0,base,w,base,"#999590");
  activeSpectrum.forEach((bins,i)=>{
   k.fillStyle=i===main?ORANGE:"#bbb9b5";
   bins.forEach((v,j)=>{
    const y=Math.max(0,(base-3)*Math.sqrt(v/max));
    k.fillRect(group*i+unit*(j+.64),base-y,Math.max(1.5,unit*.46),y);
   });
   k.font=clamp(Math.floor(w/23),10,13)+"px Segoe UI,Arial";k.fillStyle=WHITE;k.textAlign="center";k.fillText(ticks[i],group*(i+.5),h-3,group-2);
  });
  $("bandChannel").textContent=state.channel;
  $("bands").title=state.channel+" · Filtered signal · √mean power per frequency bin · 0.5–4, 4–8, 8–13, 13–30, 30–40 Hz";
 }
 function timeline(){
  const f=state.frame;if(!f)return;
  const {k,w,h}=canvas("timeline");if(!k)return;
  const p=f.playback,dur=p.duration,t=preview??p.offset_samples/p.rate;
  railSpan=Math.max(2,dur/windowZoom);
  if(!down&&(t<railStart||t+2>railStart+railSpan))railStart=clamp(t-railSpan/4,0,dur-railSpan);
  railStart=clamp(railStart,0,dur-railSpan);
  const X=s=>1+(s-railStart)/railSpan*(w-2),start=X(t),stop=X(t+2);
  const step=[.25,.5,1,2,5,10,15,20,30,60,120,300].find(x=>railSpan/x<=w/Math.min(104,w*.23))||300;
  const y=clamp(h*.33,24,45),bottom=h-7,mid=(bottom+y)/2;
  k.font=clamp(Math.floor(w/88),11,14)+"px"+MONO;
  for(let j=Math.ceil(railStart*10/step-.0001);j<=(railStart+railSpan)*10/step+.0001;j++){
   const s=j*step/10,x=X(s),major=j%10===0;
   line(k,x,y-(major?12:3),x,y,major?"#abaaa6":"#6f6e6b");
   if(major&&w-x>49){
    k.fillStyle=GRAY;k.textAlign=x<24?"left":"center";k.fillText(time(s,step<1),x,Math.max(11,y-18));
   }
  }
  k.textAlign="right";k.fillStyle=WHITE;k.fillText(time(railStart+railSpan,step<1),w,Math.max(11,y-18));
  line(k,w-1,y-12,w-1,y,"#ccc");
  k.fillStyle="#fe672526";k.fillRect(start,y,stop-start,bottom-y);
  const pairs=overview?.extrema[overview.channels.indexOf(state.channel)];
  if(pairs&&pairs.length){
   const N=pairs.length,center=pairs.reduce((a,b)=>a+(b[0]+b[1])/2,0)/N;
   const rms=Math.sqrt(pairs.reduce((a,[a0,b0])=>a+((a0-center)**2+(b0-center)**2)/2,0)/N)||1;
   const Y=x=>clamp(mid-(x-center)/rms*(bottom-y)*.21,y,bottom);
   k.lineWidth=1;k.strokeStyle="#aba8a4";k.beginPath();
   for(let j=Math.floor(railStart/dur*N);j<Math.min(N,Math.ceil((railStart+railSpan)/dur*N));j++){
    const x=X(j/N*dur);k.lineTo(x,Y(pairs[j][0]));k.lineTo(x+.35,Y(pairs[j][1]));
   }k.stroke();
  }
  line(k,start,y-6,start,bottom,ORANGE,2);k.fillStyle=ORANGE;
  k.beginPath();k.moveTo(start-7,y-14);k.lineTo(start+7,y-14);k.lineTo(start,y-2);k.fill();
  rail.setAttribute("aria-valuenow",t.toFixed(2));rail.setAttribute("aria-valuemax",Math.max(0,dur-2));rail.setAttribute("aria-valuetext",time(t));
  $("clock").textContent=time(t)+" / "+time(dur);
  $("minus").disabled=windowZoom===1;$("plus").disabled=railSpan<=3;
 }
 function zoomBy(factor){
  if(!state.frame)return;
  const p=state.frame.playback;windowZoom=clamp(windowZoom*factor,1,p.duration/2.5);
  railStart=clamp(p.offset_samples/p.rate-p.duration/windowZoom*.4,0,p.duration-p.duration/windowZoom);timeline();
 }
 $("minus").onclick=()=>zoomBy(.5);$("plus").onclick=()=>zoomBy(2);
 function point(e,canvas){const b=canvas.getBoundingClientRect();return {x:e.clientX-b.left,y:e.clientY-b.top}}
 sig.onpointermove=e=>{mouse=point(e,sig);scope()};sig.onpointerleave=()=>{mouse=null;scope()};
 sig.onclick=e=>{if(!grid)return;const i=Math.floor((point(e,sig).y-grid.top)/grid.step);if(grid.names[i])onChannel(grid.names[i])};
 function scrub(e){
  if(!state.frame)return;
  preview=clamp(railStart+point(e,rail).x/rail.clientWidth*railSpan,0,state.frame.playback.duration-2);
  timeline();
 }
 rail.onpointerdown=e=>{if(!state.frame)return;down=true;rail.setPointerCapture(e.pointerId);scrub(e)};
 rail.onpointermove=e=>{if(down)scrub(e)};
 rail.onpointerup=e=>{if(down){scrub(e);down=false;const t=preview;preview=null;onSeek(t)}};
 rail.onpointercancel=()=>{preview=null;down=false;timeline()};
 rail.onkeydown=e=>{if(!state.frame)return;const p=state.frame.playback,t=p.offset_samples/p.rate;
  const dest={ArrowLeft:t-.25,ArrowRight:t+.25,Home:0,End:p.duration-2}[e.key];
  if(dest!==undefined){e.preventDefault();onSeek(dest)}
 };
 function draw(){scope();power();timeline();return lastPulse}
 new ResizeObserver(draw).observe($("workspace"));
 return {draw,overview(data){overview=data;timeline()},reset(){windowZoom=1;railStart=0;overview=null;down=false;preview=null}};
}
g.Charts={create,extremaFrom,spectrum,time,pickChannels};
})(globalThis);
