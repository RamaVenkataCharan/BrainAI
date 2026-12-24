(function(){
"use strict";
const $=id=>document.getElementById(id);
const put=(id,text)=>{$(id).textContent=text};
const icons={
 export:"M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6",
 settings:"M9.5 3 10 1.8h4L15 5l2.2 1.3 3.1-.5 2 3.5-2.2 2.1v2l2.2 2-2 3.4-3.1-.6-2.3 1.2-1 2.9h-4l-.9-3-2.3-1.2-3.1.6-2-3.5 2.2-2V11L1.7 9.1l2-3.4 3.1.6L9 5ZM15.6 12a3.6 3.6 0 1 1-7.2 0 3.6 3.6 0 0 1 7.2 0",
 orbit:"M14.7 12a2.7 2.7 0 1 1-5.4 0 2.7 2.7 0 0 1 5.4 0M19 3C12 2-1 16 3 21s21-11 18-17q-.6-1-2-1M3 4c-2 6 11 19 17 17M3 9V4h5",
 reset:"M12 4a9 9 0 1 1-9 9M13 1l-4 3.5L13 8",
 layers:"m1 7 11-5 11 5-11 5zm0 5 11 5 11-5M1 17l11 5 11-5",
 expand:"M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
 tune:"M2 5h5m4 0h11M2 12h12m4 0h4M2 19h5m4 0h11M11 5a2 2 0 1 1-4 0 2 2 0 0 1 4 0M18 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0M11 19a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
 prev:"M4 4v16h1V4zm15 0L7 12l12 8z",next:"M20 4v16h-1V4zM5 4l12 8-12 8z",
 pause:"M6 4h3v16H6zm9 0h3v16h-3z",play:"M6 4v16l14-8z",minus:"M4 12h16",plus:"M4 12h16M12 4v16",
 info:"M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v6m0-10v.5",
 close:"m5 5 14 14M5 19 19 5"
};
function icon(el,key){
 const fill=["pause","play","prev","next"].includes(key)?"currentColor":"none";
 el.querySelector("svg")?.remove();
 el.insertAdjacentHTML("afterbegin",'<svg aria-hidden="true" viewBox="0 0 24 24" fill="'+fill+'" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[key]+'"/></svg>');
 if(el.title)el.setAttribute("aria-label",el.title);
}
document.querySelectorAll("[data-icon]").forEach(el=>icon(el,el.dataset.icon));
const offline=$("offline")?JSON.parse($("offline").textContent):null;
const state={channel:"C3",filtered:true,playing:true,gain:1,speed:1,frame:null};
let ws,catalog,frames,index=0,timer=null,notice,session=null,report=null,history=[],page="workspace",reconnectTimer,onlineEpoch=0;
const pct=n=>Number(n).toFixed(2)+"%",sid=n=>"S"+String(n).padStart(3,"0");
const atlas=Atlas.create(name=>selectChannel(name,false));
const charts=Charts.create(state,selectChannel,seek);
function toast(text,duration=3400){clearTimeout(notice);$("message").hidden=false;put("message",text);notice=setTimeout(()=>{$("message").hidden=true},duration)}
async function request(url,body){
 const res=await fetch(url,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{cache:"no-store"});
 if(!res.ok){const detail=await res.json().catch(()=>({}));throw new Error(detail.detail||"Request failed ("+res.status+")")}
 return res.json();
}
function status(text,error=false){put("connection",text);$("status").classList.toggle("warn",error)}
function send(data){if(ws?.readyState===1)ws.send(typeof data==="string"?data:JSON.stringify(data))}
function options(select,values,current){
 select.replaceChildren(...values.map(v=>new Option(v,v,false,v===current)));select.value=current;
}
function showCatalog(){
 if(!catalog.current)return;
 options($("record"),catalog.meta[catalog.current].recordings,catalog.recording);
 put("dataset",catalog.current==="SYNTHETIC"?"Synthetic":catalog.current);
}
function selectChannel(name,move=true){
 state.channel=name;
 if(move)atlas.focus(name);
 atlas.update(charts.draw(),state.playing,state.frame);
}
function mode(filtered){
 state.filtered=filtered;
 for(const id of ["raw","filtered"]){
  const active=(id==="filtered")===filtered;
  $(id).classList.toggle("active",active);$(id).setAttribute("aria-pressed",active);
 }charts.draw();
}
$("raw").onclick=()=>mode(false);$("filtered").onclick=()=>mode(true);
const bars=Array.from({length:4},()=>{
 const button=document.createElement("button");
 button.innerHTML='<span></span><div class="track"><div></div></div>';
 $("attributions").append(button);return button;
});
function renderIG(f){
 const top=f.xai.top.slice(0,4),values=top.map(x=>x.signed),positive=Math.max(0,...values),negative=-Math.min(0,...values);
 const zero=Math.max(14,Math.min(86,100*negative/(negative+positive||1)));
 const unit=Math.min((100-zero)/(positive||1e-10),zero/(negative||1e-10))*.98;
 $("attributions").style.setProperty("--zero",zero+"%");
 bars.forEach((button,i)=>{
  const item=top[i];button.hidden=!item;if(!item)return;
  const {channel,feature,signed}=item,w=Math.abs(signed)*unit;
  button.firstElementChild.textContent=channel+" · "+feature;
  button.title=channel+" · "+feature+"  "+(signed>0?"+":"")+signed.toFixed(4)+" · Select channel";
  const mark=button.lastElementChild.firstElementChild;
  mark.style.width=w+"%";mark.style.left=(signed<0?zero-w:zero)+"%";mark.className=signed<0?"negative":"";
  button.onclick=()=>selectChannel(channel);
 });
}
async function getOverview(id){
 try{const data=await request("/overview");if(session===id&&data.recording===catalog.recording)charts.overview(data)}
 catch{if(id===session)toast("Restart the updated local server to load the recording overview.")}
}
function frame(f){
 if(f.error){toast(f.error,9000);return}
 const p=f.playback,q=f.predictions;
 state.frame=f;
 if(session!==f.session.id){
  session=f.session.id;charts.reset();
  catalog.current=p.dataset;catalog.recording=p.recording;catalog.artifacts=p.artifacts||[];
  showCatalog();
  if(offline)charts.overview({channels:f.research_data.channels,extrema:Charts.extremaFrom(offline.recordings[p.recording])});
  else getOverview(session);
  put("rate",p.rate+" Hz");
  put("mode",offline?"Recorded EEG · Offline preview":p.dataset==="SYNTHETIC"?"Synthetic demo":p.artifacts?.length?"Recorded EEG + simulated noise":"Recorded EEG");
  put("reference",p.label?"Reference · "+p.label:"No reference label");
  put("taskHeading",p.dataset==="SYNTHETIC"?"Demo prediction":p.dataset==="PhysioNet"?"Predicted task":"Predicted class");
  if(page==="evaluation")evaluation();
 }
 put("task",q.task_condition);$("task").classList.toggle("long",q.task_condition.length>14);$("task").title=q.task_condition;
 put("confidence",Math.round(q.confidence)+"% confidence");
 $("confidence").title="Uncalibrated model probability · "+pct(q.confidence);
 renderIG(f);atlas.update(charts.draw(),state.playing,state.frame);
 history.unshift([p.dataset,p.recording,(p.offset_samples/p.rate).toFixed(2),p.label||"Demo",q.task_condition,pct(q.confidence),q.inference_latency.toFixed(1),p.artifacts?.join(" + ")||"None"]);
 if(history.length>1000)history.pop();
 if(page==="history")renderHistory();
}
function previewFrame(n){
 index=(n+frames.length)%frames.length;
 const f=frames[index],v=f.research_data,pos=f.playback.offset_samples;
 const raw=offline.recordings[f.playback.recording];
 const packed=atob(v.filtered16),arr=new Uint8Array(packed.length);
 for(let i=0;i<arr.length;i++)arr[i]=packed.charCodeAt(i);
 const samples=new DataView(arr.buffer),N=2*f.playback.rate;
 const filtered=raw.map((_,i)=>Array.from({length:N},(_,j)=>samples.getInt16((i*N+j)*2,true)/1000));
 frame({...f,research_data:{channels:v.channels,raw_eeg:raw.map(a=>a.slice(pos,pos+N)),filtered_eeg:filtered}});
}
function schedule(){
 clearInterval(timer);if(offline&&state.playing)timer=setInterval(()=>previewFrame(index+1),250/state.speed);
}
function seek(seconds){
 if(!state.frame)return;
 const t=Math.max(0,Math.min(seconds,state.frame.playback.duration-2));
 if(offline){previewFrame(Math.min(frames.length-1,Math.round(t*4)));schedule()}
 else send({seek:t,paused:!state.playing,speed:state.speed});
}
function step(dt){if(state.frame){const p=state.frame.playback;seek(p.offset_samples/p.rate+dt)}}
function play(value){
 state.playing=value;
 $("play").title=value?"Pause (Space)":"Play (Space)";icon($("play"),value?"pause":"play");
 if(offline)schedule();else send(value?"resume":"pause");
 atlas.update(charts.draw(),value,state.frame);
}
$("play").onclick=()=>play(!state.playing);$("prev").onclick=()=>step(-2);$("next").onclick=()=>step(2);
$("speed").onchange=e=>{state.speed=+e.target.value;if(offline)schedule();else send({speed:state.speed})};
async function change(name,recording,artifacts=[]){
 const prev=catalog.recording;
 try{
  $("record").disabled=true;
  if(offline){frames=offline.replays[recording];previewFrame(0);schedule()}
  else {await request("/simulate",{dataset_name:name,recording,artifacts});status("Local")}
 }catch(err){$("record").value=prev;toast(err.message,6000)}
 finally{$("record").disabled=false}
}
$("record").onchange=e=>change(catalog.current,e.target.value,catalog.artifacts);
async function connect(){
 const current=++onlineEpoch;
 clearTimeout(reconnectTimer);
 try{
  catalog=await request("/datasets");
  if(current!==onlineEpoch)return;
  showCatalog();
  if(!catalog.current){status("No dataset",true);put("task","No model");toast("No trained recordings available. Check local data and models.",10000);return}
  ws=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/ws");
  ws.onopen=()=>{status("Local");send({speed:state.speed,paused:!state.playing})};
  ws.onmessage=e=>frame(JSON.parse(e.data));
  ws.onclose=()=>{if(onlineEpoch!==current)return;status("Reconnecting",true);reconnectTimer=setTimeout(connect,2300)};
 }catch(e){
  status("Disconnected",true);put("task","Server offline");toast("Start the local server or open Neural-Link-3D.html for offline replay.",5000);
  reconnectTimer=setTimeout(connect,5000);
 }
}
function save(filename,text,type){
 const link=document.createElement("a");link.href=URL.createObjectURL(new Blob([text],{type}));link.download=filename;link.click();
 setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}
const columns=["Dataset","Recording","Start (s)","Reference","Prediction","Confidence","Latency (ms)","Added noise"];
$("export").onclick=$("csv").onclick=()=>{
 if(!history.length){toast("Play a recording to start collecting predictions.");return}
 const cell=v=>'"'+String(v).replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"';
 save("Neural-Link-history.csv",[columns,...history].map(row=>row.map(cell).join(",")).join("\r\n"),"text/csv;charset=utf-8");
};
function element(tag,text,parent){
 const el=document.createElement(tag);el.textContent=text;if(parent)parent.append(el);return el;
}
function table(id,headers,rows,heat=false){
 const t=element("table","",$(id)),head=t.createTHead().insertRow(),body=t.createTBody();
 headers.forEach(k=>element("th",k,head));
 rows.forEach(row=>{
  const tr=body.insertRow(),peak=heat?Math.max(1,...row.slice(1)):0;
  row.forEach((v,i)=>{const c=element("td",v,tr);if(heat&&i>0)c.style.backgroundColor="rgba(255,104,40,"+v/peak*.45+")"});
 });
}
function renderHistory(){
 put("historyCount",history.length+" windows in this session · Newest first · Up to 1,000 in CSV");
 const wrap=$("rows"),left=wrap.scrollLeft,top=wrap.scrollTop;
 wrap.replaceChildren();table("rows",columns,history.slice(0,100));wrap.scrollLeft=left;wrap.scrollTop=top;
}
async function evaluation(){
 try{
  const r=offline?offline.report:await request("/metrics");
  if(!r.folds){put("protocol","No evaluation available.");return}
  report=r;
  put("protocol",r.dataset+" · One participant held out per fold · "+r.fs+" Hz · Non-overlapping test windows");
  ["metrics","folds","matrix"].forEach(id=>$(id).replaceChildren());
  for(const [label,value] of [["Mean accuracy",pct(r.accuracy)],["Mean macro F1",pct(r.f1_score)],["Participants",r.subjects.length],["Test windows",r.windows]]){
   const el=element("section",label,$("metrics"));element("strong",value,el);
  }
  element("h2","Held-out participants",$("folds"));
  table("folds",["Participant","Windows","Accuracy","Precision","Recall","Macro F1"],r.folds.map(f=>[sid(f.held_out),f.n_test,pct(f.accuracy),pct(f.precision),pct(f.recall),pct(f.f1_score)]));
  if(r.pooled?.confusion_matrix){
   element("h2","Confusion matrix",$("matrix"));
   element("p","Rows show reference classes. Columns show predictions across all held-out participants.",$("matrix"));
   table("matrix",["Reference",...r.labels],r.pooled.confusion_matrix.map((a,i)=>[r.labels[i],...a]),true);
  }
  element("p","Confidence describes a single window. Accuracy measures agreement with recorded labels across the test set.",$("matrix"));
 }catch(e){toast(e.message)}
}
$("report").onclick=()=>{if(report)save(report.dataset+"-report.json",JSON.stringify(report,null,2),"application/json")};
function showPage(name){
 page=name;
 document.querySelectorAll("[data-page]").forEach(b=>{
  const active=b.dataset.page===page;b.classList.toggle("active",active);$(b.dataset.page).hidden=!active;
  if(active)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current");
 });
 if(name==="evaluation")evaluation();else if(name==="history")renderHistory();else charts.draw();
}
document.querySelectorAll("[data-page]").forEach(b=>b.onclick=()=>showPage(b.dataset.page));
const dialog=$("dialog"),contents=$("contents");
function open(title){
 put("dialogTitle",title);contents.replaceChildren();if(!dialog.open)dialog.showModal();
}
$("close").onclick=()=>dialog.close();
dialog.onclick=e=>{if(e.target===dialog){const b=dialog.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)dialog.close()}};
function settings(){
 if(!catalog){toast("Connecting to the recording library…");return}
 open("Workspace settings");
 const field=(label,tag="select")=>element(tag,"",element("label",label,contents));
 const source=field("Dataset");
 for(const [id,m] of Object.entries(catalog.meta)){
  const o=new Option((m.name||id)+(m.ready?"":" · unavailable"),id,false,id===catalog.current);
  o.disabled=!m.ready;source.add(o);
 }
 const rec=field("Recording");
 const fill=()=>{const values=catalog.meta[source.value].recordings;options(rec,values,values.includes(catalog.recording)?catalog.recording:values[0])};
 source.onchange=fill;if(source.value)fill();
 const channel=field("Selected electrode");
 options(channel,Atlas.sensors.map(s=>s.key),state.channel);
 const gain=field("Trace gain");options(gain,["0.5×","1×","1.5×","2×"],state.gain+"×");
 const inputs=[];
 if(!offline){
  element("h3","Simulated noise",contents);
  for(const value of catalog.artifact_options){
   const box=field(value,"input");box.type="checkbox";box.value=value;box.checked=catalog.artifacts.includes(value);inputs.push(box);
  }
 }else element("p","Offline preview includes 12 seconds per recording. Start the server for full recordings and simulated noise.",contents);
 element("p","Drag the brain to rotate. Scroll to zoom. Select a sensor, signal row or attribution to link it to the atlas.",contents);
 const apply=element("button","Apply settings",contents);apply.className="action";
 apply.onclick=()=>{
  const added=inputs.filter(i=>i.checked).map(i=>i.value);dialog.close();
  state.gain=parseFloat(gain.value);selectChannel(channel.value,channel.value!==state.channel);
  if(source.value&&(rec.value!==catalog.recording||source.value!==catalog.current||added.join()!==catalog.artifacts.join()))change(source.value,rec.value,added);
 };
}
$("tune").onclick=$("settings").onclick=$("dataset").onclick=$("status").onclick=settings;
$("aboutIG").onclick=()=>{
 const f=state.frame;if(!f)return;
 open("Integrated Gradients");
 element("p","For this window, orange features increase the predicted class score. Gray features decrease it. Select a contribution in the workspace to find its electrode.",contents);
 element("h3",f.predictions.task_condition+" · "+Charts.time(f.playback.offset_samples/f.playback.rate),contents);
 for(const v of f.xai.top)element("p",v.channel+" · "+v.feature+"   "+(v.signed>=0?"+":"")+v.signed.toFixed(4),contents);
 element("p","Baseline is the training-fold feature mean. Completeness error "+f.xai.completeness_error.toPrecision(3)+(f.xai.converged?" · Converged":" · Approximation only"),contents);
 element("h3","Class probabilities",contents);
 for(const [label,value] of Object.entries(f.predictions.condition_probs))element("p",label+"   "+pct(value),contents);
 element("p","These scores describe the model's response to a two-second recording. They do not establish a person's mental state.",contents);
};
$("powerInfo").onclick=()=>{
 const f=state.frame;if(!f)return;
 open("Signal details");
 element("p",f.playback.recording+" at "+Charts.time(f.playback.offset_samples/f.playback.rate)+" / Two-second window",contents);
 element("h3","Signal quality",contents);
 element("p",pct(f.signal_quality.quality_percent)+" / "+(f.signal_quality.artifact_detected?"Possible artifact":"No artifact flagged")+" / "+f.predictions.inference_latency.toFixed(1)+" ms inference",contents);
 element("h3","Relative band power across channels",contents);
 const total=Object.values(f.bands).reduce((a,b)=>a+b,0)||1;
 for(const [name,value] of Object.entries(f.bands))element("p",name[0].toUpperCase()+name.slice(1)+"   "+pct(100*value/total),contents);
 element("h3","Illustrative signal ratios",contents);
 for(const [name,formula] of Object.entries({focus:"beta / (beta + theta)",attention:"beta / (beta + alpha + theta)",stress:"beta / (beta + alpha)",fatigue:"(theta + delta) / (theta + delta + beta)"})){
  element("p",name[0].toUpperCase()+name.slice(1)+"   "+pct(f.predictions[name])+"   "+formula,contents);
 }
 element("p","These ratios are experimental proxies. The atlas activity layer displays short-window amplitude at each sensor, without localizing brain sources.",contents);
};
$("profile").onclick=$("credits").onclick=()=>{
 open("Neural Link");
 element("p","Research workspace for recorded EEG. The 3D anatomy is a shared reference. Contact positions approximate the 10–20 layout and are independent of the participant.",contents);
 element("p","The orange ring follows the selected trace at the signal cursor. The timeline shows raw amplitude ranges. Raw traces are centered and individually scaled. Filtered signals use standard deviation units.",contents);
 element("p","Drag to orbit · Scroll to zoom · Space to play or pause · R to reset · F for a larger view · Escape to return.",contents);
 element("h3","Sources",contents);
 element("p","PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0 · Schalk et al. · doi.org/10.13026/C28G6P · Open Data Commons Attribution License v1.0. Signals were subset and processed into two-second windows.",contents);
 element("p","BrainNet Viewer · Ch2 with cerebellum · Xia, Wang & He (2013) · doi.org/10.1371/journal.pone.0068910 · Three.js r160 · "+$("stage").dataset.renderer,contents);
 const link=element("button","View notices",contents);link.className="action";
 link.onclick=async()=>{
  try{
   const text=offline?$("licenses").textContent:(await Promise.all(["NOTICE.txt","BrainNet-LICENSE.txt"].map(f=>fetch("vendor/"+f).then(r=>r.text())))).join("\n");
   save("Neural-Link-notices.txt",text,"text/plain");
  }catch(e){toast(e.message)}
 };
};
document.addEventListener("keydown",e=>{
 if(dialog.open||page!=="workspace"||e.ctrlKey||e.metaKey||e.altKey||e.target.closest("select,input,textarea,button"))return;
 if(e.code==="Space"){e.preventDefault();play(!state.playing)}
 if(e.code==="KeyR")$("reset").click();
 if(e.code==="KeyF")$("expand").click();
});
mode(true);
if(offline){
 catalog=offline.catalog;frames=offline.replays[catalog.recording];status("Offline");previewFrame(0);schedule();
}else connect();
})();
