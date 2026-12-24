/* Patient-independent template with a parametric 10–20 cap.
   World axes in the default view: rightward = posterior, up = superior, toward viewer = left. */
(function (g) {
"use strict";
const T=g.THREE, V=T.Vector3, PI=Math.PI, $=id=>document.getElementById(id);
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const montage={
 Fp1:[-29,84,-7,"Left frontopolar"],Fp2:[30,85,-7,"Right frontopolar"],
 F7:[-70,42,-11,"Left anterior temporal"],F3:[-50,53,42,"Left frontal"],Fz:[0,59,66,"Midline frontal"],
 F4:[52,54,41,"Right frontal"],F8:[73,44,-12,"Right anterior temporal"],
 T7:[-84,-16,-9,"Left temporal"],C3:[-65,-12,64,"Left central"],Cz:[0,-9,100,"Midline central"],
 C4:[67,-11,64,"Right central"],T8:[85,-15,-9,"Right temporal"],
 P7:[-72,-73,-2,"Left posterior temporal"],P3:[-53,-79,56,"Left parietal"],Pz:[0,-81,83,"Midline parietal"],
 P4:[56,-79,57,"Right parietal"],P8:[73,-73,-3,"Right posterior temporal"],
 O1:[-29,-112,9,"Left occipital"],O2:[30,-112,9,"Right occipital"]
};
const radii=new V(96,81,78),exponent=2.35;
function capPosition(v){
 const f=Math.pow(Math.abs(v.x)**exponent+Math.abs(v.y)**exponent+Math.abs(v.z)**exponent,-1/exponent);
 return v.clone().multiplyScalar(f).multiply(radii).add(new V(0,2,0));
}
const sensors=Object.entries(montage).map(([key,[x,y,z,area]])=>{
 const pos=capPosition(new V(-(y+16)/100,z/93,-x/85));
 const normal=pos.clone().sub(new V(0,2,0)).divide(radii);
 for(const k of ["x","y","z"])normal[k]=Math.sign(normal[k])*Math.abs(normal[k])**(exponent-1)/radii[k];
 return {key,area,pos,normal:normal.normalize(),raised:0};
});
function makeScene(canvas,geo){
 const context=canvas.getContext("webgl2",{alpha:true,antialias:true,premultipliedAlpha:true})||canvas.getContext("webgl",{alpha:true,antialias:true});
 if(!context||(!context.createVertexArray&&!context.getExtension("OES_element_index_uint")))return null;
 const renderer=new T.WebGLRenderer({canvas,context,alpha:true,antialias:true});
 const camera=new T.OrthographicCamera(-100,100,100,-100,1,1000),scene=new T.Scene(),group=new T.Group();
 camera.position.z=500;scene.add(group);
 const brain=new T.Mesh(geo,new T.ShaderMaterial({
  side:T.DoubleSide,uniforms:{cut:{value:73}},
  vertexShader:'attribute float visibility; varying float ao; varying vec3 N; varying vec3 P; void main(){P=position;N=normalMatrix*normal;ao=visibility;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:[
  'varying vec3 N;varying float ao;varying vec3 P;uniform float cut;',
  'void main(){ if(P.z>cut)discard; vec3 n=normalize(N); if(!gl_FrontFacing)n=-n;',
  'float key=max(0.,dot(n,vec3(-.49,.76,.43)));',
  'float spec=pow(max(0.,dot(n,vec3(-.28,.45,.846))),25.);',
  'float rim=pow(max(0.,1.-abs(n.z)),3.)*max(0.,.6+.5*n.y+.3*n.x);',
  'float fill=max(0.,dot(n,vec3(.85,.19,-.49)));',
  'float light=(.16+.14*(n.y+.7)+.38*key+.19*spec+.20*rim+.1*max(0.,n.z))*(.29+.71*sqrt(max(ao,0.)));',
  'float grain=fract(sin(dot(floor(P*6.),vec3(41.31,17.13,32.48)))*4232.14)-.5;',
  'vec3 c=vec3(1.07,.963,.875)*light+vec3(.11,.072,.036)*fill+vec3(.015*grain+.055*spec);',
  'if(cut<72. && P.z>cut-1.)c+=vec3(.34,.105,.02);gl_FragColor=vec4(c,1.);}'
  ].join('\n')
 }));
 group.add(brain);
 const shellGeo=new T.SphereGeometry(1,100,64),a=shellGeo.attributes.position;
 for(let j=0;j<a.count;j++){const p=capPosition(new V().fromBufferAttribute(a,j));a.setXYZ(j,p.x,p.y,p.z)}
 shellGeo.computeVertexNormals();
 const shell=new T.Mesh(shellGeo,new T.ShaderMaterial({
  transparent:true,depthWrite:false,
  vertexShader:'varying vec3 N;varying float Y;void main(){N=normalMatrix*normal;Y=position.y;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:[
   'varying vec3 N;varying float Y; void main(){vec3 n=normalize(N);',
   'float f=pow(1.-clamp(n.z,0.,1.),4.); float s=pow(max(0.,dot(n,vec3(-.38,.825,.416))),60.);',
   'float edge=1.-smoothstep(.0,.65,abs(Y+15.));',
   'float a=(.023+f*.39+.12*s+edge*.17)*smoothstep(-16.,-13.,Y);',
   'gl_FragColor=vec4(.92,.9,.89,a);}'
  ].join('\n')
 }));
 group.add(shell);
 const net=new T.Mesh(geo,new T.ShaderMaterial({wireframe:true,depthWrite:false,transparent:true,
  uniforms:brain.material.uniforms,
  vertexShader:'varying vec3 P;void main(){P=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_Position.z-=.0003;}',
  fragmentShader:'varying vec3 P;uniform float cut;void main(){if(P.z>cut)discard;gl_FragColor=vec4(.2,.135,.11,.51);}'
 }));
 group.add(net);
 // The physical contact stacks are attached to cap normals, including during the lift animation.
 const steel=new T.MeshPhongMaterial({color:0xb9ada2,specular:0xffffff,shininess:28});
 const base=new T.MeshPhongMaterial({color:0x524a43,specular:0xbaa99a,shininess:19});
 const ivory=new T.MeshPhongMaterial({color:0xe9dfd6,specular:0xffffff,shininess:10});
 const orange=new T.MeshPhongMaterial({color:0xff6220,emissive:0x972b04,specular:0xffdeb1,shininess:18});
 const rims=[new T.CylinderGeometry(4.65,4.35,1.2,36),new T.CylinderGeometry(4.1,4.6,1.25,36),new T.CylinderGeometry(2.86,3.04,.53,36)];
 const up=new V(0,1,0);
 for(const s of sensors){
  const unit=new T.Group();unit.quaternion.setFromUnitVectors(up,s.normal);group.add(unit);
  rims.forEach((shape,j)=>{let part=new T.Mesh(shape,[base,steel,ivory][j]);part.position.y=[.14,1.32,2.19][j];unit.add(part)});
  const bevel=new T.Mesh(new T.TorusGeometry(3.42,.22,8,48),steel);
  bevel.rotation.x=PI/2;bevel.position.y=1.98;unit.add(bevel);
  s.unit=unit;
 }
 scene.add(new T.HemisphereLight(0xfff9f2,0xbcaf9f,1.55));
 for(const [x,y,z,intensity] of [[-4,7,5,2.2],[3,4,-4,2.1],[2,0,8,.7]]){
  const light=new T.DirectionalLight(0xfff8ed,intensity);light.position.set(x,y,z);scene.add(light);
 }
 return (w,h,pixel,scale,cx,cy,m,cut,lift,selected)=>{
  if(canvas.width!==Math.floor(w*pixel)||canvas.height!==Math.floor(h*pixel)){
   renderer.setPixelRatio(pixel);renderer.setSize(w,h,false);
  }
  Object.assign(camera,{left:-cx/scale,right:(w-cx)/scale,top:cy/scale,bottom:-(h-cy)/scale});
  camera.updateProjectionMatrix();group.quaternion.setFromRotationMatrix(m);
  brain.material.uniforms.cut.value=cut*73;net.visible=$("wire").checked;
  shell.visible=$("cap").checked;shell.scale.setScalar(1+lift*.07);
  for(const s of sensors){
   s.unit.position.copy(s.anchor);s.unit.visible=s.visible;
   s.unit.children[0].material=s.key===selected?orange:base;
   s.unit.children[1].material=s.key===selected?orange:steel;
  }
  renderer.render(scene,camera);
 };
}
function createAtlas(onSelect){
 const overlay=$("overlay"),ctx=overlay.getContext("2d"),stage=$("stage"),geo=g.AtlasCore.loadSurface();
 let surface=$("surface"),render=null;
 try{render=makeScene(surface,geo)}catch(err){console.warn("Using software 3D",err)}
 let soft,softBuffer;
 function useSoftware(){
  const copy=surface.cloneNode();surface.replaceWith(copy);surface=copy;soft=copy.getContext("2d");render=null;
  $("stage").dataset.renderer="Software 3D";dirty=true;
 }
 let dirty=true,overlayDirty=false,target=0;
 if(!render)useSoftware();
 else{
  stage.dataset.renderer="WebGL";
  surface.addEventListener("webglcontextlost",e=>{e.preventDefault();useSoftware()},{once:true});
 }
 const reduced=matchMedia("(prefers-reduced-motion: reduce)").matches;
 let width=0,height=0,pixel=1,scale,cx,cy,selected="C3",signal=0,playing=false;
 let yaw=reduced?-.148:-.78,pitch=reduced?.33:.50,zoom=reduced?1.5:1.12,ty=-.148,tp=.33,tz=1.5,cut=1,lift=0;
 let last=0,lastPaint=0,rotating=false,drag=null,dx=0,dy=0,hover=null,world=new T.Matrix4(),visible=[];
 const presets={left:[-.148,.33],right:[PI,.23],top:[0,PI/2],front:[PI/2,0],back:[-PI/2,0]};
 const nearest=(angle,base)=>base+Math.atan2(Math.sin(angle-base),Math.cos(angle-base));
 function spin(v){rotating=v;$("spin").setAttribute("aria-pressed",String(v));if(v)$("view").value="free";dirty=true}
 function aim(y,p){spin(false);dx=dy=0;ty=nearest(y,yaw);tp=p;dirty=true}
 function preset(name){if(presets[name]){aim(...presets[name]);$("view").value=name}}
 function setZoom(amount){
  tz=clamp(amount,.75,2.5);
  const el=$("zoom");el.value=Math.round(tz*100)+"%";dirty=true;
 }
 function reset(){
  preset("left");setZoom(1.5);$("lift").checked=false;$("slice").value=100;
  $("cap").checked=$("labels").checked=true;$("wire").checked=false;
  if(selected!=="C3"){selected="C3";onSelect("C3")}
 }
 function focus(name,move=true){
  const sensor=sensors.find(s=>s.key===name);if(!sensor)return;
  selected=name;dirty=true;
  if(move){
   const n=sensor.normal;
   const a=Math.hypot(n.x,n.z)<.13?yaw:Math.atan2(-n.x,n.z);
   aim(a,clamp(Math.asin(n.y)*.62,-.5,1.15));$("view").value="free";
  }
 }
 function drawSoftware(moving){
  const f=Math.min(moving?.85:pixel, (moving?600:1300)/width),w=Math.max(1,Math.round(width*f)),h=Math.max(1,Math.round(height*f));
  surface.width=w;surface.height=h;
  softBuffer=g.AtlasCore.raster(geo,world,w,h,scale*f,cx*f,cy*f,cut,$("wire").checked);
  soft.putImageData(new ImageData(softBuffer.pixels,w,h),0,0);
  if($("cap").checked){
   soft.save();soft.translate(cx*f,cy*f);soft.scale(scale*f,scale*f);
   const r=1+lift*.07;
   const grad=soft.createRadialGradient(0,0,63*r,0,0,91*r);
   grad.addColorStop(0,"#fff7ee03");grad.addColorStop(1,"#fff7ee19");
   soft.beginPath();soft.ellipse(0,-2,Math.hypot(world.elements[0]*96,world.elements[8]*78)*r,81*r,0,PI*.97,PI*2.03);
   soft.fillStyle=grad;soft.fill();soft.strokeStyle="#ded4cb70";soft.lineWidth=.45;soft.stroke();soft.restore();
  }
 }
 function contact(s,r){
  const x=s.x,y=s.y,n=s.n;
  ctx.save();ctx.translate(x,y);ctx.rotate(Math.atan2(-n.y,n.x));ctx.scale(Math.max(.27,Math.abs(n.z)),1);
  const grad=ctx.createLinearGradient(-r,-r,r,r);
  ["#584940","#fff9ec","#94857a","#4d423d","#cec1b6"].forEach((c,j)=>grad.addColorStop(j/4,c));
  ctx.fillStyle=s.key===selected?"#ff6321":grad;ctx.shadowColor="#0c0706b0";ctx.shadowBlur=4;ctx.shadowOffsetY=3;
  ctx.beginPath();ctx.arc(0,0,r,0,2*PI);ctx.fill();ctx.shadowColor="transparent";
  ctx.fillStyle="#f7f3e9";ctx.beginPath();ctx.arc(0,0,.64*r,0,2*PI);ctx.fill();ctx.restore();
 }
 function axes(){
  const c=$("axes").getContext("2d");c.clearRect(0,0,162,152);c.font="26px Segoe UI,Arial";c.textAlign="center";c.textBaseline="middle";
  for(const [v,k] of [[new V(0,0,-1),"X"],[new V(-1,0,0),"Y"],[new V(0,1,0),"Z"]]){
   v.applyMatrix4(world);let x=v.x*48-v.z*17,y=-v.y*48+v.z*17;
   const a=Math.atan2(y,x);c.save();c.translate(81,76);c.strokeStyle=c.fillStyle="#e6e4e1";c.lineWidth=2.5;
   c.beginPath();c.moveTo(0,0);c.lineTo(x,y);c.stroke();c.fillText(k,x+19*Math.cos(a),y+19*Math.sin(a));
   c.translate(x,y);c.rotate(a);c.beginPath();c.moveTo(4,0);c.lineTo(-9,-6);c.lineTo(-9,6);c.fill();c.restore();
  }
 }
 function annotate(){
  ctx.clearRect(0,0,width,height);
  const r=clamp(4.68*scale,5,29),font=clamp(width*.021,12,19),occupied=[];
  for(const s of visible){
   if(lift>.03){
    const a=s.pos.clone().applyMatrix4(world);ctx.strokeStyle="#d6cac094";ctx.setLineDash([2,3]);ctx.beginPath();
    ctx.moveTo(cx+a.x*scale,cy-a.y*scale);ctx.lineTo(s.x,s.y);ctx.stroke();ctx.setLineDash([]);
   }
   if($("heat").checked && s.activity>0){
    const radius=clamp(scale*14,18,65),glow=ctx.createRadialGradient(s.x,s.y,0,s.x,s.y,radius);
    glow.addColorStop(0,"rgba(255,130,55,"+(s.activity*.66)+")");
    glow.addColorStop(.55,"rgba(255,88,21,"+(s.activity*.28)+")");
    glow.addColorStop(1,"rgba(255,82,20,0)");ctx.fillStyle=glow;
    ctx.fillRect(s.x-radius,s.y-radius,radius*2,radius*2);
   }
   if(!render)contact(s,r);
   if(s.key===selected||s.key===hover){
    const p=$("pulse").checked&&playing&&!reduced?signal:0;
    const col=s.key===selected?"255,103,39":"255,255,255";
    ctx.strokeStyle="rgba("+col+",.89)";ctx.lineWidth=1.45;
    ctx.beginPath();ctx.arc(s.x,s.y,r*1.05,0,PI*2);ctx.stroke();
    if(p>0){ctx.lineWidth=1.7;ctx.strokeStyle="rgba("+col+","+(p*.66)+")";ctx.beginPath();ctx.arc(s.x,s.y,r*(1.25+p*.85),0,PI*2);ctx.stroke()}
   }
  }
  if(!$("labels").checked)return;
  function label(s,main){
   const x=s.x,y=s.y,side=x>cx?1:-1;
   if(x<4||x>width-4||y<4||y>height-4)return;
   const big=main?font*1.65:font, pad=main?font*6.5:font*2.1;
   let tx=x+side*(main?width*.173:font*2.5),ty=y+(y<cy?-1:1)*(main?height*.19:font*2.5);
   if(!main&&s.key==="P3")ty=y+font*2.9;
   if(!main&&s.key==="Cz"){tx=x+font*2.15;ty=y-font*1.8}
   if(main&&width<500){tx=x+side*width*.17;ty=y-height*.12}
   tx=clamp(tx,side<0?pad+10:14,width-(side>0?pad+10:14));ty=clamp(ty,width<500?91:82,height-65);
   const xl=tx-(side<0?pad:0),xr=xl+pad,yt=ty-big,yb=ty+font*(main?1.9:.5);
   if(!main&&(Math.hypot(tx-x,ty-y)<r*1.7||occupied.some(a=>a[0]<xr&&a[1]>xl&&a[2]<yb&&a[3]>yt)||
      visible.some(q=>q!==s&&q.x>xl-r&&q.x<xr+r&&q.y>yt-r&&q.y<yb+r)))return;
   occupied.push([xl-4,xr+4,yt-5,yb+5]);
   const angle=Math.atan2(ty-y,tx-x);ctx.save();ctx.strokeStyle=main?"#ff712d":"#e7e3e1bd";ctx.lineWidth=main?1.65:1;
   ctx.beginPath();ctx.moveTo(x+(r+3)*Math.cos(angle),y+(r+3)*Math.sin(angle));ctx.lineTo(tx,ty);ctx.stroke();
   ctx.textAlign=side>0?"left":"right";ctx.shadowColor="#0b0908";ctx.shadowBlur=4;
   ctx.font=(main?"bold ":"")+big+"px Segoe UI,Arial";ctx.fillStyle=main?"#ff7335":"#f2efeb";
   ctx.fillText(s.key,tx+side*6,ty+(main?0:font*.3));
   if(main){ctx.font=font*.93+"px Segoe UI,Arial";ctx.fillStyle="#f1ece9";ctx.fillText(s.area,tx+side*6,ty+font*1.4,pad+3)}
   ctx.restore();
  }
  const current=visible.find(s=>s.key===selected);if(current)label(current,true);
  const list=new Set([hover,"F3","Cz","P3","F4","P4"]);
  if(width<500){for(const s of visible)if(s.key===hover&&hover!==selected)label(s,false)}

  if(width>=500)for(const k of list){
   const s=visible.find(a=>a.key===k);
   if(s&&s!==current&&occupied.length<4)label(s,false);
  }
 }
function frame(now){
  requestAnimationFrame(frame);
  if(!stage.clientWidth||document.hidden)return;
  const dt=clamp((now-last)/1000,.001,.06);last=now;
  if(rotating){ty+=dt*.27;dirty=true}
  if(!drag&&!reduced&&Math.abs(dx)+Math.abs(dy)>.0005){
   ty+=dx*dt*50;tp=clamp(tp+dy*dt*50,-1.55,1.57);dx*=Math.exp(-dt*8);dy*=Math.exp(-dt*8);dirty=true;
  }
  const factor=reduced||drag?1:1-Math.exp(-dt*7.6);
  let moving=false;
  function approach(a,b){if(Math.abs(a-b)<.001)return b;moving=true;return a+(b-a)*factor}
  yaw=approach(yaw,ty);pitch=approach(pitch,tp);zoom=approach(zoom,tz);
  lift=approach(lift,$("lift").checked?1:0);cut=approach(cut,+$("slice").value/100);
  for(const s of sensors)s.raised=approach(s.raised,s.key===selected?1:0);
  const k=reduced?1:1-Math.exp(-dt*14);
  if(Math.abs(target-signal)>.003){signal+=(target-signal)*k;overlayDirty=true}
  if($("heat").checked)for(const s of sensors){
   if(Math.abs((s.target||0)-(s.activity||0))>.003){
    s.activity=(s.activity||0)+(s.target-(s.activity||0))*k;overlayDirty=true;
   }
  }
  if(!dirty&&!moving){if(overlayDirty&&width){annotate();overlayDirty=false}return}
  if(!render&&moving&&now-lastPaint<52){dirty=true;return}
  dirty=moving;lastPaint=now;
  width=stage.clientWidth;height=stage.clientHeight;pixel=Math.min(2,devicePixelRatio||1);
  if(overlay.width!==Math.round(width*pixel)||overlay.height!==Math.round(height*pixel)){
   overlay.width=Math.round(width*pixel);overlay.height=Math.round(height*pixel);ctx.setTransform(pixel,0,0,pixel,0,0);
  }
  cx=width*.523;cy=height*.555;
  scale=Math.min((height-76)/169,(width-42)/212)*zoom/1.5*(1-.115*lift);
  world.makeRotationFromEuler(new T.Euler(pitch,yaw,.035,"XYZ"));
  visible=[];
  for(const s of sensors){
   s.anchor=s.pos.clone().addScaledVector(s.normal,2.3*s.raised+18*lift);
   const p=s.anchor.clone().addScaledVector(s.normal,2.5).applyMatrix4(world);
   s.n=s.normal.clone().transformDirection(world);s.x=cx+p.x*scale;s.y=cy-p.y*scale;s.z=p.z;
   s.visible=s.n.z>-.102;
   if(s.visible)visible.push(s);
  }
  visible.sort((a,b)=>a.z-b.z);
  if(render)render(width,height,pixel,scale,cx,cy,world,cut,lift,selected);else drawSoftware(moving);
  const mm=scale>3.35?20:50;
  $("ruler").style.width=(mm*scale)+"px";$("ruler").textContent=mm+" mm";
  axes();annotate();
 }
 function hit(e){
  const rect=overlay.getBoundingClientRect();
  return visible.slice().reverse().find(s=>Math.hypot(e.clientX-rect.left-s.x,e.clientY-rect.top-s.y)<Math.max(13,scale*5.55));
 }
 overlay.onpointerdown=e=>{
  if(e.button!==0)return;spin(false);overlay.setPointerCapture(e.pointerId);dx=dy=0;
  drag={x:e.clientX,y:e.clientY,total:0,id:e.pointerId};ty=yaw;tp=pitch;
 };
 overlay.onpointermove=e=>{
  if(!drag){const next=hit(e)?.key||null;if(hover!==next){hover=next;overlay.style.cursor=hover?"pointer":"";annotate()}return}
  if(drag.id!==e.pointerId)return;
  const x=e.clientX-drag.x,y=e.clientY-drag.y;drag.total+=Math.abs(x)+Math.abs(y);
  drag.x=e.clientX;drag.y=e.clientY;
  if(drag.total<4)return;
  dx=clamp(x*.008,-.18,.18);dy=clamp(y*.008,-.18,.18);
  ty+=dx;tp=clamp(tp+dy,-1.55,1.57);$("view").value="free";dirty=true;
 };
 overlay.onpointerup=e=>{if(drag&&drag.id===e.pointerId){const s=hit(e);if(drag.total<5&&s){focus(s.key);onSelect(s.key)}drag=null}};
 overlay.onpointercancel=()=>{drag=null;dx=dy=0};
 overlay.onpointerleave=()=>{if(hover){hover=null;annotate()}};
 overlay.ondblclick=reset;
 overlay.onwheel=e=>{if(!e.ctrlKey){e.preventDefault();setZoom(tz-Math.sign(e.deltaY)*.25)}};
 overlay.onkeydown=e=>{
  if(e.key==="Home")reset();
  else if(e.key==="+"||e.key==="=")setZoom(tz+.25);
  else if(e.key==="-")setZoom(tz-.25);
  else if(e.key.startsWith("Arrow")){
   aim(ty+(e.key==="ArrowRight"?.25:e.key==="ArrowLeft"?-.25:0),clamp(tp+(e.key==="ArrowUp"?.2:e.key==="ArrowDown"?-.2:0),-1.55,1.57));$("view").value="free";
  }else return;e.preventDefault();
 };
 $("view").onchange=e=>preset(e.target.value);$("zoom").onchange=e=>setZoom(parseInt(e.target.value)/100);
 $("spin").onclick=()=>spin(!rotating);$("reset").onclick=reset;
 $("expand").onclick=()=>{const full=$("atlas").classList.toggle("expanded");$("expand").setAttribute("aria-pressed",String(full));dirty=true};
 $("layers").onclick=()=>{$("layerMenu").hidden=!$("layerMenu").hidden};
 $("layerMenu").oninput=()=>{dirty=true};
 document.addEventListener("pointerdown",e=>{if(!e.target.closest("#layers,#layerMenu"))$("layerMenu").hidden=true});
 document.addEventListener("keydown",e=>{if(e.key==="Escape"){
  if(!$("layerMenu").hidden)$("layerMenu").hidden=true;
  else if(!$("dialog").open)$("atlas").classList.remove("expanded");
 }});
 new ResizeObserver(()=>{dirty=true}).observe(stage);
 requestAnimationFrame(frame);
 return {focus,update(value,play,frame){
  playing=play;target=clamp(value/2.45,0,1);overlayDirty=true;
  if(frame){
   const f=frame.research_data;
   const half=Math.round(.0625*frame.playback.rate);
   for(const s of sensors){
    const trace=f.filtered_eeg[f.channels.indexOf(s.key)],center=Math.floor(trace.length*.575);
    let sum=0;for(let j=center-half;j<center+half;j++)sum+=trace[j]*trace[j];
    s.target=clamp(Math.sqrt(sum/(2*half))/1.9,0,1);
   }
  }
 }};
}
g.Atlas={create:createAtlas,sensors};
})(globalThis);
