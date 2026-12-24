const assert=require("node:assert/strict");
const path=require("node:path"),fs=require("node:fs"),vm=require("node:vm");
const dir=path.join(__dirname,"../backend/dashboard");
const read=(name)=>fs.readFileSync(path.join(dir,name),"utf8");
const html=read("index.html"),ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size);
const sources=[...html.matchAll(/<script src="([^"]+)"/g)].map(m=>m[1]);
const env=vm.createContext({atob,console,Uint8Array,Uint8ClampedArray,Float32Array,Int16Array,Uint32Array});
for(const name of sources){
  const code=read(name);
  const script=new vm.Script(code,{filename:name});
  if(name!=="app.js")script.runInContext(env);
  if(!["surface.js","vendor/three.min.js"].includes(name)){
    for(const m of code.matchAll(/\$\("([a-zA-Z0-9]+)"\)/g)){
      assert.ok(["offline","licenses"].includes(m[1])||ids.includes(m[1]),"Missing #"+m[1]);
    }
  }
}
const {THREE:T,AtlasCore,Charts,Atlas}=env;
assert.equal(T.REVISION,"160");
const surface=AtlasCore.loadSurface();
assert.equal(surface.attributes.position.count,77124);
assert.equal(surface.index.count,154244*3);
let previous=null;
for(const [angle,cut] of [[-.148,1],[Math.PI,1],[0,.1]]){
 const rotation=new T.Matrix4().makeRotationFromEuler(new T.Euler(.33,angle,.035,"XYZ"));
 const buf=AtlasCore.raster(surface,rotation,400,380,1.94,200,198,cut);
 const count=buf.depth.filter(x=>x>-100).length;
 assert(count>30000&&count<130000);
 assert.notDeepEqual(buf.pixels,previous);previous=buf.pixels;
}
const keys=Atlas.sensors.map(s=>s.key);
assert.equal(new Set(keys).size,19);
for(const s of Atlas.sensors){
  assert.ok(s.pos.length()>71&&s.pos.length()<110);
  assert.ok(Math.abs(s.normal.length()-1)<1e-5);
  assert.ok(Charts.pickChannels(keys,s.key).includes(s.key));
  assert.equal(Charts.pickChannels(keys,s.key).length,8);
}
assert.equal(Charts.time(123.75),"02:03.75");
for(const fs of [128,160,200]){
 for(const [idx,freq] of [2,6,10,22,35].entries()){
  const trace=Array.from({length:fs*2},(_,i)=>Math.sin(2*Math.PI*freq*i/fs));
  const values=Charts.spectrum(trace,fs).map(b=>Math.max(...b));
  assert.equal(values.indexOf(Math.max(...values)),idx);
 }
}
console.log("Verified page IDs, browser script loading, 3 mesh projections, 19 channels and 15 frequency tests.");
