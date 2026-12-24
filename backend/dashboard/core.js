/* Shared geometry and software renderer. Coordinates are millimetres, +Z is anatomical left. */
(function (g) {
  "use strict";
  const T=g.THREE;
  function loadSurface(){
    const {payload,count,triangles}=g.CORTEX;
    const src=atob(payload),bytes=new Uint8Array(src.length);
    for(let i=0;i<src.length;i++) bytes[i]=src.charCodeAt(i);
    const positions=Float32Array.from(new Int16Array(bytes.buffer,0,count*3),x=>x/256);
    const cavity=Float32Array.from(bytes.subarray(count*6,count*7),x=>x/255);
    const mesh=new T.BufferGeometry();
    mesh.setAttribute("position",new T.BufferAttribute(positions,3));
    mesh.setAttribute("visibility",new T.BufferAttribute(cavity,1));
    mesh.setIndex(new T.BufferAttribute(new Uint32Array(bytes.buffer,count*7,triangles*3),1));
    mesh.computeVertexNormals();
    return mesh;
  }

  // In a browser without WebGL, z-buffer the same actual triangle mesh in software.
  function raster(geo,matrix,width,height,scale,cx,cy,clip=1,wire=false){
    const pos=geo.attributes.position.array,norm=geo.attributes.normal.array,ao=geo.attributes.visibility.array;
    const face=geo.index.array,m=matrix.elements,n=pos.length/3;
    const px=new Float32Array(n),py=new Float32Array(n),pz=new Float32Array(n),lum=new Float32Array(n);
    const pixels=new Uint8ClampedArray(width*height*4),depth=new Float32Array(width*height).fill(-9999);
    for(let i=0;i<n;i++){
      let k=i*3,x=pos[k],y=pos[k+1],z=pos[k+2];
      px[i]=cx+scale*(x*m[0]+y*m[4]+z*m[8]);py[i]=cy-scale*(x*m[1]+y*m[5]+z*m[9]);
      pz[i]=x*m[2]+y*m[6]+z*m[10];
      x=norm[k];y=norm[k+1];z=norm[k+2];
      let u=x*m[0]+y*m[4]+z*m[8],v=x*m[1]+y*m[5]+z*m[9],w=x*m[2]+y*m[6]+z*m[10];
      let key=Math.max(0,-.49*u+.76*v+.43*w),spec=Math.pow(Math.max(0,-.28*u+.45*v+.846*w),23);
      let rim=Math.pow(1-Math.abs(w),3)*Math.max(0,.6+.5*v+.3*u);
      lum[i]=(42+37*(v+.7)+104*key+47*spec+46*rim+27*Math.max(0,w))*(.28+.72*Math.sqrt(ao[i]));
    }
    for(let i=0;i<face.length;i+=3){
      let a=face[i],b=face[i+1],c=face[i+2];
      if(clip<1&&pos[3*a+2]>clip*73)continue;
      let ax=px[a],ay=py[a],bx=px[b],by=py[b],dx=px[c],dy=py[c];
      let A=by-dy,B=dx-bx,C=dy-ay,D=ax-dx,det=A*D+B*(ay-dy);
      if(Math.abs(det)<.00001)continue;
      let x0=Math.max(0,Math.ceil(Math.min(ax,bx,dx))),x1=Math.min(width-1,Math.floor(Math.max(ax,bx,dx)));
      let y0=Math.max(0,Math.ceil(Math.min(ay,by,dy))),y1=Math.min(height-1,Math.floor(Math.max(ay,by,dy)));
      A/=det;B/=det;C/=det;D/=det;
      for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
        let u=A*(x-dx)+B*(y-dy),v=C*(x-dx)+D*(y-dy),w=1-u-v;
        if(u<0||v<0||w<0)continue;
        let j=y*width+x,z=pz[a]*u+pz[b]*v+pz[c]*w;
        if(z<=depth[j])continue;
        depth[j]=z;
        const l=(lum[a]*u+lum[b]*v+lum[c]*w)*(wire&&Math.min(u,v,w)<.085?.64:1);
        let k=j*4;pixels[k]=l*1.07;pixels[k+1]=l*.967;pixels[k+2]=l*.87;pixels[k+3]=255;
      }
    }
    return {pixels,depth};
  }
  g.AtlasCore={loadSurface,raster};
})(globalThis);
