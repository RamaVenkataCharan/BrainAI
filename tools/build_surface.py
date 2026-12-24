"""Convert the BrainNet CH2 surface to a compact offline geometry buffer.
Source mesh and attribution are distributed with the project."""
import base64
import gzip
import json
from pathlib import Path
import struct

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[1]
d = gzip.decompress((ROOT/'tools/source/BrainMesh_Ch2withCerebellum.mz3').read_bytes())
magic, flags, f, n, skip = struct.unpack_from("<HHIII", d)
assert magic == 23117 and flags == 3
faces = np.frombuffer(d, '<i4', 3*f, 16+skip).reshape(-1, 3)
ras = np.frombuffer(d, '<f4', 3*n, 16+skip+12*f).reshape(-1, 3)
# Left camera sees the frontal lobe at negative X. Model lengths are in mm.
x,y,z = ras.T
p = np.column_stack((-y-16,z-5,1-x)).astype(float)
a = coo_matrix((np.ones(f*3), (faces.ravel(),np.roll(faces,1,axis=1).ravel())),shape=(n,n)).tocsr()
a = diags(1.0/np.maximum(np.asarray(a.sum(axis=1)).ravel(),1)) @ a
for _ in range(3):
    p += .46*(a@p-p)
    p -= .24*(a@p-p)
norm = np.zeros_like(p)
u,v,w = p[faces.T]
for col in faces.T:
    np.add.at(norm,col,np.cross(v-u,w-u))
norm /= np.maximum(1e-8,np.linalg.norm(norm,axis=1,keepdims=True))

# Hemispherical visibility, using parallel depth maps from a spherical Fibonacci lattice.
seen = np.zeros(n)
weight = np.zeros(n)
for i in range(112):
    el = np.arcsin((i+.5)/56-1)
    az = i*2.39996323
    look = np.array([np.cos(el)*np.cos(az), np.sin(el), np.cos(el)*np.sin(az)])
    right = np.array([np.sin(az),0,-np.cos(az)])
    up = np.cross(look,right)
    ij = np.rint(p@np.column_stack([right,up])*.63).astype(int) + 80
    depth = p@look
    im = np.full((161,161),-999.)
    np.maximum.at(im,tuple(ij.T),depth)
    visible = maximum_filter(im,size=3)[tuple(ij.T)]-depth
    cos = np.clip(norm@look,0,1)
    seen += cos*np.clip((5-visible)/3.5,0,1)
    weight += cos
ao = seen/np.maximum(.0001,weight)
for _ in range(3):
    ao = .5*(ao+a@ao)
# Mean curvature adds fine relief to the broad occlusion pass.
curv = np.sum((p-a@p)*norm,axis=1)
ao = np.clip(.13+.88*ao+.17*curv,0,1)
payload = (np.round(p*256).astype('<i2').tobytes()+
           np.round(ao*255).astype('u1').tobytes()+
           faces.astype('<u4').tobytes())
encoded = base64.b64encode(payload).decode('ascii')
asset = dict(count=n, triangles=f, payload=encoded)
(ROOT/'backend/dashboard/surface.js').write_text('globalThis.CORTEX='+json.dumps(asset)+';\n',encoding='ascii')
print(n, f, 'surface bounds',p.min(0),p.max(0),'AO',np.percentile(ao,[0,25,50,75,100]))
