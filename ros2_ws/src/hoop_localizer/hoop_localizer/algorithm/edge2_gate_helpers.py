#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
import math,numpy as np
import edge_local_lib as EL
from c44_common import et
def holdout_line_metrics(pose,K,edge,line,p_e,g,gx,gy,mag,tau,n_samples=32):
    a3,b3=EL.EDGE3D[edge]; pts3=EL.sample_ts(a3,b3,n_samples); proj,z=EL.proj(pose,K,pts3); cen,_=EL.proj(pose,K,np.array([[et.W/2,et.H/2,0.0]])); cen=cen[0]
    line=np.asarray(line,float); offs=np.arange(-4.0,4.0+1e-9,0.25); h,w=mag.shape
    samples=[]; vis=0
    for i in range(n_samples):
        if z[i]<=0: continue
        p=proj[i]
        if p[0]<0 or p[0]>w-1 or p[1]<0 or p[1]>h-1: continue
        if i==0: d=proj[1]-proj[0]
        elif i==n_samples-1: d=proj[-1]-proj[-2]
        else: d=proj[i+1]-proj[i-1]
        L=np.linalg.norm(d)
        if L<1e-9: continue
        nrm=np.array([-d[1],d[0]])/L
        if np.dot(nrm,p-cen)<0: nrm=-nrm
        pos=p[None,:]+offs[:,None]*nrm[None,:]
        mm=et.bilinear(mag,pos[:,0],pos[:,1]); gxs=et.bilinear(gx,pos[:,0],pos[:,1]); gys=et.bilinear(gy,pos[:,0],pos[:,1]); signed=gxs*nrm[0]+gys*nrm[1]
        # peak position relative to candidate line: search nearest strong peak within +/-2.0 of line crossing
        # line crossing with normal ray p+t*nrm: solve a*(p+t*n)+b*(p+t*n)+c=0
        den=line[0]*nrm[0]+line[1]*nrm[1]
        if abs(den)<1e-6: continue
        tline=-(line[0]*p[0]+line[1]*p[1]+line[2])/den
        kk=int(np.argmin(np.abs(offs-tline)))
        k=int(np.argmax(mm))
        vis+=1
        strong=bool(mm[k]>=tau and abs(offs[k]-tline)<=2.0)
        samples.append({"i":i,"vis":True,"support":strong,"delta_line":float(offs[k]-tline),"peak_mag":float(mm[k]/tau)})
    if vis==0: return {"vis":0,"support_frac":None,"holdout_frac":None,"fit_frac":None,"n_hold":0,"n_fit":0}
    fit=[s for s in samples if s["i"]<int(0.75*n_samples)]; hold=[s for s in samples if s["i"]>=int(0.75*n_samples)]
    def frac(arr): return None if not arr else sum(1 for x in arr if x["support"])/len(arr)
    return {"vis":vis,"support_frac":sum(1 for x in samples if x["support"])/len(samples),"holdout_frac":frac(hold),"fit_frac":frac(fit),"n_hold":len(hold),"n_fit":len(fit),"median_delta_line":float(np.median([x["delta_line"] for x in samples]))}
