#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-rt2: optimization shadow for t9_tracker track_once internals (no change to original file)."""
import sys, time, math
import numpy as np, cv2
BASE="/mnt/f/bigtask"; OUT=BASE+"/work/G1_rt3"
import t9_tracker as et
import functools

def bilinear_vec(img, x, y):
    h,w=img.shape
    x=np.clip(x,0.0,w-1.001); y=np.clip(y,0.0,h-1.001)
    x0=np.floor(x).astype(np.int32); y0=np.floor(y).astype(np.int32)
    fx=x-x0; fy=y-y0
    return (img[y0,x0]*(1-fx)*(1-fy)+img[y0,x0+1]*fx*(1-fy)+
            img[y0+1,x0]*(1-fx)*fy+img[y0+1,x0+1]*fx*fy)

def sample_signed_fast(pose,K,gx,gy,mag,p_e,window):
    pts3,ids,proj,normals=et.edge_geometry(pose,K)
    h,w=mag.shape; n=len(proj)
    offs=np.arange(-window,window+1e-9,0.25); m=len(offs)
    deltas=np.full(n,np.nan); peaks=np.full(n,np.nan); signs=np.full(n,np.nan); valid=np.zeros(n,bool)
    nm=np.linalg.norm(normals,axis=1)
    base=(proj[:,0]>=0)&(proj[:,0]<=w-1)&(proj[:,1]>=0)&(proj[:,1]<=h-1)&(nm>=1e-9)
    bi=np.where(base)[0]
    if len(bi)==0:
        return {"pts3":pts3,"ids":ids,"proj":proj,"normals":normals,"deltas":deltas,"peaks":peaks,"signs":signs,"valid":valid}
    px=proj[bi,0][:,None]+offs[None,:]*normals[bi,0][:,None]
    py=proj[bi,1][:,None]+offs[None,:]*normals[bi,1][:,None]
    gxs=bilinear_vec(gx,px,py); gys=bilinear_vec(gy,px,py); mm=bilinear_vec(mag,px,py)
    signed=gxs*normals[bi,0][:,None]+gys*normals[bi,1][:,None]
    pe=np.asarray(p_e,float)[ids[bi]][:,None]
    score=pe*signed
    k=np.argmax(score,axis=1)
    rows=np.arange(len(bi))
    interior=(k>0)&(k<m-1)
    kk=np.clip(k,1,m-2)
    s_k=signed[rows,kk]; m_k=mm[rows,kk]; sc_k=score[rows,kk]
    ok=interior&(s_k*pe[:,0]>0)&(m_k>=0.0)
    v0=score[rows,kk-1]; v1=sc_k; v2=score[rows,kk+1]
    den=v0-2*v1+v2
    delta=offs[kk].copy()
    denok=np.abs(den)>1e-12
    delta[denok]+=0.5*(v0[denok]-v2[denok])/den[denok]*0.25
    ok&=np.abs(delta)<=window
    sel=bi[ok]
    deltas[sel]=delta[ok]; peaks[sel]=m_k[ok]; signs[sel]=s_k[ok]; valid[sel]=True
    return {"pts3":pts3,"ids":ids,"proj":proj,"normals":normals,"deltas":deltas,"peaks":peaks,"signs":signs,"valid":valid}

def edge_geometry_fast(pose,K):
    # static geometry cache
    if not hasattr(et,'_FAST_EDGE3D'):
        edges3d=[(np.array([0,et.H,0.0]),np.array([et.W,et.H,0.0])),
                 (np.array([et.W,et.H,0.0]),np.array([et.W,0.0,0.0])),
                 (np.array([et.W,0.0,0.0]),np.array([0,0.0,0.0])),
                 (np.array([0,0.0,0.0]),np.array([0,et.H,0.0]))]
        ts=(np.arange(40,dtype=np.float64)+0.5)/40.0
        pts=[]; ids=[]
        for ei,(a,b) in enumerate(edges3d):
            for t in ts: pts.append(a+t*(b-a)); ids.append(ei)
        et._FAST_EDGE3D=(np.asarray(pts,float),np.asarray(ids),np.array([[et.W/2,et.H/2,0.0]],float))
    pts3,ids,cen3=et._FAST_EDGE3D
    rvec,tvec=pose
    R,_=cv2.Rodrigues(np.asarray(rvec,float).reshape(3,1))
    t=np.asarray(tvec,float).reshape(3)
    def proj_arr(P):
        X=(P@R.T)+t[None,:]
        return np.column_stack([K[0,0]*X[:,0]/X[:,2]+K[0,2],K[1,1]*X[:,1]/X[:,2]+K[1,2]])
    proj=et.project(pose,K,pts3); cen=et.project(pose,K,cen3)[0]
    # vectorized normals per edge (central difference same as original)
    normals=np.zeros_like(proj)
    for ei in range(4):
        idx=np.where(ids==ei)[0]; p=proj[idx]
        d=np.empty_like(p)
        d[1:-1]=p[2:]-p[:-2]; d[0]=p[1]-p[0]; d[-1]=p[-1]-p[-2]
        L=np.linalg.norm(d,axis=1)
        n=np.column_stack([-d[:,1],d[:,0]])/L[:,None]
        flip=np.sum(n*(p-cen[None,:]),axis=1)<0; n[flip]=-n[flip]
        n[L<1e-9]=0
        normals[idx]=n
    return pts3,ids,proj,normals

def install(level=1):
    """Monkeypatch t9_tracker shadow module only (process-local)."""
    if level>=1:
        et.sample_signed=sample_signed_fast
    if level>=2:
        et.edge_geometry=edge_geometry_fast
    return et


# --- rt3 exact caches (no numerical change) ---
_GRAD_CACHE={}
_ORIG_GRAD=et.gradient_maps
def gradient_maps_cached(gray):
    key=(int(gray.__array_interface__["data"][0]),gray.shape,tuple(gray.strides),int(gray[0,0]),int(gray[-1,-1]),int(gray[gray.shape[0]//2,gray.shape[1]//2]))
    if _GRAD_CACHE.get("key")==key:
        return _GRAD_CACHE["val"]
    val=_ORIG_GRAD(gray)
    _GRAD_CACHE.clear(); _GRAD_CACHE.update(key=key,val=val,tau=None)
    return val
def get_grad_tau(gray):
    val=gradient_maps_cached(gray)
    if _GRAD_CACHE.get("tau") is None:
        _GRAD_CACHE["tau"]=float(np.percentile(val[3],75))
    return val[0],val[1],val[2],val[3],_GRAD_CACHE["tau"]
def install3(use_grad=True,use_level2=True):
    if use_level2: install(2)
    if use_grad:
        # rebind module function used by track_once/others; keep original accessible
        et.gradient_maps=gradient_maps_cached
    return et
