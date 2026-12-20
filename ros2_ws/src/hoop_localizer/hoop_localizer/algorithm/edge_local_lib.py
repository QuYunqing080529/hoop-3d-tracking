#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
import math, json, os, sys
import numpy as np, cv2
BASE="/mnt/f/bigtask"
import c44_common as C
from c44_common import et
try:
    from scipy.optimize import least_squares
except Exception:
    least_squares=None
EDGES=["top","right","bottom","left"]
EDGE3D={
 "top":(np.array([0.0,et.H,0.0]),np.array([et.W,et.H,0.0])),
 "right":(np.array([et.W,et.H,0.0]),np.array([et.W,0.0,0.0])),
 "bottom":(np.array([et.W,0.0,0.0]),np.array([0.0,0.0,0.0])),
 "left":(np.array([0.0,0.0,0.0]),np.array([0.0,et.H,0.0])),
}
def pose_t(p):
    return (np.asarray(p[0],float).reshape(3), np.asarray(p[1],float).reshape(3))
def proj(pose,K,pts):
    R,_=cv2.Rodrigues(np.asarray(pose[0],float).reshape(3,1)); t=np.asarray(pose[1],float).reshape(3)
    pc=(R@np.asarray(pts,float).T).T+t
    uv=(K@pc.T).T; z=uv[:,2:3]; return uv[:,:2]/z, z.ravel()
def sample_ts(a,b,n=32):
    ts=(np.arange(n,dtype=float)+0.5)/n
    return np.asarray(a,float)[None,:]+ts[:,None]*(np.asarray(b,float)-np.asarray(a,float))[None,:]
def edge_samples_peak(pose,K,e,gx,gy,mag,tau,p_e,window=8.0,n=32):
    a,b=EDGE3D[e]; pts3=sample_ts(a,b,n); proj2,z=proj(pose,K,pts3)
    # normals outward from projected board center
    cen,zc=proj(pose,K,np.array([[et.W/2,et.H/2,0.0]])); cen=cen[0]
    # tangent from neighbor points
    offs=np.arange(-window,window+1e-9,0.25); h,w=mag.shape
    pts=[]; deltas=[]; mags=[]; signed_vals=[]
    for i in range(n):
        if z[i]<=0: continue
        p=proj2[i]
        if p[0]<0 or p[0]>w-1 or p[1]<0 or p[1]>h-1: continue
        if i==0: d=proj2[1]-proj2[0]
        elif i==n-1: d=proj2[-1]-proj2[-2]
        else: d=proj2[i+1]-proj2[i-1]
        L=np.linalg.norm(d)
        if L<1e-9: continue
        nrm=np.array([-d[1],d[0]])/L
        if np.dot(nrm,p-cen)<0: nrm=-nrm
        pos=p[None,:]+offs[:,None]*nrm[None,:]
        gxs=et.bilinear(gx,pos[:,0],pos[:,1]); gys=et.bilinear(gy,pos[:,0],pos[:,1]); mm=et.bilinear(mag,pos[:,0],pos[:,1])
        signed=gxs*nrm[0]+gys*nrm[1]
        score=p_e[EDGES.index(e)]*signed
        k=int(np.argmax(score))
        if k==0 or k==len(offs)-1: continue
        if score[k]<=0 or mm[k]<tau: continue
        v0,v1,v2=score[k-1],score[k],score[k+1]; den=v0-2*v1+v2
        delta=offs[k]
        if abs(den)>1e-12: delta += 0.5*(v0-v2)/den*0.25
        if abs(delta)>window: continue
        pts.append(p+nrm*delta); deltas.append(delta); mags.append(mm[k]); signed_vals.append(signed[k])
    return {"points":np.asarray(pts,float) if pts else np.zeros((0,2)), "deltas":deltas, "mags":mags, "signed":signed_vals, "proj":proj2, "z":z}
def fit_observed_line(pose,K,gray,K_e=None):
    pass
def fit_line_pts(points):
    if len(points)<8: return None
    pts=np.asarray(points,np.float32).reshape(-1,1,2)
    vx,vy,x0,y0=cv2.fitLine(pts,cv2.DIST_HUBER,0,0.01,0.01).ravel()
    L=math.hypot(vx,vy)
    if L<1e-9: return None
    vx,vy=vx/L,vy/L
    a,b=-vy,vx; c=-(a*x0+b*y0)
    n=math.hypot(a,b); return (a/n,b/n,c/n)
def observe_edges(pose,K,gray,p_e,window=8.0):
    blur,gx,gy,mag=et.gradient_maps(gray); tau=float(np.percentile(mag,75))
    out={}
    for e in EDGES:
        s=edge_samples_peak(pose,K,e,gx,gy,mag,tau,p_e,window=window,n=32)
        line=fit_line_pts(s["points"]) if len(s["points"])>=8 else None
        out[e]={"line":line,"n":len(s["points"]),"support":float(len(s["points"])/32.0),"points":s["points"].tolist(),"median_delta":float(np.median(s["deltas"])) if s["deltas"] else None,"median_mag":float(np.median(s["mags"])) if s["mags"] else None}
    return out
def optimize_pose(pose0,K,obs,weight_reg=0.0):
    if least_squares is None: return None, {"error":"no_scipy"}
    x0=np.concatenate([np.asarray(pose0[0],float).reshape(3),np.asarray(pose0[1],float).reshape(3)])
    lines=[(e,obs[e]["line"],max(1.0,obs[e]["n"]/32.0)) for e in EDGES if obs.get(e,{}).get("line") is not None]
    if len(lines)<2: return None, {"error":"too_few_lines","n_lines":len(lines)}
    # use 16 samples along each reliable 3D edge
    samplepts={e:sample_ts(EDGE3D[e][0],EDGE3D[e][1],16) for e,_,_ in lines}
    def fun(x):
        pose=(x[:3],x[3:6]); res=[]
        for e,l,w in lines:
            uv,z=proj(pose,K,samplepts[e])
            d=l[0]*uv[:,0]+l[1]*uv[:,1]+l[2]
            res.append(d*w)
        if weight_reg>0: res.append(weight_reg*(x-x0))
        return np.concatenate(res)
    try:
        sol=least_squares(fun,x0,method='trf',loss='soft_l1',f_scale=2.0,max_nfev=120,xtol=1e-8,ftol=1e-8,gtol=1e-8)
        pose=(sol.x[:3],sol.x[3:6]); return pose,{"success":bool(sol.success),"cost":float(sol.cost),"n_lines":len(lines),"lines":[e for e,_,_ in lines],"nfev":int(sol.nfev)}
    except Exception as ex:
        return None,{"error":str(ex)}
def missing_edge_peaks(pose,K,gray,p_e,edge,window=20.0):
    blur,gx,gy,mag=et.gradient_maps(gray); tau=float(np.percentile(mag,75))
    a,b=EDGE3D[edge]; pts3=sample_ts(a,b,40); proj2,z=proj(pose,K,pts3); h,w=mag.shape
    cen,_=proj(pose,K,np.array([[et.W/2,et.H/2,0.0]])); cen=cen[0]
    offs=np.arange(-window,window+1e-9,0.5); prof=[]; mags=[]; signed_p=[]; vis=0
    for i in range(len(pts3)):
        if z[i]<=0: continue
        p=proj2[i]
        if p[0]<0 or p[0]>w-1 or p[1]<0 or p[1]>h-1: continue
        if i==0: d=proj2[1]-proj2[0]
        elif i==len(pts3)-1: d=proj2[-1]-proj2[-2]
        else: d=proj2[i+1]-proj2[i-1]
        L=np.linalg.norm(d)
        if L<1e-9: continue
        nrm=np.array([-d[1],d[0]])/L
        if np.dot(nrm,p-cen)<0: nrm=-nrm
        pos=p[None,:]+offs[:,None]*nrm[None,:]
        gxs=et.bilinear(gx,pos[:,0],pos[:,1]); gys=et.bilinear(gy,pos[:,0],pos[:,1]); mm=et.bilinear(mag,pos[:,0],pos[:,1])
        signed=gxs*nrm[0]+gys*nrm[1]; score=p_e[EDGES.index(edge)]*signed
        prof.append(score); signed_p.append(signed); mags.append(mm); vis+=1
    cands=[]
    if prof:
        prof=np.asarray(prof,float); mags=np.asarray(mags,float); signed_p=np.asarray(signed_p,float)
        ms=prof.mean(axis=0); msign=signed_p.mean(axis=0); Klen=len(offs)
        for k in range(1,Klen-1):
            if ms[k]>0 and ms[k]>=ms[k-1] and ms[k]>=ms[k+1]:
                sf=float(np.mean((prof[:,k]>0)&(mags[:,k]>tau)))
                cands.append({"offset_px":float(offs[k]),"mean_score_over_tau":float(ms[k]/max(tau,1e-9)),"support_frac":sf,"polarity":1 if msign[k]>=0 else -1})
        cands.sort(key=lambda z:-z["mean_score_over_tau"])
    return {"visible":vis,"tau":tau,"candidates":cands[:8]}

def _line_fit_two(p1,p2):
    dx=p2[0]-p1[0]; dy=p2[1]-p1[1]; L=math.hypot(dx,dy)
    if L<1e-9: return None
    a=-dy/L; b=dx/L; c=-(a*p1[0]+b*p1[1]); return np.array([a,b,c],float)

def candidate_edge_lines(pose,K,e,gx,gy,mag,tau,p_e,window=10.0,n_samples=32,max_per_sample=3,min_inliers=8):
    """Extract coherent candidate image lines for one board edge at pose."""
    a3,b3=EDGE3D[e]; pts3=sample_ts(a3,b3,n_samples); proj2,z=proj(pose,K,pts3)
    cen,_=proj(pose,K,np.array([[et.W/2,et.H/2,0.0]])); cen=cen[0]
    offs=np.arange(-window,window+1e-9,0.25); h,w=mag.shape
    allpts=[]; metas=[]
    vis_samples=0
    for i in range(n_samples):
        if z[i]<=0: continue
        p=proj2[i]
        if p[0]<0 or p[0]>w-1 or p[1]<0 or p[1]>h-1: continue
        if i==0: d=proj2[1]-proj2[0]
        elif i==n_samples-1: d=proj2[-1]-proj2[-2]
        else: d=proj2[i+1]-proj2[i-1]
        L=np.linalg.norm(d)
        if L<1e-9: continue
        nrm=np.array([-d[1],d[0]])/L
        if np.dot(nrm,p-cen)<0: nrm=-nrm
        pos=p[None,:]+offs[:,None]*nrm[None,:]
        gxs=et.bilinear(gx,pos[:,0],pos[:,1]); gys=et.bilinear(gy,pos[:,1]*0+pos[:,1],pos[:,1]) if False else et.bilinear(gy,pos[:,0],pos[:,1])
        mm=et.bilinear(mag,pos[:,0],pos[:,1]); signed=gxs*nrm[0]+gys*nrm[1]; score=p_e[EDGES.index(e)]*signed
        vis_samples+=1
        # local maxima
        ks=[]
        for k in range(1,len(offs)-1):
            if score[k]>0 and score[k]>=score[k-1] and score[k]>=score[k+1] and mm[k]>=tau:
                ks.append((score[k],k))
        ks.sort(reverse=True)
        for sc,k in ks[:max_per_sample]:
            pt=p+nrm*offs[k]
            allpts.append(pt); metas.append({"sample":i,"delta":float(offs[k]),"score":float(sc/tau),"mag":float(mm[k]/tau),"polarity":1 if signed[k]>=0 else -1,"nrm":nrm.tolist(),"p":p.tolist()})
    if len(allpts)<min_inliers: return {"lines":[],"n_valid_samples":vis_samples}
    allpts=np.asarray(allpts,float); mets=metas; n=len(allpts)
    cands=[]
    # deterministic pair hypotheses (limit sampling stride if huge)
    for i in range(0,n,max(1,n//80)):
        for j in range(i+1,n,max(1,n//80)):
            if mets[i]["sample"]==mets[j]["sample"]: continue
            l=_line_fit_two(allpts[i],allpts[j])
            if l is None: continue
            dist=np.abs(allpts@l[:2]+l[2])
            inl=np.where(dist<=1.5)[0]
            if len(inl)<min_inliers: continue
            # unique sample support
            samp={}; scores=[]; deltas=[]; pols=[]
            for q in inl:
                s=mets[q]["sample"]; sc=mets[q]["score"]
                if s not in samp or sc>samp[s]: samp[s]=sc
            supp=sorted(samp.keys()); sn=len(supp)
            if sn<min_inliers: continue
            # refit line on inliers using PCA
            P=allpts[inl]; c0=P.mean(axis=0); _,_,Vt=np.linalg.svd(P-c0); v=Vt[0]; a,b=-v[1],v[0]; c=-(a*c0[0]+b*c0[1]); L=math.hypot(a,b); a,b,c=a/L,b/L,c/L
            dist2=np.abs(allpts@np.array([a,b])+c)
            in2=np.where(dist2<=1.5)[0]; samp={}; pols=[]; deltas=[]
            for q in in2:
                s=mets[q]["sample"]
                if s not in samp or mets[q]["score"]>samp[s]: samp[s]=mets[q]["score"]; 
                deltas.append(mets[q]["delta"]); pols.append(mets[q]["polarity"])
            supp=sorted(samp.keys()); sn=len(supp)
            if sn<min_inliers: continue
            # continuity: longest consecutive run of sample indices in supp
            idxs=set(supp); best=0; cur=0
            for ii in range(n_samples):
                if ii in idxs: cur+=1; best=max(best,cur)
                else: cur=0
            span=(max(supp)-min(supp)+1)/max(1,n_samples)
            cands.append({"line":(float(a),float(b),float(c)),"support_n":sn,"coverage":sn/max(1,vis_samples),"continuity":best/max(1,n_samples),"span":float(span),"mean_score":float(np.mean([samp[s] for s in supp])),"median_delta":float(np.median([mets[q]["delta"] for q in in2])) if in2.size else None,"polarity":1 if np.mean(pols)>=0 else -1,"inlier_pts":int(in2.size)})
    if not cands: return {"lines":[],"n_valid_samples":vis_samples}
    cands.sort(key=lambda z:(-(z["support_n"]),-z["continuity"],-z["mean_score"]))
    ded=[]
    for c in cands:
        dup=False
        for d in ded[:12]:
            # compare line angle+offset at image center ~450,350
            l1=np.array(c["line"]); l2=np.array(d["line"]); p=np.array([450.,350.]);
            v1=abs(l1[0]*p[0]+l1[1]*p[1]+l1[2]); v2=abs(l2[0]*p[0]+l2[1]*p[1]+l2[2]); ang=abs(l1[0]*l2[0]+l1[1]*l2[1])
            if v1<8 and v2<8 and ang>0.995: dup=True; break
        if not dup: ded.append(c)
        if len(ded)>=8: break
    return {"lines":ded,"n_valid_samples":vis_samples}

def observe_edges_multipeak(pose,K,gray,p_e,window=10.0,n_samples=32):
    blur,gx,gy,mag=et.gradient_maps(gray); tau=float(np.percentile(mag,75)); out={}
    for e in EDGES:
        cl=candidate_edge_lines(pose,K,e,gx,gy,mag,tau,p_e,window=window,n_samples=n_samples)
        best=cl["lines"][0] if cl["lines"] else None
        out[e]={"best":best,"candidates":cl["lines"][:5],"n_valid_samples":cl["n_valid_samples"],"tau":tau,"gray":gray}
    return out

def observe_edges_with_lines(pose,K,gray,p_e,window=10.0,n_samples=32):
    obs=observe_edges_multipeak(pose,K,gray,p_e,window,n_samples)
    out={}
    for e in EDGES:
        b=obs[e]["best"]
        out[e]={"line": b["line"] if b else None,"n": b["support_n"] if b else 0,"support": b["coverage"] if b else 0.0,
                "continuity": b["continuity"] if b else 0.0,"span": b["span"] if b else 0.0,"median_delta": b["median_delta"] if b else None,
                "polarity": b["polarity"] if b else None,"mean_score": b["mean_score"] if b else None,"accepted": bool(b is not None),"candidates":obs[e]["candidates"]}
    return out
