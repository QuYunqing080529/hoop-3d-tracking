#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-long-drift-K independent structural evidence (raw features + frozen rules)."""
import math, sys
import cv2, numpy as np
BASE="/mnt/f/bigtask"
import c44_common as C
from c44_common import et, t16
import state_decouple_lib as SD

W,H=et.W,et.H
INNER_OFFSETS={"top":0.01688,"right":0.04027,"bottom":0.03587,"left":0.02615}
RIM_CENTER=SD.RIM_CENTER_3D
RIM_RADIUS=SD.RIM_RADIUS_M

def _proj(pose,K,pts3):
    return et.project(pose,K,np.asarray(pts3,float))

def _inner_poly3():
    xL=INNER_OFFSETS["left"]; xR=W-INNER_OFFSETS["right"]
    yB=INNER_OFFSETS["bottom"]; yT=H-INNER_OFFSETS["top"]
    return np.array([[xL,yT,0.0],[xR,yT,0.0],[xR,yB,0.0],[xL,yB,0.0]],float)

INNER_CORNERS=_inner_poly3()
OUTER_CORNERS=np.array([[0,H,0.0],[W,H,0.0],[W,0,0.0],[0,0,0.0]],float)

def _edge_sample_3d(poly, e):
    a=poly[e]; b=poly[(e+1)%4]
    return a,b

def _edge_normals(proj, center):
    normals=[]
    for i in range(4):
        p0=proj[i]; p1=proj[(i+1)%4]
        d=p1-p0; L=np.linalg.norm(d)
        if L<1e-9:
            normals.append(np.zeros(2)); continue
        n=np.array([-d[1],d[0]])/L
        mid=(p0+p1)/2.0
        if np.dot(n,mid-center)<0: n=-n
        normals.append(n)
    return normals

def _sample_profile_pts(pts_img,normals,gx,gy,mag,offs):
    # pts_img Nx2, normals Nx2; return signed, mag arrays NxK, valid mask N
    N=len(pts_img); K=len(offs); h,w=mag.shape
    signed=np.zeros((N,K),float); mm=np.zeros((N,K),float); valid=np.zeros(N,bool)
    for i,(p,n) in enumerate(zip(pts_img,normals)):
        if not (0<=p[0]<=w-1 and 0<=p[1]<=h-1): continue
        if np.linalg.norm(n)<1e-9: continue
        pos=p[None,:]+offs[:,None]*n[None,:]
        gxs=et.bilinear(gx,pos[:,0],pos[:,1]); gys=et.bilinear(gy,pos[:,0],pos[:,1])
        signed[i]=gxs*n[0]+gys*n[1]
        mm[i]=et.bilinear(mag,pos[:,0],pos[:,1])
        valid[i]=True
    return signed,mm,valid

def edge_dual_features(pose,K,gx,gy,mag,tau):
    proj=_proj(pose,K,INNER_CORNERS)
    cen=_proj(pose,K,np.array([[W/2,H/2,0.0]]))[0]
    normals=_edge_normals(proj,cen)
    ts=np.linspace(0.08,0.92,24)
    offs=np.arange(-6.0,6.0+1e-9,0.25)
    out={}
    for e,ename in enumerate(et.EDGE_NAMES):
        a,b=_edge_sample_3d(INNER_CORNERS,e)
        pts3=np.array([a+ts_i*(b-a) for ts_i in ts])
        p_img=_proj(pose,K,pts3)
        noms=np.tile(normals[e],(len(ts),1))
        signed,mm,valid=_sample_profile_pts(p_img,noms,gx,gy,mag,offs)
        nvis=int(valid.sum())
        if nvis:
            idx=np.where(valid)[0]
            # peak magnitude per sample (position only)
            kmax=np.argmax(mm[idx],axis=1)
            peak_mag=mm[idx,kmax]
            peak_delta=offs[kmax]
            peak_signed=signed[idx,kmax]
            kk=np.arange(len(idx))
            # boundary peak => ignore
            interior=(kmax>0)&(kmax<len(offs)-1)
            strong=(peak_mag>tau)&interior
            support=strong&(np.abs(peak_delta)<=3.0)
            strong_frac=float(np.mean(strong))
            support_frac=float(np.mean(support))
            sign_cons=float(max(np.mean(peak_signed>0),np.mean(peak_signed<0))) if len(idx) else 0.0
            med_abs=float(np.median(np.abs(peak_delta[strong]))) if strong.any() else None
            med_mag_ratio=float(np.median(peak_mag/tau)) if len(idx) and tau>0 else None
        else:
            strong_frac=support_frac=sign_cons=0.0; med_abs=None; med_mag_ratio=None
        out[ename]={"visible_n":nvis,"span_frac":float(nvis/len(ts)),
                    "strong_frac":strong_frac,"support_frac":support_frac,
                    "sign_consistency":sign_cons,"median_abs_offset_px":med_abs,
                    "median_peak_mag_over_tau":med_mag_ratio}
    return out

def edge_frame_features(pose,K,gray,gx,gy,mag,tau,p_e):
    proj=_proj(pose,K,OUTER_CORNERS)
    cen=_proj(pose,K,np.array([[W/2,H/2,0.0]]))[0]
    normals=_edge_normals(proj,cen)
    ts=np.linspace(0.08,0.92,24)
    offs=np.arange(-10.0,14.0+1e-9,0.5)
    out={}
    for e,ename in enumerate(et.EDGE_NAMES):
        a,b=_edge_sample_3d(OUTER_CORNERS,e)
        pts3=np.array([a+t_i*(b-a) for t_i in ts])
        p_img=_proj(pose,K,pts3)
        noms=np.tile(normals[e],(len(ts),1))
        signed,mm,valid=_sample_profile_pts(p_img,noms,gx,gy,mag,offs)
        nvis=int(valid.sum())
        if nvis:
            idx=np.where(valid)[0]
            # gradient peak near predicted edge (-4,+4)
            near=(offs>=-4.0)&(offs<=4.0)
            sub_signed=signed[idx][:,near]; sub_mm=mm[idx][:,near]; sub_offs=offs[near]
            kmax=np.argmax(sub_mm,axis=1)
            kk=np.arange(len(idx))
            peak_mag=sub_mm[kk,kmax]
            peak_signed=sub_signed[kk,kmax]
            peak_off=sub_offs[kmax]
            interior=(kmax>0)&(kmax<len(sub_offs)-1)
            strong=(peak_mag>tau)&interior
            pol_ok=(peak_signed*float(p_e[e])>0)
            # grayscale strip profile mean over valid samples
            prof=np.zeros(len(offs),float)
            for i in idx:
                pos=p_img[i][None,:]+offs[:,None]*noms[i][None,:]
                prof+=et.bilinear(gray,pos[:,0],pos[:,1])
            prof/=len(idx)
            # edge diff inward vs outward (inward = -? offsets negative)
            in_mask=(offs>=-8.0)&(offs<=-2.0); out_mask=(offs>=2.0)&(offs<=8.0)
            inner_val=float(prof[in_mask].mean()); outer_val=float(prof[out_mask].mean())
            diff=inner_val-outer_val
            # dark strip width: contiguous below mid threshold around min within -8..+8
            mid=(inner_val+outer_val)/2.0
            low=(prof<mid)
            # locate min dark stripe near 0
            reg=(offs>=-8.0)&(offs<=8.0)
            j=np.argmin(prof[reg]); jglob=np.where(reg)[0][j]
            if prof[jglob] < mid:
                l=jglob
                while l>0 and prof[l-1]<mid: l-=1
                r=jglob
                while r+1<len(offs) and prof[r+1]<mid: r+=1
                width=float(offs[r]-offs[l]+0.5)
            else:
                width=0.0
            strong_frac=float(np.mean(strong))
            pol_match_frac=float(np.mean(strong&pol_ok)) if strong.any() else 0.0
            sup=strong&pol_ok
            out[ename]={"visible_n":nvis,"span_frac":float(nvis/len(ts)),
                        "strong_frac":strong_frac,"polarity_match_frac":pol_match_frac,
                        "support_frac":float(np.mean(sup)),
                        "median_peak_mag_over_tau":float(np.median(peak_mag/tau)) if tau>0 else None,
                        "frame_strip_width_px":width,"inner_outer_diff":diff,
                        "peak_offset_med_px":float(np.median(peak_off[strong])) if strong.any() else None}
        else:
            out[ename]={"visible_n":0,"span_frac":0.0,"strong_frac":0.0,"polarity_match_frac":0.0,
                        "support_frac":0.0,"median_peak_mag_over_tau":None,
                        "frame_strip_width_px":0.0,"inner_outer_diff":None,"peak_offset_med_px":None}
    return out

def rim_features(pose,K,gx,gy,mag,tau):
    th=np.linspace(0,2*np.pi,64,endpoint=False)
    pts=np.array([[RIM_CENTER[0]+RIM_RADIUS*np.cos(t), RIM_CENTER[1],
                   RIM_CENTER[2]+RIM_RADIUS*np.sin(t)] for t in th])
    proj=_proj(pose,K,pts)
    center=_proj(pose,K,RIM_CENTER.reshape(1,3))[0]
    h,w=mag.shape
    normals=[]
    for i in range(len(proj)):
        p=proj[i]; p0=proj[(i-1)%len(proj)]; p1=proj[(i+1)%len(proj)]
        tang=p1-p0; L=np.linalg.norm(tang)
        if L<1e-9: normals.append(np.zeros(2)); continue
        n=np.array([-tang[1],tang[0]])/L
        # orient outward from projected center
        if np.dot(n,p-center)<0: n=-n
        normals.append(n)
    offs=np.arange(-4.0,4.0+1e-9,0.25)
    signed,mm,valid=_sample_profile_pts(proj,normals,gx,gy,mag,offs)
    nvis=int(valid.sum()); vis_deg=float(nvis*360.0/64.0)
    sup_arr=np.zeros(64,bool)
    peak_mags=[]; peak_offs=[]
    for i in range(64):
        if not valid[i]: continue
        k=int(np.argmax(mm[i]))
        if k==0 or k==len(offs)-1: continue
        peak_mags.append(float(mm[i,k])); peak_offs.append(float(offs[k]))
        if mm[i,k]>tau and abs(offs[k])<=2.5:
            sup_arr[i]=True
    sup_frac=float(sup_arr.sum()/max(1,nvis))
    # longest contiguous supported run (circular)
    best=0; cur=0
    arr=np.concatenate([sup_arr,sup_arr])
    for v in arr:
        if v: cur+=1; best=max(best,cur)
        else: cur=0
    best=min(best,64)
    longest_deg=float(best*360.0/64.0)
    med_mag_ratio=float(np.median(peak_mags)/tau) if peak_mags and tau>0 else None
    return {"visible_n":nvis,"visible_deg":vis_deg,"support_frac":sup_frac,
            "longest_supported_arc_deg":longest_deg,
            "median_peak_mag_over_tau":med_mag_ratio,
            "n_strong_peak":int(sum(1 for m in peak_mags if m>tau)),
            "rim_center_px":[float(center[0]),float(center[1])] if np.all(np.isfinite(center)) else None}

def raw_features(cand, gray_img, K, p_e):
    blur,gx,gy,mag=et.gradient_maps(np.asarray(gray_img))
    tau=float(np.percentile(mag,75))
    pose=(np.asarray(cand["pose"][0],float).reshape(3),np.asarray(cand["pose"][1],float).reshape(3))
    return {"tau":tau,
            "dual":edge_dual_features(pose,K,gx,gy,mag,tau),
            "frame":edge_frame_features(pose,K,gray_img,gx,gy,mag,tau,p_e),
            "rim":rim_features(pose,K,gx,gy,mag,tau)}
