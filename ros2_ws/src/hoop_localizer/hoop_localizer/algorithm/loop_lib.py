#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-long-drift-loop shared library: frozen S4 validator + dynamic keyframe lib."""
import json, math, os, sys
import cv2, numpy as np
BASE="/mnt/f/bigtask"






import c44_common as C
from c44_common import et, t16
import long_drift_lib as LD
import validator_lib as V
import pipeline_lib as PL
import state_decouple_lib as SD

SIFT_KW=dict(nfeatures=1200,contrastThreshold=0.01,edgeThreshold=12)
RING_INNER=0.72; RING_OUTER=1.05; RIM_FACTOR=1.20

def ring_mask(corners, shape):
    h,w=shape; c=np.asarray(corners,float); cen=c.mean(0)
    po=cen+(c-cen)*RING_OUTER; pi=cen+(c-cen)*RING_INNER
    mo=np.zeros((h,w),np.uint8); mi=np.zeros((h,w),np.uint8)
    cv2.fillPoly(mo,[np.round(po).astype(np.int32)],255)
    cv2.fillPoly(mi,[np.round(pi).astype(np.int32)],255)
    return cv2.bitwise_and(mo,cv2.bitwise_not(mi))

def rim_disk_mask(pose,K,shape):
    h,w=shape
    th=np.linspace(0,2*np.pi,64,endpoint=False)
    r=SD.RIM_RADIUS_M*RIM_FACTOR
    pts=np.array([[SD.RIM_CENTER_3D[0]+r*np.cos(t),SD.RIM_CENTER_3D[1],SD.RIM_CENTER_3D[2]+r*np.sin(t)] for t in th])
    proj=et.project(pose,K,pts)
    if not np.all(np.isfinite(proj)): return np.zeros((h,w),np.uint8)
    m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.round(proj).astype(np.int32)],255)
    return m

def make_keyframe(gray, corners, pose, K, seg, frame, kind, sift):
    g=np.asarray(gray)
    c=np.asarray(corners,float)
    mask=ring_mask(c,g.shape)
    mask=cv2.bitwise_and(mask,cv2.bitwise_not(rim_disk_mask(pose,K,g.shape)))
    mask[g>245]=0
    kp,des=sift.detectAndCompute(g,mask)
    if kp is None or des is None:
        kp=[]; des=np.zeros((0,128),np.float32)
    kp_xy=np.array([k.pt for k in kp],np.float32) if len(kp) else np.zeros((0,2),np.float32)
    obj=np.array([[0,et.H],[et.W,et.H],[et.W,0],[0,0]],np.float32)
    try:
        Hinv=cv2.getPerspectiveTransform(c.astype(np.float32),obj)
        kp_board=cv2.perspectiveTransform(kp_xy.reshape(-1,1,2),Hinv).reshape(-1,2) if len(kp_xy) else np.zeros((0,2),np.float32)
    except Exception:
        kp_board=np.zeros_like(kp_xy)
    return {"seg":seg,"frame":int(frame),"kind":kind,"gray":g.copy(),
            "corners":c.tolist(),"pose":[np.asarray(pose[0],float).reshape(3).tolist(),np.asarray(pose[1],float).reshape(3).tolist()],
            "kp_xy":kp_xy,"kp_board_xy":kp_board.astype(np.float32),
            "descriptors":np.asarray(des,np.float32) if des is not None else np.zeros((0,128),np.float32)}

def save_keyframe(prefix,kf,image_path,features_path):
    cv2.imwrite(image_path,kf["gray"])
    np.savez_compressed(features_path,kp_xy=kf["kp_xy"],kp_board_xy=kf["kp_board_xy"],descriptors=kf["descriptors"])

def spatial_stats(kp_xy, bbox):
    p=np.asarray(kp_xy,float)
    if len(p)==0: return {"quadrants":0,"span_frac_x":0.0,"span_frac_y":0.0,"hull_ratio":0.0}
    xmin,ymin,xmax,ymax=bbox; cx=(xmin+xmax)/2; cy=(ymin+ymax)/2
    quads=set((0 if x<cx else 1,0 if y<cy else 1) for x,y in p)
    span_x=(p[:,0].max()-p[:,0].min())/max(1.0,(xmax-xmin))
    span_y=(p[:,1].max()-p[:,1].min())/max(1.0,(ymax-ymin))
    hull=0.0
    if len(p)>=3:
        try: hull=float(cv2.contourArea(cv2.convexHull(p.astype(np.float32))))
        except Exception: pass
    return {"quadrants":int(len(quads)),"span_frac_x":float(span_x),"span_frac_y":float(span_y),
            "hull_ratio":float(hull/max(1.0,(xmax-xmin)*(ymax-ymin)))}

def match_kf_mem(kf, gray_cur, K, sift, bf, kp2=None, des2=None):
    if kf is None: return {"usable":False,"reason":"no_prior_keyframe"}
    kp1=np.asarray(kf["kp_xy"],np.float32)
    des1=np.asarray(kf["descriptors"],np.float32)
    if kp2 is None:
        kp2,des2=sift.detectAndCompute(np.asarray(gray_cur),None)
    if len(kp1)<8 or des2 is None or kp2 is None or len(kp2)<8:
        return {"usable":False,"reason":"too_few_features","n_kp_kf":int(len(kp1)),
                "n_kp_cur":0 if des2 is None else int(len(kp2)),"keyframe_frame":int(kf["frame"])}
    m=bf.knnMatch(des1,des2,k=2)
    good=[a for a,b in m if a.distance<0.75*b.distance]; ratio=0.75
    if len(good)<8:
        good=[a for a,b in m if a.distance<0.85*b.distance]; ratio=0.85
    if len(good)<8:
        return {"usable":False,"reason":"too_few_matches","n_kp_kf":int(len(kp1)),
                "n_kp_cur":int(len(kp2)),"n_good":len(good),"keyframe_frame":int(kf["frame"])}
    src=kp1[[a.queryIdx for a in good]].reshape(-1,1,2).astype(np.float32)
    dst=np.array([kp2[a.trainIdx].pt for a in good],np.float32).reshape(-1,1,2)
    H,maskh=cv2.findHomography(src,dst,cv2.RANSAC,3.0,maxIters=3000,confidence=0.995)
    base={"n_kp_kf":int(len(kp1)),"n_kp_cur":int(len(kp2)),"n_good":len(good),"match_ratio_thr":ratio,
          "keyframe_frame":int(kf["frame"])}
    if H is None:
        return {"usable":False,"reason":"homography_failed",**base}
    inl=maskh.ravel().astype(bool) if maskh is not None else np.zeros(len(good),bool)
    n_inl=int(inl.sum()); ratio_inl=float(n_inl/max(1,len(good)))
    c1=np.asarray(kf["corners"],float)
    xmin,ymin=c1.min(0); xmax,ymax=c1.max(0)
    stats=spatial_stats(src[inl,0,:],(xmin,ymin,xmax,ymax))
    base.update({"n_inliers":n_inl,"inlier_ratio":ratio_inl,**stats})
    if n_inl<10 or ratio_inl<0.20 or stats["quadrants"]<3 or stats["span_frac_x"]<0.25 or stats["span_frac_y"]<0.25:
        return {"usable":False,"reason":"degenerate_or_insufficient_distribution",**base}
    pts_src=src[inl,0,:]; pts_dst=dst[inl,0,:]
    hold=np.array([((int(round(x/35.0))+int(round(y/35.0)))%5==0) for x,y in pts_src],bool)
    fit=~hold
    if int(hold.sum())<4 or int(fit.sum())<8:
        idx=np.arange(len(pts_src)); hold=(idx%5==0); fit=~hold
    if int(hold.sum())<4 or int(fit.sum())<8:
        return {"usable":False,"reason":"holdout_too_small",**base}
    Hfit,_=cv2.findHomography(pts_src[fit].reshape(-1,1,2),pts_dst[fit].reshape(-1,1,2),0)
    if Hfit is None:
        return {"usable":False,"reason":"holdout_fit_failed",**base}
    pred=cv2.perspectiveTransform(pts_src[hold].reshape(-1,1,2),Hfit).reshape(-1,2)
    hold_rms=float(np.sqrt(np.mean(np.sum((pred-pts_dst[hold])**2,axis=1))))
    warp=cv2.perspectiveTransform(c1.reshape(-1,1,2).astype(np.float32),H).reshape(-1,2).astype(float)
    try:
        _,rv,tv=et.pnp(warp,K); pose=(np.asarray(rv,float).reshape(3),np.asarray(tv,float).reshape(3))
    except Exception:
        return {"usable":False,"reason":"pnp_failed",**base,"holdout_n":int(hold.sum()),"holdout_rms_px":hold_rms}
    pose_corners=C.pose_corners(pose,K)
    reproj=float(np.mean(np.linalg.norm(pose_corners-warp,axis=1)))
    if not PL._convex(warp) or not PL._convex(pose_corners):
        return {"usable":False,"reason":"nonconvex",**base}
    a1=abs(cv2.contourArea(c1.astype(np.float32))); a2=abs(cv2.contourArea(warp.astype(np.float32)))
    ar=a2/max(a1,1e-6)
    base.update({"holdout_n":int(hold.sum()),"holdout_rms_px":hold_rms,"fit_n":int(fit.sum()),
                 "reproj_pose_vs_H_px":reproj,"area_ratio":float(ar)})
    if hold_rms>4.0 or ar<0.2 or ar>5.0:
        return {"usable":False,"reason":"holdout_or_geometry_failed",**base}
    return {"usable":True,"reason":"ok","pose":[[float(x) for x in pose[0]],[float(x) for x in pose[1]]],
            "corners":pose_corners.tolist(),"warp_corners":warp.tolist(),"H":H.tolist(),**base}

def raw_features_maps(pose,K,gray,gx,gy,mag,tau,p_e):
    return {"tau":float(tau),
            "dual":V.edge_dual_features(pose,K,gx,gy,mag,tau),
            "frame":V.edge_frame_features(pose,K,gray,gx,gy,mag,tau,p_e),
            "rim":V.rim_features(pose,K,gx,gy,mag,tau)}

def edge_status_dual(d):
    sts=[]
    for e in ["top","right","bottom","left"]:
        x=d[e]
        if x["visible_n"]<8: s="unknown"
        elif x["support_frac"]>=0.45: s="support"
        elif x["strong_frac"]>=0.70 and x["support_frac"]<0.15 and (x["median_abs_offset_px"] or 0)>=3.0: s="contradict"
        else: s="unknown"
        sts.append(s)
    ns,nc=sts.count("support"),sts.count("contradict")
    if nc>=2: return "contradict",sts
    if ns>=2 and nc==0: return "support",sts
    return "unknown",sts

def frame_status(d):
    pos=0; sn=0
    for e in ["top","right","bottom","left"]:
        x=d[e]
        if (x["inner_outer_diff"] or 0)>0: pos+=1
        if x["visible_n"]>=8 and x["support_frac"]>=0.40: sn+=1
    if sn>=3 and pos<=1: return "support",{"support_edges":sn,"positive_diff_edges":pos}
    if sn<=1 or (sn<=2 and pos>=1) or pos>=2: return "contradict",{"support_edges":sn,"positive_diff_edges":pos}
    return "unknown",{"support_edges":sn,"positive_diff_edges":pos}

def rim_status(x):
    if x["visible_deg"]>=180 and x["support_frac"]>=0.35 and x["longest_supported_arc_deg"]>=25: return "support"
    if x["visible_deg"]>=180 and x["support_frac"]<0.10 and x["longest_supported_arc_deg"]<5 and (x["median_peak_mag_over_tau"] or 0)>=1.5: return "contradict"
    return "unknown"

def kf_status(corners,m):
    if not m or not m.get("usable"): return "unknown",None
    kc=np.asarray(m["corners"],float); cc=np.asarray(corners,float)
    dist=float(np.mean(np.linalg.norm(kc-cc,axis=1)))
    if dist<=8.0 and (m.get("holdout_rms_px") or 999)<=2.5: s="support"
    elif dist>20.0: s="contradict"
    else: s="unknown"
    return s,dist

def combine(statuses):
    nc=sum(1 for x in statuses if x=="contradict"); ns=sum(1 for x in statuses if x=="support")
    if nc>0: return "contradict"
    if ns>=3: return "support"
    return "unknown"

def eval_s4(corners, raw, match):
    dstat,_=edge_status_dual(raw["dual"])
    fstat,fdet=frame_status(raw["frame"])
    rstat=rim_status(raw["rim"])
    kstat,kdist=kf_status(corners,match)
    st=[dstat,fstat,rstat,kstat]
    dec=combine(st)
    return {"decision":dec,"statuses":{"dual":dstat,"frame":fstat,"rim":rstat,"keyframe":kstat},
            "frame_detail":fdet,"keyframe_divergence_px":kdist,
            "frame_features":{e:{k:raw["frame"][e][k] for k in ["visible_n","support_frac","frame_strip_width_px","inner_outer_diff"]} for e in ["top","right","bottom","left"]},
            "dual_features":{e:{k:raw["dual"][e][k] for k in ["visible_n","support_frac","strong_frac","median_abs_offset_px"]} for e in ["top","right","bottom","left"]},
            "rim_features":raw["rim"]}
