#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-BC-reloc-rollback: immediate adopt + N30 review + two rollback mechanisms (shadow only).
Variants:
  keyframe_only : on N30 fail, only undo auto_trusted keyframes written from event frame; keep active candidate pose chain.
  active_replay : on N30 fail, restore full pre-event state (pose/tracker/counters/kf_entries), suppress that event frame,
                  undo auto keyframes, truncate rows f..deadline and replay from event frame forward with normal R3 logic.
"""
import json, os, sys, time, math, copy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
BASE="/mnt/f/bigtask"; OUT=BASE+"/work/G1_BC_edge6"

import cv2, numpy as np
import edge3_lib as E3
import edge_local_lib as EL
import loop_lib as LL, long_drift_lib as LD, pipeline_lib as PL, state_decouple_lib as SD
import c44_common as C
from c44_common import et, t16
import motion_narrow_lib as M
import run_r as RR
N_CONFIRM=30
LSIFT=dict(nfeatures=1200,contrastThreshold=0.01,edgeThreshold=12)
EDGE_DISABLE={int(x) for x in os.environ.get("EDGE_DISABLE","").split(",") if x.strip()}
N30_DISABLE={int(x) for x in os.environ.get("N30_DISABLE","").split(",") if x.strip()}
DUAL_ONLY_GUARD=bool(int(os.environ.get("DUAL_ONLY_GUARD","0")))
GEOM_PEAK_GUARD=bool(int(os.environ.get("GEOM_PEAK_GUARD","0")))
def clone_state(st):
    return {"pose":(np.asarray(st["pose"][0],float).copy().reshape(3),np.asarray(st["pose"][1],float).copy().reshape(3)),
            "corners":np.asarray(st["corners"],float).copy(),
            "prev_gray":st.get("prev_gray"),
            "low":int(st.get("low",0)),"last_area":st.get("last_area"),
            "runs":dict(st.get("runs",{"visual":0,"motion":0,"side":0,"global":0})),
            "kf_entries":list(st["kf_entries"]),
            "edge":copy.deepcopy(st.get("edge",init_edge_state()))}
def init_edge_state():
    return {"sup_hist":{"left":[],"right":[]},"weak_run":{"left":0,"right":0},
            "weak_latch":{"left":False,"right":False},"trend_latch":{"left":False,"right":False},
            "edge_hist":{}}
def edge_gate_apply(seg,idx,pose,corners,row,K,p_e,g,state):
    ed=state.setdefault("edge",init_edge_state())
    edges=row.get("edges") or {}
    sups={}
    for e in ("left","right"):
        s=float((edges.get(e) or {}).get("support",1.0)); sups[e]=s
        ed["sup_hist"][e].append(s)
        if len(ed["sup_hist"][e])>80: ed["sup_hist"][e]=ed["sup_hist"][e][-80:]
        ed["weak_run"][e]=ed["weak_run"][e]+1 if s<0.35 else 0
        if ed["weak_run"][e]>=3: ed["weak_latch"][e]=True
        if ed["weak_latch"][e] and s>=0.50: ed["weak_latch"][e]=False
    trend_cond={}
    for e in ("left","right"):
        vals=ed["sup_hist"][e]; cond=False
        if len(vals)>=3:
            cur=vals[-3:]
            base=vals[max(0,len(vals)-23):len(vals)-3]
            if max(cur)<0.65 and cur[-1]<0.50 and len(base)>=5:
                import numpy as _np
                if float(_np.median(base))>=0.75 and float(_np.median(base)-_np.median(cur))>=0.15: cond=True
        trend_cond[e]=cond
        if cond: ed["trend_latch"][e]=True
        if ed["trend_latch"][e] and sups[e]>=0.75: ed["trend_latch"][e]=False
    trig_edges=[e for e in ("left","right") if (sups[e]<0.35 or ed["weak_latch"][e]) or (trend_cond[e] or ed["trend_latch"][e])]
    # history current placeholder
    ed["edge_hist"][idx]={"missing_best":None}
    keys=sorted(ed["edge_hist"].keys())
    for k in keys:
        if k<idx-4: ed["edge_hist"].pop(k,None)
    if not trig_edges: return False,None,None,{"trigger":False,"weak_edge":None,"trend_cond":trend_cond,"weak_latch":dict(ed["weak_latch"]),"trend_latch":dict(ed["trend_latch"])}
    weak=min(trig_edges,key=lambda e:sups[e])
    info={"trigger":True,"weak_edge":weak,"trig_edges":trig_edges,"weak_now":{e:bool(sups[e]<0.35) for e in sups},"weak_latch":dict(ed["weak_latch"]),"trend_latch":dict(ed["trend_latch"]),"trend_cond":trend_cond}
    # local candidate generation
    blur,gx,gy,mag=et.gradient_maps(g); tau=float(np.percentile(mag,75))
    obs={}; n_rel=0
    for e in ("top","right","bottom","left"):
        if e==weak: continue
        cl=EL.candidate_edge_lines(pose,K,e,gx,gy,mag,tau,p_e,window=8.0,n_samples=32,max_per_sample=3,min_inliers=8)
        best=cl["lines"][0] if cl["lines"] else None
        if best is not None and best["coverage"]>=0.25:
            obs[e]={"line":best["line"],"n":best["support_n"],"coverage":best["coverage"],"continuity":best["continuity"]}; n_rel+=1
    p3,info3=EL.optimize_pose(pose,K,obs) if n_rel>=2 else (None,{"success":False})
    p3_ok=p3 is not None and bool(info3.get("success"))
    info["n_reliable"]=n_rel; info["p3_ok"]=p3_ok
    mb=None; p4=None; info4=None; hm=None; cand_pose=None; cand_corners=None; p3_corners=None
    if p3_ok:
        p3_corners=np.asarray(C.pose_corners(p3,K),float)
        clm=EL.candidate_edge_lines(p3,K,weak,gx,gy,mag,tau,p_e,window=20.0,n_samples=32,max_per_sample=3,min_inliers=8)
        valid=[c for c in clm["lines"] if c["coverage"]>=0.25 and c["continuity"]>=0.15]
        mb=valid[0] if valid else None
        ed["edge_hist"][idx]={"missing_best":mb}
        if mb is not None:
            obs4=dict(obs); obs4[weak]={"line":mb["line"],"n":mb["support_n"],"coverage":mb["coverage"],"continuity":mb["continuity"]}
            p4,info4=EL.optimize_pose(p3,K,obs4)
            if p4 is not None and bool(info4.get("success")):
                c4=np.asarray(C.pose_corners(p4,K),float)
                active_c=np.asarray(corners,float)
                area4=abs(float(cv2.contourArea(c4.astype(np.float32)))); area0=max(1.0,abs(float(cv2.contourArea(active_c.astype(np.float32)))))
                if 0.35<area4/area0<2.5 and np.all(np.isfinite(c4)):
                    cand_pose=p4; cand_corners=c4
    # history for temporal uses prior frames
    hist={k:v for k,v in ed["edge_hist"].items() if k>=idx-2 and k<idx}
    hist[idx]={"missing_best":mb}
    # evaluate gates
    if cand_pose is None:
        info["accepted"]=False; info["reason"]="no_candidate"; row["edge_gate"]=info; return False,None,None,info
    mp=E3.MSG(); rawA=E3.LL.raw_features_maps(pose,K,g,gx,gy,mag,tau,p_e); s4A=E3.LL.eval_s4(np.asarray(corners,float),rawA,mp)
    rawC=E3.LL.raw_features_maps(cand_pose,K,g,gx,gy,mag,tau,p_e); s4C=E3.LL.eval_s4(cand_corners,rawC,mp)
    eA=E3.evidence_score(s4A); eC=E3.evidence_score(s4C)
    hm=E3.holdout_line_metrics(cand_pose,K,weak,mb["line"],p_e,g,gx,gy,mag,tau)
    pw,pwi=E3.peak_whitelist(mb,hm)
    hold_ok=bool(hm.get("support_frac") is not None and hm["support_frac"]>=0.25 and (hm.get("holdout_frac") is None or hm["holdout_frac"]>=0.20))
    base_evid=bool(eC-eA>=0.5-1e-9); evid_ok=bool(base_evid and (s4C.get("decision")!="contradict" or pw))
    active_c=np.asarray(corners,float); dCorner=float(np.mean(np.linalg.norm(cand_corners-active_c,axis=1)))
    dActP3=float(np.mean(np.linalg.norm(p3_corners-active_c,axis=1)))
    dP3P4=float(np.mean(np.linalg.norm(cand_corners-p3_corners,axis=1)))
    amp_ok=bool(True if dCorner<=20.0 else (dActP3>19.0 and dP3P4<=10.0))
    p0=active_c[0] if weak=="left" else active_c[1]; p1=active_c[3] if weak=="left" else active_c[2]; midpoint=0.5*(p0+p1)
    tbase,td=E3.temporal_check(hist,idx,mb["line"],weak,midpoint); temp_ok=bool(tbase or pw)
    geom_ok=bool(n_rel>=2)
    # E1: block dual-only evidence gain unless extra holdout/line evidence is strong
    rmap={"support":2,"unknown":1,"contradict":0}
    def _sc(s4,mod): return rmap.get((s4.get("statuses") or {}).get(mod),"unknown")
    d_dual=_sc(s4C,"dual")-_sc(s4A,"dual")
    d_frame=_sc(s4C,"frame")-_sc(s4A,"frame")
    d_rim=_sc(s4C,"rim")-_sc(s4A,"rim")
    dual_only=bool(d_dual>0 and d_frame<=0 and d_rim<=0)
    extra_ok=bool((hm.get("support_frac") is not None and hm.get("support_frac")>=0.50 and
                   (hm.get("holdout_frac") is not None and hm.get("holdout_frac")>=0.75) and
                   mb.get("coverage") is not None and mb.get("coverage")>=0.65 and
                   mb.get("continuity") is not None and mb.get("continuity")>=0.40))
    dual_guard_ok=bool((not dual_only) or extra_ok)
    evid_ok=bool(evid_ok and ((not DUAL_ONLY_GUARD) or dual_guard_ok))
    geom_peak_ok=bool((dActP3>=12.0) or (mb.get("mean_score") is not None and mb.get("mean_score")>=2.0))
    evid_ok=bool(evid_ok and ((not GEOM_PEAK_GUARD) or geom_peak_ok))
    accept=bool(evid_ok and hold_ok and amp_ok and temp_ok and geom_ok)
    info.update({"active_s4":{"decision":s4A["decision"],"statuses":s4A["statuses"],"score":eA},
                 "cand_s4":{"decision":s4C["decision"],"statuses":s4C["statuses"],"score":eC},
                 "holdout":{"support_frac":hm.get("support_frac"),"holdout_frac":hm.get("holdout_frac")},
                 "peak_whitelist":pw,"evidence_gate":evid_ok,"holdout_gate":hold_ok,"amplitude_gate":amp_ok,
                 "temporal_gate":temp_ok,"geometry_gate":geom_ok,"dCorner":dCorner,"dActP3":dActP3,"dP3P4":dP3P4,
                 "dual_only":bool(dual_only),"extra_evidence_ok":bool(extra_ok),"dual_guard_ok":bool(dual_guard_ok),
                 "geom_peak_ok":bool(geom_peak_ok),
                 "missing_best":{"coverage":mb.get("coverage"),"continuity":mb.get("continuity"),"mean_score":mb.get("mean_score"),"line":mb.get("line"),"polarity":mb.get("polarity")},
                 "midpoint":midpoint.tolist(),"accepted":accept,"candidate_corners":cand_corners.tolist(),
                 "candidate_pose":[[float(x) for x in np.asarray(cand_pose[0]).reshape(-1)],[float(x) for x in np.asarray(cand_pose[1]).reshape(-1)]]})
    info["accepted_before_disable"]=bool(accept)
    if idx in EDGE_DISABLE:
        accept=False; info["counterfactual_edge_disabled"]=True
    info["accepted"]=bool(accept)
    row["edge_gate"]=info
    return accept,cand_pose,cand_corners,info

def compact_row(r):
    return {"frame":int(r.get("frame_index")),"corners":r.get("corners"),"pose":r.get("pose"),
            "publish_decision":r.get("publish_decision"),"publish_label":r.get("publish_label"),"publish_core_label":r.get("publish_core_label"),
            "publish_confidence":r.get("publish_confidence"),"depth_state":r.get("depth_state"),"support":r.get("support"),"rms":r.get("rms"),
            "old_box":r.get("old_box"),"tentative":r.get("tentative"),"visual_reliable":r.get("visual_reliable")}
def base_step(seg, idx, st, g, dep, K, p_e, stamps, reloc_meta=None):
    pose=st["pose"]; prev_corners=st.get("corners"); prev_gray=st.get("prev_gray"); low=int(st.get("low",0)); last_area=st.get("last_area")
    motion_stats=None; pred_reliable=False; pred_source="none"; pred_reason=""; used_fallback=False; pnp_rms_pred=None
    if idx==0 or prev_gray is None:
        pred_reliable=True; pred_source="seed_identity"; pred_reason="start_anchor"; pose_use=pose; window=M.NARROW_WINDOW
    else:
        poly_prev=C.pose_corners(pose,K) if prev_corners is None else np.asarray(prev_corners,float)
        Hstep,mst=M.estimate_step_homography(prev_gray,g,poly_prev); motion_stats=mst
        if Hstep is not None and mst.get("reliable"):
            pc=M.warp_pts(Hstep,poly_prev); rms_p,rvp,tvp=et.pnp(pc,K); pnp_rms_pred=float(rms_p)
            if np.isfinite(rms_p) and rms_p<=M.PNP_MAX_RMS_PX and tvp[2]>0:
                pose_use=(np.asarray(rvp,float).reshape(3),np.asarray(tvp,float).reshape(3)); pred_reliable=True; pred_source="motion_homography"; pred_reason="ok"; window=M.NARROW_WINDOW
            else:
                used_fallback=True; pred_reason="pnp_rms_too_large"; pose_use=pose; window=M.ORIGINAL_WINDOW
        else:
            used_fallback=True; pred_reason=mst.get("reason","motion_failed"); pose_use=pose; window=M.ORIGINAL_WINDOW
    r=et.track_once(g,pose_use,K,p_e,window,c=C.C_SCALE)
    ok=bool(r.get("ok")); support=float(r.get("support",0.0)); rms=float(r.get("rms",0.0)) if ok else 0.0
    if ok:
        pose=(np.asarray(r["pose"][0],float).reshape(3),np.asarray(r["pose"][1],float).reshape(3)); corners=C.pose_corners(pose,K)
    else:
        corners=(np.asarray(prev_corners,float) if prev_corners is not None else C.pose_corners(pose,K))
    corners=np.asarray(corners,float); low=low+1 if support<t16.SUPPORT_THR else 0
    dep_feat=SD.depth_spatial_evidence(corners,pose,dep,K)
    pred_info={"source":pred_source,"reason":pred_reason,"fallback":used_fallback,"stats":motion_stats,"pnp_rms":pnp_rms_pred}
    row,area=RR.build_row(idx,stamps,r,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,pred_reliable,window,reloc_meta=reloc_meta)
    eg_ok,eg_pose,eg_corners,eg_info=edge_gate_apply(seg,idx,pose,corners,row,K,p_e,g,st)
    if eg_ok:
        pose=eg_pose; corners=np.asarray(eg_corners,float); dep_feat=SD.depth_spatial_evidence(corners,pose,dep,K)
        row,area=RR.build_row(idx,stamps,r,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,pred_reliable,window,reloc_meta=reloc_meta)
        row["edge_gate"]=eg_info
    newst={"pose":pose,"corners":corners,"prev_gray":g,"low":int(low),"last_area":area,"runs":dict(st.get("runs",{"visual":0,"motion":0,"side":0,"global":0})),"kf_entries":st["kf_entries"],"edge":st.get("edge",init_edge_state())}
    return row,newst,r,{"ok":ok,"support":support,"rms":rms,"low":low,"dep_feat":dep_feat,"area":area,"pred_reliable":pred_reliable,"window":window,"pred_info":pred_info}
def stab(rs):
    if not rs: return {"n":0,"visual_reliable_frac":0.0,"trusted_frac":0.0,"ok_frac":0.0,"max_jump_px":0.0}
    vis=float(np.mean([1 if r.get("visual_reliable") else 0 for r in rs])); tr=float(np.mean([1 if r.get("publish_confidence")=="TRUSTED" else 0 for r in rs])); okf=float(np.mean([1 if r.get("ok") else 0 for r in rs]))
    jumps=[float(np.mean(np.linalg.norm(np.asarray(b["corners"],float)-np.asarray(a["corners"],float),axis=1))) for a,b in zip(rs[:-1],rs[1:])]
    return {"n":len(rs),"visual_reliable_frac":vis,"trusted_frac":tr,"ok_frac":okf,"max_jump_px":float(max(jumps)) if jumps else 0.0}
def confirm_eval(seg,f,D,cand_rows,old_rows,gray,K,p_e,sift,bf,base_kf,cache_match,cache_s4):
    tlist=[t for t in range(f+1,min(D+1,len(gray))) if t in cand_rows and t in old_rows]
    co=[cand_rows[t] for t in tlist]; oo=[old_rows[t] for t in tlist]
    if not tlist: return {"confirmed":False,"reason":"no_frames"}
    so=stab(oo); sc=stab(co); ro=[];rc=[];supo=[];supc=[];cono=[];conc=[];eval_n=0
    for t,row_o,row_c in zip(tlist,oo,co):
        if (seg,t) in cache_match: kf,mt=cache_match[(seg,t)]
        else:
            prior=[k for k in base_kf if int(k['frame'])<t]
            if not prior: cache_match[(seg,t)]=(None,None); kf,mt=None,None
            else:
                kf=max(prior,key=lambda k:int(k['frame'])); g2=np.asarray(gray[t]); mt=LL.match_kf_mem(kf,g2,K,sift,bf); cache_match[(seg,t)]=(kf,mt)
        if mt is None: continue
        g2=np.asarray(gray[t]); blur,gx,gy,mag=et.gradient_maps(g2); tau=float(np.percentile(mag,75))
        def s4_of(row):
            key=(int(t),tuple(np.round(np.asarray(row['corners'],float).reshape(-1),1)))
            if key in cache_s4: return cache_s4[key]
            pose=(np.asarray(row['pose'][0],float).reshape(3),np.asarray(row['pose'][1],float).reshape(3))
            raw=LL.raw_features_maps(pose,K,g2,gx,gy,mag,tau,p_e); s4=LL.eval_s4(np.asarray(row['corners'],float),raw,mt); cache_s4[key]=s4; return s4
        s4o=s4_of(row_o); s4c=s4_of(row_c); eval_n+=1
        rk={"support":2,"unknown":1,"contradict":0}
        ro.append(rk[s4o["decision"]]); rc.append(rk[s4c["decision"]])
        supo.append(sum(1 for v in s4o["statuses"].values() if v=="support")); supc.append(sum(1 for v in s4c["statuses"].values() if v=="support"))
        cono.append(sum(1 for v in s4o["statuses"].values() if v=="contradict")); conc.append(sum(1 for v in s4c["statuses"].values() if v=="contradict"))
    mean_ro=float(np.mean(ro)) if ro else 0.0; mean_rc=float(np.mean(rc)) if rc else 0.0
    cf_o=float(np.mean([1 if x>0 else 0 for x in cono])) if cono else 0.0; cf_c=float(np.mean([1 if x>0 else 0 for x in conc])) if conc else 0.0
    conds={"visual_ok":bool(sc['visual_reliable_frac']>=0.9),"trusted_ok":bool(sc['trusted_frac']>=0.9),"rank_ok":bool(mean_rc>=mean_ro-0.05),"contradict_ok":bool(cf_c<=cf_o),"jump_ok":bool(sc['max_jump_px']<=20.0)}
    return {"confirmed":bool(eval_n>0 and all(conds.values())),"conditions":conds,"n_frames":len(tlist),"eval_n":eval_n,
            "old_stability":so,"cand_stability":sc,"old_mean_rank":mean_ro,"cand_mean_rank":mean_rc,"old_contradict_frac":cf_o,"cand_contradict_frac":cf_c}
def process_frame(seg,idx,state,g,dep,K,p_e,stamps,global_pool,sift,bf,suppressed=False):
    pose=state["pose"]; prev_corners=state.get("corners"); prev_gray=state.get("prev_gray"); low=int(state.get("low",0)); last_area=state.get("last_area")
    runs=state.get("runs",{"visual":0,"motion":0,"side":0,"global":0}); kf_entries=state["kf_entries"]
    snapshot=clone_state(state)  # before this frame
    # base track
    motion_stats=None; pred_reliable=False; pred_source="none"; pred_reason=""; used_fallback=False; pnp_rms_pred=None
    if idx==0 or prev_gray is None:
        pred_reliable=True; pred_source="seed_identity"; pred_reason="start_anchor"; pose_use=pose; window=M.NARROW_WINDOW
    else:
        poly_prev=C.pose_corners(pose,K) if prev_corners is None else np.asarray(prev_corners,float)
        Hstep,mst=M.estimate_step_homography(prev_gray,g,poly_prev); motion_stats=mst
        if Hstep is not None and mst.get("reliable"):
            pc=M.warp_pts(Hstep,poly_prev); rms_p,rvp,tvp=et.pnp(pc,K); pnp_rms_pred=float(rms_p)
            if np.isfinite(rms_p) and rms_p<=M.PNP_MAX_RMS_PX and tvp[2]>0:
                pose_use=(np.asarray(rvp,float).reshape(3),np.asarray(tvp,float).reshape(3)); pred_reliable=True; pred_source="motion_homography"; pred_reason="ok"; window=M.NARROW_WINDOW
            else:
                used_fallback=True; pred_reason="pnp_rms_too_large"; pose_use=pose; window=M.ORIGINAL_WINDOW
        else:
            used_fallback=True; pred_reason=mst.get("reason","motion_failed"); pose_use=pose; window=M.ORIGINAL_WINDOW
    r=et.track_once(g,pose_use,K,p_e,window,c=C.C_SCALE)
    ok=bool(r.get("ok")); support=float(r.get("support",0.0)); rms=float(r.get("rms",0.0)) if ok else 0.0
    if ok:
        pose=(np.asarray(r["pose"][0],float).reshape(3),np.asarray(r["pose"][1],float).reshape(3)); corners=C.pose_corners(pose,K)
    else:
        corners=(np.asarray(prev_corners,float) if prev_corners is not None else C.pose_corners(pose,K))
    corners=np.asarray(corners,float); low=low+1 if support<t16.SUPPORT_THR else 0
    dep_feat=SD.depth_spatial_evidence(corners,pose,dep,K)
    pred_info={"source":pred_source,"reason":pred_reason,"fallback":used_fallback,"stats":motion_stats,"pnp_rms":pnp_rms_pred}
    row,area=RR.build_row(idx,stamps,r,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,pred_reliable,window)
    eg_ok,eg_pose,eg_corners,eg_info=edge_gate_apply(seg,idx,pose,corners,row,K,p_e,g,state)
    if eg_ok:
        pose=eg_pose; corners=np.asarray(eg_corners,float); dep_feat=SD.depth_spatial_evidence(corners,pose,dep,K)
        row,area=RR.build_row(idx,stamps,r,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,pred_reliable,window)
        row["edge_gate"]=eg_info
    # triggers
    vis_fail=not bool(row.get("visual_reliable",False)); mot_low=PL.prediction_quality_low(row); edges=row.get("edges") or {}
    side_weak=bool((edges.get("left",{}).get("support",1.0)<0.15) or (edges.get("right",{}).get("support",1.0)<0.15))
    is_global=dep_feat.get("depth_state")=="GLOBAL_OCCLUSION"
    run_vis=runs.get("visual",0)+1 if vis_fail else 0; run_motion=runs.get("motion",0)+1 if mot_low else 0; run_side=runs.get("side",0)+1 if side_weak else 0; run_global=runs.get("global",0)+1 if is_global else 0
    trigs={"visual_fail":run_vis>=PL.TRIGGER_N,"motion_quality":run_motion>=PL.TRIGGER_N,"side_weak":run_side>=PL.TRIGGER_N,"persistent_global":run_global>=PL.TRIGGER_N}
    trigger_condition=any(trigs.values()); periodic=bool(idx>0 and idx%15==0); check_needed=trigger_condition or periodic
    reloc_meta={"reloc_attempt":False,"reloc_success":False,"reloc_source":None,"reloc_rejected":False,"reloc_divergence_px":None,"reloc_fail_reason":None,
                "periodic_check":bool(periodic),"trigger_condition":bool(trigger_condition),"trigger_flags":trigs,
                "trigger_runs":{"visual":int(run_vis),"motion":int(run_motion),"side":int(run_side),"global":int(run_global)},
                "current_s4":None,"candidate_s4":None,"keyframe_match":None,"reloc_keyframe_updated":False,"rollback_suppressed":False}
    accepted_event=None; cur_kf_entries=kf_entries
    if check_needed:
        kp2,des2=sift.detectAndCompute(g,None); prior=[k for k in cur_kf_entries if int(k["frame"])<int(idx)]
        recent=max(prior,key=lambda k:int(k["frame"])) if prior else None
        match={"usable":False,"reason":"no_prior_keyframe","keyframe_frame":None} if recent is None else LL.match_kf_mem(recent,g,K,sift,bf,kp2,des2)
        match_pub={k:match.get(k) for k in ["usable","reason","keyframe_frame","n_good","n_inliers","inlier_ratio","quadrants","span_frac_x","span_frac_y","holdout_n","holdout_rms_px","reproj_pose_vs_H_px","area_ratio"]}
        blur,gx,gy,mag=et.gradient_maps(g); tau_cur=float(np.percentile(mag,75))
        raw_cur=LL.raw_features_maps(pose,K,g,gx,gy,mag,tau_cur,p_e); s4_cur=LL.eval_s4(corners,raw_cur,match)
        reloc_meta["keyframe_match"]=match_pub; reloc_meta["current_s4"]=s4_cur
        attempted_now=False; adopted=False; chosen_source=None; chosen_pose=None; chosen_corners=None; chosen_r=None; chosen_s4=None; chosen_div=None
        if match.get("usable") and match.get("pose") is not None:
            kf_pose=(np.asarray(match["pose"][0],float).reshape(3),np.asarray(match["pose"][1],float).reshape(3)); kf_corners=np.asarray(match["corners"],float)
            div=float(np.mean(np.linalg.norm(kf_corners-corners,axis=1))); raw_k=LL.raw_features_maps(kf_pose,K,g,gx,gy,mag,tau_cur,p_e); s4_k=LL.eval_s4(kf_corners,raw_k,match)
            reloc_meta["candidate_s4"]=s4_k; reloc_meta["reloc_divergence_px"]=div
            if RR.more_reliable(s4_k,s4_cur) and div>RR.MIN_CORRECTION_DIVERGENCE_PX:
                attempted_now=True; rr=et.track_once(g,kf_pose,K,p_e,PL.RELOC_WINDOW,c=C.C_SCALE)
                if rr.get("ok"):
                    p_new=(np.asarray(rr["pose"][0],float).reshape(3),np.asarray(rr["pose"][1],float).reshape(3)); c_new=C.pose_corners(p_new,K)
                    raw_ref=LL.raw_features_maps(p_new,K,g,gx,gy,mag,tau_cur,p_e); s4_ref=LL.eval_s4(c_new,raw_ref,match); div_ref=float(np.mean(np.linalg.norm(c_new-corners,axis=1)))
                    if RR.more_reliable(s4_ref,s4_cur) and div_ref>RR.MIN_CORRECTION_DIVERGENCE_PX:
                        adopted=True; chosen_source="keyframe"; chosen_pose=p_new; chosen_corners=c_new; chosen_r=rr; chosen_s4=s4_ref; chosen_div=div_ref
        if (not adopted) and trigger_condition and global_pool:
            cand_pool=global_pool.get(int(idx),[])
            if cand_pool:
                attempted_now=True; rr=PL.relocalize_from_global(int(idx),g,dep,K,p_e,corners,cand_pool)
                if rr.get("success"):
                    p_new=rr["pose"]; c_new=np.asarray(rr["corners"],float); raw_new=LL.raw_features_maps(p_new,K,g,gx,gy,mag,tau_cur,p_e); s4_new=LL.eval_s4(c_new,raw_new,match); div_new=float(np.mean(np.linalg.norm(c_new-corners,axis=1)))
                    reloc_meta["candidate_s4"]=s4_new; reloc_meta["reloc_divergence_px"]=div_new
                    if RR.more_reliable(s4_new,s4_cur) and div_new>RR.MIN_CORRECTION_DIVERGENCE_PX:
                        adopted=True; chosen_source="global"; chosen_pose=p_new; chosen_corners=c_new; chosen_r=rr["track_result"]; chosen_s4=s4_new; chosen_div=div_new
        n30_block=bool(int(idx) in N30_DISABLE)
        if suppressed or n30_block:
            # block adoption at suppressed/disabled event frame; record
            if suppressed:
                reloc_meta["rollback_suppressed"]=True; reloc_meta["reloc_fail_reason"]="rollback_suppressed_event"
            if n30_block:
                reloc_meta["n30_disabled_counterfactual"]=True; reloc_meta["reloc_fail_reason"]="counterfactual_n30_disabled"
            if attempted_now:
                reloc_meta["reloc_attempt"]=True; reloc_meta["reloc_rejected"]=True
            adopted=False
        else:
            if attempted_now: reloc_meta["reloc_attempt"]=True
            if adopted:
                reloc_meta.update({"reloc_success":True,"reloc_source":chosen_source,"candidate_s4":chosen_s4,"reloc_divergence_px":chosen_div})
                pose=chosen_pose; corners=np.asarray(chosen_corners,float); r_use=chosen_r; ok=bool(r_use.get("ok")); support=float(r_use.get("support",0.0)); rms=float(r_use.get("rms",0.0)) if ok else 0.0
                low=low+1 if support<t16.SUPPORT_THR else 0
                dep_feat=SD.depth_spatial_evidence(corners,pose,dep,K)
                row,area=RR.build_row(idx,stamps,r_use,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,True,PL.RELOC_WINDOW)
                run_vis=run_motion=run_side=run_global=0; trigs={k:False for k in trigs}; trigger_condition=False
                if chosen_s4 and chosen_s4.get("decision")=="support":
                    if not any(int(k["frame"])==int(idx) for k in cur_kf_entries):
                        nk=LL.make_keyframe(g,corners,pose,K,seg,idx,"auto_trusted",sift)
                        if len(nk["kp_xy"])>=8:
                            nk.pop("gray",None); cur_kf_entries.append(nk); reloc_meta["reloc_keyframe_updated"]=True
                accepted_event={"frame":int(idx),"source":chosen_source,"chosen_s4":chosen_s4,"current_s4":s4_cur,"div":chosen_div,"kf_frame":(match.get("keyframe_frame") if match.get("usable") else None),"snapshot":snapshot,
                                "old_branch":None,"trigger_flags":trigs}
            elif attempted_now:
                reloc_meta["reloc_rejected"]=True; reloc_meta["reloc_fail_reason"]="validation_not_more_reliable_or_divergence_le_8px"
    # finalize row/state
    row["reloc_meta"]=reloc_meta; row["check_needed"]=bool(check_needed)
    newstate={"pose":pose,"corners":corners,"prev_gray":g,"low":int(low),"last_area":area,"runs":{"visual":run_vis,"motion":run_motion,"side":run_side,"global":run_global},"kf_entries":cur_kf_entries,"edge":state.get("edge",init_edge_state())}
    return row,newstate,accepted_event,{"snapshot":snapshot}
def run_task(seg,variant):
    t_all=time.time(); cv2.setNumThreads(1)
    gray=np.load(f"{C.CACHE}/{seg}_gray.npy",mmap_mode="r"); depth=np.load(f"{C.CACHE}/{seg}_depth.npy",mmap_mode="r")
    nframes=int(gray.shape[0]); _lim=int(os.environ.get("RB_LIMIT","0"))
    if _lim>0: nframes=min(nframes,_lim)
    stamps=[{"text":str(i)} for i in range(nframes)]
    K=LD.seg_K(seg); seed_c,_=LD.seed_corners(seg); _,rv,tv=et.pnp(seed_c,K); seed_pose=(np.asarray(rv,float).reshape(3),np.asarray(tv,float).reshape(3))
    p_e,tau=et.polarity_from_seed(np.asarray(gray[0]),K,seed_pose); p_e=[int(x) for x in p_e]
    sift=cv2.SIFT_create(**LSIFT); bf=cv2.BFMatcher(cv2.NORM_L2)
    kf_entries=RR.load_kf_entries(seg,seed_c,seed_pose,np.asarray(gray[0]),K,sift)
    base_kf=list(kf_entries)
    global_pool=RR.load_global_pool(seg) if seg in ["B","C"] else {}
    state={"pose":seed_pose,"corners":np.asarray(seed_c,float),"prev_gray":None,"low":0,"last_area":None,"runs":{"visual":0,"motion":0,"side":0,"global":0},"kf_entries":kf_entries,"edge":init_edge_state()}
    rows=[]; pending=[]; pending_log=[]; rollback_log=[]; events_final=[]; suppressed=set(); cache_match={}; cache_s4={}
    idx=0; replay_count=0
    while idx < nframes:
        g=np.asarray(gray[idx]); dep=np.asarray(depth[idx])
        row,newstate,acc,meta2=process_frame(seg,idx,state,g,dep,K,p_e,stamps,global_pool,sift,bf,suppressed=(idx in suppressed))
        rows.append(row); state=newstate
        if acc is not None:
            evf=acc["frame"]; snap=acc["snapshot"]; print(f"[{variant} {seg}] ACCEPT f={evf} src={acc['source']} div={acc['div']} s4={(acc['chosen_s4'] or {}).get('decision')}",flush=True)
            # old branch step at event frame f from snapshot (base-only, candidate rejected)
            old_st=clone_state(snap); old_st["kf_entries"]=list(snap["kf_entries"])
            old_row_f,old_st,_oldr_f,_oinfo=base_step(seg,evf,old_st,g,dep,K,p_e,stamps)
            # candidate rows at f is active row (accepted)
            pend={"f":evf,"deadline":min(nframes-1,evf+N_CONFIRM),"snapshot":snap,"old_state":old_st,"old_rows":{evf:old_row_f},
                  "cand_rows":{evf:row},"screen":acc["source"],"kf_frame":acc.get("kf_frame"),"chosen_s4":acc.get("chosen_s4"),"current_s4":acc.get("current_s4"),"div":acc.get("div")}
            pending.append(pend); events_final.append({k:v for k,v in acc.items() if k!="snapshot"})
        # advance old branches for all pending on current idx (except newly created already stepped at f)
        for p in pending:
            f=p["f"]; D=p["deadline"]
            if idx==f: continue
            if f<idx<=D:
                oldrow,oldst,_,_=base_step(seg,idx,p["old_state"],g,dep,K,p_e,stamps)
                p["old_state"]=oldst; p["old_rows"][idx]=oldrow
            if f<=idx<=D:
                # store candidate active row at idx if row corresponds to active path (rows[-1] frame idx)
                p["cand_rows"][idx]=row
        # evaluate due deadlines
        due=[p for p in pending if p["deadline"]==idx]
        roll=False
        for p in sorted(due,key=lambda z:z["f"]):
            f=p["f"]; D=p["deadline"]
            conf=confirm_eval(seg,f,D,p["cand_rows"],p["old_rows"],gray,K,p_e,sift,bf,base_kf,cache_match,cache_s4)
            # provisional commitment rows f..D = active rows at deadline (may have been overwritten? we have cand_rows, and final rows list f..D? rows currently include active path rows through idx)
            prov_rows=[compact_row(rows[t]) for t in range(f,D+1) if t<len(rows)]
            rec={"event_frame":int(f),"deadline":int(D),"screen":p["screen"],"kf_frame":p["kf_frame"],"chosen_s4":(p.get("chosen_s4") or {}).get("decision"),
                 "confirmation":conf,"action":None,"provisional_window_rows":prov_rows,"auto_kf_removed":[],"replay_frames":0}
            print(f"[{variant} {seg}] REVIEW f={f} D={D} confirmed={conf.get('confirmed')} conds={conf.get('conditions')}",flush=True)
            if conf.get("confirmed"):
                rec["action"]="keep_confirmed"; pending_log.append(rec)
            else:
                # rollback
                if variant=="keyframe_only":
                    removed=[int(k["frame"]) for k in state["kf_entries"] if k.get("kind")=="auto_trusted" and int(k["frame"])>=f and not any(int(q["frame"])==int(k["frame"]) for q in p["snapshot"]["kf_entries"])]
                    # remove auto entries >=f not in snapshot
                    snapkeys={(int(q["frame"]),q.get("kind")) for q in p["snapshot"]["kf_entries"]}
                    state["kf_entries"]=[k for k in state["kf_entries"] if not (k.get("kind")=="auto_trusted" and int(k["frame"])>=f and (int(k["frame"]),k.get("kind")) not in snapkeys)]
                    # also newer auto entries maybe; update base_kf? base_kf manual unchanged
                    rec["action"]="rollback_keyframe_only"; rec["auto_kf_removed"]=removed; pending_log.append(rec); rollback_log.append(rec)
                    # remove pending events >=f? keep? nested events; drop those >=f
                    pending=[q for q in pending if not (q is p)]
                else:
                    # full active rollback + replay
                    rec["action"]="rollback_active_replay"
                    rec["auto_kf_removed"]=[int(k["frame"]) for k in state["kf_entries"] if k.get("kind")=="auto_trusted" and int(k["frame"])>=f and not any(int(q["frame"])==int(k["frame"]) for q in p["snapshot"]["kf_entries"])]
                    rec["replay_frames"]=D-f+1
                    rec["suppressed_event_frame"]=int(f)
                    # provisional rows already captured; truncate rows & events
                    rows=rows[:f]
                    events_final=[e for e in events_final if e["frame"]<f]
                    pending=[q for q in pending if q["f"]<f]
                    state=clone_state(p["snapshot"]); state["kf_entries"]=list(p["snapshot"]["kf_entries"])
                    suppressed.add(f)
                    pending_log.append(rec); rollback_log.append(rec)
                    idx=f; roll=True; replay_count+=1
                    break
                # keyframe_only: continue with candidate state; remove pending entry handled
        if roll:
            # continue outer while at idx=f (no increment)
            continue
        idx+=1
        if idx%100==0: print(f"[{variant} {seg}] f={idx} pending={len(pending)} rb={len(rollback_log)} elapsed={time.time()-t_all:.1f}s",flush=True)
    summary={"seg":seg,"variant":variant,"n":len(rows),"checks":sum(1 for r in rows if r.get("check_needed")),
             "attempts":sum(1 for r in rows if (r.get("reloc_meta") or {}).get("reloc_attempt")),
             "accepted_final":len(events_final),"events_final":events_final,"pending_log":pending_log,"rollbacks":rollback_log,
             "rollback_count":len(rollback_log),"replay_count":replay_count,
             "kf_update_frames_final":[int(k["frame"]) for k in state["kf_entries"] if k.get("kind")=="auto_trusted"],
             "publish_decision":dict(Counter(r.get("publish_decision") for r in rows)),"publish_label":dict(Counter(r.get("publish_label") for r in rows)),"publish_confidence":dict(Counter(r.get("publish_confidence") for r in rows)),
             "visual_reliable":sum(1 for r in rows if r.get("visual_reliable")),"elapsed_s":float(time.time()-t_all)}
    out={"meta":{"seg":seg,"variant":variant,"seal":"20261213","note":"immediate adopt + N30 review; rollback mechanism shadow; publication rules unchanged","tracker_sha256":C.sha256_file(BASE+"/tools/t9_tracker.py")},"summary":summary,"rows":rows}
    path=f"{OUT}/{variant}_{seg}.json"; json.dump(out,open(path,"w"),indent=1)
    print(f"[{variant} {seg}] done rows={len(rows)} events={len(events_final)} rollbacks={len(rollback_log)} kf_final={summary['kf_update_frames_final']} elapsed={time.time()-t_all:.1f}s -> {path}",flush=True)
    return variant,seg,path
if __name__=="__main__":
    t0=time.time()
    if os.environ.get("E5_SINGLE","0")=="1":
        variant=os.environ.get("E5_VARIANT","E1"); seg=os.environ.get("E5_SEG","B")
        print("single task",variant,seg,"edge_disable",sorted(EDGE_DISABLE),"n30_disable",sorted(N30_DISABLE),"dual_guard",DUAL_ONLY_GUARD,flush=True)
        print(run_task(seg,variant),flush=True)
        raise SystemExit(0)
    tasks=[("active_replay",s) for s in ["A","B","C"]]
    print("rollback tasks",tasks,flush=True)
    with ProcessPoolExecutor(max_workers=min(4,len(tasks))) as ex:
        futs=[ex.submit(run_task,s,v) for v,s in tasks]
        for fut in as_completed(futs):
            try: print("result",fut.result(),flush=True)
            except Exception as e: print("ERROR",repr(e),flush=True); raise
    print("all done",time.time()-t0,flush=True)
