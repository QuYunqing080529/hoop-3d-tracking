#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
"""G1-BC-reloc: unified active relocalization variants R1-R4 on A/B/C.

R0 is the frozen previous-version baseline saved under baseline_manifest.json.
R1 = anomaly trigger only; R2/R3/R4 = anomaly + periodic checks every 30/15/10.
"""
import json, os, sys, time, math
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
BASE="/mnt/f/bigtask"; HERE=BASE+"/work/G1_BC_reloc"
import cv2, numpy as np
import loop_lib as LL
import long_drift_lib as LD
import pipeline_lib as PL
import state_decouple_lib as SD
import c44_common as C
from c44_common import et, t16
import motion_narrow_lib as M

SEGS=["A","B","C"]
VARIANTS=["R1","R2","R3","R4"]
INTERVAL={"R1":None,"R2":30,"R3":15,"R4":10}
MIN_CORRECTION_DIVERGENCE_PX=8.0
LSIFT=dict(nfeatures=1200,contrastThreshold=0.01,edgeThreshold=12)

def more_reliable(cand,curr):
    rank={"contradict":0,"unknown":1,"support":2}
    if cand is None: return False
    cd,rd=cand["decision"],curr["decision"]
    if cd=="contradict": return False
    if rank[cd]>rank[rd]: return True
    if rank[cd]==rank[rd] and cd!="contradict":
        cs=cand["statuses"]; rs=curr["statuses"]
        c_sup=sum(1 for x in cs.values() if x=="support"); r_sup=sum(1 for x in rs.values() if x=="support")
        c_con=sum(1 for x in cs.values() if x=="contradict"); r_con=sum(1 for x in rs.values() if x=="contradict")
        if c_sup>r_sup: return True
        if c_sup==r_sup and c_con<r_con: return True
    return False

def load_kf_entries(seg, seed_corners, seed_pose, gray0, K, sift):
    idx=json.load(open(BASE+"/work/G1_long_drift_K/keyframes/index.json"))
    entries=[]
    # initial reference from seed clicks (same frozen initial)
    init=LL.make_keyframe(np.asarray(gray0),seed_corners,seed_pose,K,seg,0,"initial_seed",sift)
    entries.append(init)
    for e in idx["library"][seg]["entries"]:
        if int(e["frame"])==0: continue
        if e.get("kind")!="manual_verified": continue
        feat=np.load(e["features_path"])
        entries.append({"seg":seg,"frame":int(e["frame"]),"kind":"manual_verified",
                        "corners":e["corners"],"pose":e["pose"],
                        "kp_xy":feat["kp_xy"].astype(np.float32),
                        "kp_board_xy":feat["kp_board_xy"].astype(np.float32),
                        "descriptors":feat["descriptors"].astype(np.float32)})
    return entries

def load_global_pool(seg):
    if seg=="C":
        d=json.load(open(BASE+"/work/G1_c_next/c287_raw_candidates.json"))
        out={}
        for fr in d["frames"]:
            fi=int(fr.get("frame",fr.get("frame_index")))
            out[fi]=fr.get("global",[])
        return out
    if seg=="B":
        d=json.load(open(BASE+"/work/G1_b_restart/b_global_pool_merged.json"))
        fr=d.get("frames",{})
        return {int(k):v for k,v in fr.items()}
    return {}

def old_status(ok,support,low,xout,area_jump,ev):
    st,rs=t16.ST_MEASURED,t16.R_NONE
    if not ok: st,rs=t16.ST_INVALID,t16.R_NO_BOARD
    elif low>=2: st,rs=t16.ST_INVALID,t16.R_NO_BOARD
    elif xout or area_jump: st,rs=t16.ST_INVALID,t16.R_DEG
    if ev==3: st,rs=t16.ST_INVALID,t16.R_OCCLUDED
    return int(st),int(rs)

def build_row(idx,stamps,r,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,pred_reliable,window,reloc_meta=None):
    o40=t16.out40(corners)
    x_out=bool(np.any(corners[:,0]<0) or np.any(corners[:,0]>t16.W_IMG-1) or np.any(corners[:,1]<0) or np.any(corners[:,1]>t16.H_IMG-1))
    area=abs(float(cv2.contourArea(corners.astype(np.float32))))
    area_jump=bool(last_area is not None and last_area>1.0 and abs(area-last_area)/last_area>0.50)
    ev=int(dep_feat["depth_evidence"]); dz=float(dep_feat["depth_dz"])
    status,reason=old_status(ok,support,low,x_out,area_jump,ev)
    edges=t16.edges_of(r) if ok else {}
    base_row={"frame_index":int(idx),"stamp":stamps[idx]["text"],"ok":bool(ok),"reason_original":r.get("reason",""),
              "support":float(support),"rms":float(rms),"corners":corners.tolist(),
              "pose":[pose[0].reshape(3).tolist(),pose[1].reshape(3).tolist()],
              "edges":edges,"visible_ratio":float(t16.t12.visible_ratio(corners)),
              "depth_evidence":ev,"depth_dz":dz,"depth_valid_ratio":float(dep_feat["valid_ratio"]),
              "depth_nvalid":int(dep_feat["nvalid"]),"status":status,"state_reason":reason,
              "out40":[bool(v) for v in o40],"old_box":not bool(ok),"low_run":int(low),
              "x_out":bool(x_out),"area_jump":bool(area_jump),"area_px":float(area),"window":float(window),
              "prediction_reliable":bool(pred_reliable),"prediction_used":bool(pred_reliable),
              "prediction_source":pred_info.get("source"),"prediction_reason":pred_info.get("reason"),
              "used_fallback":bool(pred_info.get("fallback",False)),"motion_stats":pred_info.get("stats"),
              "pnp_rms_pred":pred_info.get("pnp_rms"),"p_e":[int(x) for x in p_e],
              "iterations":int(r.get("iterations",0)),"accepted":int(r.get("accepted",0)),
              "exit_reason":r.get("exit_reason"),"n_valid":r.get("n_valid"),"rms_rematch":r.get("rms_rematch")}
    pub=PL.publish_v2(base_row,pose,corners,dep_feat,K,prediction_reliable=bool(pred_reliable))
    row=dict(base_row); row.update(pub)
    if reloc_meta: row.update(reloc_meta)
    return row,area

def run_task(seg,variant):
    t_all=time.time(); cv2.setNumThreads(1)
    gray=np.load(f"{C.CACHE}/{seg}_gray.npy",mmap_mode="r")
    depth=np.load(f"{C.CACHE}/{seg}_depth.npy",mmap_mode="r")
    K=LD.seg_K(seg)
    # stamps from meta cache or t12? generate generic strings
    meta=json.load(open(f"{C.CACHE}/{seg}_meta.json"))
    stamps=[{"text":str(i)} for i in range(meta.get("n_frames",len(gray)))]
    # actually nframes from gray shape
    nframes=int(gray.shape[0])
    stamps=[{"text":f"{i}"} for i in range(nframes)]
    seed_c,_=LD.seed_corners(seg)
    _,rv,tv=et.pnp(seed_c,K)
    seed_pose=(np.asarray(rv,float).reshape(3),np.asarray(tv,float).reshape(3))
    p_e,tau=et.polarity_from_seed(np.asarray(gray[0]),K,seed_pose)
    p_e=[int(x) for x in p_e]
    sift=cv2.SIFT_create(**LSIFT)
    bf=cv2.BFMatcher(cv2.NORM_L2)
    kf_entries=load_kf_entries(seg,seed_c,seed_pose,np.asarray(gray[0]),K,sift)
    global_pool=load_global_pool(seg) if seg in ["B","C"] else {}
    interval=INTERVAL[variant]
    pose=seed_pose; corners=np.asarray(seed_c,float); prev_corners=None; low=0; last_area=None
    run_vis=run_motion=run_side=run_global=0
    checks=0; attempts=0; accepted=0; source_counts=Counter(); fail_counts=Counter()
    check_time=0.0; frame_time=0.0; events=[]; kf_update_frames=[]
    rows=[]; prev_gray=None
    for idx in range(nframes):
        t0=time.time(); g=np.asarray(gray[idx]); dep=np.asarray(depth[idx])
        motion_stats=None; pred_reliable=False; pred_source="none"; pred_reason=""; used_fallback=False; pnp_rms_pred=None
        if idx==0 or prev_gray is None:
            pred_reliable=True; pred_source="seed_identity"; pred_reason="start_anchor"
            pose_use=pose; window=M.NARROW_WINDOW
        else:
            poly_prev=C.pose_corners(pose,K) if prev_corners is None else np.asarray(prev_corners,float)
            Hstep,st=M.estimate_step_homography(prev_gray,g,poly_prev)
            motion_stats=st
            if Hstep is not None and st.get("reliable"):
                pc=M.warp_pts(Hstep,poly_prev)
                rms_p,rvp,tvp=et.pnp(pc,K); pnp_rms_pred=float(rms_p)
                if np.isfinite(rms_p) and rms_p<=M.PNP_MAX_RMS_PX and tvp[2]>0:
                    pose_use=(np.asarray(rvp,float).reshape(3),np.asarray(tvp,float).reshape(3))
                    pred_reliable=True; pred_source="motion_homography"; pred_reason="ok"; window=M.NARROW_WINDOW
                else:
                    used_fallback=True; pred_reason="pnp_rms_too_large"; pose_use=pose; window=M.ORIGINAL_WINDOW
            else:
                used_fallback=True; pred_reason=st.get("reason","motion_failed"); pose_use=pose; window=M.ORIGINAL_WINDOW
        r=et.track_once(g,pose_use,K,p_e,window,c=C.C_SCALE)
        ok=bool(r.get("ok")); support=float(r.get("support",0.0)); rms=float(r.get("rms",0.0)) if ok else 0.0
        if ok:
            pose=(np.asarray(r["pose"][0],float).reshape(3),np.asarray(r["pose"][1],float).reshape(3))
            corners=C.pose_corners(pose,K)
        else:
            corners=(np.asarray(prev_corners,float) if prev_corners is not None else C.pose_corners(pose,K))
        corners=np.asarray(corners,float)
        low=low+1 if support<t16.SUPPORT_THR else 0
        dep_feat=SD.depth_spatial_evidence(corners,pose,dep,K)
        pred_info={"source":pred_source,"reason":pred_reason,"fallback":used_fallback,"stats":motion_stats,"pnp_rms":pnp_rms_pred}
        row,area=build_row(idx,stamps,r,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,pred_reliable,window)
        last_area=area
        # triggers (pre-reloc state, same frozen trigger sense as previous version)
        vis_fail=not bool(row.get("visual_reliable",False))
        mot_low=PL.prediction_quality_low(row)
        edges=row.get("edges") or {}
        side_weak=bool((edges.get("left",{}).get("support",1.0)<0.15) or (edges.get("right",{}).get("support",1.0)<0.15))
        is_global=dep_feat.get("depth_state")=="GLOBAL_OCCLUSION"
        run_vis=run_vis+1 if vis_fail else 0
        run_motion=run_motion+1 if mot_low else 0
        run_side=run_side+1 if side_weak else 0
        run_global=run_global+1 if is_global else 0
        trigs={"visual_fail":run_vis>=PL.TRIGGER_N,"motion_quality":run_motion>=PL.TRIGGER_N,
               "side_weak":run_side>=PL.TRIGGER_N,"persistent_global":run_global>=PL.TRIGGER_N}
        trigger_condition=any(trigs.values())
        periodic=bool(interval and idx>0 and idx%interval==0)
        check_needed=trigger_condition or periodic
        reloc_meta={"reloc_attempt":False,"reloc_success":False,"reloc_source":None,"reloc_rejected":False,
                    "reloc_divergence_px":None,"reloc_fail_reason":None,"periodic_check":bool(periodic),
                    "trigger_condition":bool(trigger_condition),"trigger_flags":trigs,
                    "trigger_runs":{"visual":int(run_vis),"motion":int(run_motion),"side":int(run_side),"global":int(run_global)},
                    "current_s4":None,"candidate_s4":None,"keyframe_match":None,"reloc_keyframe_updated":False}
        if check_needed:
            checks+=1; tc0=time.time()
            kp2,des2=sift.detectAndCompute(g,None)
            prior=[k for k in kf_entries if int(k["frame"])<int(idx)]
            recent=max(prior,key=lambda k:int(k["frame"])) if prior else None
            if recent is None:
                match={"usable":False,"reason":"no_prior_keyframe","keyframe_frame":None}
            else:
                match=LL.match_kf_mem(recent,g,K,sift,bf,kp2,des2)
            match_pub={k:match.get(k) for k in ["usable","reason","keyframe_frame","n_good","n_inliers","inlier_ratio","quadrants","span_frac_x","span_frac_y","holdout_n","holdout_rms_px","reproj_pose_vs_H_px","area_ratio"]}
            blur,gx,gy,mag=et.gradient_maps(g); tau_cur=float(np.percentile(mag,75))
            raw_cur=LL.raw_features_maps(pose,K,g,gx,gy,mag,tau_cur,p_e)
            s4_cur=LL.eval_s4(corners,raw_cur,match)
            reloc_meta["keyframe_match"]=match_pub; reloc_meta["current_s4"]=s4_cur
            attempted_now=False; adopted=False; chosen_source=None; chosen_pose=None; chosen_corners=None; chosen_r=None; chosen_s4=None; chosen_div=None; chosen_kf_s4=None
            if match.get("usable") and match.get("pose") is not None:
                kf_pose=(np.asarray(match["pose"][0],float).reshape(3),np.asarray(match["pose"][1],float).reshape(3))
                kf_corners=np.asarray(match["corners"],float)
                div=float(np.mean(np.linalg.norm(kf_corners-corners,axis=1)))
                raw_k=LL.raw_features_maps(kf_pose,K,g,gx,gy,mag,tau_cur,p_e)
                s4_k=LL.eval_s4(kf_corners,raw_k,match)
                reloc_meta["candidate_s4"]=s4_k; reloc_meta["reloc_divergence_px"]=div
                if more_reliable(s4_k,s4_cur) and div>MIN_CORRECTION_DIVERGENCE_PX:
                    attempted_now=True
                    rr=et.track_once(g,kf_pose,K,p_e,PL.RELOC_WINDOW,c=C.C_SCALE)
                    if rr.get("ok"):
                        p_new=(np.asarray(rr["pose"][0],float).reshape(3),np.asarray(rr["pose"][1],float).reshape(3))
                        c_new=C.pose_corners(p_new,K)
                        raw_ref=LL.raw_features_maps(p_new,K,g,gx,gy,mag,tau_cur,p_e)
                        s4_ref=LL.eval_s4(c_new,raw_ref,match)
                        div_ref=float(np.mean(np.linalg.norm(c_new-corners,axis=1)))
                        if more_reliable(s4_ref,s4_cur) and div_ref>MIN_CORRECTION_DIVERGENCE_PX:
                            adopted=True; chosen_source="keyframe"; chosen_pose=p_new; chosen_corners=c_new; chosen_r=rr; chosen_s4=s4_ref; chosen_div=div_ref
                        else:
                            fail_counts["keyframe_refine_not_better"]+=1
                    else:
                        fail_counts["keyframe_refine_failed"]+=1
            # severe lost lock global fallback when keyframe not accepted and trigger active
            if (not adopted) and trigger_condition and global_pool:
                cand_pool=global_pool.get(int(idx),[])
                if cand_pool:
                    attempted_now=True
                    rr=PL.relocalize_from_global(int(idx),g,dep,K,p_e,corners,cand_pool)
                    if rr.get("success"):
                        p_new=rr["pose"]; c_new=np.asarray(rr["corners"],float)
                        raw_new=LL.raw_features_maps(p_new,K,g,gx,gy,mag,tau_cur,p_e)
                        s4_new=LL.eval_s4(c_new,raw_new,match)
                        div_new=float(np.mean(np.linalg.norm(c_new-corners,axis=1)))
                        reloc_meta["candidate_s4"]=s4_new; reloc_meta["reloc_divergence_px"]=div_new
                        if more_reliable(s4_new,s4_cur) and div_new>MIN_CORRECTION_DIVERGENCE_PX:
                            adopted=True; chosen_source="global"; chosen_pose=p_new; chosen_corners=c_new; chosen_r=rr["track_result"]; chosen_s4=s4_new; chosen_div=div_new
                        else:
                            fail_counts["global_not_better"]+=1
                    else:
                        fail_counts[rr.get("fail_reason") or "global_failed"]+=1
                else:
                    fail_counts["global_no_candidates"]+=1
            if attempted_now:
                attempts+=1; reloc_meta["reloc_attempt"]=True
            if adopted:
                accepted+=1; source_counts[chosen_source]+=1
                pose=chosen_pose; corners=np.asarray(chosen_corners,float)
                r_use=chosen_r; ok=bool(r_use.get("ok")); support=float(r_use.get("support",0.0)); rms=float(r_use.get("rms",0.0)) if ok else 0.0
                low=low+1 if support<t16.SUPPORT_THR else 0
                # recompute row on adopted pose/corners and result
                dep_feat=SD.depth_spatial_evidence(corners,pose,dep,K)
                row,area=build_row(idx,stamps,r_use,pose,corners,ok,support,rms,low,last_area,pred_info,dep,dep_feat,K,p_e,True,PL.RELOC_WINDOW)
                last_area=area
                reloc_meta.update({"reloc_success":True,"reloc_source":chosen_source,"candidate_s4":chosen_s4,
                                   "reloc_divergence_px":chosen_div})
                # after correction, reset trigger run counters; optional auto keyframe update if S4 support
                run_vis=run_motion=run_side=run_global=0; trigs={k:False for k in trigs}; trigger_condition=False
                if chosen_s4 and chosen_s4.get("decision")=="support":
                    if not any(int(k["frame"])==int(idx) for k in kf_entries):
                        nk=LL.make_keyframe(g,corners,pose,K,seg,idx,"auto_trusted",sift)
                        if len(nk["kp_xy"])>=8:
                            nk.pop("gray",None)
                            kf_entries.append(nk); kf_update_frames.append(int(idx)); reloc_meta["reloc_keyframe_updated"]=True
                events.append({"frame":int(idx),"source":chosen_source,"attempt_kind":"trigger" if trigger_condition else "periodic",
                               "old_pose":[pose[0].tolist(),pose[1].tolist()],
                               "candidate_s4":chosen_s4,"current_s4":s4_cur,"divergence_px":chosen_div,
                               "trigger_flags":trigs})
            elif attempted_now:
                reloc_meta["reloc_rejected"]=True
                reloc_meta["reloc_fail_reason"]=("validation_not_more_reliable_or_divergence_le_8px")
            check_time+=time.time()-tc0
        # record output row with reloc metadata and state
        row["reloc_meta"]=reloc_meta
        row["check_needed"]=bool(check_needed)
        rows.append(row)
        prev_gray=g; prev_corners=corners
        frame_time+=time.time()-t0
        if idx%100==0:
            print(f"[{variant} {seg}] f={idx} checks={checks} attempts={attempts} acc={accepted} elapsed={time.time()-t_all:.1f}s",flush=True)
    summary={"seg":seg,"variant":variant,"n":len(rows),"interval":interval,
             "checks":checks,"attempts":attempts,"accepted":accepted,"source_counts":dict(source_counts),
             "fail_counts":dict(fail_counts),"events":events,"kf_update_frames":kf_update_frames,
             "publish_decision":dict(Counter(r.get("publish_decision") for r in rows)),
             "publish_core_label":dict(Counter(r.get("publish_core_label") for r in rows)),
             "publish_label":dict(Counter(r.get("publish_label") for r in rows)),
             "publish_confidence":dict(Counter(r.get("publish_confidence") for r in rows)),
             "visual_reliable":sum(1 for r in rows if r.get("visual_reliable")),
             "elapsed_s":float(time.time()-t_all),"frame_time_sum_s":float(frame_time),
             "check_time_sum_s":float(check_time),
             "mean_frame_ms":float(1000*frame_time/max(1,len(rows))),
             "mean_check_ms":float(1000*check_time/max(1,checks)) if checks else None,
             "extra_check_ms_per_frame":float(1000*check_time/max(1,len(rows)))}
    out={"meta":{"seg":seg,"variant":variant,"seal":"20261213","frozen_rules":"frozen_rules_R.md",
                 "tracker_sha256":C.sha256_file(BASE+"/tools/t9_tracker.py"),
                 "min_correction_divergence_px":MIN_CORRECTION_DIVERGENCE_PX,
                 "scheduler":INTERVAL},
         "summary":summary,"rows":rows}
    path=f"{HERE}/R{variant[-1]}_{seg}.json"
    json.dump(out,open(path,"w"),indent=1)
    print(f"[{variant} {seg}] done rows={len(rows)} checks={checks} attempts={attempts} acc={accepted} elapsed={time.time()-t_all:.1f}s -> {path}",flush=True)
    return path

def main():
    t0=time.time(); tasks=[(v,s) for v in VARIANTS for s in SEGS]
    print("R tasks",tasks,flush=True)
    with ProcessPoolExecutor(max_workers=min(8,len(tasks))) as ex:
        futs=[ex.submit(run_task,s,v) for v,s in tasks]
        for fut in as_completed(futs):
            print("result",fut.result(),flush=True)
    print(f"all R done elapsed={time.time()-t0:.1f}s",flush=True)

if __name__=="__main__": main()
