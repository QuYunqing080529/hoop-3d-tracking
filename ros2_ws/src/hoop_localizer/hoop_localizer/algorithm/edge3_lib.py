#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
import json,os,sys,time,math
import numpy as np, cv2
BASE="/mnt/f/bigtask"; OUT=BASE+"/work/G1_BC_edge3"
import c44_common as C
from c44_common import et
import evaluate_rollback as ER, long_drift_lib as LD
import edge_local_lib as EL
import loop_lib as LL
from trigger_analysis import trigger_series, load_rows, sup
MSG=lambda: {"usable":False,"reason":"no_prior_keyframe","keyframe_frame":None}
def line_angle_diff(l1,l2):
    l1=np.asarray(l1,float); l2=np.asarray(l2,float)
    return math.degrees(math.acos(min(1.0,max(-1.0,abs(float(l1[:2]@l2[:2]))))))
def line_val(l,p):
    l=np.asarray(l,float); return float(l[0]*p[0]+l[1]*p[1]+l[2])
def module_score(st): return {"support":2.0,"unknown":1.0,"contradict":0.0}.get(st,1.0)
def evidence_score(s4):
    st=s4.get("statuses",{}); return float(module_score(st.get("frame"))+module_score(st.get("rim"))+0.5*module_score(st.get("dual")))
def holdout_line_metrics(pose,K,edge,line,p_e,g,gx,gy,mag,tau,n_samples=32):
    import edge2_gate_helpers as H
    return H.holdout_line_metrics(pose,K,edge,line,p_e,g,gx,gy,mag,tau,n_samples)
def peak_whitelist(mb,hold):
    if mb is None or hold is None: return False,{"reason":"no_line_or_holdout"}
    ok_cov=mb.get("coverage",0)>=0.70; ok_cont=mb.get("continuity",0)>=0.45; ok_score=mb.get("mean_score",0)>=1.5; ok_hold=hold.get("holdout_frac") is not None and hold.get("holdout_frac")>=0.5
    ok=bool(ok_cov and ok_cont and ok_score and ok_hold)
    return ok,{"coverage":mb.get("coverage"),"continuity":mb.get("continuity"),"mean_score":mb.get("mean_score"),"holdout_frac":hold.get("holdout_frac"),"checks":{"cov":ok_cov,"cont":ok_cont,"score":ok_score,"hold":ok_hold}}
def temporal_check(by,f,current_line,weak,midpoint):
    if current_line is None: return False,{"count":0,"details":[]}
    cur_mb=by.get(f,{}).get("missing_best") or {}; cur_pol=cur_mb.get("polarity"); cnt=1; det=[{"frame":f,"similar":True}]
    for k in [1,2]:
        prev=by.get(f-k,{}).get("missing_best")
        if not prev: det.append({"frame":f-k,"similar":False,"reason":"no_candidate"}); continue
        if prev.get("coverage",0)<0.25 or prev.get("continuity",0)<0.15:
            det.append({"frame":f-k,"similar":False,"reason":"weak_line"}); continue
        if prev.get("polarity")!=cur_pol: det.append({"frame":f-k,"similar":False,"reason":"polarity"}); continue
        ang=line_angle_diff(prev["line"],current_line); doff=abs(line_val(prev["line"],midpoint)-line_val(current_line,midpoint))
        sim=bool(ang<=3.0 and doff<=10.0)
        if sim: cnt+=1
        det.append({"frame":f-k,"similar":sim,"angle_deg":ang,"offset_diff_px":doff})
    return cnt>=2,{"count":cnt,"details":det}
def trend_trigger_series(rows,n=3,abs_thr=0.65,last_thr=0.50,base_min=0.75,base_drop=0.15,hold_blen=20,reset=0.75,edges=("left","right")):
    frames=sorted(rows); cond_edges={e:[] for e in edges}; trig_latch={e:False for e in edges}; acts=[]; prev_any=False; frame_info={}
    for i,f in enumerate(frames):
        cond_e={}; lat_e={}
        for e in edges:
            co=False
            if i>=2:
                cur=[sup(rows[frames[i-k]],e) for k in [2,1,0]]
                if max(cur)<abs_thr and cur[-1]<last_thr:
                    base=[sup(rows[g],e) for g in frames[max(0,i-hold_blen-2):i-2]]
                    if len(base)>=5 and np.median(base)>=base_min and np.median(base)-np.median(cur)>=base_drop: co=True
            cond_e[e]=co
            if co: trig_latch[e]=True
            if trig_latch[e] and sup(rows[f],e)>=reset: trig_latch[e]=False
            lat_e[e]=trig_latch[e]
        anyc=any(cond_e.values()); anylat=any(lat_e.values())
        frame_info[f]={"trend_cond":cond_e,"trend_latch":lat_e,"gate_edge":{e:bool(cond_e[e] or lat_e[e]) for e in edges},"active":any(cond_e.values()) or anylat}
        if anyc and not prev_any: acts.append({"frame":f,"edges":[e for e in edges if cond_e[e]]})
        prev_any=anyc
    return frame_info,acts
