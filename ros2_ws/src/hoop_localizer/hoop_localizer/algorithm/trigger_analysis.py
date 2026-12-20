#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
import json,os,sys,time
import numpy as np
BASE="/mnt/f/bigtask"; OUT=BASE+"/work/G1_BC_edge2"
import evaluate_rollback as ER
def load_rows(seg):
    if seg=="A":
        rows=json.load(open(BASE+"/work/G1_c44_motion/ab_motion_A.json"))["rows"]
    else:
        rows=json.load(open(f"{BASE}/work/G1_BC_reloc_rollback/rollback_active_replay_{seg}.json"))["rows"]
    return {int(r["frame_index"]):r for r in rows}
def sup(r,e):
    ed=r.get("edges") or {}
    try: return float(ed[e]["support"])
    except Exception: return 1.0
def trigger_series(rows,threshold,n=3,edges=("left","right")):
    frames=sorted(rows); runs={e:0 for e in edges}; latched={e:False for e in edges}; out={}; activations=[]
    prev_active=False
    for f in frames:
        r=rows[f]; weak={}; act={}
        for e in edges:
            s=sup(r,e); w=s<threshold; weak[e]=w
            runs[e]=runs[e]+1 if w else 0
            if runs[e]>=n: latched[e]=True
            if latched[e] and s>=0.50: latched[e]=False
            act[e]=bool(w or latched[e])
        trig_cond=any(latched.values())
        out[f]={"weak":weak,"gate_active":act,"active":latched,"cond":trig_cond,"runs":dict(runs),"latched":dict(latched)}
        if trig_cond and not prev_active:
            activations.append({"frame":f,"active_edges":[e for e in edges if latched[e]],"weak_edges":[e for e in edges if weak[e]]})
        prev_active=trig_cond
    return out,activations
def main():
    res={}
    for seg in ["A","B","C"]:
        rows=load_rows(seg); gold=ER.load_gold(seg) if seg in ["B","C"] else {}
        cur_series,cur_act=trigger_series(rows,0.15,3,("left","right"))
        lr_series,lr_act=trigger_series(rows,0.35,3,("left","right"))
        all_series,all_act=trigger_series(rows,0.35,3,("top","right","bottom","left"))
        goldinfo={}
        if seg in ["B","C"]:
            for f,g in gold.items():
                if f in rows:
                    goldinfo[int(f)]=float(ER.row_err(rows[f],g)["corner_mean_px"])
        res[seg]={"n_frames":len(rows),
            "current_015_activations":cur_act,"current_015_trigger_frames":sum(1 for f in cur_series if cur_series[f]["cond"]),
            "new_lr_035_activations":lr_act,"new_lr_035_trigger_frames":sum(1 for f in lr_series if lr_series[f]["cond"]),
            "new_all_035_activations":all_act,"new_all_035_trigger_frames":sum(1 for f in all_series if all_series[f]["cond"]),
            "events_pairwise":[]}
        def first_run3(edge,thr,w0,w1):
            run=0
            for ff in range(w0,w1+1):
                if ff not in rows: continue
                if sup(rows[ff],edge)<thr: run+=1
                else: run=0
                if run>=3: return ff
            return None
        for seg_,windows in [("B",[(240,295),(402,520)]),("C",[(120,175)])]:
            if seg!=seg_: continue
            for w0,w1 in windows:
                gp=[f for f in sorted(goldinfo) if w0<=f<=w1 and goldinfo[f]>5]
                first_gold=gp[0] if gp else None
                for edge in ["left","right","top","bottom"]:
                    raw=next((f for f in range(w0,w1+1) if f in rows and sup(rows[f],edge)<0.35),None)
                    run3=first_run3(edge,0.35,w0,w1)
                    act=(next((a["frame"] for a in lr_act if w0<=a["frame"]<=w1 and edge in a["active_edges"]),None) if edge in ("left","right") else None)
                    act_all=next((a["frame"] for a in all_act if w0<=a["frame"]<=w1 and edge in a["active_edges"]),None)
                    res[seg]["events_pairwise"].append({"window":[w0,w1],"edge":edge,"first_below_035":raw,"first_run3_edge":run3,"first_activation_lr":act,"first_activation_all":act_all,"first_gold_gt5":first_gold,"gold_err":None if first_gold is None else goldinfo[first_gold],"lead_run3":None if (run3 is None or first_gold is None) else first_gold-run3,"lead_lr":None if (act is None or first_gold is None) else first_gold-act,"lead_all":None if (act_all is None or first_gold is None) else first_gold-act_all})
        if seg=="B":
            res[seg]["f295"]={"support":{e:sup(rows[295],e) for e in ["top","right","bottom","left"]},"lr_trigger_active":lr_series.get(295),"all_trigger_active":all_series.get(295)}
    windows={"A":[],"B":[(240,295),(400,520)],"C":[(120,175)]}
    for seg in ["A","B","C"]:
        acts=res[seg]["new_lr_035_activations"]
        inw=[]; outw=[]
        for a in acts:
            f=a["frame"]
            if any(w0-5<=f<=w1 for w0,w1 in windows[seg]): inw.append(a)
            else: outw.append(a)
        res[seg]["new_lr_035_in_drift_windows"]=inw
        res[seg]["new_lr_035_outside_drift_windows"]=outw
        res[seg]["A_false_activations" if seg=="A" else "outside_window_activations_n"]=len(outw)
    json.dump(res,open(OUT+"/trigger_analysis.json","w"),indent=1)
    for seg in ["A","B","C"]:
        x=res[seg]; print("\nSEG",seg,"frames",x["n_frames"])
        print(" current015 act",len(x["current_015_activations"]),"trigFrames",x["current_015_trigger_frames"])
        print(" newLR035 act",len(x["new_lr_035_activations"]),"trigFrames",x["new_lr_035_trigger_frames"],"inWin",len(x["new_lr_035_in_drift_windows"]),"outWin",len(x["new_lr_035_outside_drift_windows"]))
        print(" newALL035 act",len(x["new_all_035_activations"]),"trigFrames",x["new_all_035_trigger_frames"])
        for e in x["events_pairwise"]: print("  ",e)
        if "f295" in x: print(" f295",x["f295"])
if __name__=="__main__": main()
