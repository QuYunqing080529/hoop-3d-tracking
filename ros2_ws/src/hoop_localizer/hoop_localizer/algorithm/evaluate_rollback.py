#!/usr/bin/env python3
import os as _os, sys as _sys
_ALGO = _os.path.dirname(_os.path.abspath(__file__))
if _ALGO not in _sys.path: _sys.path.insert(0, _ALGO)
import json, os, sys, math
from collections import Counter
import numpy as np
BASE="/mnt/f/bigtask"; OUT=BASE+"/work/G1_BC_reloc_rollback"
import long_drift_lib as LD
import c44_common as C
from c44_common import et
def fmt(v,nd=2): return "NA" if v is None else f"{v:.{nd}f}"
def load_gold(seg):
    g=LD.load_gold(seg); K=LD.seg_K(seg); out={}
    for f,it in g.items():
        hc=np.asarray(it.get("exact_human_corners",it["corners"]),float)
        rms,rv,tv=et.pnp(hc,K); pose=(np.asarray(rv,float).reshape(3),np.asarray(tv,float).reshape(3))
        out[f]={"corners":np.asarray(it["corners"],float),"hoop":C.hoop_center(pose)}
    return out
def row_err(row,goldf):
    if row is None or goldf is None: return None
    c=np.asarray(row["corners"],float); ce=float(np.mean(np.linalg.norm(c-goldf["corners"],axis=1))); cm=float(np.max(np.linalg.norm(c-goldf["corners"],axis=1)))
    p=row.get("pose"); hm=None
    if p is not None:
        pose=(np.asarray(p[0],float).reshape(3),np.asarray(p[1],float).reshape(3)); hm=float(np.linalg.norm(C.hoop_center(pose)-goldf["hoop"])*1000.0)
    return {"corner_mean_px":ce,"corner_max_px":cm,"hoop_mm":hm}
def summarize(rows,gold):
    by={int(r["frame_index"]):r for r in rows}; es=[]
    for f in sorted(gold):
        if f not in by: continue
        r=by[f]; er=row_err(r,gold[f]); er.update({"frame":f,"publish_decision":r.get("publish_decision"),"publish_label":r.get("publish_label"),"publish_confidence":r.get("publish_confidence"),"old_box":bool(r.get("old_box")),"tentative":bool(r.get("tentative")),"depth_state":r.get("depth_state")})
        es.append(er)
    cs=np.array([x["corner_mean_px"] for x in es]); hs=np.array([x["hoop_mm"] for x in es if x["hoop_mm"] is not None])
    measured=[x for x in es if x["publish_decision"]=="MEASURED"]; inval=[x for x in es if x["publish_decision"]!="MEASURED"]
    corr5=[x for x in measured if x["corner_mean_px"]<=5]; wrong5=[x for x in measured if x["corner_mean_px"]>5]; fr5=[x for x in inval if x["corner_mean_px"]<=5]
    corr50=[x for x in measured if x["hoop_mm"] is not None and x["hoop_mm"]<=50]; wrong50=[x for x in measured if x["hoop_mm"] is not None and x["hoop_mm"]>50]; fr50=[x for x in inval if x["hoop_mm"] is not None and x["hoop_mm"]<=50]
    jumps=[float(np.mean(np.linalg.norm(np.asarray(b["corners"],float)-np.asarray(a["corners"],float),axis=1))) for a,b in zip(rows[:-1],rows[1:])]
    j=np.array(jumps) if jumps else np.array([0.0])
    return {"n_frames":len(rows),"gold_n":len(es),"corner_mean":float(np.mean(cs)) if len(cs) else None,"corner_median":float(np.median(cs)) if len(cs) else None,"corner_p90":float(np.percentile(cs,90)) if len(cs) else None,
            "pass5":int(sum(1 for x in es if x["corner_mean_px"]<=5)),"pass5_measured":len(corr5),"pass50":int(sum(1 for x in es if x["hoop_mm"] is not None and x["hoop_mm"]<=50)),"pass50_measured":len(corr50),
            "hoop_median":float(np.median(hs)) if len(hs) else None,"hoop_p90":float(np.percentile(hs,90)) if len(hs) else None,
            "correct_publish5":len(corr5),"wrong_publish5":len(wrong5),"false_reject5":len(fr5),"correct_publish50":len(corr50),"wrong_publish50":len(wrong50),"false_reject50":len(fr50),
            "publish_decision":dict(Counter(r.get("publish_decision") for r in rows)),"publish_label":dict(Counter(r.get("publish_label") for r in rows)),"publish_confidence":dict(Counter(r.get("publish_confidence") for r in rows)),
            "old_box":sum(1 for r in rows if r.get("old_box")),"tentative":sum(1 for r in rows if r.get("tentative")),"invalid":sum(1 for r in rows if r.get("publish_decision")!="MEASURED"),
            "jump_median":float(np.median(j)),"jump_p90":float(np.percentile(j,90)),"jump_max":float(j.max()),"jump_gt20":int((j>20).sum()),"jump_gt50":int((j>50).sum())},es,by
def compare(base_rows,var_rows,gold):
    sb,eb,bb=summarize(base_rows,gold); sv,ev,bv=summarize(var_rows,gold)
    be={x["frame"]:x for x in eb}; ve={x["frame"]:x for x in ev}; frames=sorted(set(be)&set(ve))
    resc5=[]; lost5=[]; resc50=[]; lost50=[]; wrong_new=[]; wrong_rem=[]; changes=[]
    for f in frames:
        a=be[f]; b=ve[f]
        if a["corner_mean_px"]>5 and b["corner_mean_px"]<=5: resc5.append(f)
        if a["corner_mean_px"]<=5 and b["corner_mean_px"]>5: lost5.append(f)
        if a["hoop_mm"] is not None and b["hoop_mm"] is not None:
            if a["hoop_mm"]>50 and b["hoop_mm"]<=50: resc50.append(f)
            if a["hoop_mm"]<=50 and b["hoop_mm"]>50: lost50.append(f)
        wa=(a["publish_decision"]=="MEASURED" and a["corner_mean_px"]>5); wb=(b["publish_decision"]=="MEASURED" and b["corner_mean_px"]>5)
        if wb and not wa: wrong_new.append(f)
        if wa and not wb: wrong_rem.append(f)
    for a,b in zip(base_rows,var_rows):
        if int(a["frame_index"])==int(b["frame_index"]):
            d=float(np.mean(np.linalg.norm(np.asarray(a["corners"],float)-np.asarray(b["corners"],float),axis=1)))
            if d>0.1: changes.append((int(a["frame_index"]),d))
    return {"base":sb,"var":sv,"rescue5":resc5,"lost5":lost5,"rescue50":resc50,"lost50":lost50,"wrong_publish_new":wrong_new,"wrong_publish_removed":wrong_rem,"changed_gt0.1_frames":len(changes),"max_corner_diff":max([x[1] for x in changes],default=0.0)}
def event_effect(seg,rec,gold,final_by,r3_by):
    f=int(rec["event_frame"]); D=int(rec["deadline"])
    def compact_errors(rows):
        out=[]
        for r in rows:
            fr=int(r.get("frame", r.get("frame_index"))); g=gold.get(fr)
            if not g: continue
            er=row_err(r,g); er.update({"frame":fr,"publish_decision":r.get("publish_decision"),"publish_label":r.get("publish_label"),"publish_confidence":r.get("publish_confidence"),"depth_state":r.get("depth_state"),"old_box":r.get("old_box"),"tentative":r.get("tentative")})
            out.append(er)
        return out
    prov_rows=rec.get("provisional_window_rows",[])
    prov_es=compact_errors(prov_rows)
    final_window=[final_by[t] for t in range(f,min(D+1,len(final_by))) if t in final_by]
    final_win_es=compact_errors(final_window)
    post_hi=min(max(final_by)+1,D+61) if final_by else D+61
    post_rows=[final_by[t] for t in range(D+1,min(post_hi,max(final_by)+1)) if t in final_by and t in gold]
    post_es=compact_errors(post_rows)
    r3_post_es=compact_errors([r3_by[t] for t in range(D+1,min(post_hi,max(r3_by)+1)) if t in r3_by and t in gold])
    # provisional wrong publish within window
    prov_wrong=[x for x in prov_es if x["publish_decision"]=="MEASURED" and x["corner_mean_px"]>5]
    prov_trust_wrong=[x for x in prov_wrong if x["publish_confidence"]=="TRUSTED"]
    prov = {
        "provisional_window_gold": prov_es,
        "provisional_wrong_publish_frames": [x["frame"] for x in prov_wrong],
        "provisional_trusted_wrong_frames": [x["frame"] for x in prov_trust_wrong],
        "final_window_gold": final_win_es,
        "post_window_final_gold": post_es,
        "post_window_r3_gold": r3_post_es,
    }
    return prov
def episode_rows(seg,rows_variant,rows_r3,gold,event_frames):
    # merge [f,f+30]
    fs=sorted(set(int(f) for f in event_frames)); eps=[]; cur=[]
    for f in fs:
        if not cur or f-cur[-1]<=30: cur.append(f)
        else: eps.append(cur); cur=[f]
    if cur: eps.append(cur)
    bv={r["frame_index"]:r for r in rows_variant}; br={r["frame_index"]:r for r in rows_r3}
    out=[]
    for i,fsx in enumerate(eps):
        lo=min(fsx); hi=min(max(bv)+1,max(fsx)+30+1)
        golds=[g for g in sorted(gold) if lo<=g<=hi and g in bv and g in br]
        rows=[]
        for g in golds:
            ev=row_err(bv[g],gold[g]); er=row_err(br[g],gold[g])
            rows.append({"frame":g,"final_err":ev["corner_mean_px"],"r3_err":er["corner_mean_px"],"diff":ev["corner_mean_px"]-er["corner_mean_px"]})
        diffs=[r["diff"] for r in rows]; rec={"episode":f"{seg}_{i+1}_{lo}_{max(fsx)}","event_frames":fsx,"rows":rows}
        if diffs:
            ds=np.array(diffs); imax=int(np.argmax(ds)); imin=int(np.argmin(ds)); wf=rows[imax]["frame"]
            worsened=[r["frame"] for r in rows if r["diff"]>0.1]; improved=[r["frame"] for r in rows if r["diff"]<-0.1]
            recovery=next((r["frame"] for r in rows if r["frame"]>wf and r["diff"]<=0.1),None)
            longest=curc=0
            for r in rows:
                if r["diff"]>0.1: curc+=1; longest=max(longest,curc)
                else: curc=0
            rec.update({"n":len(rows),"mean_diff":float(np.mean(ds)),"max_worsening":float(ds[imax]),"max_worsening_frame":wf,"max_improvement":float(ds[imin]),"max_improvement_frame":rows[imin]["frame"],"worsened_frames":worsened,"improved_frames":improved,"worsened_span":max(worsened)-min(worsened) if worsened else 0,"longest_consecutive_worsened":longest,"recovery_frame_after_max_worsening":recovery,"rescue5":[r["frame"] for r in rows if r["r3_err"]>5 and r["final_err"]<=5],"worsen5":[r["frame"] for r in rows if r["r3_err"]<=5 and r["final_err"]>5]})
        out.append(rec)
    return out
def main():
    gold={s:load_gold(s) for s in ["B","C"]}; R3={s:json.load(open(BASE+f"/work/G1_BC_reloc/R3_{s}.json")) for s in ["B","C"]}
    variants=["active_replay","keyframe_only"]
    out={"variants":{},"events":{},"episodes":{}}
    for v in variants:
        out["variants"][v]={}; out["events"][v]={}; out["episodes"][v]={}
        for s in ["B","C"]:
            p=f"{OUT}/rollback_{v}_{s}.json"
            if not os.path.isfile(p): continue
            d=json.load(open(p)); rows=d["rows"]; summ=d["summary"]
            cmp=compare(R3[s]["rows"],rows,gold[s])
            out["variants"][v][s]={"comparison_R3":cmp,"summary":summ}
            # event effects
            evs=[]
            final_by={int(r["frame_index"]):r for r in rows}; r3_by={int(r["frame_index"]):r for r in R3[s]["rows"]}
            for rec in summ.get("pending_log",[]):
                rec["event_effect"]=event_effect(s,rec,gold[s],final_by,r3_by)
                # recovery after rollback deadline: first subsequent gold <=5px for final trajectory
                D=int(rec.get("deadline",0)); rec["recovery_after_deadline"]=None
                if D and final_by:
                    for g in sorted(gold[s]):
                        if g>D and g in final_by:
                            er=row_err(final_by[g],gold[s][g])["corner_mean_px"]
                            if er<=5.0:
                                rec["recovery_after_deadline"]={"gold_frame":int(g),"frames_after_deadline":int(g-D),"err_px":float(er)}; break
                evs.append(rec)
            out["events"][v][s]=evs
            # episode grouping over event frames + R3 accepted events + rollback frames
            frames=set(int(x["event_frame"]) for x in evs)|set(int(e["frame"]) for e in summ.get("events_final",[]))
            out["episodes"][v][s]=episode_rows(s,rows,R3[s]["rows"],gold[s],frames)
    # targeted B/C frame summaries for report
    targeted={}
    for v in variants:
        targeted[v]={}
        for s in ["B","C"]:
            p=f"{OUT}/rollback_{v}_{s}.json"
            if not os.path.isfile(p): continue
            d=json.load(open(p)); by={int(r["frame_index"]):r for r in d["rows"]}; r3by={int(r["frame_index"]):r for r in R3[s]["rows"]}
            if s=="B":
                frames=[229,294,447,449,451,490,502,507,520]
            else:
                frames=[143,150,159,222,230,240,260,272,280,285]
            arr=[]
            for f in frames:
                if f in gold[s] and f in by and f in r3by:
                    ev=row_err(by[f],gold[s][f])["corner_mean_px"]; er=row_err(r3by[f],gold[s][f])["corner_mean_px"]
                    arr.append({"frame":f,"r3_err":er,"final_err":ev,"diff":ev-er,"final_label":by[f].get("publish_label"),"r3_label":r3by[f].get("publish_label")})
            targeted[v][s]=arr
    out["targeted_frames"]=targeted
    json.dump(out,open(OUT+"/rollback_eval.json","w"),indent=1,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else float(o) if isinstance(o,np.floating) else str(o))
    print("wrote rollback_eval.json")
    for v in variants:
        for s in out["variants"].get(v,{}):
            cmp=out["variants"][v][s]["comparison_R3"]; sm=out["variants"][v][s]["summary"]
            print(v,s,"base",cmp["base"]["pass5"],cmp["base"]["pass50"],cmp["base"]["wrong_publish5"],"var",cmp["var"]["pass5"],cmp["var"]["pass50"],cmp["var"]["wrong_publish5"],"rb",sm.get("rollback_count"),"events",[(e["frame"],e["source"]) for e in sm.get("events_final",[])],"kf",sm.get("kf_update_frames_final"),"resc",cmp["rescue5"],"lost",cmp["lost5"])
if __name__=="__main__": main()
