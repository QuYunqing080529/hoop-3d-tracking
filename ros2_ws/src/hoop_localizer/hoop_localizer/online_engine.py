"""True online E1G+OPT3 engine (incremental, N30 confirmation + active replay).

This module runs the frozen E1G rules on images/depth frames as they arrive.
It is used by the ROS 2 online node; nothing here reads frozen result rows.
Reference data (manual_verified keyframe features and global candidate pools)
are loaded from the packaged datasets/reference directory.
"""
import copy
import json
import os
import sys
from collections import Counter, deque

import cv2
import numpy as np

_ALGO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "algorithm")
if _ALGO not in sys.path:
    sys.path.insert(0, _ALGO)

import et_fast3 as et_fast  # noqa: E402
import c44_common as C  # noqa: E402
from c44_common import et  # noqa: E402
import loop_lib as LL  # noqa: E402
import run_edge6 as E  # noqa: E402


class FrameStore:
    """Bounded gray/depth frame store implementing the list-like gray access used by E1G."""
    def __init__(self, nframes):
        self.nframes = int(nframes)
        self.frames = {}

    def __len__(self):
        return self.nframes

    def put(self, idx, gray, depth, stamp_info):
        self.frames[int(idx)] = (gray, depth, stamp_info)

    def has(self, idx):
        return int(idx) in self.frames

    def get(self, idx):
        return self.frames[int(idx)]

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self.frames[i][0] for i in range(*idx.indices(self.nframes))]
        return self.frames[int(idx)][0]

    def drop_before(self, idx):
        old = [k for k in self.frames if k < int(idx)]
        for k in old:
            self.frames.pop(k, None)


class OnlineE1GEngine:
    """Incremental E1G (E1 + R_geom_peak) + OPT3 engine.

    feed_frame(idx, gray, depth, stamp_info) consumes one frame and publishes
    all trajectory rows that are final after the N=30 confirmation horizon.
    final row callback signature: on_final_row(row_dict, stamp_info_dict)
    """
    def __init__(self, segment, dataset_dir, reference_root, expected_frames=None,
                 on_final_row=None, log=None):
        self.seg = str(segment).upper()
        self.dataset_dir = dataset_dir
        self.reference_root = reference_root
        self.log = log or (lambda *a, **k: None)
        self.on_final_row = on_final_row or (lambda row, stamp: None)

        # Instantiate OPT3 vectorization/caches exactly as frozen rt3 delivery.
        et_fast.install3(use_grad=True, use_level2=True)
        # Frozen E1G flags (same as rt3/edge6 E1G baseline)
        E.DUAL_ONLY_GUARD = True
        E.GEOM_PEAK_GUARD = True
        E.EDGE_DISABLE = set()
        E.N30_DISABLE = set()
        E.N_CONFIRM = 30
        E.LSIFT = dict(nfeatures=1200, contrastThreshold=0.01, edgeThreshold=12)
        cv2.setNumThreads(1)

        dj = json.load(open(os.path.join(dataset_dir, "dataset.json")))
        self.nframes = int(expected_frames) if expected_frames else int(dj.get("frames"))
        binfo = json.load(open(os.path.join(dataset_dir, "baginfo.json")))
        self.K = et.K_from(binfo)
        clicks_path = os.path.join(dataset_dir, "clicks.json")
        dj_clicks = dj.get("clicks")
        if dj_clicks and os.path.isfile(dj_clicks):
            # packaged installs always point to their own share copy
            clicks_path = os.path.join(dataset_dir, os.path.basename(dj_clicks)) if os.path.isfile(os.path.join(dataset_dir, os.path.basename(dj_clicks))) else clicks_path
        self.seed_c = np.asarray(et.human_corners(clicks_path), np.float64)
        _rms, rv, tv = et.pnp(self.seed_c, self.K)
        self.seed_pose = (np.asarray(rv, float).reshape(3), np.asarray(tv, float).reshape(3))
        self.perf = et.polarity_from_seed

        self.sift = cv2.SIFT_create(**E.LSIFT)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.global_pool = self._load_global_pool()
        self.manual_kf = self._load_manual_keyframes()
        self.base_kf = None

        self.frames = FrameStore(self.nframes)
        self.stamps = [{"text": str(i)} for i in range(self.nframes)]
        self.ros_stamps = [None] * self.nframes

        self.state = None
        self.rows = []
        self.pending = []
        self.pending_log = []
        self.rollback_log = []
        self.events_final = []
        self.suppressed = set()
        self.cache_match = {}
        self.cache_s4 = {}
        self.replay_count = 0
        self.idx = 0
        self.published_upto = -1
        self.done = False
        self.max_fed = -1
        self._initialized = False

    def _load_manual_keyframes(self):
        entries = []
        idx_path = os.path.join(self.reference_root, "keyframes", "index.json")
        if not os.path.isfile(idx_path):
            return entries
        idx = json.load(open(idx_path))
        if self.seg not in idx.get("library", {}):
            return entries
        for e in idx["library"][self.seg]["entries"]:
            if int(e["frame"]) == 0:
                continue
            if e.get("kind") != "manual_verified":
                continue
            feat_path = os.path.join(self.reference_root, "features", os.path.basename(e["features_path"]))
            feat = np.load(feat_path)
            entries.append({
                "seg": self.seg, "frame": int(e["frame"]), "kind": "manual_verified",
                "corners": e["corners"], "pose": e["pose"],
                "kp_xy": feat["kp_xy"].astype(np.float32),
                "kp_board_xy": feat["kp_board_xy"].astype(np.float32),
                "descriptors": feat["descriptors"].astype(np.float32),
            })
        return entries

    def _load_global_pool(self):
        if self.seg == "B":
            p = os.path.join(self.reference_root, "global", "b_global_pool_merged.json")
            d = json.load(open(p))
            return {int(k): v for k, v in d.get("frames", {}).items()}
        if self.seg == "C":
            p = os.path.join(self.reference_root, "global", "c287_raw_candidates.json")
            d = json.load(open(p))
            out = {}
            for fr in d["frames"]:
                fi = int(fr.get("frame", fr.get("frame_index")))
                out[fi] = fr.get("global", [])
            return out
        return {}

    def _init_first_frame(self, gray0):
        p_e, _tau = et.polarity_from_seed(np.asarray(gray0), self.K, self.seed_pose)
        self.p_e = [int(x) for x in p_e]
        init = LL.make_keyframe(np.asarray(gray0), self.seed_c, self.seed_pose, self.K,
                                self.seg, 0, "initial_seed", self.sift)
        kf_entries = [init] + list(self.manual_kf)
        self.base_kf = list(kf_entries)
        self.state = {
            "pose": self.seed_pose, "corners": np.asarray(self.seed_c, float), "prev_gray": None,
            "low": 0, "last_area": None,
            "runs": {"visual": 0, "motion": 0, "side": 0, "global": 0},
            "kf_entries": kf_entries, "edge": E.init_edge_state(),
        }
        self._initialized = True

    def feed_frame(self, idx, gray, depth, stamp_info):
        idx = int(idx)
        if idx != self.max_fed + 1:
            raise RuntimeError(f"non-sequential online frame {idx}, expected {self.max_fed+1}")
        gray = np.asarray(gray)
        depth = np.asarray(depth, np.float32)
        if not self._initialized:
            if idx != 0:
                raise RuntimeError("first online frame must be index 0")
            self._init_first_frame(gray)
        self.ros_stamps[idx] = stamp_info
        self.frames.put(idx, gray, depth, stamp_info)
        self.max_fed = idx
        self._advance()

    def _emit_ready(self, force=False):
        if not self.rows:
            return
        if force:
            limit = len(self.rows) - 1
        else:
            # row t is final once no pending accepted event can still overwrite it
            limit = min(len(self.rows) - 1, self.idx - 1 - E.N_CONFIRM)
        while self.published_upto < limit:
            t = self.published_upto + 1
            row = self.rows[t]
            st = self.ros_stamps[t]
            bar = {"sec": int(st[0]), "nanosec": int(st[1]), "text": f"{int(st[0])}.{int(st[1]):09d}"}
            self.on_final_row(row, bar)
            self.published_upto = t

    def _advance(self):
        # Exact port of frozen run_edge6.run_task while loop; only frames already
        # received are processed. Replay reads earlier frames from FrameStore.
        seg = self.seg; K = self.K; p_e = self.p_e; stamps = self.stamps
        global_pool = self.global_pool; sift = self.sift; bf = self.bf
        nframes = self.nframes
        while self.idx < nframes and self.frames.has(self.idx):
            idx = self.idx
            g, dep, _stamp = self.frames.get(idx)
            row, newstate, acc, meta2 = E.process_frame(
                seg, idx, self.state, g, dep, K, p_e, stamps, global_pool, sift, bf,
                suppressed=(idx in self.suppressed))
            self.rows.append(row); self.state = newstate
            if acc is not None:
                evf = acc["frame"]; snap = acc["snapshot"]
                old_st = E.clone_state(snap); old_st["kf_entries"] = list(snap["kf_entries"])
                old_row_f, old_st, _oldr_f, _oinfo = E.base_step(seg, evf, old_st, g, dep, K, p_e, stamps)
                pend = {"f": evf, "deadline": min(nframes - 1, evf + E.N_CONFIRM), "snapshot": snap,
                        "old_state": old_st, "old_rows": {evf: old_row_f},
                        "cand_rows": {evf: row}, "screen": acc["source"], "kf_frame": acc.get("kf_frame"),
                        "chosen_s4": acc.get("chosen_s4"), "current_s4": acc.get("current_s4"), "div": acc.get("div")}
                self.pending.append(pend)
                self.events_final.append({k: v for k, v in acc.items() if k != "snapshot"})
                self.log(f"[online {seg}] ACCEPT f={evf} src={acc['source']} div={acc['div']} s4={(acc['chosen_s4'] or {}).get('decision')}")
            for p in self.pending:
                f = p["f"]; D = p["deadline"]
                if idx == f:
                    continue
                if f < idx <= D:
                    oldrow, oldst, _, _ = E.base_step(seg, idx, p["old_state"], g, dep, K, p_e, stamps)
                    p["old_state"] = oldst; p["old_rows"][idx] = oldrow
                if f <= idx <= D:
                    p["cand_rows"][idx] = row
            due = [p for p in self.pending if p["deadline"] == idx]
            roll = False
            for p in sorted(due, key=lambda z: z["f"]):
                f = p["f"]; D = p["deadline"]
                conf = E.confirm_eval(seg, f, D, p["cand_rows"], p["old_rows"], self.frames,
                                      K, p_e, sift, bf, self.base_kf, self.cache_match, self.cache_s4)
                prov_rows = [E.compact_row(self.rows[t]) for t in range(f, D + 1) if t < len(self.rows)]
                rec = {"event_frame": int(f), "deadline": int(D), "screen": p["screen"], "kf_frame": p["kf_frame"],
                       "chosen_s4": (p.get("chosen_s4") or {}).get("decision"), "confirmation": conf,
                       "action": None, "provisional_window_rows": prov_rows, "auto_kf_removed": [], "replay_frames": 0}
                self.log(f"[online {seg}] REVIEW f={f} D={D} confirmed={conf.get('confirmed')} conds={conf.get('conditions')}")
                if conf.get("confirmed"):
                    rec["action"] = "keep_confirmed"; self.pending_log.append(rec)
                else:
                    rec["action"] = "rollback_active_replay"
                    rec["auto_kf_removed"] = [int(k["frame"]) for k in self.state["kf_entries"]
                                              if k.get("kind") == "auto_trusted" and int(k["frame"]) >= f
                                              and not any(int(q["frame"]) == int(k["frame"]) for q in p["snapshot"]["kf_entries"])]
                    rec["replay_frames"] = D - f + 1; rec["suppressed_event_frame"] = int(f)
                    self.rows = self.rows[:f]
                    self.events_final = [e for e in self.events_final if e["frame"] < f]
                    self.pending = [q for q in self.pending if q["f"] < f]
                    self.state = E.clone_state(p["snapshot"]); self.state["kf_entries"] = list(p["snapshot"]["kf_entries"])
                    self.suppressed.add(f)
                    self.pending_log.append(rec); self.rollback_log.append(rec)
                    self.idx = f; roll = True; self.replay_count += 1
                    break
            if roll:
                continue
            self.idx += 1
            if self.idx - 1 >= 0:
                self._emit_ready(force=False)
            # bounded frame retention (confirm/replay windows are <=30 frames)
            if self.frames.has(self.idx):
                pass
            self.frames.drop_before(max(0, self.idx - 60))
            if self.idx >= nframes:
                self._emit_ready(force=True)
                self.done = True
                break
        if self.done:
            return
        if self.idx >= nframes:
            self._emit_ready(force=True)
            self.done = True

    def summary(self):
        return {
            "segment": self.seg, "n": len(self.rows), "accepted_final": len(self.events_final),
            "events_final": self.events_final, "pending_log": self.pending_log,
            "rollbacks": self.rollback_log, "rollback_count": len(self.rollback_log),
            "replay_count": self.replay_count,
            "kf_update_frames_final": [int(k["frame"]) for k in self.state["kf_entries"] if k.get("kind") == "auto_trusted"] if self.state else [],
            "publish_decision": dict(Counter(r.get("publish_decision") for r in self.rows)),
            "publish_label": dict(Counter(r.get("publish_label") for r in self.rows)),
            "publish_confidence": dict(Counter(r.get("publish_confidence") for r in self.rows)),
            "visual_reliable": sum(1 for r in self.rows if r.get("visual_reliable")),
        }
