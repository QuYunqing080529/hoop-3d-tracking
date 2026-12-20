"""Online continuous confidence proxy (board_conf / rim_conf), display/record only.

Same frozen models as G1-rt4 (approach a: neutral depth-OOD imputation + guard).
Does not read gold labels and does not participate in triggers or publish decisions.
"""
import json
import math
import numpy as np

EDGES = ["top", "right", "bottom", "left"]
TRAIN_DEPTH_STATES = ("CLEAR", "LOCALIZED_FOREGROUND", "GLOBAL_OCCLUSION")


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _pred(model, x):
    z = (np.asarray(x, float) - np.asarray(model["mu"], float)) / np.asarray(model["sd"], float)
    z = np.concatenate([[1.0], z])
    return float(_sigmoid(np.dot(np.asarray(model["b"], float), z)))


class ConfidenceTracker:
    def __init__(self, model_path):
        d = json.load(open(model_path))
        self.board_feats = d["features"]["board"]
        self.rim_feats = d["features"]["rim"]
        self.depth_board = set(d["depth_board"])
        self.depth_rim = set(d["depth_rim"])
        self.train_depth_min = float(d["train_depth_valid_ratio_min"])
        self.models = d["models"]
        # same running state as frozen extract_features()
        self.last_s4 = {"rank": 1.0, "support": 0.0, "contradict": 0.0, "age": 30.0}
        self.last_kf = {"ok": 0.0, "hold": 0.0, "age": 30.0}

    def _features(self, r):
        ok = bool(r.get("ok"))
        ed = r.get("edges") or {}
        sups, deltas, sigmas = [], [], []
        for e in EDGES:
            q = ed.get(e) or {}
            sups.append(float(q.get("support", 0.0)))
            if q.get("delta") is not None:
                deltas.append(abs(float(q["delta"])))
            if q.get("sigma") is not None:
                sigmas.append(float(q["sigma"]))
        if not ed:
            sups = [0.0] * 4
        edge_mean = float(np.mean(sups)); edge_min = float(np.min(sups))
        edge_low = float(np.mean([1.0 if s < 0.35 else 0.0 for s in sups]))
        rm = r.get("reloc_meta") or {}
        s4 = rm.get("current_s4")
        if s4 is not None:
            rank = {"support": 2.0, "unknown": 1.0, "contradict": 0.0}.get(s4.get("decision"), 1.0)
            st = s4.get("statuses") or {}
            self.last_s4 = {"rank": rank,
                            "support": float(sum(1 for v in st.values() if v == "support")),
                            "contradict": float(sum(1 for v in st.values() if v == "contradict")),
                            "age": 0.0}
        else:
            self.last_s4 = dict(self.last_s4); self.last_s4["age"] = min(30.0, self.last_s4["age"] + 1.0)
        kf = rm.get("keyframe_match")
        if kf is not None:
            okf = 1.0 if kf.get("usable") else 0.0
            hold = float(kf.get("holdout_rms_px") or 4.0) if okf else 4.0
            self.last_kf = {"ok": okf, "hold": min(hold, 8.0), "age": 0.0}
        else:
            self.last_kf = dict(self.last_kf); self.last_kf["age"] = min(30.0, self.last_kf["age"] + 1.0)
        dstate = r.get("depth_state", "CLEAR")
        return {
            "support": float(r.get("support", 0.0)), "rms": min(float(r.get("rms", 0.0)), 10.0),
            "edge_mean": edge_mean, "edge_min": edge_min, "edge_low_frac": edge_low,
            "ok": 1.0 if ok else 0.0, "visual_reliable": 1.0 if r.get("visual_reliable") else 0.0,
            "partial_board": 1.0 if r.get("partial_board") else 0.0, "corners_out": 1.0 if r.get("corners_out") else 0.0,
            "hoop_out": 1.0 if r.get("hoop_out") else 0.0, "old_box": 1.0 if r.get("old_box") else 0.0,
            "area_jump": 1.0 if r.get("area_jump") else 0.0,
            "depth_clear": 1.0 if dstate == "CLEAR" else 0.0,
            "depth_localized": 1.0 if dstate == "DEPTH_CONFLICT_LOCALIZED" else 0.0,
            "depth_global": 1.0 if dstate == "GLOBAL_OCCLUSION" else 0.0,
            "depth_valid_ratio": float(r.get("depth_valid_ratio", 0.0)), "abs_depth_dz": min(abs(float(r.get("depth_dz", 0.0))), 3.0),
            "pred_reliable": 1.0 if r.get("prediction_reliable") else 0.0,
            "s4_rank_last": self.last_s4["rank"], "s4_support_last": self.last_s4["support"],
            "s4_contra_last": self.last_s4["contradict"], "s4_age": min(self.last_s4["age"], 12.0),
            "kf_ok_last": self.last_kf["ok"], "kf_hold_last": self.last_kf["hold"], "kf_age": min(self.last_kf["age"], 12.0),
        }

    def score(self, row):
        f = self._features(row)
        xb = np.array([f[k] for k in self.board_feats], float)
        xr = np.array([f[k] for k in self.rim_feats], float)
        dstate = row.get("depth_state", "CLEAR")
        valid = float(row.get("depth_valid_ratio", 0.0) or 0.0)
        ood = (dstate == "UNAVAILABLE") or (valid < self.train_depth_min) or (dstate not in TRAIN_DEPTH_STATES)
        if ood:
            for j, k in enumerate(self.board_feats):
                if k in self.depth_board:
                    xb[j] = float(self.models["board"]["mu"][j])
            for j, k in enumerate(self.rim_feats):
                if k in self.depth_rim:
                    xr[j] = float(self.models["rim30"]["mu"][j])
        p_b = _pred(self.models["board"], xb)
        p30 = _pred(self.models["rim30"], xr)
        p50 = _pred(self.models["rim50"], xr)
        rim = 0.16 * p30 + 0.84 * p50
        guard = bool(ood and ((not row.get("ok")) or (not row.get("visual_reliable")) or row.get("publish_decision") != "MEASURED"))
        if guard:
            p_b = 0.0; p30 = 0.0; p50 = 0.0; rim = 0.0
        return {"board_conf": float(p_b), "rim_conf": float(rim), "p30": float(p30), "p50": float(p50),
                "rim_trusted": bool(rim >= 0.84), "depth_ood": bool(ood), "conf_guard": guard}
