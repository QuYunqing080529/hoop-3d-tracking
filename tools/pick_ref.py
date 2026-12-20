#!/usr/bin/env python3
"""Manual 8-point picker: top2, right2, bottom2, left2.

Usage:
  python3 tools/pick_ref.py --image <png> --out <json> [--frame NAME]

Order is validated: top left->right, right top->bottom,
bottom left->right, left top->bottom.  ESC aborts, u undoes.
No edge detection, no snapping, no candidates, no other click file is read.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

STEPS = [
    ("top", "TOP", "left -> right"),
    ("top", "TOP", "left -> right"),
    ("right", "RIGHT", "top -> bottom"),
    ("right", "RIGHT", "top -> bottom"),
    ("bottom", "BOTTOM", "left -> right"),
    ("bottom", "BOTTOM", "left -> right"),
    ("left", "LEFT", "top -> bottom"),
    ("left", "LEFT", "top -> bottom"),
]
COLORS = {
    "top": (0, 0, 255),
    "right": (0, 255, 0),
    "bottom": (255, 0, 0),
    "left": (255, 0, 255),
}
CJK_FONT = "/mnt/c/Windows/Fonts/msyh.ttc"
HINT = "基准=篮板外轮廓+保护套底边；只显示本次点击；u 撤销；esc 中止"


def text_cn(bgr, text, org, size=20):
    try:
        font = ImageFont.truetype(CJK_FONT, size, index=0)
    except OSError:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    d = ImageDraw.Draw(pil)
    d.text(org, text, font=font, fill=(0, 255, 255),
           stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", default=None)
    args = ap.parse_args()

    base = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if base is None:
        raise SystemExit(f"cannot read {args.image}")
    h, w = base.shape[:2]
    frame = args.frame or os.path.splitext(os.path.basename(args.image))[0]

    canvas0 = base.copy()
    res = text_cn(canvas0, HINT, (10, 6), 20)
    if res is None:
        cv2.putText(canvas0, "outer contour + bottom sleeve; u=undo esc=abort",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2, cv2.LINE_AA)
    else:
        canvas0 = res

    state = {"pts": [], "msg": "", "auto": False}
    pad = 20
    padded = cv2.copyMakeBorder(base, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    zsize = 240
    src = zsize // 6  # 6x magnifier

    def update_zoom(x, y):
        x0 = int(np.clip(x, 0, w - 1)) + pad
        y0 = int(np.clip(y, 0, h - 1)) + pad
        crop = padded[y0 - src // 2:y0 + src // 2,
                      x0 - src // 2:x0 + src // 2]
        if crop.shape[0] != src or crop.shape[1] != src:
            return
        big = cv2.resize(crop, (zsize, zsize), interpolation=cv2.INTER_NEAREST)
        c = zsize // 2
        cv2.line(big, (c - 15, c), (c + 15, c), (0, 255, 0), 1)
        cv2.line(big, (c, c - 15), (c, c + 15), (0, 255, 0), 1)
        cv2.rectangle(big, (0, 0), (zsize - 1, zsize - 1), (80, 80, 80), 1)
        cv2.imshow("zoom 6x", big)

    def on_mouse(event, x, y, flags, param):
        if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
            return
        if event == cv2.EVENT_MOUSEMOVE:
            update_zoom(x, y)
        elif event == cv2.EVENT_LBUTTONDOWN and len(state["pts"]) < 8:
            state["pts"].append((int(x), int(y)))
            state["msg"] = ""
            if len(state["pts"]) == 8:
                state["auto"] = True
            render()

    def render():
        vis = canvas0.copy()
        pts = state["pts"]
        for e in range(4):
            if len(pts) >= 2 * e + 2:
                name = STEPS[2 * e][0]
                cv2.line(vis, pts[2 * e], pts[2 * e + 1],
                         COLORS[name], 1, cv2.LINE_AA)
        for i, p in enumerate(pts):
            name = STEPS[i][0]
            cv2.drawMarker(vis, p, COLORS[name], cv2.MARKER_CROSS, 12, 2,
                           cv2.LINE_AA)
            cv2.putText(vis, str(i + 1), (p[0] + 7, p[1] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLORS[name], 2,
                        cv2.LINE_AA)
        if len(pts) < 8:
            name, label, direction = STEPS[len(pts)]
            sub = "2/2" if len(pts) % 2 else "1/2"
            hint = f"{label} {sub} ({direction})   u=undo  esc=abort"
            color = COLORS[name]
        else:
            hint = "8/8   saving..."
            color = (0, 255, 255)
        cv2.putText(vis, hint, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, hint, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                    color, 2, cv2.LINE_AA)
        if state["msg"]:
            cv2.putText(vis, state["msg"], (12, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4,
                        cv2.LINE_AA)
            cv2.putText(vis, state["msg"], (12, h - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                        cv2.LINE_AA)
        cv2.imshow("pick_ref_" + frame, vis)

    def order_ok():
        p = state["pts"]
        checks = [
            ("top", p[0][0] < p[1][0], "TOP must be left->right"),
            ("right", p[2][1] < p[3][1], "RIGHT must be top->bottom"),
            ("bottom", p[4][0] < p[5][0], "BOTTOM must be left->right"),
            ("left", p[6][1] < p[7][1], "LEFT must be top->bottom"),
        ]
        for _, ok, msg in checks:
            if not ok:
                return msg
        return None

    def do_save():
        if len(state["pts"]) != 8:
            state["msg"] = f"need 8 points, have {len(state['pts'])}"
            return False
        bad = order_ok()
        if bad:
            state["msg"] = bad
            return False
        out = {
            "frame": frame,
            "order": [s[0] for s in STEPS],
            "points": [[int(x), int(y)] for x, y in state["pts"]],
            "source": "manual",
            "scale": 1.0,
            "reference": "outer+sleeve",
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"saved {args.out}: {out['points']}")
        return True

    win = "pick_ref_" + frame
    try:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow("zoom 6x", cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(win, 0, 0)
        cv2.moveWindow("zoom 6x", 1240, 20)
        cv2.setMouseCallback(win, on_mouse)
        render()
        update_zoom(w // 2, h // 2)
    except cv2.error as e:
        print(f"cv2 GUI unavailable: {e}", file=sys.stderr)
        return 2

    while True:
        if state["auto"]:
            state["auto"] = False
            if do_save():
                cv2.destroyAllWindows()
                return 0
            render()
            continue
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            print("aborted (ESC); nothing saved")
            cv2.destroyAllWindows()
            return 1
        if key in (ord("u"), ord("U"), 8, 127):
            if state["pts"]:
                state["pts"].pop()
                state["msg"] = ""
            render()
            continue
        if key in (13, 10):
            if do_save():
                cv2.destroyAllWindows()
                return 0
            render()
            continue
        render()


if __name__ == "__main__":
    sys.exit(main())
