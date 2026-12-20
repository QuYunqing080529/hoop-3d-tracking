#!/usr/bin/env python3
"""Manual 4-corner picker: TL -> TR -> BR -> BL. ESC aborts, S saves."""
import argparse
import json
import os
import sys

import cv2
import numpy as np

NAMES = ["TL", "TR", "BR", "BL"]


def make_grid(img):
    """Fallback: 50 px grid + readable coordinate labels."""
    vis = img.copy()
    h, w = vis.shape[:2]
    step = 50
    for x in range(0, w, step):
        cv2.line(vis, (x, 0), (x, h - 1), (0, 255, 255), 1)
        for txt, org in ((str(x), (x + 2, 14)), (str(x), (x + 2, h - 4))):
            cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (255, 255, 255), 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(vis, (0, y), (w - 1, y), (0, 255, 255), 1)
        org = (2, y - 3) if y > 8 else (2, y + 14)
        cv2.putText(vis, str(y), org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, str(y), org, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "x ->", (w - 70, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(vis, "y v", (w - 70, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 0), 2, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", default="f0096")
    ap.add_argument("--grid-out", default=None)
    args = ap.parse_args()

    base = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if base is None:
        raise SystemExit(f"cannot read {args.image}")
    h, w = base.shape[:2]

    state = {"pts": [], "msg": ""}

    def to_image(x, y):
        # OpenCV's Qt backend already reports mouse positions in image pixels
        # (verified on this host: raw coords are relative to the image origin,
        # while getWindowImageRect returns screen coords and must NOT be used
        # for subtraction/scaling). Clamp to the image just in case.
        if 0 <= x <= w - 1 and 0 <= y <= h - 1:
            return (int(x), int(y))
        return None

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or len(state["pts"]) >= 4:
            return
        p = to_image(x, y)
        if p is None:
            return
        state["pts"].append(p)
        state["msg"] = ""

    def render():
        vis = base.copy()
        pts = state["pts"]
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 7, (0, 0, 255), 2)
            cv2.putText(vis, f"{i + 1} {NAMES[i]}", (p[0] + 10, p[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        if len(pts) == 4:
            cv2.polylines(vis, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
        hint = (f"click {NAMES[len(pts)]}   Backspace=undo  R=reset"
                if len(pts) < 4 else "S=save  ESC=abort")
        cv2.putText(vis, hint, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255), 2, cv2.LINE_AA)
        if state["msg"]:
            cv2.putText(vis, state["msg"], (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("pick_corners", vis)

    try:
        cv2.namedWindow("pick_corners", cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback("pick_corners", on_mouse)
        render()
    except cv2.error as e:
        print(f"cv2.imshow unavailable: {e}", file=sys.stderr)
        grid_path = args.grid_out or os.path.join(
            os.path.dirname(os.path.abspath(args.image)),
            os.path.splitext(os.path.basename(args.image))[0] + "_grid.png")
        if not cv2.imwrite(grid_path, make_grid(base)):
            print(f"failed to write grid {grid_path}", file=sys.stderr)
            return 2
        print(f"GUI unavailable; grid saved to {grid_path}")
        print("Read TL TR BR BL pixel coordinates yourself, then run: "
              "python3 tools/make_corners_from_list.py x1 y1 x2 y2 x3 y3 x4 y4")
        return 2

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            print("aborted (ESC); nothing saved")
            cv2.destroyAllWindows()
            return 1
        if key in (8, 127):
            if state["pts"]:
                state["pts"].pop()
                state["msg"] = ""
            render()
            continue
        if key in (ord("r"), ord("R")):
            state["pts"] = []
            state["msg"] = ""
            render()
            continue
        if key in (ord("s"), ord("S")):
            if len(state["pts"]) != 4:
                state["msg"] = f"need 4 points, have {len(state['pts'])}"
                render()
                continue
            out = {
                "frame": args.frame,
                "order": NAMES,
                "points": [[int(x), int(y)] for x, y in state["pts"]],
                "source": "manual",
                "scale": 1.0,
            }
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(out, f, indent=2)
            print(f"saved {args.out}: {out['points']}")
            cv2.destroyAllWindows()
            return 0
        render()


if __name__ == "__main__":
    sys.exit(main())
