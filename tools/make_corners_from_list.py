#!/usr/bin/env python3
"""Build corners.json from 8 user-supplied numbers: x1 y1 x2 y2 x3 y3 x4 y4.

Order is fixed: TL, TR, BR, BL, in original-image pixels.
"""
import argparse
import json

NAMES = ["TL", "TR", "BR", "BL"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("values", type=float, nargs=8,
                    help="x1 y1 x2 y2 x3 y3 x4 y4 (TL TR BR BL)")
    ap.add_argument("--out", default="/mnt/f/bigtask/data/frames/234019_315/corners.json")
    ap.add_argument("--frame", default="f0096")
    args = ap.parse_args()

    v = args.values
    pts = [[v[2 * i], v[2 * i + 1]] for i in range(4)]
    out = {
        "frame": args.frame,
        "order": NAMES,
        "points": pts,
        "source": "manual",
        "scale": 1.0,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {args.out}: {pts}")


if __name__ == "__main__":
    main()
