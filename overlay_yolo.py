"""
给 highway-env 渲染帧叠加 YOLO 检测框（感知层接入成熟仿真环境）
==============================================================
把"自己会跑的目标检测"接到"行业标准仿真环境"的渲染画面上，
对比：检测在仿真画面上的表现 vs 在真实照片上的表现（sim-to-real gap 再验证）。

用法：
    .venv/bin/python run.py all --steps 300 --out output/frames
    .venv/bin/python overlay_yolo.py output/frames output/overlay --model yolo11n.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir", help="输入截图目录")
    ap.add_argument("out_dir", help="输出目录")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    frames = sorted(Path(args.frames_dir).glob("*.png"))
    if not frames:
        raise SystemExit(f"没有找到截图: {args.frames_dir}")
    model = YOLO(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = {"det": 0, "frames": 0}
    for fp in frames:
        img = cv2.imread(str(fp))
        res = model.predict(img, conf=args.conf, verbose=False)[0]
        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cls = res.names[int(box.cls[0])]
                conf = float(box.conf[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"{cls} {conf:.2f}", (x1, max(y1 - 6, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                total["det"] += 1
        total["frames"] += 1
        cv2.imwrite(str(out_dir / fp.name), img)

    print(f"处理 {total['frames']} 帧 | 检出 {total['det']} 个目标 -> {out_dir}")


if __name__ == "__main__":
    main()
