"""Preprocess WLASL_100 MP4 → MediaPipe landmarks .npy.

Chạy 1 lần. Multiprocess trên i5-12500H (~30-60 phút cho 1443 video).

    python -m src.extract_landmarks

Output:
    data/processed/<split>/<class>/<id>.npy   (shape [NUM_FRAMES, FEATURES_PER_FRAME])
    data/processed/classes.txt
    data/processed/<split>.csv  (id, class, label_idx, npy_path)
"""
from __future__ import annotations
import os
import sys
import csv
from pathlib import Path
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
from tqdm import tqdm

# Allow `python src/extract_landmarks.py` and `python -m src.extract_landmarks`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src.utils import (
    extract_keypoints,
    normalize_sequence,
    uniform_sample_indices,
    pad_or_truncate,
    resize_keep_aspect,
)


def _process_one(args: tuple[Path, Path]) -> tuple[Path, bool, str]:
    """Worker: 1 video → 1 .npy. Trả (output_path, ok, message)."""
    # Lazy import — MediaPipe không pickle-friendly nên init trong worker
    import mediapipe as mp

    video_path, output_path = args
    if output_path.exists():
        return output_path, True, "skip (exists)"

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return output_path, False, "empty video"

    indices = uniform_sample_indices(total, C.NUM_FRAMES)
    indices_set = set(indices)

    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=C.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=C.MIN_TRACKING_CONFIDENCE,
    )

    seq = []
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in indices_set:
                frame = resize_keep_aspect(frame, C.RESIZE_WIDTH)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                seq.append(extract_keypoints(results, keep_face=C.KEEP_FACE))
            frame_idx += 1
    finally:
        cap.release()
        holistic.close()

    if len(seq) == 0:
        return output_path, False, "no frames extracted"

    arr = np.stack(seq, axis=0).astype(np.float32)  # [T, FEATURES]
    arr = pad_or_truncate(arr, C.NUM_FRAMES)
    arr = normalize_sequence(arr)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, arr)
    return output_path, True, "ok"


def collect_jobs() -> tuple[list[str], list[tuple[Path, Path, str, str]]]:
    """Đi qua dts/WLASL_100, build danh sách (video, output, split, class)."""
    classes = sorted(p.name for p in (C.RAW_DATA_DIR / "train").iterdir() if p.is_dir())
    jobs = []
    for split in C.SPLITS:
        split_dir = C.RAW_DATA_DIR / split
        if not split_dir.exists():
            print(f"[warn] missing split: {split_dir}")
            continue
        for cls in classes:
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
            for mp4 in cls_dir.glob("*.mp4"):
                out = C.PROCESSED_DIR / split / cls / f"{mp4.stem}.npy"
                jobs.append((mp4, out, split, cls))
    return classes, jobs


def write_classes(classes: list[str]) -> None:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.CLASSES_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(classes))


def write_csvs(classes: list[str], jobs: list[tuple[Path, Path, str, str]]) -> None:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    by_split: dict[str, list[tuple]] = {s: [] for s in C.SPLITS}
    for mp4, out, split, cls in jobs:
        if not out.exists():
            continue  # skip files that failed
        rel = out.relative_to(C.PROCESSED_DIR).as_posix()
        by_split[split].append((mp4.stem, cls, cls_to_idx[cls], rel))

    for split, rows in by_split.items():
        if not rows:
            continue
        csv_path = C.PROCESSED_DIR / f"{split}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "class", "label_idx", "npy_path"])
            w.writerows(rows)
        print(f"  {split}.csv: {len(rows)} rows")


def main() -> None:
    print(f"[info] CPU cores: {cpu_count()}, workers: {C.NUM_WORKERS_PREPROCESS}")
    print(f"[info] features/frame: {C.FEATURES_PER_FRAME}, frames: {C.NUM_FRAMES}")

    classes, jobs = collect_jobs()
    print(f"[info] {len(classes)} classes, {len(jobs)} videos")
    write_classes(classes)

    args = [(mp4, out) for (mp4, out, _, _) in jobs]
    ok_count = 0
    fail_count = 0
    fails: list[tuple[str, str]] = []

    with Pool(processes=C.NUM_WORKERS_PREPROCESS) as pool:
        for out_path, ok, msg in tqdm(
            pool.imap_unordered(_process_one, args), total=len(args), desc="extract"
        ):
            if ok:
                ok_count += 1
            else:
                fail_count += 1
                fails.append((str(out_path), msg))

    print(f"[done] ok={ok_count}, fail={fail_count}")
    for p, m in fails[:10]:
        print(f"  fail: {p} ({m})")

    print("[info] writing csv splits...")
    write_csvs(classes, jobs)
    print("[done] preprocess complete.")


if __name__ == "__main__":
    main()
