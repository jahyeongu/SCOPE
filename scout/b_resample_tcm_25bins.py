#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step B: resample Step A raw TCM files to a fixed 25-layer grid.

Input path pattern:
    {src_root}/*_10_v5_raw/{model}/{model}_seed*.npy

Output path:
    {out_root}/{dataset_sanitized}_10_v5_resampled_25/{model}/{same_filename}
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from tqdm import tqdm


SAMPLE_PCT = 10
TARGET_BINS = 25


def resample_trajs_by_depth(array: np.ndarray, target_bins: int = TARGET_BINS) -> np.ndarray:
    if array.size == 0:
        return array
    if array.ndim != 3:
        raise ValueError(f"Expected [Q, L, F] array, got shape={array.shape}")

    num_questions, num_layers, num_features = array.shape
    if num_layers == target_bins:
        return array.astype(np.float32, copy=True)

    source_grid = np.linspace(0.0, 1.0, num=num_layers, dtype=np.float32)
    target_grid = np.linspace(0.0, 1.0, num=target_bins, dtype=np.float32)

    out = np.empty((num_questions, target_bins, num_features), dtype=np.float32)
    for q_idx in range(num_questions):
        for feat_idx in range(num_features):
            out[q_idx, :, feat_idx] = np.interp(
                target_grid,
                source_grid,
                array[q_idx, :, feat_idx].astype(np.float32),
            )
    return out


def output_dataset_dir(raw_dataset_dir: str) -> str:
    name = os.path.basename(raw_dataset_dir)
    suffix = f"_{SAMPLE_PCT}_v5_raw"
    if not name.endswith(suffix):
        raise ValueError(f"Unexpected raw dataset directory name: {name}")
    base = name[: -len(suffix)]
    return f"{base}_{SAMPLE_PCT}_v5_resampled_{TARGET_BINS}"


def parse_args():
    parser = argparse.ArgumentParser(description="Resample fixed 10% TCM raw features to 25 bins.")
    parser.add_argument("--src-root", default="result_a_10_raw")
    parser.add_argument("--out-root", default="result_b_10_resampled_25")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dirs = [
        path
        for path in glob.glob(os.path.join(args.src_root, f"*_{SAMPLE_PCT}_v5_raw"))
        if os.path.isdir(path)
    ]
    if not raw_dirs:
        print(f"[ERROR] No raw 10% directories found under {args.src_root}")
        return

    print(f"[Step B] raw_dirs={len(raw_dirs)}, target_bins={TARGET_BINS}")

    for raw_dir in raw_dirs:
        out_ds_dir = output_dataset_dir(raw_dir)
        model_dirs = [
            path
            for path in glob.glob(os.path.join(raw_dir, "*"))
            if os.path.isdir(path)
        ]
        print(f"\n===== DATASET={os.path.basename(raw_dir)} =====")

        for model_dir in tqdm(model_dirs, desc="models"):
            model = os.path.basename(model_dir)
            out_model_dir = os.path.join(args.out_root, out_ds_dir, model)
            os.makedirs(out_model_dir, exist_ok=True)

            for src_file in glob.glob(os.path.join(model_dir, "*.npy")):
                out_file = os.path.join(out_model_dir, os.path.basename(src_file))
                if os.path.exists(out_file) and not args.overwrite:
                    continue

                try:
                    raw = np.load(src_file)
                    resampled = resample_trajs_by_depth(raw, TARGET_BINS)
                    np.save(out_file, resampled)
                except Exception as exc:
                    print(f"[ERROR] {src_file}: {exc}")

    print(f"\n[DONE] Resampled files saved to {args.out_root}")


if __name__ == "__main__":
    main()
