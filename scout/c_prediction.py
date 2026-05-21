#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step C: predict fine-tuning improvement with nearest-dataset RF.

Design:
1. Embed the target dataset and six reference datasets with BAAI/bge-m3.
2. Compute Wasserstein distance with cosine ground metric.
3. Pick the closest reference dataset.
4. Load or train a RandomForestRegressor on that reference dataset's TCM
   features and SCORE_TABLE improvement labels.
5. Predict candidate models' improvement rates from Step B TCM files.

This script does not run LLM Judge. LLM Judge belongs to the optional NELLA
selection path that computes:
    estimated_final_score = base_judge_score * (1 + predicted_delta)

Input candidate TCM pattern:
    {candidate_tcm_root}/*_10_v5_resampled_25/{model}/{model}_seed*.npy

Reference TCM pattern:
    {reference_tcm_root}/{dataset_dir}/{model}/{model}_seed{seed}.npy

Output:
    prediction_outputs/predictions.json
    prediction_outputs/predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor


SEED = 42
SAMPLE_PCT = 10
BINS = 25
FEAT_IDX = [0, 1, 2]  # a/b output: dispersion, attention_entropy, head_diversity

REFERENCE_DATASETS = [
    "openbookqa",
    "mathqa",
    "pubmedqa",
    "coqa",
    "gsm8k",
    "olaph",
]

HF_DATASET_MAP = {
    "gsm8k": "openai/gsm8k",
    "coqa": "stanfordnlp/coqa",
    "openbookqa": "allenai/openbookqa",
    "mathqa": "allenai/math_qa",
    "pubmedqa": "qiaojin/PubMedQA",
    "olaph": "olaph",
}

TCM_DATASET_DIR_MAP = {
    "gsm8k": "openai_gsm8k",
    "coqa": "stanfordnlp_coqa",
    "openbookqa": "allenai_openbookqa",
    "mathqa": "allenai_math_qa",
    "pubmedqa": "qiaojin_PubMedQA",
    "olaph": "olaph",
}

MODELS = [
    "Qwen2.5-1.5B-Instruct",
    "Qwen2.5-Math-1.5B-Instruct",
    "Qwen2.5-Coder-1.5B-Instruct",
    "Llama-3.2-1B-Instruct",
    "Falcon3-1B-Instruct",
    "AMD-OLMo-1B-SFT",
    "OLMo-2-0425-1B-Instruct",
    "gemma-3-1b-it",
    "deepseek-coder-1.3b-instruct",
    "Qwen2.5-7B-Instruct",
    "Qwen2.5-Math-7B-Instruct",
    "Qwen2.5-Coder-7B-Instruct",
    "Llama-3.1-8B-Instruct",
    "Falcon3-7B-Instruct",
    "deepseek-llm-7b-chat",
    "deepseek-math-7b-instruct",
    "deepseek-coder-6.7b-instruct",
    "OLMo-2-1124-7B-Instruct",
]

SCORE_TABLE = {
    "gsm8k": [0.61, -0.11, 0.03, -0.18, -0.21, 0.17, -0.26, -0.5, 1.01, -0.01, -0.14, 0.07, -0.03, -0.12, 0.03, 2.07, 0.11, -0.17],
    "coqa": [0.03, 0.26, -0.03, -0.59, 0.02, -0.98, 0.13, -0.61, 0.31, -0.18, 0.09, 0.04, -0.9, 0.21, 0.12, 0.06, 0.23, -0.02],
    "openbookqa": [0.1, -0.02, 0.12, -0.08, 0, -0.47, 0.04, -0.21, -0.08, 0.03, 0.11, 0.07, -0.53, 0.02, 0.03, 0.08, 0.12, 0.02],
    "mathqa": [-0.06, -0.09, -0.15, -0.02, -0.01, 0.02, -0.01, 0.03, 0, -0.06, -0.1, -0.09, -0.14, -0.03, -0.02, 0.03, 0.01, -0.06],
    "pubmedqa": [0.08, 0.09, 0.22, -0.04, 0.02, -0.03, -0.14, -0.09, -0.02, 0.03, -0.03, 0.00, 0.03, 0.02, -0.05, 0.01, -0.05, 0.01],
    "olaph": [-0.01, -0.02, -0.02, -0.03, -0.07, -0.04, -0.05, 0.07, -0.03, -0.03, -0.04, -0.02, -0.03, -0.08, -0.09, -0.08, 0.00, -0.05],
}


@dataclass
class Prediction:
    rank: int
    candidate_dataset_dir: str
    model: str
    predicted_delta: float
    predicted_delta_std: float | None
    tcm_path: str


def load_qa_dataset(dataset_name: str, split: str = "train") -> list[str]:
    from datasets import load_dataset

    if dataset_name == "openai/gsm8k":
        ds = load_dataset(dataset_name, "main", split=split)
        return [f"Question: {ex['question']}\nAnswer: {ex['answer']}" for ex in ds]

    if dataset_name == "stanfordnlp/coqa":
        ds = load_dataset(dataset_name, split=split)
        return [
            f"Story: {ex['story']}\nQuestion: {ex['questions'][0]}\nAnswer: {ex['answers']['input_text'][0]}"
            for ex in ds
        ]

    if dataset_name == "allenai/openbookqa":
        ds = load_dataset(dataset_name, split=split)
        prompts = []
        for ex in ds:
            choices = "\n".join(
                f"{label}. {text}"
                for label, text in zip(ex["choices"]["label"], ex["choices"]["text"])
            )
            prompts.append(f"Question: {ex['question_stem']}\nChoices:\n{choices}\nAnswer: {ex['answerKey']}")
        return prompts

    if dataset_name == "allenai/math_qa":
        ds = load_dataset(dataset_name, split=split)
        return [f"Problem: {ex['Problem']}\nRationale: {ex['Rationale']}\nAnswer: {ex['Rationale']}" for ex in ds]

    if dataset_name == "qiaojin/PubMedQA":
        ds = load_dataset(dataset_name, "pqa_artificial", split=split)
        ds = ds.shuffle(seed=SEED).select(range(min(1000, len(ds))))
        prompts = []
        for ex in ds:
            context = " ".join(ex.get("context", {}).get("contexts", [])).strip()
            question = (ex.get("question") or "").strip()
            answer = ex.get("final_decision", "")
            prompt = f"Context: {context}\nQuestion: {question}" if context else f"Question: {question}"
            if answer:
                prompt += f"\nAnswer: {answer}"
            prompts.append(prompt)
        return prompts

    if dataset_name == "olaph":
        file_path = os.environ.get("OLAPH_JSONL", "./biomistral-7b_wo-healthsearch_qa_train_iter_sft_step1.jsonl")
        return load_texts_from_jsonl(file_path)

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def load_texts_from_jsonl(path: str, limit: int | None = None) -> list[str]:
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = (
                row.get("text")
                or row.get("instruction")
                or row.get("question")
                or row.get("prompt")
                or ""
            )
            if row.get("input"):
                text = f"{text}\n{row['input']}".strip()
            if "messages" in row:
                text = "\n".join(m.get("content", "") for m in row["messages"] if m.get("role") == "user")
            if text:
                texts.append(text)
            if limit and len(texts) >= limit:
                break
    return texts


def load_texts_from_plain(path: str, limit: int | None = None) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    chunks = [part.strip() for part in text.split("\n\n") if part.strip()]
    if not chunks and text.strip():
        chunks = [text.strip()]
    return chunks[:limit] if limit else chunks


def sample_fraction(items: list[str], pct: int, seed: int) -> list[str]:
    if not items:
        return []
    n = max(1, int(len(items) * (pct / 100.0)))
    rng = random.Random(seed)
    indices = list(range(len(items)))
    rng.shuffle(indices)
    return [items[i] for i in indices[:n]]


def encode_texts(texts: list[str], model_name: str, batch_size: int) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32)


def wasserstein_cosine_distance(x: np.ndarray, y: np.ndarray) -> float:
    try:
        import ot
    except ImportError as exc:
        raise RuntimeError("Package 'pot' is required for Wasserstein distance. Install with: pip install pot") from exc

    cost = cdist(x, y, metric="cosine")
    a = np.ones((len(x),), dtype=np.float64) / len(x)
    b = np.ones((len(y),), dtype=np.float64) / len(y)
    return float(ot.emd2(a, b, cost))


def get_target_texts(args) -> list[str]:
    if args.target_jsonl:
        return load_texts_from_jsonl(args.target_jsonl, limit=args.target_text_limit)
    if args.target_text_file:
        return load_texts_from_plain(args.target_text_file, limit=args.target_text_limit)
    if args.target_dataset:
        return load_qa_dataset(args.target_dataset, split=args.split)
    raise ValueError("One of --target-jsonl, --target-text-file, or --target-dataset is required.")


def compute_nearest_reference(args) -> tuple[str, dict[str, float]]:
    if args.closest_source:
        return args.closest_source, {args.closest_source: 0.0}

    target_texts = sample_fraction(get_target_texts(args), SAMPLE_PCT, args.seed)
    if not target_texts:
        raise ValueError("Target texts are empty.")

    print(f"[Similarity] Encoding target texts: {len(target_texts)} samples")
    target_emb = encode_texts(target_texts, args.embedding_model, args.embedding_batch_size)

    distances: dict[str, float] = {}
    for logical_name in REFERENCE_DATASETS:
        hf_name = HF_DATASET_MAP[logical_name]
        source_texts = sample_fraction(load_qa_dataset(hf_name, split=args.split), SAMPLE_PCT, args.seed)
        if not source_texts:
            print(f"[WARN] Empty reference dataset: {logical_name}")
            continue
        print(f"[Similarity] Encoding reference={logical_name}: {len(source_texts)} samples")
        source_emb = encode_texts(source_texts, args.embedding_model, args.embedding_batch_size)
        distances[logical_name] = wasserstein_cosine_distance(target_emb, source_emb)
        print(f"  distance(target, {logical_name}) = {distances[logical_name]:.6f}")

    if not distances:
        raise ValueError("No reference distances were computed.")

    closest = min(distances.items(), key=lambda item: item[1])[0]
    return closest, distances


def reference_tcm_path(root: str, source_dataset: str, model: str, seed: int) -> str | None:
    ds_dir = TCM_DATASET_DIR_MAP[source_dataset]
    candidates = [
        os.path.join(root, f"{ds_dir}_{SAMPLE_PCT}_v5_resampled_{BINS}", model, f"{model}_seed{seed}.npy"),
        os.path.join(root, f"{ds_dir}_{SAMPLE_PCT}_v6_merged_resampled_{BINS}", model, f"{model}_seed{seed}.npy"),
        os.path.join(root, f"{ds_dir}_{SAMPLE_PCT}_s{seed}_v7_merged_resampled_{BINS}", model, f"{model}_seed{seed}.npy"),
        os.path.join(root, f"{ds_dir}_{SAMPLE_PCT}_s{seed}_v9_resampled_{BINS}", model, f"{model}_seed{seed}.npy"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    globbed = glob.glob(os.path.join(root, f"{ds_dir}_{SAMPLE_PCT}*{BINS}", model, f"{model}_seed*.npy"))
    return globbed[0] if globbed else None


def load_flat_tcm(path: str, feat_idx: Iterable[int]) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"Expected [Q, L, F] TCM array, got {arr.shape}: {path}")
    idx = [i for i in feat_idx if i < arr.shape[2]]
    if not idx:
        raise ValueError(f"No usable feature indices for shape {arr.shape}: {path}")
    return arr[:, :, idx].reshape(arr.shape[0], -1).astype(np.float32)


def train_source_rf(source_dataset: str, args) -> RandomForestRegressor:
    x_parts = []
    y_parts = []
    labels = SCORE_TABLE[source_dataset]

    for model_idx, model in enumerate(MODELS):
        if model_idx >= len(labels):
            continue
        path = reference_tcm_path(args.reference_tcm_root, source_dataset, model, args.seed)
        if not path:
            continue
        x_model = load_flat_tcm(path, args.feat_idx)
        y_model = np.full((len(x_model),), float(labels[model_idx]), dtype=np.float32)
        x_parts.append(x_model)
        y_parts.append(y_model)

    if not x_parts:
        raise FileNotFoundError(
            f"No reference TCM files found for source='{source_dataset}' under "
            f"{args.reference_tcm_root}. Generate or point --reference-tcm-root to "
            f"the six-dataset resampled TCM archive."
        )

    x_train = np.vstack(x_parts)
    y_train = np.concatenate(y_parts)
    print(f"[RF] source={source_dataset}, train_rows={len(x_train)}, features={x_train.shape[1]}")

    rf = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.seed,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    return rf


def rf_cache_path(source_dataset: str, args) -> str:
    feat = "-".join(map(str, args.feat_idx))
    name = (
        f"rf_{source_dataset}_seed{args.seed}_pct{SAMPLE_PCT}_"
        f"bins{BINS}_feat{feat}_trees{args.n_estimators}_depth{args.max_depth}.joblib"
    )
    return os.path.join(args.rf_cache_dir, name)


def load_or_train_source_rf(source_dataset: str, args) -> RandomForestRegressor:
    import joblib

    os.makedirs(args.rf_cache_dir, exist_ok=True)
    path = rf_cache_path(source_dataset, args)
    if os.path.exists(path) and not args.retrain_rf:
        print(f"[RF] loading cached model: {path}")
        return joblib.load(path)

    rf = train_source_rf(source_dataset, args)
    joblib.dump(rf, path)
    print(f"[RF] saved cached model: {path}")
    return rf


def find_candidate_tcm_files(root: str) -> list[str]:
    files = glob.glob(os.path.join(root, f"*_{SAMPLE_PCT}_v5_resampled_{BINS}", "*", "*.npy"))
    files.extend(glob.glob(os.path.join(root, f"*_{SAMPLE_PCT}*{BINS}", "*", "*.npy")))
    return sorted(set(files))


def model_name_from_tcm_path(path: str) -> str:
    return Path(path).parent.name


def dataset_dir_from_tcm_path(path: str) -> str:
    return Path(path).parent.parent.name


def predict_candidates(rf: RandomForestRegressor, args) -> list[Prediction]:
    files = find_candidate_tcm_files(args.candidate_tcm_root)
    if not files:
        raise FileNotFoundError(
            f"No candidate TCM files found under {args.candidate_tcm_root}. "
            f"Run b_resample_tcm_25bins.py first or set --candidate-tcm-root."
        )

    rows = []
    for path in files:
        x = load_flat_tcm(path, args.feat_idx)
        tree_preds = np.vstack([tree.predict(x) for tree in rf.estimators_])
        qa_preds = tree_preds.mean(axis=0)
        predicted_delta = float(qa_preds.mean())
        predicted_delta_std = float(tree_preds.mean(axis=1).std(ddof=0))
        rows.append(
            Prediction(
                rank=0,
                candidate_dataset_dir=dataset_dir_from_tcm_path(path),
                model=model_name_from_tcm_path(path),
                predicted_delta=predicted_delta,
                predicted_delta_std=predicted_delta_std,
                tcm_path=path,
            )
        )

    rows.sort(key=lambda row: row.predicted_delta, reverse=True)
    for idx, row in enumerate(rows, 1):
        row.rank = idx
    return rows


def save_outputs(predictions: list[Prediction], source_dataset: str, distances: dict[str, float], args) -> None:
    os.makedirs(args.outdir, exist_ok=True)
    json_path = os.path.join(args.outdir, "predictions.json")
    csv_path = os.path.join(args.outdir, "predictions.csv")

    payload = {
        "meta": {
            "selection_basis": "predicted_delta",
            "rf_source_dataset": source_dataset,
            "sample_pct": SAMPLE_PCT,
            "bins": BINS,
            "seed": args.seed,
            "candidate_tcm_root": args.candidate_tcm_root,
            "reference_tcm_root": args.reference_tcm_root,
            "distances": distances,
            "note": "For LLM Judge mode, compute estimated_final_score = base_judge_score * (1 + predicted_delta).",
        },
        "predictions": [row.__dict__ for row in predictions],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "candidate_dataset_dir",
                "model",
                "predicted_delta",
                "predicted_delta_std",
                "tcm_path",
            ],
        )
        writer.writeheader()
        for row in predictions:
            writer.writerow(row.__dict__)

    print(f"[SAVED] {json_path}")
    print(f"[SAVED] {csv_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Predict model improvement using nearest-dataset RF.")
    parser.add_argument("--candidate-tcm-root", default="result_b_10_resampled_25")
    parser.add_argument("--reference-tcm-root", default="nella_reference_tcm_10pct_25bins")
    parser.add_argument("--outdir", default="prediction_outputs")
    parser.add_argument("--rf-cache-dir", default="prediction_outputs/rf_cache")
    parser.add_argument("--retrain-rf", action="store_true")

    target = parser.add_mutually_exclusive_group(required=False)
    target.add_argument("--target-jsonl", help="Target NELLA training/test JSONL for similarity search.")
    target.add_argument("--target-text-file", help="Plain text file for target similarity search.")
    target.add_argument("--target-dataset", help="HF dataset name for target similarity search.")
    parser.add_argument("--target-text-limit", type=int, default=None)
    parser.add_argument("--closest-source", choices=REFERENCE_DATASETS, help="Skip embedding and force the RF source dataset.")

    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--embedding-batch-size", type=int, default=4)
    parser.add_argument("--feat-idx", type=int, nargs="*", default=FEAT_IDX)

    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dataset, distances = compute_nearest_reference(args)
    print(f"[Nearest] source_dataset={source_dataset}")

    rf = load_or_train_source_rf(source_dataset, args)
    predictions = predict_candidates(rf, args)
    save_outputs(predictions, source_dataset, distances, args)

    print("\nTop predictions:")
    for row in predictions[:10]:
        print(
            f"  #{row.rank:02d} {row.model:35s} "
            f"dataset={row.candidate_dataset_dir} "
            f"predicted_delta={row.predicted_delta:+.4f}"
        )


if __name__ == "__main__":
    main()
