#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step A: extract TCM features from 10% of each dataset.

This is the cleaned first stage for Scout/NELLA integration experiments.
It loads prompts, samples a fixed 10% with a deterministic seed, runs each
model once, and saves per-question, per-layer internal-response features.

Output shape:
    [num_questions, num_transformer_layers, num_features]

Output path:
    {outdir}/{dataset_sanitized}_10_v5_raw/{model_short}/{model_short}_seed{seed}.npy
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from contextlib import nullcontext
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


SAMPLE_PCT = 10
EPS = 1e-12

FEATURES = [
    "dispersion",
    "attention_entropy",
    "head_diversity",
]

DATASETS = [
    "stanfordnlp/coqa",
]

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "tiiuae/Falcon3-1B-Instruct",
    "amd/AMD-OLMo-1B-SFT",
    "allenai/OLMo-2-0425-1B-Instruct",
    "google/gemma-3-1b-it",
    "deepseek-ai/deepseek-coder-1.3b-instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-Math-7B-Instruct",
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "tiiuae/Falcon3-7B-Instruct",
    "deepseek-ai/deepseek-llm-7b-chat",
    "deepseek-ai/deepseek-math-7b-instruct",
    "deepseek-ai/deepseek-coder-6.7b-instruct",
    "allenai/OLMo-2-1124-7B-Instruct",
]

DEFAULT_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}System: {{ m['content'] }}\n"
    "{% elif m['role'] == 'user' %}User: {{ m['content'] }}\n"
    "{% elif m['role'] == 'assistant' %}Assistant: {{ m['content'] }}\n"
    "{% endif %}"
    "{% endfor %}"
)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def short_name(model_id: str) -> str:
    return model_id.split("/")[-1]


def ds_sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def ensure_chat_template(tokenizer):
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = DEFAULT_CHAT_TEMPLATE
    return tokenizer


def load_qa_dataset(dataset_name: str, split: str = "train") -> List[str]:
    from datasets import load_dataset

    if dataset_name.startswith("mmlu_local/"):
        category = dataset_name.split("/", 1)[1]
        base_data_path = os.environ.get("MMLU_LOCAL_TRAIN_DIR", "./mmlu/data/train")
        files = glob.glob(os.path.join(base_data_path, category, "*.csv"))
        if not files:
            raise ValueError(f"No CSV files found for local MMLU category: {category}")
        ds = load_dataset(
            "csv",
            data_files=files,
            column_names=["question", "A", "B", "C", "D", "answer"],
            split="train",
        )
        return [
            f"Question: {ex['question']}\n"
            f"A. {ex['A']}\nB. {ex['B']}\nC. {ex['C']}\nD. {ex['D']}\n"
            f"Answer: {ex['answer']}"
            for ex in ds
        ]

    if dataset_name == "openai/gsm8k":
        ds = load_dataset(dataset_name, "main", split=split)
        return [f"Question: {ex['question']}\nAnswer: {ex['answer']}" for ex in ds]

    if dataset_name == "google-research-datasets/mbpp":
        ds = load_dataset(dataset_name, split=split)
        return [f"Task: {ex.get('text', '').strip()}\nCode: {ex.get('code', '').strip()}" for ex in ds]

    if dataset_name == "EleutherAI/hendrycks_math":
        subsets = [
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ]
        prompts: List[str] = []
        for subset in subsets:
            ds = load_dataset(dataset_name, subset, split=split)
            prompts.extend([f"Problem: {ex['problem']}\nSolution: {ex['solution']}" for ex in ds])
        return prompts

    if dataset_name == "stanfordnlp/coqa":
        ds = load_dataset(dataset_name, split=split)
        prompts = []
        for ex in ds:
            story = ex["story"]
            q = ex["questions"][0]
            a = ex["answers"]["input_text"][0]
            prompts.append(f"Story: {story}\nQuestion: {q}\nAnswer: {a}")
        return prompts

    if dataset_name == "newfacade/LeetCodeDataset":
        ds = load_dataset(dataset_name, split=split)
        return [f"Query: {ex['query']}\nSolution: {ex['code']}" for ex in ds]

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

    if dataset_name == "allenai/ai2_arc":
        ds = load_dataset(dataset_name, "ARC-Challenge", split=split)
        prompts = []
        for ex in ds:
            choices = "\n".join(
                f"{label}. {text}"
                for label, text in zip(ex["choices"]["label"], ex["choices"]["text"])
            )
            prompts.append(f"Question: {ex['question']}\nChoices:\n{choices}\nAnswer: {ex['answerKey']}")
        return prompts

    if dataset_name == "allenai/math_qa":
        ds = load_dataset(dataset_name, split=split)
        return [f"Problem: {ex['Problem']}\nRationale: {ex['Rationale']}\nAnswer: {ex['Rationale']}" for ex in ds]

    if dataset_name == "allenai/qasper":
        ds = load_dataset(dataset_name, split=split)
        prompts = []
        for ex in ds:
            title = (ex.get("title") or "").strip()
            qas = ex.get("qas") or {}
            questions = qas.get("question") or []
            answers_list = qas.get("answers") or []
            for q, ans_data in zip(questions, answers_list):
                q = (q or "").strip()
                if not q:
                    continue
                ans_text = ""
                if ans_data and "answer" in ans_data and ans_data["answer"]:
                    ans_info = ans_data["answer"][0]
                    ans_text = ans_info.get("free_form_answer", "") or " ".join(ans_info.get("highlight", []))
                prompt = f"Title: {title}\nQuestion: {q}" if title else f"Question: {q}"
                if ans_text:
                    prompt += f"\nAnswer: {ans_text}"
                prompts.append(prompt)
        return prompts

    if dataset_name == "qiaojin/PubMedQA":
        ds = load_dataset(dataset_name, "pqa_artificial", split=split)
        ds = ds.shuffle(seed=42).select(range(min(1000, len(ds))))
        prompts = []
        for ex in ds:
            question = (ex.get("question") or "").strip()
            context_str = " ".join(ex.get("context", {}).get("contexts", [])).strip()
            answer = ex.get("final_decision", "")
            prompt = f"Context: {context_str}\nQuestion: {question}" if context_str else f"Question: {question}"
            if answer:
                prompt += f"\nAnswer: {answer}"
            if prompt:
                prompts.append(prompt)
        return prompts

    if dataset_name == "olaph":
        file_path = "./biomistral-7b_wo-healthsearch_qa_train_iter_sft_step1.jsonl"
        prompts = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    text = json.loads(line).get("text", "")
                    if text:
                        prompts.append(text)
        except FileNotFoundError:
            print(f"[WARN] File not found: {file_path}. Skipping olaph dataset.")
        return prompts

    raise ValueError(f"Dataset {dataset_name} not supported")


def load_prompts_from_jsonl(path: str) -> List[str]:
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = (
                row.get("instruction")
                or row.get("question")
                or row.get("prompt")
                or row.get("text")
                or ""
            )
            if row.get("input"):
                prompt = f"{prompt}\n{row['input']}".strip()
            if "messages" in row:
                user_messages = [m.get("content", "") for m in row["messages"] if m.get("role") == "user"]
                if user_messages:
                    prompt = user_messages[-1]
            if prompt:
                prompts.append(prompt)
    return prompts


def sample_questions_10pct(all_questions: List[str], seed: int) -> List[str]:
    n = max(1, int(len(all_questions) * (SAMPLE_PCT / 100.0)))
    rng = random.Random(seed)
    indices = list(range(len(all_questions)))
    rng.shuffle(indices)
    return [all_questions[i] for i in indices[:n]]


def compute_dispersion(hidden: torch.Tensor) -> float:
    centered = hidden - hidden.mean(dim=0, keepdim=True)
    gram = centered @ centered.T
    gram = 0.5 * (gram + gram.T)
    try:
        evals = torch.linalg.eigvalsh(gram.cpu())
    except Exception:
        return 0.0
    evals = torch.clamp(evals, min=0.0)
    probs = evals / (evals.sum() + EPS)
    hhi = (probs * probs).sum().item()
    n = len(evals)
    return max(0.0, (1.0 - hhi) / (1.0 - 1.0 / n + EPS))


def compute_attention_entropy(attn: torch.Tensor) -> float:
    if attn.numel() == 0:
        return 0.0
    probs = attn.to(torch.float32).clamp_min(EPS)
    entropy = -(probs * torch.log(probs)).sum(dim=-1)
    return float(entropy.mean().item())


def compute_head_diversity(attn: torch.Tensor) -> float:
    if attn.dim() == 4:
        attn = attn.squeeze(0)
    heads, _, _ = attn.shape
    if heads <= 1:
        return 0.0
    flat = attn.reshape(heads, -1).to(torch.float32)
    normed = F.normalize(flat, p=2, dim=1)
    cos_sim = normed @ normed.T
    mask = ~torch.eye(heads, dtype=torch.bool, device=attn.device)
    return float((1.0 - cos_sim[mask].mean()).item())


def forward_tcm(model, tokenizer, questions, max_length: int, features: List[str], per_q_cap: int | None):
    rows = []

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    primary_device = next(model.parameters()).device
    first_param = next(model.parameters())
    amp_dtype = (
        torch.bfloat16
        if first_param.dtype == torch.bfloat16
        else torch.float16
        if first_param.dtype == torch.float16
        else None
    )
    amp_ctx = (
        torch.autocast("cuda", dtype=amp_dtype)
        if amp_dtype and primary_device.type == "cuda"
        else nullcontext()
    )

    with torch.inference_mode():
        for question in questions:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": question},
            ]
            try:
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            except Exception:
                text = f"System: You are a helpful assistant.\nUser: {question}\nAssistant:"

            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            enc = {k: v.to(primary_device) for k, v in enc.items()}

            with amp_ctx:
                out = model(
                    **enc,
                    output_hidden_states=True,
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )

            if out.hidden_states is None:
                raise RuntimeError("hidden_states is None.")
            if out.attentions is None:
                raise RuntimeError("attentions is None. Use eager attention if the model supports it.")

            layer_rows = []
            for layer_idx in range(len(out.attentions)):
                hidden_full = out.hidden_states[layer_idx + 1].squeeze(0).to(torch.float32)
                attn = out.attentions[layer_idx]

                if per_q_cap is not None and hidden_full.shape[0] > per_q_cap:
                    idx = torch.randperm(hidden_full.shape[0], device=hidden_full.device)[:per_q_cap]
                    hidden = hidden_full[idx]
                else:
                    hidden = hidden_full

                values = []
                for feature in features:
                    if feature == "dispersion":
                        values.append(compute_dispersion(hidden))
                    elif feature == "attention_entropy":
                        values.append(compute_attention_entropy(attn))
                    elif feature == "head_diversity":
                        values.append(compute_head_diversity(attn))
                    else:
                        raise ValueError(f"Unsupported feature: {feature}")
                layer_rows.append(values)

            rows.append(np.array(layer_rows, dtype=np.float32))
            del out, enc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not rows:
        return np.zeros((0, 0, len(features)), dtype=np.float32)

    min_layers = min(len(row) for row in rows)
    return np.stack([row[:min_layers] for row in rows], axis=0)


def run_once(dataset: str, model_id: str, args) -> tuple[str, bool] | None:
    seed = args.seed
    ds_dir = f"{ds_sanitize(dataset)}_{SAMPLE_PCT}_v5_raw"
    save_dir = os.path.join(args.outdir, ds_dir, short_name(model_id))
    save_path = os.path.join(save_dir, f"{short_name(model_id)}_seed{seed}.npy")

    if os.path.exists(save_path) and not args.overwrite:
        return save_path, False

    ensure_dir(save_dir)
    all_questions = load_prompts_from_jsonl(args.input_jsonl) if args.input_jsonl else load_qa_dataset(dataset, split=args.split)
    if not all_questions:
        print(f"[WARN] Empty dataset: {dataset}")
        return None

    questions = sample_questions_10pct(all_questions, seed=seed)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = ensure_chat_template(tokenizer)
    if "gemma" in model_id.lower():
        tokenizer.padding_side = "left"

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.config.output_hidden_states = True
    model.config.output_attentions = True
    model.config.use_cache = False
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    tcm = forward_tcm(
        model=model,
        tokenizer=tokenizer,
        questions=questions,
        max_length=args.max_length,
        features=args.features,
        per_q_cap=args.per_q_cap,
    )

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if tcm.size == 0:
        print(f"[WARN] Empty output for {dataset} | {model_id}")
        return None

    np.save(save_path, tcm)
    return save_path, True


def parse_args():
    parser = argparse.ArgumentParser(description="Extract fixed 10% TCM raw features.")
    parser.add_argument("--outdir", default="result_a_10_raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--per-q-cap", type=int, default=None)
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--target-name", default="nella_target")
    parser.add_argument("--models", nargs="*", default=MODELS)
    parser.add_argument("--features", nargs="*", default=FEATURES)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.outdir)
    print(f"[Step A] sample_pct={SAMPLE_PCT}, seed={args.seed}, features={args.features}")

    datasets = [args.target_name] if args.input_jsonl else args.datasets
    for dataset in datasets:
        print(f"\n===== DATASET={dataset} | SAMPLE={SAMPLE_PCT}% =====")
        pbar = tqdm(args.models, desc="models")
        for model_id in pbar:
            pbar.set_postfix_str(short_name(model_id))
            try:
                result = run_once(dataset, model_id, args)
                if result is None:
                    continue
                path, saved = result
                print(f"[SAVED] {path}" if saved else f"[SKIP] {path}")
            except Exception as exc:
                print(f"[ERROR] {dataset} | {model_id}: {exc}")


if __name__ == "__main__":
    main()
