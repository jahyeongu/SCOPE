from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict


SITE_DIR = Path(__file__).resolve().parent
SCOUT_DIR = Path(os.environ.get("SCOUT_DIR", SITE_DIR / "scout")).resolve()
REFERENCE_TCM_DIR = SCOUT_DIR / "nella_reference_tcm_10pct_25bins"
RUNS_DIR = SITE_DIR / "runs"
UPLOADS_DIR = SITE_DIR / "uploads"

for path in (RUNS_DIR, UPLOADS_DIR):
    path.mkdir(parents=True, exist_ok=True)


class RunRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_ids: list[str]
    target_jsonl_path: str | None = None
    target_text: str | None = None
    target_name: str = "scout_target"
    closest_source: Literal["auto", "openbookqa", "mathqa", "pubmedqa", "coqa", "gsm8k", "olaph"] = "coqa"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    max_length: int = 1024
    per_q_cap: int | None = None
    seed: int = 42


@dataclass
class Job:
    id: str
    status: str = "queued"
    phase: str = "queued"
    percent: int = 0
    message: str = "Waiting to start"
    logs: list[str] = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def push(self, line: str) -> None:
        clean = line.rstrip()
        if not clean:
            return
        self.logs.append(clean)
        self.logs = self.logs[-500:]
        self.message = clean[-300:]
        self.updated_at = time.time()


jobs: dict[str, Job] = {}

app = FastAPI(title="Scout Validator", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=SITE_DIR / "static"), name="static")


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return safe[:80] or "scout_target"


def _normalize_models(model_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    models: list[str] = []
    for raw in model_ids:
        model = raw.strip()
        if model and model not in seen:
            seen.add(model)
            models.append(model)
    if not models:
        raise HTTPException(400, detail="At least one model ID is required.")
    return models


def _jsonl_from_text(text: str, out_path: Path) -> Path:
    chunks = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not chunks and text.strip():
        chunks = [text.strip()]
    if not chunks:
        raise HTTPException(400, detail="Target text is empty.")
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
    return out_path


def _resolve_target_jsonl(req: RunRequest, job_id: str) -> Path:
    if req.target_jsonl_path:
        path = Path(req.target_jsonl_path).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            raise HTTPException(400, detail=f"Target JSONL path not found: {path}")
        return path
    if req.target_text:
        return _jsonl_from_text(req.target_text, UPLOADS_DIR / f"{job_id}.jsonl")
    raise HTTPException(400, detail="Provide target_jsonl_path or target_text.")


async def _run_step(job: Job, phase: str, percent_start: int, percent_end: int, cmd: list[str]) -> None:
    job.phase = phase
    job.percent = percent_start
    job.status = "running"
    job.updated_at = time.time()
    job.push(f"$ {' '.join(cmd)}")

    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "OLAPH_JSONL": str(SCOUT_DIR / "biomistral-7b_wo-healthsearch_qa_train_iter_sft_step1.jsonl"),
    }
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(SCOUT_DIR),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    while True:
        line = await proc.stdout.readline()
        if not line:
            break
        job.push(line.decode(errors="replace"))
        if job.percent < percent_end - 1:
            job.percent += 1
    code = await proc.wait()
    if code != 0:
        raise RuntimeError(f"{phase} failed with exit code {code}")
    job.percent = percent_end
    job.updated_at = time.time()


async def _run_job(job_id: str, req: RunRequest) -> None:
    job = jobs[job_id]
    try:
        models = _normalize_models(req.model_ids)
        target_jsonl = _resolve_target_jsonl(req, job_id)
        target_name = _safe_name(req.target_name)

        run_root = RUNS_DIR / job_id
        raw_dir = run_root / "raw_tcm"
        resampled_dir = run_root / "resampled_tcm"
        prediction_dir = run_root / "prediction"
        rf_cache_dir = run_root / "rf_cache"
        for path in (raw_dir, resampled_dir, prediction_dir, rf_cache_dir):
            path.mkdir(parents=True, exist_ok=True)

        extract_cmd = [
            sys.executable,
            "a_extract_tcm_10pct.py",
            "--input-jsonl",
            str(target_jsonl),
            "--target-name",
            target_name,
            "--outdir",
            str(raw_dir),
            "--seed",
            str(req.seed),
            "--dtype",
            req.dtype,
            "--max-length",
            str(req.max_length),
            "--models",
            *models,
        ]
        if req.per_q_cap:
            extract_cmd.extend(["--per-q-cap", str(req.per_q_cap)])
        await _run_step(job, "extract_tcm", 5, 58, extract_cmd)

        await _run_step(
            job,
            "resample_tcm",
            60,
            72,
            [
                sys.executable,
                "b_resample_tcm_25bins.py",
                "--src-root",
                str(raw_dir),
                "--out-root",
                str(resampled_dir),
                "--overwrite",
            ],
        )

        prediction_cmd = [
            sys.executable,
            "c_prediction.py",
            "--target-jsonl",
            str(target_jsonl),
            "--candidate-tcm-root",
            str(resampled_dir),
            "--reference-tcm-root",
            str(REFERENCE_TCM_DIR),
            "--outdir",
            str(prediction_dir),
            "--rf-cache-dir",
            str(rf_cache_dir),
            "--seed",
            str(req.seed),
        ]
        if req.closest_source != "auto":
            prediction_cmd.extend(["--closest-source", req.closest_source])
        await _run_step(job, "predict", 74, 96, prediction_cmd)

        prediction_path = prediction_dir / "predictions.json"
        if not prediction_path.exists():
            raise RuntimeError("Prediction output was not created.")
        payload = json.loads(prediction_path.read_text(encoding="utf-8"))
        predictions = payload.get("predictions", [])
        predictions = [p for p in predictions if str(p.get("model", "")).strip()]
        predictions.sort(key=lambda row: int(row.get("rank") or 999))
        for idx, row in enumerate(predictions, 1):
            row["rank"] = idx

        job.result = {
            "job_id": job_id,
            "target_jsonl": str(target_jsonl),
            "artifacts": {
                "raw_tcm_dir": str(raw_dir),
                "resampled_tcm_dir": str(resampled_dir),
                "prediction_dir": str(prediction_dir),
                "predictions_json": str(prediction_path),
                "predictions_csv": str(prediction_dir / "predictions.csv"),
            },
            "meta": payload.get("meta", {}),
            "predictions": predictions,
            "top_model": predictions[0]["model"] if predictions else None,
        }
        job.phase = "done"
        job.percent = 100
        job.status = "completed"
        job.message = "Scout validation completed"
        job.updated_at = time.time()
    except Exception as exc:
        job.status = "error"
        job.phase = "error"
        job.error = str(exc)
        job.message = str(exc)
        job.updated_at = time.time()
        job.push(f"[ERROR] {exc}")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(SITE_DIR / "static" / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "scout_dir": str(SCOUT_DIR),
        "reference_tcm_exists": REFERENCE_TCM_DIR.exists(),
    }


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "dataset.jsonl").suffix or ".jsonl"
    target = UPLOADS_DIR / f"{uuid.uuid4().hex}{suffix}"
    content = await file.read()
    if not content:
        raise HTTPException(400, detail="Uploaded file is empty.")
    target.write_bytes(content)
    return {"path": str(target), "filename": file.filename, "bytes": len(content)}


@app.post("/api/run")
async def run_validation(req: RunRequest) -> dict:
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = Job(id=job_id)
    asyncio.create_task(_run_job(job_id, req))
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, detail="Job not found.")
    return {
        "id": job.id,
        "status": job.status,
        "phase": job.phase,
        "percent": job.percent,
        "message": job.message,
        "logs": job.logs[-200:],
        "result": job.result,
        "error": job.error,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }
