# Scout Model Validator

Scout 기반 모델 검증만 실행하는 로컬 사이트입니다.

## Run

```bash
cd /root/nella
python -m uvicorn scout_site.server:app --host 127.0.0.1 --port 8091
```

Open:

```text
http://127.0.0.1:8091
```

## Input

- Target dataset: JSONL upload, local JSONL path, or direct text.
- Candidate models: HuggingFace model IDs separated by newlines or commas.
- RF source dataset: choose one of the bundled Scout reference sources, or `auto similarity`.

JSONL fields read by Scout include `text`, `instruction`, `question`, `prompt`, `input`, and `messages`.

## Pipeline

1. `a_extract_tcm_10pct.py`: extracts TCM features from 10% of target samples for each candidate model.
2. `b_resample_tcm_25bins.py`: resamples model-layer trajectories to 25 bins.
3. `c_prediction.py`: predicts fine-tuning improvement using reference TCM and RandomForest.

Artifacts are saved under:

```text
scout_site/runs/{job_id}/
```
