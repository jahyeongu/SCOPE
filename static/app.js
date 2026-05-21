const healthDot = document.getElementById("healthDot");
const healthText = document.getElementById("healthText");
const healthDetail = document.getElementById("healthDetail");
const fileInput = document.getElementById("fileInput");
const uploadedPath = document.getElementById("uploadedPath");
const uploadState = document.getElementById("uploadState");
const runForm = document.getElementById("runForm");
const runButton = document.getElementById("runButton");
const jobIdLabel = document.getElementById("jobId");
const phaseLabel = document.getElementById("phaseLabel");
const percentLabel = document.getElementById("percentLabel");
const barFill = document.getElementById("barFill");
const messageLine = document.getElementById("messageLine");
const logBox = document.getElementById("logBox");
const clearLog = document.getElementById("clearLog");
const results = document.getElementById("results");
const topModel = document.getElementById("topModel");
const resultRows = document.getElementById("resultRows");
const artifactPath = document.getElementById("artifactPath");

let pollTimer = null;

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    healthDot.className = `status-dot ${data.reference_tcm_exists ? "ok" : "bad"}`;
    healthText.textContent = data.reference_tcm_exists ? "Scout runtime ready" : "Reference TCM missing";
    healthDetail.textContent = data.reference_tcm_exists
      ? data.scout_dir
      : "backend/scout/nella_reference_tcm_10pct_25bins 경로를 확인하세요.";
  } catch (err) {
    healthDot.className = "status-dot bad";
    healthText.textContent = "Server offline";
    healthDetail.textContent = String(err);
  }
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  uploadState.textContent = "업로드 중...";
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    uploadedPath.value = data.path;
    uploadState.textContent = `${data.filename} 업로드 완료 (${data.bytes.toLocaleString()} bytes)`;
  } catch (err) {
    uploadedPath.value = "";
    uploadState.textContent = `업로드 실패: ${err}`;
  }
});

clearLog.addEventListener("click", () => {
  logBox.textContent = "";
});

function modelListFromText(value) {
  return value
    .split(/[\n,]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function setProgress(job) {
  const pct = Math.max(0, Math.min(100, Number(job.percent || 0)));
  phaseLabel.textContent = job.phase || "running";
  percentLabel.textContent = `${pct}%`;
  barFill.style.width = `${pct}%`;
  messageLine.textContent = job.message || "";
  logBox.textContent = (job.logs || []).join("\n");
  logBox.scrollTop = logBox.scrollHeight;
}

function renderResults(result) {
  if (!result) return;
  results.hidden = false;
  topModel.textContent = result.top_model || "-";
  resultRows.innerHTML = "";
  for (const row of result.predictions || []) {
    const tr = document.createElement("tr");
    const delta = Number(row.predicted_delta || 0);
    const std = row.predicted_delta_std == null ? null : Number(row.predicted_delta_std);
    tr.innerHTML = `
      <td>#${row.rank}</td>
      <td>${row.model}</td>
      <td>${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(2)}%</td>
      <td>${std == null ? "-" : std.toFixed(4)}</td>
    `;
    resultRows.appendChild(tr);
  }
  artifactPath.textContent = `predictions.json: ${result.artifacts?.predictions_json || ""}`;
}

async function pollJob(jobId) {
  const res = await fetch(`/api/jobs/${jobId}`);
  if (!res.ok) throw new Error(await res.text());
  const job = await res.json();
  setProgress(job);
  if (job.status === "completed") {
    runButton.disabled = false;
    runButton.textContent = "Scout 검증 시작";
    renderResults(job.result);
    clearInterval(pollTimer);
    pollTimer = null;
  }
  if (job.status === "error") {
    runButton.disabled = false;
    runButton.textContent = "Scout 검증 시작";
    messageLine.textContent = job.error || "실행 실패";
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

runForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  results.hidden = true;
  resultRows.innerHTML = "";

  const pathValue = document.getElementById("targetPath").value.trim() || uploadedPath.value.trim();
  const textValue = document.getElementById("targetText").value.trim();
  const payload = {
    model_ids: modelListFromText(document.getElementById("modelIds").value),
    target_jsonl_path: pathValue || null,
    target_text: pathValue ? null : textValue || null,
    target_name: document.getElementById("targetName").value.trim() || "scout_target",
    closest_source: document.getElementById("closestSource").value,
    dtype: document.getElementById("dtype").value,
    max_length: Number(document.getElementById("maxLength").value || 1024),
    seed: Number(document.getElementById("seed").value || 42),
  };

  if (payload.model_ids.length === 0) {
    messageLine.textContent = "후보 모델 ID를 하나 이상 입력하세요.";
    return;
  }
  if (!payload.target_jsonl_path && !payload.target_text) {
    messageLine.textContent = "JSONL 업로드, 로컬 경로, 텍스트 입력 중 하나가 필요합니다.";
    return;
  }

  runButton.disabled = true;
  runButton.textContent = "실행 중...";
  logBox.textContent = "";
  setProgress({ phase: "queued", percent: 0, message: "작업을 등록하고 있습니다.", logs: [] });

  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    jobIdLabel.textContent = data.job_id;
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(() => pollJob(data.job_id).catch((err) => {
      messageLine.textContent = String(err);
    }), 1500);
    await pollJob(data.job_id);
  } catch (err) {
    runButton.disabled = false;
    runButton.textContent = "Scout 검증 시작";
    messageLine.textContent = `시작 실패: ${err}`;
  }
});

checkHealth();
