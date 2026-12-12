const $ = (id) => document.getElementById(id);
const pct = (v) => (v * 100).toFixed(1) + "%";
const MAX_BATCH = 20;
let pollTimer = null;
let camStream = null;

function showError(msg) { $("error").textContent = msg; $("error").hidden = !msg; }
function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

/* ===================== 1. training ===================== */
function drawChart(canvas, series, fixedMax) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height;
  const style = getComputedStyle(document.body);
  const text = style.color, grid = style.getPropertyValue("--line").trim();
  const colors = [style.getPropertyValue("--accent").trim(), style.getPropertyValue("--accent2").trim()];
  const pad = { l: 38, r: 10, t: 10, b: 24 };
  ctx.clearRect(0, 0, W, H);
  const n = Math.max(...series.map((s) => s.length));
  if (!n) return;
  const maxV = fixedMax || Math.max(0.1, ...series.flat()) * 1.1;
  const X = (i) => pad.l + (n === 1 ? 0.5 : i / (n - 1)) * (W - pad.l - pad.r);
  const Y = (v) => H - pad.b - (v / maxV) * (H - pad.t - pad.b);
  ctx.font = "11px system-ui"; ctx.fillStyle = text; ctx.strokeStyle = grid; ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const v = (maxV * k) / 4, y = Y(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(v.toFixed(2), 4, y + 4);
  }
  for (let i = 0; i < n; i++) ctx.fillText(String(i + 1), X(i) - 3, H - 8);
  series.forEach((s, si) => {
    ctx.strokeStyle = ctx.fillStyle = colors[si]; ctx.lineWidth = 2;
    ctx.beginPath();
    s.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.stroke();
    s.forEach((v, i) => { ctx.beginPath(); ctx.arc(X(i), Y(v), 3, 0, 7); ctx.fill(); });
  });
}

function renderStatus(s) {
  $("n-real").textContent = s.dataset.real;
  $("n-fake").textContent = s.dataset.fake;
  const t = s.train, running = t.status === "running";
  $("btn-train").disabled = running;
  $("progress").hidden = !running;
  if (running) $("bar").style.width = (t.epochs ? (t.epoch / t.epochs) * 100 : 0) + "%";
  $("train-msg").textContent = t.status === "idle" ? (s.model_ready ? "A trained model is ready." : "No trained model yet.") : t.message;

  const h = t.history || [];
  $("charts").hidden = $("legend").hidden = h.length === 0;
  if (h.length) {
    drawChart($("chart-acc"), [h.map((e) => e.acc), h.map((e) => e.val_acc)], 1);
    drawChart($("chart-loss"), [h.map((e) => e.loss), h.map((e) => e.val_loss)]);
  }

  const m = t.metrics || s.metrics;
  $("metrics").hidden = !m;
  if (m) {
    $("m-acc").textContent = pct(m.accuracy); $("m-prec").textContent = pct(m.precision);
    $("m-rec").textContent = pct(m.recall); $("m-f1").textContent = pct(m.f1);
    $("cm00").textContent = m.confusion_matrix[0][0]; $("cm01").textContent = m.confusion_matrix[0][1];
    $("cm10").textContent = m.confusion_matrix[1][0]; $("cm11").textContent = m.confusion_matrix[1][1];
  }
  return running;
}

async function refreshStatus() {
  const s = await (await fetch("/api/status")).json();
  if (renderStatus(s)) { pollTimer = pollTimer || setInterval(refreshStatus, 1500); }
  else if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

$("btn-train").addEventListener("click", async () => {
  const res = await fetch("/api/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ epochs: +$("epochs").value || 10 }) });
  if (!res.ok) { $("train-msg").textContent = (await res.json()).error; return; }
  $("train-msg").textContent = "Starting...";
  setTimeout(refreshStatus, 300);
});

/* ===================== 2. classify ===================== */
async function classifyFile(file, { explain = true, save = true } = {}) {
  const body = new FormData();
  body.append("image", file, file.name || "image.jpg");
  body.append("explain", explain ? "1" : "0");
  body.append("save", save ? "1" : "0");
  const res = await fetch("/api/classify", { method: "POST", body });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function showResult(d, file) {
  $("verdict").textContent = `Image contains: ${d.label} (${d.confidence}%)`;
  $("verdict").className = d.is_fake ? "fake" : "real";
  $("noface").hidden = d.face_found;
  // animate the bars from 0
  ["real", "fake"].forEach((k) => { $("pb-" + k).style.width = "0"; $("pv-" + k).textContent = d.probs[k] + "%"; });
  requestAnimationFrame(() => requestAnimationFrame(() => ["real", "fake"].forEach((k) => { $("pb-" + k).style.width = d.probs[k] + "%"; })));

  $("img-orig").src = URL.createObjectURL(file);
  $("cmp-face").src = $("heat-face").src = d.face_image;
  $("cmp-lbp").src = d.lbp_image;
  $("heat-map").src = d.heatmap || "";
  $("cmp-range").value = 50; updateCompare();
  $("result").hidden = false;
}

function updateCompare() { $("cmp-lbp").style.clipPath = `inset(0 0 0 ${$("cmp-range").value}%)`; }
$("cmp-range").addEventListener("input", updateCompare);
$("heat-range").addEventListener("input", () => { $("heat-map").style.opacity = $("heat-range").value / 100; });

async function handleFiles(fileList) {
  const files = [...fileList].filter((f) => f.type.startsWith("image/")).slice(0, MAX_BATCH);
  if (!files.length) { showError("Please choose image files."); return; }
  showError(""); $("result").hidden = true; $("batch").hidden = true;

  if (files.length === 1) {
    $("loading").hidden = false;
    try { showResult(await classifyFile(files[0]), files[0]); loadHistory(); }
    catch (e) { showError(e.message); }
    finally { $("loading").hidden = true; }
    return;
  }

  // batch mode
  const grid = $("batch-grid"); grid.replaceChildren();
  $("batch").hidden = false;
  const counts = { fake: 0, real: 0, err: 0 };
  const cards = files.map((f) => {
    const label = el("span", { textContent: "waiting..." });
    const card = el("button", { type: "button", className: "bitem pending", title: f.name },
      el("img", { src: URL.createObjectURL(f), alt: "", onerror() { this.style.visibility = "hidden"; } }), label);
    card.addEventListener("click", async () => {
      document.querySelectorAll(".bitem").forEach((c) => c.classList.remove("selected"));
      card.classList.add("selected");
      showError("");
      try { showResult(await classifyFile(f, { save: false }), f); $("result").scrollIntoView({ behavior: "smooth", block: "nearest" }); }
      catch (e) { showError(e.message); }
    });
    grid.append(card);
    return { card, label };
  });
  const summary = () => ($("batch-summary").textContent = `${counts.fake} fake, ${counts.real} real${counts.err ? `, ${counts.err} failed` : ""} of ${files.length}`);
  summary();
  for (let i = 0; i < files.length; i++) {
    const { card, label } = cards[i];
    try {
      const d = await classifyFile(files[i], { explain: false });
      card.className = "bitem " + (d.is_fake ? "fake" : "real");
      label.textContent = `${d.is_fake ? "Fake" : "Real"} ${d.confidence}%`;
      counts[d.is_fake ? "fake" : "real"]++;
    } catch (e) {
      card.className = "bitem err"; label.textContent = "error"; card.title = e.message; counts.err++;
      if (/No trained model/.test(e.message)) { showError(e.message); break; }
    }
    summary();
  }
  loadHistory();
}

/* upload sources: choose, drag & drop, paste */
const drop = $("drop"), fileInput = $("file");
drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener("change", () => { if (fileInput.files.length) handleFiles(fileInput.files); fileInput.value = ""; });
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => handleFiles(ev.dataTransfer.files));
document.addEventListener("paste", (ev) => {
  const files = [...(ev.clipboardData?.items || [])].filter((i) => i.type.startsWith("image/")).map((i) => i.getAsFile()).filter(Boolean);
  if (files.length) handleFiles(files);
});

/* camera */
async function openCamera() {
  showError("");
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    $("video").srcObject = camStream;
    $("camera").hidden = false;
  } catch (e) {
    showError("Camera not available: " + (e.message || e.name) + ". Allow camera access in the browser and use http://127.0.0.1:5000.");
  }
}
function closeCamera() {
  camStream?.getTracks().forEach((t) => t.stop());
  camStream = null; $("video").srcObject = null; $("camera").hidden = true;
}
$("btn-cam").addEventListener("click", openCamera);
$("btn-cam-close").addEventListener("click", closeCamera);
$("btn-snap").addEventListener("click", () => {
  const v = $("video");
  if (!v.videoWidth) return;
  const c = el("canvas"); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob((blob) => { closeCamera(); handleFiles([new File([blob], "camera.jpg", { type: "image/jpeg" })]); }, "image/jpeg", 0.92);
});

/* ===================== history ===================== */
async function loadHistory() {
  const rows = await (await fetch("/api/history")).json();
  $("history").querySelector("tbody").replaceChildren(...rows.map((r) =>
    el("tr", {}, ...[r.id, r.filename, r.label, (r.confidence * 100).toFixed(1) + "%", r.created_at].map((v) => el("td", { textContent: v })))));
  $("no-history").hidden = rows.length > 0;
  $("history").hidden = rows.length === 0;
}
$("btn-clear").addEventListener("click", async () => { await fetch("/api/history", { method: "DELETE" }); loadHistory(); });

refreshStatus(); loadHistory();