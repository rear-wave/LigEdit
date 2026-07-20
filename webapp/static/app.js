"use strict";

const state = {
  config: null,
  dataset: "train",
  files: [],
  fileTotal: 0,
  fileQuery: "",
  currentFile: null,
  pieces: [],
  currentPiece: null,
  checked: new Set(),
  deleted: new Set(),
  zoomY: 1,
  plot: null,
  searchTimer: null,
  filesCollapsed: false,
  dragDepth: 0,
  fileRequestToken: 0,
  selectionRequestToken: 0,
};

const $ = (id) => document.getElementById(id);

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json") ? await response.json() : null;
  if (!response.ok) throw new Error(payload?.detail || `请求失败 (${response.status})`);
  return payload;
}

function encodePath(path) {
  return path.split("/").map(encodeURIComponent).join("/");
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

function toast(message, error = false) {
  const element = $("toast");
  element.textContent = message;
  element.classList.toggle("error", error);
  element.classList.remove("hidden");
  clearTimeout(element._timer);
  element._timer = setTimeout(() => element.classList.add("hidden"), 3500);
}

function setBusy(message) {
  $("pieceList").className = "piece-list empty-state";
  $("pieceList").textContent = message;
}

async function initialize() {
  bindEvents();
  try {
    state.config = await api("/api/config");
    renderDatasetTabs();
    renderLabelButtons();
    setFilesCollapsed(false);
    await Promise.all([loadFiles(false), refreshHealth()]);
    setInterval(refreshHealth, 4000);
  } catch (error) {
    $("serverStatus").textContent = "连接失败";
    $("serverStatus").className = "status-pill error";
    toast(error.message, true);
  }
}

function bindEvents() {
  $("fileSearch").addEventListener("input", (event) => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => {
      state.fileQuery = event.target.value;
      loadFiles(false);
    }, 250);
  });
  $("pieceSearch").addEventListener("input", renderPieces);
  $("loadMoreButton").addEventListener("click", () => loadFiles(true));
  $("collapseFilesButton").addEventListener("click", () => {
    setFilesCollapsed(!state.filesCollapsed);
  });
  $("closeLigButton").addEventListener("click", closeLig);
  $("importFileButton").addEventListener("click", () => $("uploadInput").click());
  $("uploadInput").addEventListener("change", (event) => {
    const files = [...event.target.files];
    event.target.value = "";
    uploadFiles(files);
  });
  $("importCorrectedButton").addEventListener("click", importCorrectedPieces);
  bindFileDrop();
  $("selectAllButton").addEventListener("click", () => {
    state.pieces.forEach((piece) => state.checked.add(piece.index));
    renderPieces();
  });
  $("clearSelectionButton").addEventListener("click", () => {
    state.checked.clear();
    renderPieces();
  });
  $("exportCheckedButton").addEventListener("click", () => exportPieces("checked"));
  $("exportRemainingButton").addEventListener("click", () => exportPieces("remaining"));
  $("cancelCorrectionButton").addEventListener("click", cancelCurrentCorrection);
  document.addEventListener("click", () => $("contextMenu").classList.add("hidden"));
  const canvas = $("waveformCanvas");
  canvas.addEventListener("wheel", (event) => {
    if (!state.plot) return;
    event.preventDefault();
    state.zoomY = Math.min(20, Math.max(.25, state.zoomY * (event.deltaY < 0 ? 1.2 : .84)));
    drawPlot();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => { state.zoomY = 1; drawPlot(); });
  new ResizeObserver(drawPlot).observe($("canvasWrap"));
  window.addEventListener("resize", () => {
    if (window.innerWidth <= 700 && state.filesCollapsed) {
      setFilesCollapsed(false);
    }
  });
}

function setFilesCollapsed(collapsed) {
  state.filesCollapsed = Boolean(collapsed && window.innerWidth > 700);
  $("workspace").classList.toggle("files-collapsed", state.filesCollapsed);
  const button = $("collapseFilesButton");
  button.title = state.filesCollapsed ? "展开数据文件栏" : "收起数据文件栏";
  button.setAttribute("aria-label", button.title);
  button.textContent = state.filesCollapsed ? "☰" : "‹";
}

function bindFileDrop() {
  const zone = $("pieceDropZone");
  const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files");
  zone.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    state.dragDepth += 1;
    $("dropOverlay").classList.remove("hidden");
  });
  zone.addEventListener("dragover", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  });
  zone.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    state.dragDepth = Math.max(0, state.dragDepth - 1);
    if (!state.dragDepth) $("dropOverlay").classList.add("hidden");
  });
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    state.dragDepth = 0;
    $("dropOverlay").classList.add("hidden");
    uploadFiles([...(event.dataTransfer?.files || [])]);
  });
}

function renderDatasetTabs() {
  const container = $("datasetTabs");
  container.replaceChildren();
  state.config.datasets.forEach((dataset) => {
    const button = document.createElement("button");
    button.className = `tab${dataset.id === state.dataset ? " active" : ""}`;
    button.textContent = dataset.label;
    button.addEventListener("click", () => {
      releaseCurrentDocument();
      state.dataset = dataset.id;
      resetOpenFile(false);
      renderDatasetTabs();
      loadFiles(false);
    });
    container.append(button);
  });
}

async function loadFiles(append) {
  const offset = append ? state.files.length : 0;
  if (!append) {
    state.files = [];
    $("fileList").className = "file-list empty-state";
    $("fileList").textContent = "正在读取文件…";
  }
  try {
    const params = new URLSearchParams({
      dataset: state.dataset, query: state.fileQuery, offset: String(offset), limit: "300",
    });
    const result = await api(`/api/files?${params}`);
    state.files = append ? state.files.concat(result.files) : result.files;
    state.fileTotal = result.total;
    renderFiles();
  } catch (error) {
    $("fileList").textContent = error.message;
    toast(error.message, true);
  }
}

function renderFiles() {
  const list = $("fileList");
  list.className = "file-list";
  list.replaceChildren();
  if (!state.files.length) {
    list.className = "file-list empty-state";
    list.textContent = "没有找到 .lig 文件";
  }
  state.files.forEach((file) => {
    const button = document.createElement("button");
    button.className = `file-item${state.currentFile === file.path ? " active" : ""}`;
    button.title = file.path;
    button.innerHTML = `<span class="file-icon">ϟ</span><span class="file-copy"><strong>${escapeHtml(file.name)}</strong><small>${escapeHtml(file.path)} · ${formatBytes(file.size)}</small></span>`;
    button.addEventListener("click", () => openFile(file.path));
    list.append(button);
  });
  $("fileCount").textContent = `${state.files.length}/${state.fileTotal}`;
  $("loadMoreButton").classList.toggle("hidden", state.files.length >= state.fileTotal);
}

async function openFile(path) {
  if (state.currentFile && state.currentFile !== path) {
    releaseCurrentDocument();
  }
  const requestToken = ++state.fileRequestToken;
  state.selectionRequestToken += 1;
  state.currentFile = path;
  state.currentPiece = null;
  state.checked.clear();
  state.deleted.clear();
  renderFiles();
  setBusy("正在解析并分类波形…");
  $("currentFileTitle").textContent = path.split("/").pop();
  $("closeLigButton").disabled = false;
  try {
    const result = await api(`/api/files/${state.dataset}/${encodePath(path)}/pieces`);
    if (requestToken !== state.fileRequestToken || state.currentFile !== path) return;
    state.pieces = result.pieces;
    $("pieceCount").textContent = result.piece_count;
    renderPieces();
    setFilesCollapsed(true);
    if (state.pieces.length) selectPiece(state.pieces[0].index);
  } catch (error) {
    if (requestToken !== state.fileRequestToken) return;
    setBusy(error.message);
    toast(error.message, true);
  }
}

function releaseCurrentDocument() {
  if (!state.currentFile) return;
  const dataset = state.dataset;
  const path = state.currentFile;
  api(`/api/files/${dataset}/${encodePath(path)}/session`, {
    method: "DELETE",
  }).catch(() => {});
}

function resetOpenFile(expandFiles = true) {
  state.fileRequestToken += 1;
  state.selectionRequestToken += 1;
  state.currentFile = null;
  state.pieces = [];
  state.currentPiece = null;
  state.checked.clear();
  state.deleted.clear();
  state.plot = null;
  $("currentFileTitle").textContent = "波形片段";
  $("pieceCount").textContent = "0";
  $("closeLigButton").disabled = true;
  $("pieceList").className = "piece-list empty-state";
  $("pieceList").textContent = "请选择一个 .lig 文件";
  renderFiles();
  clearDetail();
  if (expandFiles) setFilesCollapsed(false);
}

async function closeLig() {
  if (!state.currentFile) return;
  const name = state.currentFile.split("/").pop();
  releaseCurrentDocument();
  resetOpenFile(true);
  toast(`已关闭 ${name}`);
}

function renderPieces() {
  const query = $("pieceSearch").value.trim().toLowerCase();
  const pieces = state.pieces.filter((piece) => {
    const classification = piece.classification || {};
    return !query || `${piece.display_time} ${piece.daynight} ${classification.label || ""} ${classification.base_label || ""}`.toLowerCase().includes(query);
  });
  const list = $("pieceList");
  list.className = "piece-list";
  list.replaceChildren();
  if (!pieces.length) {
    list.className = "piece-list empty-state";
    list.textContent = state.currentFile ? "没有匹配的片段" : "请选择一个 .lig 文件";
    return;
  }
  pieces.forEach((piece) => {
    const row = document.createElement("div");
    const corrected = piece.classification?.source && piece.classification.source !== "base";
    row.className = `piece-row${state.currentPiece?.index === piece.index ? " active" : ""}${state.deleted.has(piece.index) ? " deleted" : ""}`;
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = state.checked.has(piece.index);
    checkbox.addEventListener("click", (event) => {
      event.stopPropagation();
      checkbox.checked ? state.checked.add(piece.index) : state.checked.delete(piece.index);
    });
    const copy = document.createElement("div");
    copy.className = "piece-time";
    copy.innerHTML = `<strong>${escapeHtml(piece.display_time)}</strong><small>#${piece.index + 1} · ${piece.daynight} · ${piece.sample_count} 点</small>`;
    const tag = document.createElement("span");
    tag.className = `class-tag${corrected ? " corrected" : ""}`;
    const mainLabel = piece.classification?.main_model?.label || piece.classification?.base_label || "—";
    const correctionLabel = piece.classification?.correction_model?.label || piece.classification?.label || "—";
    tag.textContent = `${mainLabel} → ${correctionLabel}`;
    tag.title = `主模型 ${mainLabel}；纠错模型 ${correctionLabel}`;
    row.append(checkbox, copy, tag);
    row.addEventListener("click", () => selectPiece(piece.index));
    row.addEventListener("dblclick", () => {
      state.checked.has(piece.index) ? state.checked.delete(piece.index) : state.checked.add(piece.index);
      renderPieces();
    });
    row.addEventListener("contextmenu", (event) => showContextMenu(event, piece));
    list.append(row);
  });
}

async function selectPiece(index) {
  if (!state.currentFile) return;
  const requestToken = ++state.selectionRequestToken;
  const selectedFile = state.currentFile;
  const selectedDataset = state.dataset;
  try {
    const detail = await api(`/api/files/${selectedDataset}/${encodePath(selectedFile)}/piece/${index}`);
    if (
      requestToken !== state.selectionRequestToken
      || state.currentFile !== selectedFile
      || state.dataset !== selectedDataset
    ) return;
    state.currentPiece = detail;
    state.zoomY = 1;
    renderPieces();
    renderDetail();
  } catch (error) {
    if (requestToken !== state.selectionRequestToken) return;
    toast(error.message, true);
  }
}

function renderDetail() {
  const piece = state.currentPiece;
  if (!piece) return clearDetail();
  $("pieceTitle").textContent = `${piece.display_time} · #${piece.index + 1}`;
  $("pieceSubtitle").textContent = `${state.currentFile} · ${piece.daynight}`;
  const classification = piece.classification;
  const main = classification.main_model || { label: classification.base_label, confidence: classification.confidence, probabilities: classification.probabilities };
  const correction = classification.correction_model || { label: classification.label, source: classification.source, similarity: classification.similarity };
  $("mainModelLabel").textContent = main.label;
  $("mainModelMeta").textContent = `置信度 ${(main.confidence * 100).toFixed(1)}%`;
  $("correctionModelLabel").textContent = correction.label;
  const sourceNames = { base: "基础模型", manual_exact: "人工纠正", adapter: "纠错模型" };
  const similarity = correction.similarity === null || correction.similarity === undefined ? "" : ` · 相似度 ${(correction.similarity * 100).toFixed(1)}%`;
  $("correctionModelMeta").textContent = `${sourceNames[correction.source] || correction.source}${similarity}`;
  $("sourceBadge").textContent = sourceNames[classification.source] || classification.source;
  $("sourceBadge").style.background = classification.source === "base" ? "#edf1f3" : "#fce8e3";
  $("sourceBadge").style.color = classification.source === "base" ? "#617078" : "#a73520";
  renderProbabilities(main.probabilities);
  $("cancelCorrectionButton").classList.toggle("hidden", classification.source !== "manual_exact");
  const metadata = { "发生时间": piece.display_time, "昼夜": piece.daynight, "原始点数": piece.waveform.original_sample_count, ...piece.metadata };
  const list = $("metadataList");
  list.replaceChildren();
  Object.entries(metadata).forEach(([key, value]) => {
    const term = document.createElement("dt"); term.textContent = metadataLabel(key);
    const detailElement = document.createElement("dd"); detailElement.textContent = value ?? "—";
    list.append(term, detailElement);
  });
  state.plot = piece.waveform;
  $("plotEmpty").classList.add("hidden");
  drawPlot();
}

function renderProbabilities(probabilities) {
  const container = $("probabilityBars");
  container.replaceChildren();
  Object.entries(probabilities).forEach(([label, value]) => {
    const row = document.createElement("div");
    row.className = "probability-row";
    row.innerHTML = `<strong>${label}</strong><span class="bar-track"><span class="bar-value" style="width:${Math.max(0, Math.min(100, value * 100))}%"></span></span><span>${(value * 100).toFixed(1)}%</span>`;
    container.append(row);
  });
}

function renderLabelButtons() {
  const container = $("labelButtons");
  container.replaceChildren();
  state.config.classes.forEach((label) => {
    const button = document.createElement("button");
    button.className = "label-button";
    button.textContent = label;
    button.addEventListener("click", () => correctPiece(state.currentPiece?.index, label));
    container.append(button);
  });
}

async function correctPiece(index, label) {
  if (index === null || index === undefined || !state.currentFile) return;
  try {
    await api("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset: state.dataset, path: state.currentFile, piece_index: index, corrected_label: label }),
    });
    const summary = state.pieces.find((piece) => piece.index === index);
    if (summary?.classification) {
      summary.classification.label = label;
      summary.classification.source = "manual_exact";
      summary.classification.correction_model = {
        ...(summary.classification.correction_model || {}),
        label,
        applied: true,
        source: "manual_exact",
        similarity: null,
      };
    }
    toast(`已记录：#${index + 1} → ${label}`);
    await selectPiece(index);
    refreshHealth();
  } catch (error) { toast(error.message, true); }
}

async function cancelCurrentCorrection() {
  if (!state.currentPiece) return;
  const pieceIndex = state.currentPiece.index;
  try {
    await api(`/api/feedback/${state.currentPiece.waveform_hash}`, { method: "DELETE" });
    toast("已取消本条人工纠错");
    await openFile(state.currentFile);
    await selectPiece(pieceIndex);
  } catch (error) { toast(error.message, true); }
}

function showContextMenu(event, piece) {
  event.preventDefault();
  const menu = $("contextMenu");
  menu.replaceChildren();
  const preview = menuButton("预览波形", () => selectPiece(piece.index));
  const check = menuButton(state.checked.has(piece.index) ? "取消勾选" : "勾选", () => {
    state.checked.has(piece.index) ? state.checked.delete(piece.index) : state.checked.add(piece.index);
    renderPieces();
  });
  const remove = menuButton(state.deleted.has(piece.index) ? "撤销删除标记" : "标记删除", () => {
    state.deleted.has(piece.index) ? state.deleted.delete(piece.index) : state.deleted.add(piece.index);
    renderPieces();
  });
  menu.append(preview, check, remove, document.createElement("hr"));
  state.config.classes.forEach((label) => menu.append(menuButton(`纠正为 ${label}`, () => correctPiece(piece.index, label))));
  menu.style.left = `${Math.min(event.clientX, window.innerWidth - 190)}px`;
  menu.style.top = `${Math.min(event.clientY, window.innerHeight - 260)}px`;
  menu.classList.remove("hidden");
}

function menuButton(label, callback) {
  const button = document.createElement("button");
  button.textContent = label;
  button.addEventListener("click", callback);
  return button;
}

async function refreshHealth() {
  try {
    const result = await api("/api/health");
    $("serverStatus").textContent = "服务器在线";
    $("serverStatus").className = "status-pill online";
    updateTrainingStatus(result.training);
  } catch (_error) {
    $("serverStatus").textContent = "服务器离线";
    $("serverStatus").className = "status-pill error";
  }
}

function updateTrainingStatus(training) {
  const labels = { activated: "模型已激活", pending: "有待训练纠错", queued: "训练已排队", retained: "保留现有模型", failed: "训练失败", no_changes: "模型已是最新", idle: "尚未训练" };
  const correction = training.correction || training;
  const main = training.main || {};
  $("trainingStatus").textContent = correction.running ? "纠错模型：训练中…" : `纠错模型：${labels[correction.status] || correction.status} · ${correction.record_count} 条 · G${correction.generation}`;
  const mainLabels = { activated: "已激活", preparing: "准备数据", training: "训练中", exporting: "导出中", failed: "失败", waiting: "等待 22:00" };
  $("mainTrainingStatus").textContent = `主模型：${mainLabels[main.status] || main.status || "等待 22:00"}`;
  $("mainTrainingStatus").title = `${main.reason || "每天 22:00 自动训练"}${training.automation?.next_main_training ? `；下次 ${new Date(training.automation.next_main_training).toLocaleString()}` : ""}`;
}

async function exportPieces(mode) {
  if (!state.currentFile) return toast("请先选择文件", true);
  const keep = mode === "checked"
    ? [...state.checked]
    : state.pieces.map((piece) => piece.index).filter((index) => !state.deleted.has(index));
  if (!keep.length) return toast("没有可导出的片段", true);
  const base = state.currentFile.split("/").pop().replace(/\.lig$/i, "");
  const outputName = `${base}_${mode === "checked" ? "selected" : "remaining"}.lig`;
  try {
    const result = await api("/api/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset: state.dataset, path: state.currentFile, keep_indices: keep, output_name: outputName }),
    });
    toast(`已导出 ${result.piece_count} 条波形`);
    window.location.assign(result.download_url);
  } catch (error) { toast(error.message, true); }
}

async function importCorrectedPieces() {
  if (!state.currentFile) return toast("请先选择包含人工纠错的文件", true);
  const indices = state.checked.size
    ? [...state.checked]
    : (state.currentPiece ? [state.currentPiece.index] : []);
  if (!indices.length) return toast("请勾选或打开已人工纠错的片段", true);
  try {
    $("importCorrectedButton").disabled = true;
    const result = await api("/api/correction-imports", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: state.dataset,
        path: state.currentFile,
        piece_indices: indices,
      }),
    });
    if (!result.imported_piece_count) {
      return toast("所选片段尚未进行人工纠错，未导入", true);
    }
    const labels = result.files.map((item) => `${item.label} ${item.piece_count} 条`).join("，");
    const skipped = result.skipped_indices.length ? `；跳过 ${result.skipped_indices.length} 条未纠错片段` : "";
    const unknownDistance = result.files.filter((item) => !item.main_training_eligible).length;
    const distanceNote = unknownDistance ? `；${unknownDistance} 个非 IC 文件缺少距离标签，不进入主模型训练` : "";
    toast(`已加入纠错数据集：${labels}${skipped}${distanceNote}`);
    if (state.dataset === "correction") await loadFiles(false);
  } catch (error) { toast(error.message, true); }
  finally { $("importCorrectedButton").disabled = false; }
}

async function uploadFiles(files) {
  const ligFiles = files.filter((file) => file.name.toLowerCase().endsWith(".lig"));
  if (!ligFiles.length) return toast("请拖入 .lig 文件", true);
  if (ligFiles.length !== files.length) toast("已忽略非 .lig 文件");
  const imported = [];
  try {
    $("importFileButton").disabled = true;
    for (let index = 0; index < ligFiles.length; index += 1) {
      const file = ligFiles[index];
      $("importFileButton").textContent = `上传 ${index + 1}/${ligFiles.length}`;
      const result = await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
      imported.push(result);
    }
    toast(`已上传 ${imported.length} 个 .lig 文件到待处理区，人工确认后再添加到纠错集`);
    releaseCurrentDocument();
    state.dataset = "inbox";
    resetOpenFile(false);
    state.fileQuery = "";
    $("fileSearch").value = "";
    renderDatasetTabs();
    await loadFiles(false);
    if (imported.length) await openFile(imported[imported.length - 1].path);
  } catch (error) {
    toast(`已完成 ${imported.length} 个；${error.message}`, true);
  } finally {
    $("importFileButton").disabled = false;
    $("importFileButton").textContent = "上传待处理 LIG";
  }
}

function drawPlot() {
  if (!state.plot) return;
  const canvas = $("waveformCanvas");
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  const width = rect.width, height = rect.height;
  const margin = { left: 50, right: 17, top: 15, bottom: 32 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  context.clearRect(0, 0, width, height);
  context.strokeStyle = "#e3e8ea"; context.lineWidth = 1;
  context.fillStyle = "#718088"; context.font = "10px Segoe UI";
  for (let i = 0; i <= 5; i++) {
    const x = margin.left + plotWidth * i / 5;
    context.beginPath(); context.moveTo(x, margin.top); context.lineTo(x, margin.top + plotHeight); context.stroke();
    const value = state.plot.time_ms[Math.round((state.plot.time_ms.length - 1) * i / 5)] || 0;
    context.fillText(`${value.toFixed(2)} ms`, x - 14, height - 10);
  }
  for (let i = 0; i <= 4; i++) {
    const y = margin.top + plotHeight * i / 4;
    context.beginPath(); context.moveTo(margin.left, y); context.lineTo(width - margin.right, y); context.stroke();
  }
  const all = state.plot.raw.concat(state.plot.filtered);
  let extent = Math.max(Math.abs(Math.min(...all)), Math.abs(Math.max(...all)), 1) / state.zoomY;
  const mapX = (index) => margin.left + plotWidth * index / Math.max(1, state.plot.raw.length - 1);
  const mapY = (value) => margin.top + plotHeight / 2 - value / extent * plotHeight * .46;
  drawSeries(context, state.plot.raw, mapX, mapY, "#9aa5aa", .8);
  drawSeries(context, state.plot.filtered, mapX, mapY, "#e45435", 1.35);
  context.fillStyle = "#718088";
  context.fillText(`±${extent.toFixed(1)}`, 5, margin.top + 4);
  context.fillText("0", 30, margin.top + plotHeight / 2 + 3);
}

function drawSeries(context, values, mapX, mapY, color, lineWidth) {
  context.beginPath(); context.strokeStyle = color; context.lineWidth = lineWidth;
  values.forEach((value, index) => {
    const x = mapX(index), y = mapY(value);
    if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.stroke();
}

function clearDetail() {
  state.plot = null;
  $("pieceTitle").textContent = "请选择波形";
  $("pieceSubtitle").textContent = "从左侧选择服务器上的数据文件";
  $("mainModelLabel").textContent = "—";
  $("mainModelMeta").textContent = "尚未运行";
  $("correctionModelLabel").textContent = "—";
  $("correctionModelMeta").textContent = "尚未运行";
  $("probabilityBars").replaceChildren();
  $("plotEmpty").classList.remove("hidden");
  const canvas = $("waveformCanvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
}

function metadataLabel(key) {
  const labels = { m_samplingRate: "采样率", m_numOfData: "数据点", m_numOfChannel: "通道", m_stationID: "站点 ID", m_stationName: "站点名称", m_GPSCurrentLocationLat: "纬度", m_GPSCurrentLocationLon: "经度", m_preTriggerNum: "预触发点", m_Range: "量程", version: "版本" };
  return labels[key] || key;
}

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}

initialize();
