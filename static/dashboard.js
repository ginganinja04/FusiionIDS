const byId = (id) => document.getElementById(id);
const form = byId("analysis-form");
const dataset = byId("dataset");
const method = byId("method");
const input = byId("traffic-log");
const dropZone = byId("drop-zone");
const run = byId("run");
const template = byId("template");
const filter = byId("filter");
const previous = byId("previous");
const next = byId("next");
const predictionTab = byId("predictions-tab");
const dashboardTab = byId("dashboard-tab");
const recordNumber = byId("record-number");
const recordPrevious = byId("record-previous");
const recordNext = byId("record-next");
const fieldSearch = byId("field-search");
const explain = byId("explain");
const number = new Intl.NumberFormat();
const percentage = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});
const signedPercent = new Intl.NumberFormat(undefined, {
  style: "percent", signDisplay: "always", maximumFractionDigits: 2,
});
const pageSize = 20;
const fieldPageSize = 80;
const methodHelp = {
  gated: "Learns how much weight to give each model for each record.",
  stacking: "Uses a trained classifier to combine the four model scores.",
  weighted: "Averages model scores using weights learned on validation data.",
  soft: "Averages the four estimated intrusion probabilities.",
  hard: "Flags a record when more than half the models vote intrusion.",
};

const modelNames = ["MLP", "Random Forest", "XGBoost", "Logistic Regression"];
const trafficMetrics = {
  cic_ids2017: [
    ["Flow Duration", "Flow duration"], ["Destination Port", "Destination port"],
    ["Total Fwd Packets", "Forward packets"], ["Total Backward Packets", "Backward packets"],
    ["Flow Bytes/s", "Bytes per second"], ["Flow Packets/s", "Packets per second"],
  ],
  unsw_nb15: [
    ["dur", "Flow duration"], ["proto", "Protocol"], ["service", "Service"],
    ["sbytes", "Source bytes"], ["dbytes", "Destination bytes"], ["rate", "Packets per second"],
  ],
  nsl_kdd: [
    ["duration", "Connection duration"], ["protocol_type", "Protocol"], ["service", "Service"],
    ["src_bytes", "Source bytes"], ["dst_bytes", "Destination bytes"], ["flag", "Connection flag"],
  ],
};

let file = null;
let result = null;
let page = 0;
let activeRecord = 1;
let visibleFields = fieldPageSize;
let explanationRequest = null;
let explanationTimer;

function showError(id, message = "") {
  const target = byId(id);
  target.textContent = message;
  target.hidden = !message;
}

function setScanStatus(state, message) {
  const status = byId("analysis-status");
  status.dataset.state = state;
  status.textContent = message;
}

function fileError(candidate) {
  if (!candidate) return "Choose a traffic log to analyze.";
  const supportsTxt = dataset.value === "nsl_kdd";
  const extension = supportsTxt ? /\.(csv|txt)$/i : /\.csv$/i;
  if (!extension.test(candidate.name)) {
    return supportsTxt ? "Choose a CSV or headerless TXT file." : "Choose a CSV file for this format.";
  }
  if (candidate.size > Number(form.dataset.maxBytes)) return "Choose a file that is 10 MB or smaller.";
  if (!candidate.size) return "The selected file is empty.";
  return "";
}

function selectFile(candidate) {
  file = candidate;
  const label = byId("file-label");
  const emphasis = document.createElement("strong");
  emphasis.textContent = file ? file.name : "Choose a file";
  label.replaceChildren(emphasis, file ? " · Choose another file" : " or drag it here");
  const message = file ? fileError(file) : "";
  showError("analysis-error", message);
  if (!result) {
    const ready = file && !message;
    setScanStatus(ready ? "ready" : "idle", ready ? "Ready to scan" : "Awaiting upload");
  }
}

dataset.addEventListener("change", () => {
  const isNsl = dataset.value === "nsl_kdd";
  input.accept = isNsl ? ".csv,.txt" : ".csv";
  byId("upload-help").textContent =
    (isNsl ? "CSV with headers or headerless TXT" : "CSV with headers") +
    ` · 10 MB and ${number.format(form.dataset.maxRows)} records max`;
  showError("template-error");
  selectFile(file);
});
method.addEventListener("change", () => {
  byId("method-help").textContent = methodHelp[method.value];
});
input.addEventListener("change", () => selectFile(input.files[0]));

for (const event of ["dragenter", "dragover"]) {
  dropZone.addEventListener(event, (event) => {
    event.preventDefault();
    if (!run.disabled) dropZone.classList.add("dragging");
  });
}
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  if (run.disabled) return;
  if (event.dataTransfer.files.length !== 1) {
    showError("analysis-error", "Drop one traffic log at a time.");
    return;
  }
  input.value = "";
  selectFile(event.dataTransfer.files[0]);
});

function download(blob, filename) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

template.addEventListener("click", async () => {
  const format = dataset.value;
  showError("template-error");
  template.disabled = true;
  try {
    const response = await fetch(`/schema/${format}.csv`);
    if (!response.ok) throw new Error((await response.json()).error);
    download(await response.blob(), `${format}_template.csv`);
  } catch (error) {
    showError("template-error", error.message || "The template could not be downloaded.");
  } finally {
    template.disabled = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (run.disabled) return;
  const message = fileError(file);
  showError("analysis-error", message);
  if (message) return;

  const payload = new FormData(form);
  payload.set("traffic_log", file);
  const filename = file.name;
  for (const control of [run, input, dataset, method]) control.disabled = true;
  form.setAttribute("aria-busy", "true");
  setScanStatus("running", "Scanning");
  run.textContent = "Scanning…";
  try {
    const response = await fetch(form.action, {method: "POST", body: payload});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    showResults(data, filename, payload.get("dataset"), payload.get("method"));
    setScanStatus("complete", "Scan complete");
  } catch (error) {
    setScanStatus("error", "Scan failed");
    showError("analysis-error", error.message || "Analysis failed. Please try again.");
  } finally {
    for (const control of [run, input, dataset, method]) control.disabled = false;
    form.removeAttribute("aria-busy");
    run.textContent = "Run detection scan";
  }
});

function showResults(data, filename, datasetKey, methodKey) {
  const fields = data.uploaded.columns.map((column) => column.trim());
  if (datasetKey === "cic_ids2017" && fields.filter((field) => field === "Fwd Header Length").length === 2) {
    fields[fields.lastIndexOf("Fwd Header Length")] = "Fwd Header Length.1";
  }
  result = {...data, filename, datasetKey, methodKey, fields, explanations: new Map()};
  byId("upload-panel").open = false;
  byId("result-context").textContent = [filename, result.dataset, result.method].join(" · ");
  byId("total").textContent = number.format(result.total);
  byId("flagged").textContent = number.format(result.flagged);
  byId("benign-count").textContent = number.format(result.total - result.flagged);
  byId("flagged-rate").textContent = percentage.format(result.flagged / result.total);
  byId("score-heading").textContent = result.score_label;
  byId("empty-results").hidden = true;
  for (const id of ["result-context", "result-data"]) byId(id).hidden = false;
  filter.value = "all";
  page = 0;
  renderRows();
  recordNumber.max = result.total;
  byId("record-total").textContent = `of ${number.format(result.total)}`;
  fieldSearch.value = "";
  inspectRecord(1);
  setResultsView(dashboardTab);
  byId("results-title").focus();
}

function setResultsView(activeTab) {
  for (const tab of [dashboardTab, predictionTab]) {
    const selected = tab === activeTab;
    tab.setAttribute("aria-selected", selected);
    tab.tabIndex = selected ? 0 : -1;
    byId(tab.getAttribute("aria-controls")).hidden = !selected;
  }
  byId("export").hidden = false;
}

for (const tab of [dashboardTab, predictionTab]) {
  tab.addEventListener("click", () => setResultsView(tab));
  tab.addEventListener("keydown", (event) => {
    const targets = {
      ArrowLeft: tab === predictionTab ? dashboardTab : predictionTab,
      ArrowRight: tab === predictionTab ? dashboardTab : predictionTab,
      Home: dashboardTab,
      End: predictionTab,
    };
    const target = targets[event.key];
    if (!target) return;
    event.preventDefault();
    setResultsView(target);
    target.focus();
  });
}

function inspectRecord(record) {
  activeRecord = record;
  recordNumber.value = record;
  recordPrevious.disabled = record === 1;
  recordNext.disabled = record === result.total;
  byId("record-title").textContent = `Record ${number.format(record)}`;
  explanationRequest?.abort();
  explanationRequest = null;
  clearTimeout(explanationTimer);
  explain.hidden = true;
  showError("explanation-error");
  visibleFields = fieldPageSize;
  renderPrediction(result.rows[record - 1]);
  renderFields();
  if (result.explanations.has(record)) {
    renderExplanation(result.explanations.get(record));
  } else {
    byId("explanation-output").hidden = true;
    byId("explanation-status").textContent = "Calculating feature contributions…";
    renderTrafficMetrics([]);
    explanationTimer = setTimeout(loadExplanation, 150);
  }
}

function renderPrediction(row) {
  const verdict = row.intrusion ? "Intrusion" : "Benign";
  const support = row.intrusion ? row.score : 1 - row.score;
  const hardVoting = result.methodKey === "hard";
  const gauge = byId("verdict-gauge");
  gauge.dataset.verdict = row.intrusion ? "intrusion" : "benign";
  gauge.style.setProperty("--gauge-value", `${support * 100}%`);
  gauge.setAttribute("aria-valuenow", support * 100);
  gauge.setAttribute("aria-valuetext", `${verdict}, ${percentage.format(support)}`);
  byId("gauge-value").textContent = percentage.format(support);
  byId("gauge-verdict").textContent = verdict;
  byId("gauge-label").textContent = hardVoting ? "Vote share for verdict" : "Confidence score for verdict";
  const intrusionScore = `${result.score_label} ${percentage.format(row.score)}`;
  byId("gauge-context").textContent = hardVoting
    ? intrusionScore + (row.score === 0.5 ? " · Tie classified as benign" : "")
    : `${intrusionScore} · Uncalibrated confidence`;

  const models = row.models.map((score, index) => {
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = modelNames[index];
    const amount = document.createElement("strong");
    amount.textContent = percentage.format(score);
    const meter = document.createElement("meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = score;
    meter.setAttribute("aria-hidden", "true");
    item.append(label, amount, meter);
    return item;
  });
  byId("model-scores").replaceChildren(...models);
}

function trafficValue(feature) {
  const index = result.fields.indexOf(feature);
  return result.uploaded.records[activeRecord - 1][index] || "—";
}

function renderTrafficMetrics(contributors) {
  const effects = new Map(contributors.map(({feature, effect}) => [feature, effect]));
  const tiles = trafficMetrics[result.datasetKey].map(([feature, name]) => {
    const tile = document.createElement("div");
    const label = document.createElement("dt");
    const value = document.createElement("dd");
    label.textContent = name;
    value.textContent = trafficValue(feature);
    tile.append(label, value);
    if (effects.has(feature)) {
      const effect = effects.get(feature);
      const change = document.createElement("dd");
      change.textContent = signedPercent.format(effect);
      change.title = "Effect on intrusion score or vote share";
      change.className = "metric-effect";
      tile.dataset.effect = effect > 0 ? "raises" : "lowers";
      tile.append(change);
    }
    return tile;
  });
  byId("traffic-metrics").replaceChildren(...tiles);
}

function renderExplanation(contributors) {
  const peak = Math.max(...contributors.map(({effect}) => Math.abs(effect)), 0);
  const items = contributors.map(({feature, reference, effect}) => {
    const item = document.createElement("li");
    item.dataset.effect = effect > 0 ? "raises" : "lowers";
    const name = document.createElement("strong");
    name.textContent = feature;
    const change = document.createElement("strong");
    change.className = "contribution-effect";
    change.textContent = signedPercent.format(effect);
    const values = document.createElement("span");
    values.className = "help contribution-values";
    values.textContent = `Recorded ${trafficValue(feature)} · Training reference ${reference}`;
    const track = document.createElement("span");
    track.className = "effect-track";
    track.setAttribute("aria-hidden", "true");
    track.style.setProperty("--effect-size", `${Math.abs(effect) / peak * 50}%`);
    item.append(name, change, values, track);
    return item;
  });
  byId("contributions").replaceChildren(...items);
  const score = result.score_label.toLowerCase();
  byId("explanation-help").textContent =
    `Effects are percentages of the full scale. Positive effects raise the ${score} relative to the training reference. Effects can overlap.`;
  byId("explanation-output").hidden = !items.length;
  byId("explanation-status").textContent = items.length
    ? "" : `No single replacement changed the ${score} by at least 0.01% of the full scale.`;
  renderTrafficMetrics(contributors);
}

async function loadExplanation() {
  const controller = new AbortController();
  explanationRequest = controller;
  const recordNumber = activeRecord;
  explain.hidden = true;
  showError("explanation-error");
  byId("explanation-status").textContent = "Calculating feature contributions…";

  const {columns, records} = result.uploaded;
  const record = records[recordNumber - 1];
  const rows = /\.txt$/i.test(result.filename) ? [record] : [columns, record];
  const csv = rows.map((row) => row.map((value) => `"${value.replaceAll('"', '""')}"`).join(",")).join("\r\n");
  const payload = new FormData();
  payload.set("dataset", result.datasetKey);
  payload.set("method", result.methodKey);
  payload.set("traffic_log", new Blob([csv]), result.filename);
  try {
    const response = await fetch(byId("record-view").dataset.explainUrl, {
      method: "POST", body: payload, signal: controller.signal,
    });
    const data = await response.json();
    if (explanationRequest !== controller) return;
    if (!response.ok) throw new Error(data.error);

    result.explanations.set(recordNumber, data.contributors);
    renderExplanation(data.contributors);
  } catch (error) {
    if (explanationRequest !== controller) return;
    byId("explanation-status").textContent = "";
    showError("explanation-error", error.message || "The prediction could not be explained.");
    explain.hidden = false;
  } finally {
    if (explanationRequest === controller) explanationRequest = null;
  }
}

explain.addEventListener("click", loadExplanation);

function renderFields() {
  const {columns, records} = result.uploaded;
  const values = records[activeRecord - 1];
  const query = fieldSearch.value.trim().toLowerCase();
  const fields = document.createDocumentFragment();
  let matches = 0;
  for (const [index, value] of values.entries()) {
    const name = columns[index];
    if (!name.toLowerCase().includes(query)) continue;
    matches++;
    if (matches > visibleFields) continue;

    const field = document.createElement("div");
    const label = document.createElement("dt");
    const detail = document.createElement("dd");
    label.textContent = name;
    detail.textContent = value || "Empty";
    detail.classList.toggle("empty-value", value === "");
    field.append(label, detail);
    fields.append(field);
  }
  byId("record-fields").replaceChildren(fields);
  const count = `${number.format(matches)} ${matches === 1 ? "field" : "fields"}`;
  byId("field-count").textContent = matches
    ? matches > visibleFields ? `Showing ${number.format(visibleFields)} of ${count}` : count
    : "No fields match your search.";
  byId("more-fields").hidden = matches <= visibleFields;
}

byId("record-jump").addEventListener("submit", (event) => {
  event.preventDefault();
  inspectRecord(recordNumber.valueAsNumber);
});
recordPrevious.addEventListener("click", () => inspectRecord(activeRecord - 1));
recordNext.addEventListener("click", () => inspectRecord(activeRecord + 1));
fieldSearch.addEventListener("input", () => {
  visibleFields = fieldPageSize;
  renderFields();
});
byId("more-fields").addEventListener("click", () => {
  visibleFields += fieldPageSize;
  renderFields();
});

function renderRows() {
  const rows = filter.value === "all" ? result.rows :
    result.rows.filter((row) => row.intrusion === (filter.value === "intrusion"));
  const start = page * pageSize;
  const visible = rows.slice(start, start + pageSize);
  const body = byId("predictions");
  body.replaceChildren();
  for (const row of visible) {
    const tr = body.insertRow();
    const record = document.createElement("button");
    record.type = "button";
    record.className = "text-button record-link";
    record.textContent = number.format(row.record);
    record.setAttribute("aria-label", `Inspect record ${record.textContent}`);
    record.addEventListener("click", () => {
      fieldSearch.value = "";
      inspectRecord(row.record);
      setResultsView(dashboardTab);
      byId("record-title").focus();
    });
    tr.insertCell().append(record);
    const badge = document.createElement("span");
    badge.className = row.intrusion ? "verdict intrusion" : "verdict benign";
    badge.textContent = row.intrusion ? "Intrusion" : "Benign";
    tr.insertCell().append(badge);
    for (const value of [row.score, ...row.models]) {
      tr.insertCell().textContent = percentage.format(value);
    }
  }
  if (!rows.length) {
    const cell = body.insertRow().insertCell();
    cell.colSpan = 7;
    cell.textContent = "No records match this filter.";
  }
  byId("page-info").textContent = rows.length
    ? `${number.format(start + 1)}–${number.format(start + visible.length)} of ${number.format(rows.length)} records`
    : "0 records";
  previous.disabled = page === 0;
  next.disabled = start + visible.length >= rows.length;
}

filter.addEventListener("change", () => {
  page = 0;
  renderRows();
});
previous.addEventListener("click", () => {
  page--;
  renderRows();
});
next.addEventListener("click", () => {
  page++;
  renderRows();
});
byId("export").addEventListener("click", () => {
  const scoreColumn = result.score_label === "Intrusion vote share" ? "intrusion_vote_share" : "intrusion_score";
  const header = ["record", "verdict", scoreColumn, "mlp", "random_forest", "xgboost", "logistic_regression"];
  const rows = result.rows.map((row) => [row.record, row.intrusion ? "Intrusion" : "Benign", row.score, ...row.models]);
  const csv = [header, ...rows].map((row) => row.join(",")).join("\r\n") + "\r\n";
  download(new Blob([csv], {type: "text/csv;charset=utf-8"}), result.filename.replace(/\.[^.]+$/, "") + "_predictions.csv");
});
