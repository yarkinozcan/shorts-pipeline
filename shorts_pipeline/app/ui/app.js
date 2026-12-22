"use strict";
/* Shorts Pipeline desktop UI. Plain JS; talks to Python through window.pywebview.api. All text from the
   pipeline is inserted with textContent (never innerHTML). */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else if (k in el && k !== "list") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

/* ---------------------------------------------------------------- api helpers */
async function call(name, ...args) {
  const api = window.pywebview && window.pywebview.api;
  if (!api || !api[name]) throw new Error("The app backend is not connected.");
  const res = await api[name](...args);
  if (!res || res.ok === false) throw new Error((res && res.error) || "Something went wrong.");
  return res;
}

function toast(msg, kind = "") {
  const t = h("div", { class: "toast " + kind, text: msg });
  $("#toasts").append(t);
  setTimeout(() => t.remove(), kind === "err" ? 8000 : 3500);
}

async function guard(fn) {
  try { return await fn(); } catch (e) { toast(e.message || String(e), "err"); return null; }
}

function fmtDur(s) {
  if (s === null || s === undefined || isNaN(s)) return "";
  s = Math.round(s);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    const ta = h("textarea", { value: text, style: "position:fixed;opacity:0" });
    document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  toast("Copied", "ok");
}

/* ---------------------------------------------------------------- state */
const state = { info: null, libFilter: "", lastRun: localStorage.getItem("lastRun") || "", genJob: null,
                pbJob: null, currentPlaybook: null };
const tracked = new Map(); // job id -> {offset, onUpdate, onDone}

/* ---------------------------------------------------------------- job tracking */
function track(id, onUpdate, onDone) {
  tracked.set(id, { offset: 0, onUpdate, onDone, done: false });
  pollJob(id);
}

async function pollJob(id) {
  const t = tracked.get(id);
  if (!t || t.busy) return;
  t.busy = true;
  try {
    const res = await call("job_status", id, t.offset);
    const job = res.job;
    t.offset = job.offset;
    if (t.onUpdate) t.onUpdate(job);
    if (!["queued", "running"].includes(job.state) && !t.done) {
      t.done = true;
      tracked.delete(id);
      if (t.onDone) await t.onDone(job);
    }
  } catch (e) {
    tracked.delete(id);
  } finally {
    t.busy = false;
  }
}

setInterval(() => { for (const id of tracked.keys()) pollJob(id); }, 700);

/* jobs dock */
let dockSeen = new Set();
async function refreshDock() {
  if (!window.pywebview || !window.pywebview.api) return;
  let res;
  try { res = await call("jobs"); } catch (e) { return; }
  const jobs = res.jobs;
  const active = jobs.filter(j => ["queued", "running"].includes(j.state));
  const recent = jobs.filter(j => !["queued", "running"].includes(j.state)).slice(0, 3);
  const show = active.length ? [...active, ...recent] : [];
  $("#dock").classList.toggle("hidden", show.length === 0);
  const list = $("#dock-list");
  list.replaceChildren(...show.map(j => {
    const status = j.state === "queued" ? `queued (${j.ahead} ahead)` :
      j.state === "running" ? "running…" : j.state === "done" ? "done" :
      j.state === "stopped" ? "stopped" : `failed (exit ${j.exit_code})`;
    return h("div", { class: "job " + j.state },
      h("div", { class: "jl" }, h("div", { class: "jt", text: j.label, title: j.label }), h("div", { class: "js", text: status })),
      ["queued", "running"].includes(j.state)
        ? h("button", { class: "btn sm danger", text: "Stop", onclick: () => guard(() => call("stop_job", j.id)) }) : null);
  }));
}
setInterval(refreshDock, 1500);
$("#dock-toggle").addEventListener("click", () => {
  const d = $("#dock"); d.classList.toggle("min");
  $("#dock-toggle").textContent = d.classList.contains("min") ? "+" : "–";
});

/* ---------------------------------------------------------------- navigation */
function showView(name) {
  $$(".view").forEach(v => v.classList.toggle("active", v.id === "view-" + name));
  $$(".nav").forEach(n => n.classList.toggle("active", n.dataset.view === name));
  if (name === "library") loadLibrary();
  if (name === "playbooks") loadPlaybooks();
  if (name === "settings") loadSettings();
}
$$(".nav").forEach(n => n.addEventListener("click", () => showView(n.dataset.view)));

/* dialogs */
$$("[data-close]").forEach(b => b.addEventListener("click", () => $("#" + b.dataset.close).close()));
$$("dialog form").forEach(f => f.addEventListener("submit", e => e.preventDefault()));

/* ---------------------------------------------------------------- Short card */
const STATUS_LABEL = { review: "in review", approved: "approved", rejected: "rejected", published: "published" };

function copyRow(label, text) {
  if (!text) return null;
  return h("div", { class: "copyrow" },
    h("div", { class: "t" }, h("b", { text: label }), h("span", { text })),
    h("button", { class: "btn sm", text: "Copy", onclick: () => copyText(text) }));
}

function renderCard(it, refresh) {
  const score = it.score !== null && it.score !== undefined ? `${it.score}/10` : "–";
  const meta = [`CLIP ${it.rank || "·"}`, `VIRAL ${score}`, it.duration ? fmtDur(it.duration) : null].filter(Boolean).join("  ·  ");
  const video = h("video", { controls: true, preload: "metadata", playsInline: true, src: it.video_url || "" });
  const card = h("div", { class: "short", "data-key": it.key });
  const pending = h("div", { class: "pending hidden" });
  const busy = (msg) => { pending.textContent = msg; pending.classList.remove("hidden"); card.querySelectorAll(".actions .btn").forEach(b => b.disabled = true); };
  const runJob = async (label, start, okMsg) => {
    const res = await guard(start);
    if (!res) return;
    busy(label);
    track(res.job, null, async (job) => {
      if (job.state === "done") toast(okMsg, "ok");
      else toast(`${label.replace("…", "")} did not finish: ` + (lastErrorLine(job) || job.state), "err");
      refresh();
    });
  };
  const actions = h("div", { class: "actions" },
    it.recuttable ? h("button", { class: "btn sm", text: "Re-cut…", onclick: () => openRecut(it, refresh) }) : null,
    h("button", { class: "btn sm", text: "Approve", disabled: it.test_only || it.status === "approved" || it.status === "published",
      title: it.test_only ? "Test-mode Short: can never be approved or published" : "",
      onclick: () => runJob("Approving…", () => call("approve", it.key), "Approved") }),
    h("button", { class: "btn sm danger", text: "Reject", disabled: it.status === "rejected" || it.status === "published",
      onclick: () => openReject(it, runJob) }),
    h("button", { class: "btn sm", text: "Open folder", onclick: () => guard(() => call("open_folder", it.key)) }),
    h("button", { class: "btn sm primary", text: "Publish", disabled: it.test_only || it.status !== "approved",
      title: it.status === "approved" ? "Makes the posting packet (or uploads, if enabled in settings)" : "Approve first",
      onclick: () => runJob("Publishing…", () => call("publish", it.key), "Published (packet created)") }));
  card.append(video, h("div", { class: "body" },
    h("div", { class: "meta" }, h("span", { class: "meta-text", text: meta }),
      it.test_only ? h("span", { class: "chip-status test", text: "TEST" }) : null,
      h("span", { class: "chip-status " + it.status, text: STATUS_LABEL[it.status] || it.status })),
    it.hook_title ? h("div", { class: "hook", text: it.hook_title }) : null,
    it.reason ? h("div", { class: "reason", text: it.reason }) : null,
    copyRow("YOUTUBE TITLE", it.captions.youtube_title),
    copyRow("TIKTOK CAPTION", it.captions.tiktok_caption),
    copyRow("INSTAGRAM CAPTION", it.captions.instagram_caption),
    pending, actions));
  return card;
}

function lastErrorLine(job) {
  const ls = job.lines || [];
  for (let i = ls.length - 1; i >= 0; i--) if (/^error:|Error|failed/i.test(ls[i])) return ls[i];
  return ls.length ? ls[ls.length - 1] : "";
}

function fillGrid(grid, items, refresh) {
  grid.replaceChildren(...items.map(it => renderCard(it, refresh)));
}

/* reject dialog */
function openReject(it, runJob) {
  $("#rj-reason").value = "";
  $("#dlg-reject").showModal();
  $("#rj-go").onclick = () => {
    const reason = $("#rj-reason").value.trim();
    if (!reason) { toast("Please give a reason.", "err"); return; }
    $("#dlg-reject").close();
    runJob("Rejecting…", () => call("reject", it.key, reason), "Rejected");
  };
}

/* re-cut dialog */
let lastRange = null;
function parseRange(spec) {
  const m = /^s?(\d+)(?:-s?(\d+))?$/i.exec((spec || "").trim());
  return m ? [parseInt(m[1], 10), parseInt(m[2] || m[1], 10)] : null;
}
function fmtRange(a, b) { return a === b ? String(a) : `${Math.min(a, b)}-${Math.max(a, b)}`; }
function rangeOf(ids) { return ids && ids.length ? fmtRange(ids[0], ids[ids.length - 1]) : ""; }

async function openRecut(it, refresh) {
  const layouts = state.info.layouts;
  for (const id of ["rc-qlayout", "rc-alayout"]) {
    $("#" + id).replaceChildren(h("option", { value: "", text: "(keep current)" }), ...layouts.map(l => h("option", { value: l, text: l })));
  }
  $("#rc-key").textContent = it.key;
  $("#rc-question").value = rangeOf(it.question_ids);
  $("#rc-answer").value = rangeOf(it.sentence_ids);
  $("#rc-qlayout").value = it.question_layout && layouts.includes(it.question_layout) ? it.question_layout : "";
  $("#rc-alayout").value = it.answer_layout && layouts.includes(it.answer_layout) ? it.answer_layout : "";
  $("#rc-hook").value = it.hook_title || "";
  $("#rc-nophotos").checked = false;
  $("#rc-fake").checked = false;
  lastRange = $("#rc-answer");
  const box = $("#rc-transcript");
  box.replaceChildren(h("div", { class: "tline", text: "Loading…" }));
  $("#dlg-recut").showModal();
  const res = await guard(() => call("transcript", it.key));
  const lines = ((res && res.text) || "").split("\n");
  box.replaceChildren(...lines.filter(l => l.trim()).map(l => {
    const m = /^(Q |>>|  )\s*\[S(\d+)\s/.exec(l);
    const el = h("div", { class: "tline" + (m && m[1] === "Q " ? " q" : m && m[1] === ">>" ? " a" : ""), text: l });
    if (m) el.addEventListener("click", () => pickSentence(parseInt(m[2], 10)));
    else el.style.cursor = "default";
    return el;
  }));
  if (!lines.join("").trim()) box.replaceChildren(h("div", { class: "tline", text: "No transcript.txt found for this Short." }));
  $("#rc-go").onclick = async () => {
    const opts = { question: $("#rc-question").value.trim(), answer: $("#rc-answer").value.trim(),
      question_layout: $("#rc-qlayout").value, answer_layout: $("#rc-alayout").value,
      hook: $("#rc-hook").value.trim() === (it.hook_title || "") ? "" : $("#rc-hook").value.trim(),
      no_photos: $("#rc-nophotos").checked, fake: $("#rc-fake").checked };
    const r = await guard(() => call("recut", it.key, opts));
    if (!r) return;
    $("#dlg-recut").close();
    toast("Re-cutting… this takes a minute. Progress is in the Jobs box.");
    const card = document.querySelector(`.short[data-key="${CSS.escape(it.key)}"]`);
    if (card) card.querySelectorAll(".actions .btn").forEach(b => b.disabled = true);
    track(r.job, null, (job) => {
      if (job.state === "done") toast("Re-cut finished", "ok");
      else toast("Re-cut failed: " + (lastErrorLine(job) || job.state), "err");
      refresh();
    });
  };
}
["rc-question", "rc-answer"].forEach(id => $("#" + id).addEventListener("focus", e => { lastRange = e.target; }));
function pickSentence(n) {
  const input = lastRange || $("#rc-answer");
  const cur = parseRange(input.value);
  if (!cur || cur[0] !== cur[1]) input.value = String(n);   // start a new range
  else input.value = fmtRange(cur[0], n);                   // extend a single sentence to a range
}

/* ---------------------------------------------------------------- 01 generator */
function setStages(job) {
  const order = job.stage_order || state.info.stages.clips;
  $("#g-stages").replaceChildren(...order.map((s, i) => h("li", { class: job.stages[s] || "" },
    h("span", { class: "dot" }), h("div", {}, h("div", { class: "n", text: String(i + 1).padStart(2, "0") }), h("div", { text: s })))));
}

const genLog = [];
let genTimer = null;
function updateGenerator(job) {
  $("#g-live").classList.remove("hidden");
  setStages(job);
  if (job.lines.length) {
    genLog.push(...job.lines);
    if (genLog.length > 3000) genLog.splice(0, genLog.length - 3000);
    const pre = $("#g-log");
    const stick = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
    pre.textContent = genLog.join("\n");
    if (stick) pre.scrollTop = pre.scrollHeight;
    $("#g-lines").textContent = `(${genLog.length} lines)`;
  }
  const running = Object.entries(job.stages).find(([, v]) => v === "running");
  const labels = { queued: "Waiting in the queue…", running: running ? `Working: ${running[0]}…` : "Starting…",
    done: "Finished.", failed: "Something went wrong.", stopped: "Stopped." };
  $("#g-status").textContent = labels[job.state] || job.state;
  $("#g-stop").classList.toggle("hidden", !["queued", "running"].includes(job.state));
  $("#g-generate").disabled = false;
  if (job.state === "failed") {
    const tail = genLog.slice(-8).join("\n");
    $("#g-error").textContent = tail;
    $("#g-error").classList.remove("hidden");
  }
}

function tickElapsed(start) {
  clearInterval(genTimer);
  const upd = () => { $("#g-elapsed").textContent = fmtDur(Date.now() / 1000 - start); };
  upd(); genTimer = setInterval(upd, 1000);
}

async function startGenerate() {
  const opts = { target: $("#g-target").value.trim(), language: $("#g-language").value,
    playbook: $("#g-playbook").value, format: $("#g-format").value, fake: $("#g-fake").checked,
    test_mode: $("#g-testmode").checked, topic: $("#g-topic").value.trim(), start: $("#g-start").value };
  const res = await guard(() => call("generate", opts));
  if (!res) return;
  state.genJob = res.job;
  genLog.length = 0;
  $("#g-log").textContent = "";
  $("#g-error").classList.add("hidden");
  $("#g-results").classList.add("hidden");
  $("#g-live").classList.remove("hidden");
  $("#g-status").textContent = "Starting…";
  $("#g-stop").classList.remove("hidden");
  tickElapsed(Date.now() / 1000);
  track(res.job, updateGenerator, async (job) => {
    clearInterval(genTimer);
    if (job.ended && job.started) $("#g-elapsed").textContent = fmtDur(job.ended - job.started);
    if (job.state === "done" && job.result_run) {
      state.lastRun = job.result_run;
      localStorage.setItem("lastRun", job.result_run);
      await loadGeneratedGrid();
      toast("Done — your Shorts are ready below.", "ok");
    } else if (job.state === "done") {
      toast("Finished, but no Shorts were reported. Check the system log.", "err");
    }
  });
}

async function loadGeneratedGrid() {
  if (!state.lastRun) return;
  const res = await guard(() => call("library", "", state.lastRun));
  if (!res) return;
  $("#g-results").classList.toggle("hidden", res.items.length === 0);
  $("#g-run").textContent = state.lastRun;
  fillGrid($("#g-grid"), res.items.slice().sort((a, b) => (a.rank || 0) - (b.rank || 0)), loadGeneratedGrid);
}

$("#g-generate").addEventListener("click", startGenerate);
$("#g-target").addEventListener("keydown", e => { if (e.key === "Enter") startGenerate(); });
$("#g-stop").addEventListener("click", () => state.genJob && guard(() => call("stop_job", state.genJob)));
$("#g-browse").addEventListener("click", async () => {
  const res = await guard(() => call("browse_video"));
  if (res && res.path) $("#g-target").value = res.path;
});

/* ---------------------------------------------------------------- 02 library */
async function loadLibrary() {
  const res = await guard(() => call("library", state.libFilter, ""));
  if (!res) return;
  $("#l-empty").classList.toggle("hidden", res.items.length > 0);
  fillGrid($("#l-grid"), res.items, loadLibrary);
}
$("#l-filters").addEventListener("click", e => {
  const b = e.target.closest(".chip"); if (!b) return;
  $$("#l-filters .chip").forEach(c => c.classList.toggle("active", c === b));
  state.libFilter = b.dataset.status; loadLibrary();
});
$("#l-refresh").addEventListener("click", loadLibrary);
$("#l-folder").addEventListener("click", () => guard(() => call("open_folder", "data")));

/* ---------------------------------------------------------------- 03 playbooks */
async function loadPlaybooks(select) {
  const res = await guard(() => call("playbooks"));
  if (!res) return;
  const list = $("#p-list");
  $("#p-none").classList.toggle("hidden", res.items.length > 0);
  list.replaceChildren(...res.items.map(p => h("li", { class: p.name === state.currentPlaybook ? "active" : "",
    onclick: () => openPlaybook(p.name) }, h("span", { text: p.name }), h("span", { class: "mono small dim", text: Math.max(1, Math.round(p.size / 1024)) + " KB" }))));
  await refreshPlaybookChoices(res.items.map(p => p.name));
  if (select) openPlaybook(select);
}

async function openPlaybook(name) {
  const res = await guard(() => call("playbook_read", name));
  if (!res) return;
  state.currentPlaybook = name;
  $("#p-current").textContent = "— " + name + ".md";
  $("#p-text").value = res.text; $("#p-text").disabled = false; $("#p-save").disabled = false;
  $$("#p-list li").forEach(li => li.classList.toggle("active", li.firstChild.textContent === name));
}

async function refreshPlaybookChoices(names) {
  const sel = $("#g-playbook"), cur = sel.value;
  sel.replaceChildren(h("option", { value: "none", text: "none" }), ...names.map(n => h("option", { value: n, text: n })));
  sel.value = names.includes(cur) ? cur : "none";
}

$("#p-save").addEventListener("click", async () => {
  if (!state.currentPlaybook) return;
  if (await guard(() => call("playbook_save", state.currentPlaybook, $("#p-text").value))) toast("Playbook saved", "ok");
});

function splitHashtags(text) {  // accepts one per line, spaces, or pasted [#tag](hashtag page link) links
  const out = [];
  for (const m of text.matchAll(/youtube\.com\/hashtag\/([^\/?#\s)]+)|#([^\s\[\]()#,]+)|^\s*([^\s#\[\]()]+)\s*$/gmu)) {
    let t = m[1] ? decodeURIComponent(m[1]) : (m[2] || m[3]);
    if (t && !out.includes(t.toLowerCase())) out.push(t.toLowerCase());
  }
  return out;
}

$("#pb-build").addEventListener("click", async () => {
  const opts = { name: $("#pb-name").value.trim(), language: $("#pb-language").value, region: $("#pb-region").value.trim(),
    captions: $("#pb-captions").checked, niche: $("#pb-niche").value.trim(),
    queries: $("#pb-queries").value.split("\n").map(s => s.trim()).filter(Boolean),
    hashtags: splitHashtags($("#pb-hashtags").value),
    recent: $("#pb-recent").value, study: $("#pb-study").value };
  const res = await guard(() => call("playbook_build", opts));
  if (!res) return;
  state.pbJob = res.job;
  $("#pb-live").classList.remove("hidden");
  $("#pb-log").textContent = "";
  $("#pb-status").textContent = "Building… this can take several minutes.";
  $("#pb-build").disabled = true;
  const lines = [];
  track(res.job, job => {
    lines.push(...job.lines);
    const pre = $("#pb-log"); pre.textContent = lines.join("\n"); pre.scrollTop = pre.scrollHeight;
    $("#pb-stop").classList.toggle("hidden", !["queued", "running"].includes(job.state));
  }, async job => {
    $("#pb-build").disabled = false;
    $("#pb-status").textContent = job.state === "done" ? "Playbook written." : job.state === "stopped" ? "Stopped." : "Failed — see the log.";
    if (job.state === "done") { toast("Playbook built", "ok"); await loadPlaybooks(opts.name); }
  });
});
$("#pb-stop").addEventListener("click", () => state.pbJob && guard(() => call("stop_job", state.pbJob)));

/* ---------------------------------------------------------------- 04 settings */
let settingsSchema = [];
async function loadSettings() {
  const res = await guard(() => call("settings_get"));
  if (!res) return;
  if (res.created) refreshInfo();  // config.yaml was just created from the example
  settingsSchema = res.schema;
  $("#s-path").textContent = res.path;
  $("#s-raw").value = res.raw;
  $("#s-data").textContent = res.data_dir;
  $("#s-project").textContent = state.info.project_dir;
  const keyName = Object.keys(res.env)[0];
  $("#s-key").textContent = keyName ? `${keyName}: ${res.env[keyName] ? "set ✓" : "NOT set"}` : "";
  const err = $("#s-error");
  err.classList.toggle("hidden", !res.error);
  err.textContent = res.error ? "config.yaml has a problem: " + res.error : "";
  const groups = {};
  for (const f of settingsSchema) (groups[f.group] = groups[f.group] || []).push(f);
  $("#s-form").replaceChildren(...Object.entries(groups).map(([g, fields]) =>
    h("div", { class: "card pad sgroup" }, h("div", { class: "label", text: g }),
      h("div", { class: "grid4" }, fields.map(f => settingField(f, res.values[f.key]))))));
}

function settingField(f, value) {
  let input;
  if (f.type === "select") {
    const opts = f.options.slice(); if (value && !opts.includes(value)) opts.push(value);
    input = h("select", {}, opts.map(o => h("option", { value: o, text: o })));
    input.value = value ?? opts[0];
  } else if (f.type === "bool") {
    input = h("input", { type: "checkbox", checked: !!value, "data-key": f.key, "data-type": "bool" });
    return h("label", { class: "check" }, input, h("span", { text: f.label }));
  } else if (f.type === "int" || f.type === "number") {
    input = h("input", { type: "number", step: f.type === "int" ? "1" : "any", value: value ?? "" });
  } else {
    input = h("input", { type: "text", value: value ?? "" });
  }
  input.dataset.key = f.key;
  input.dataset.type = f.type;
  return h("label", { class: "field" }, h("span", { class: "label", text: f.label }), input,
    f.help ? h("div", { class: "help", text: f.help }) : null);
}

$("#s-save").addEventListener("click", async () => {
  const values = {};
  $$("#s-form [data-key]").forEach(el => { values[el.dataset.key] = el.type === "checkbox" ? el.checked : el.value; });
  if (await guard(() => call("settings_save", values))) { toast("Settings saved", "ok"); loadSettings(); refreshInfo(); }
});
$("#s-save-raw").addEventListener("click", async () => {
  if (await guard(() => call("settings_save_raw", $("#s-raw").value))) { toast("config.yaml saved", "ok"); loadSettings(); refreshInfo(); }
});
$("#s-open-data").addEventListener("click", () => guard(() => call("open_folder", "data")));
$("#s-open-project").addEventListener("click", () => guard(() => call("open_folder", "project")));

/* ---------------------------------------------------------------- init */
function applyInfo(res) {
  state.info = res;
  $("#foot-data").textContent = res.data_dir;
  $("#g-language").value = res.default_language || "en";
  $("#g-testmode").checked = !!res.test_mode;
  const banner = $("#banner");
  if (!res.has_config) {
    banner.textContent = "No config.yaml yet — open Settings once to create it from the example.";
    banner.classList.remove("hidden");
  } else if (banner.textContent.startsWith("No config.yaml")) {
    banner.classList.add("hidden");
  }
}

async function refreshInfo() {  // after Settings are saved: banner, default language
  const res = await guard(() => call("app_info"));
  if (res) applyInfo(res);
}

function wireTestMode() {
  $("#g-testmode").addEventListener("change", async (ev) => {
    const on = ev.target.checked;
    const res = await guard(() => call("set_test_mode", on));
    if (!res) { ev.target.checked = !on; return; }
    toast(on ? "Test mode on: any channel, Shorts marked TEST (never publishable)" : "Test mode off: allowlist enforced", "ok");
  });
}

async function init() {
  wireTestMode();
  const res = await guard(() => call("app_info"));
  if (!res) return;
  state.info = res;
  applyInfo(res);
  const pb = await guard(() => call("playbooks"));
  if (pb) await refreshPlaybookChoices(pb.items.map(p => p.name));
  await loadGeneratedGrid();
  refreshDock();
}

let started = false;
function boot() { if (started) return; started = true; init(); }
window.addEventListener("pywebviewready", boot);
if (window.pywebview && window.pywebview.api) boot();
else setTimeout(() => {
  if (!started && !(window.pywebview && window.pywebview.api)) {
    const b = $("#banner"); b.textContent = "Not connected to the app backend. Start this with “python -m shorts_pipeline.app”.";
    b.classList.remove("hidden");
  }
}, 4000);
