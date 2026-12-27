/* Alpha research control panel. Vanilla JS, no build step, no network beyond this server. */
"use strict";

/* ---- tiny DOM helpers ------------------------------------------------------------------ */
const SVGNS = "http://www.w3.org/2000/svg";

function el(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  setAttrs(node, attrs);
  append(node, kids);
  return node;
}

function sv(tag, attrs, ...kids) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) node.setAttribute(k, v);
  append(node, kids);
  return node;
}

function setAttrs(node, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "style" && typeof v === "object") {
      for (const [prop, val] of Object.entries(v)) {
        if (prop.startsWith("--")) node.style.setProperty(prop, val);
        else node.style[prop] = val;
      }
    }
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
}

function append(node, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
}

/* ---- icons: only the collapsed sidebar and the number stepper use them ------------------ */
const ICONS = {
  overview: '<path d="M4 4h16v16H4zM4 10h16M11 10v10"/>',
  generate: '<path d="M9 18h6M10 21h4M8.5 15a6 6 0 1 1 7 0v0h-7z"/>',
  write: '<path d="m8 7-5 5 5 5M16 7l5 5-5 5"/>',
  results: '<path d="M5 3h14v18H5zM8.5 12.5l2.5 2.5 4.5-5"/>',
  queue: '<path d="M4 6h16M4 12h9M4 18h9M17 12.5v7l4-3.5z"/>',
  history: '<path d="M12 3a9 9 0 1 1-8.5 6M3 4v5h5M12 7v5l3 2"/>',
  submit: '<path d="M4 5h16v15H4zM4 9.5h16M8 3v4M16 3v4M8.5 14.5l2.5 2.5 4.5-4.5"/>',
  record: '<path d="M4 20V4M4 20h16M8 16v-4M12.5 16V8M17 16v-6"/>',
  hurdles: '<path d="M4 7h9M17 7h3M4 17h3M11 17h9M15 4.5v5M9 14.5v5"/>',
  quota: '<path d="M4 18a9 9 0 1 1 16 0M12 14l4-5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
};

function icon(name) {
  const node = document.createElementNS(SVGNS, "svg");
  for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.6", "aria-hidden": "true" })) node.setAttribute(k, v);
  node.innerHTML = ICONS[name] || "";
  return node;
}

/* ---- data helpers ------------------------------------------------------------------ */
async function api(path, { method = "GET", body } = {}) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    throw new Error("The panel server is not reachable. Is research-agent ui still running?");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail ?? (data.problems || []).join("; ");
    const err = new Error(typeof detail === "string" ? detail : `request failed (${res.status})`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

const fx = (v, d = 2) => (v == null ? "-" : Number(v).toFixed(d));
const pct = (v, d = 1) => (v == null ? "-" : `${(v * 100).toFixed(d)}%`);
const signed = (v, d = 2) => (v == null ? "" : `${v >= 0 ? "+" : ""}${v.toFixed(d)}`);
function shortDate(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short" }) + ", " +
    d.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
}
function truncate(text, n) {
  return text && text.length > n ? text.slice(0, n - 1) + "\u2026" : text || "";
}

/* Every status is a word with a colour. */
const GRADES = {
  PASS: { c: "pass", label: "Pass" },
  CHECK: { c: "warn", label: "Check on BRAIN" },
  NEAR_MISS: { c: "warn", label: "Near miss" },
  FAIL: { c: "fail", label: "Fail" },
  INCOMPLETE: { c: "grey", label: "Incomplete" },
};
const UNTESTED = { c: "grey", label: "Untested" };
const STATUS = {
  pass: { c: "pass", label: "Pass" },
  near: { c: "warn", label: "Near miss" },
  fail: { c: "fail", label: "Fail" },
  check: { c: "warn", label: "Check on BRAIN" },
  unknown: { c: "grey", label: "Unknown" },
};

const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : "");
const tierName = (tier) => (tier === "second" ? "Second strong" : cap(tier));
const sentence = (s) => { const t = cap(String(s).trim()); return /[.!?]$/.test(t) ? t : `${t}.`; };
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
function tag(text, kind = "grey") { return el("span", { class: `tag ${kind}` }, text); }
function gradeTag(grade) { const g = GRADES[grade] || UNTESTED; return tag(g.label, g.c); }
function statusTag(status) { const s = STATUS[status] || STATUS.unknown; return tag(s.label, s.c); }

/* ---- shared components ------------------------------------------------------------- */
function toast(message, kind = "ok") {
  const node = el("div", { class: `toast ${kind}` }, message);
  document.getElementById("toasts").append(node);
  setTimeout(() => node.remove(), 4200);
}

async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = el("textarea", { style: { position: "fixed", opacity: "0" } });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  if (button) {
    button.textContent = "Copied";
    setTimeout(() => { button.textContent = "Copy"; }, 1400);
  }
}

function copyButton(text, label = "Copy expression") {
  const b = el("button", { class: "copy", type: "button", "aria-label": label }, "Copy");
  b.addEventListener("click", () => copyText(text, b));
  return b;
}

const TOKEN = /([A-Za-z_][A-Za-z0-9_]*)(?=\s*\()|\b(\d+(?:\.\d+)?)\b|\b(sector|subindustry|industry|market)\b/g;
function highlight(code) {
  const frag = document.createDocumentFragment();
  const plain = (s) => { for (const part of s.split(/(?<=\()/)) { frag.append(part); if (part.endsWith("(")) frag.append(el("wbr")); } }; // break lines after "(", not inside a name
  let last = 0;
  for (const m of code.matchAll(TOKEN)) {
    if (m.index > last) plain(code.slice(last, m.index));
    const cls = m[1] ? "tok-fn" : m[2] ? "tok-num" : "tok-grp";
    frag.append(el("span", { class: cls }, m[0]));
    last = m.index + m[0].length;
  }
  plain(code.slice(last));
  return frag;
}

function codeBlock(code, { copy = true, scroll = false, plain = false } = {}) {
  const pre = el("pre", { class: `code${scroll ? " scroll" : ""}` });
  pre.append(plain ? document.createTextNode(code) : highlight(code || ""));
  if (copy) pre.prepend(copyButton(code, plain ? "Copy text" : "Copy expression"));
  return pre;
}

/* A section of a page: a heading that says what it shows, then its panel. */
function sec(title, { cls = "", right = null, id, wash } = {}, ...kids) {
  return el("section", { class: `sec ${cls}`.trim(), id },
    title && el("div", { class: "sec-head" }, el("h2", { class: "sec-title" }, title), right),
    el("div", { class: `panel${wash ? ` wash-${wash}` : ""}` }, ...kids));
}

function note(kind, text, label) {
  const lead = label || { warn: "Warning.", err: "Problem." }[kind];
  return el("div", { class: `note ${kind}` }, lead && el("b", {}, lead), lead && " ", text);
}

function emptyState(title, body, action) {
  return el("div", { class: "empty" }, el("h3", {}, title), body && el("p", {}, body), action || null);
}

function fold(summary, open, ...kids) {
  return el("details", { class: "fold", open: !!open }, el("summary", {}, summary), el("div", { class: "fold-body" }, ...kids));
}

function kv(rows) {
  return el("dl", { class: "kv" }, rows.map(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
}

/* columns: [label, class]; rows: arrays of cells, or <tr> nodes */
function table(columns, rows, label) {
  return el("div", { class: "table-wrap" }, el("table", { class: "table", "aria-label": label },
    el("thead", {}, el("tr", {}, columns.map(([h, cls]) => el("th", { class: cls, scope: "col" }, h || el("span", { class: "sr" }, "Actions"))))),
    el("tbody", {}, rows.map((r) => (r instanceof Node ? r : el("tr", {}, r.map((c, i) => el("td", { class: columns[i][1] }, c))))))));
}

function settingsFold(settings) {
  return fold("BRAIN settings for this alpha", false, kv(settings.map((s) => [s.name, s.value])));
}

/* A half-circle gauge. With a target the scale runs to 1.6 times the target, marked in amber. */
function arcGauge(value, target, text, label, max) {
  const R = 84, cx = 110, cy = 104, len = Math.PI * R, top = max || target * 1.6;
  const at = (share, r) => [cx - r * Math.cos(Math.PI * share), cy - r * Math.sin(Math.PI * share)];
  const share = value == null || !top ? 0 : Math.max(0, Math.min(1, value / top));
  const line = (s, r1, r2, stroke, width) => { const [x1, y1] = at(s, r1), [x2, y2] = at(s, r2); return sv("line", { x1, y1, x2, y2, stroke, "stroke-width": width }); };
  const path = `M ${cx - R} ${cy} A ${R} ${R} 0 0 1 ${cx + R} ${cy}`;
  const [dx, dy] = at(share, R);
  const goal = target != null && target / top;
  return sv("svg", { class: "arc", viewBox: "0 0 220 124", role: "img", "aria-label": `${label} ${text}${target != null ? `, target ${fx(target)}` : ""}` },
    Array.from({ length: 21 }, (_, i) => line(i / 20, R - 11, R - 7, "#4a5259", 1)),
    sv("path", { d: path, fill: "none", stroke: "#3a4147", "stroke-width": 1.5 }),
    share > 0 && sv("path", { d: path, fill: "none", stroke: "var(--blue)", "stroke-width": 5, "stroke-dasharray": `${len * share} ${len}` }),
    goal && line(goal, R - 9, R + 9, "var(--amber)", 2),
    value != null && sv("circle", { cx: dx, cy: dy, r: 5, fill: "var(--text)" }),
    sv("text", { class: "val", x: cx, y: cy - 6, "text-anchor": "middle" }, text),
    sv("text", { x: cx - R, y: cy + 18, "text-anchor": "middle" }, "0"),
    sv("text", { x: cx + R, y: cy + 18, "text-anchor": "middle" }, String(Number(top.toFixed(1)))));
}

/* Turnover on its allowed range: tall blue ticks are the range to aim for. */
function turnoverScale(t) {
  const top = Math.max(0.8, Math.ceil((t.value || 0) * 10) / 10);
  const ticks = Array.from({ length: 41 }, (_, i) => {
    const v = (i / 40) * top;
    return el("i", { class: v >= t.preferred[0] && v <= t.preferred[1] ? "pref" : v >= t.min && v <= t.max ? "ok" : "", style: { left: `${(i / 40) * 100}%` } });
  });
  return [
    el("div", { class: "scale", role: "img", "aria-label": `Turnover ${t.value_text}, allowed ${pct(t.min, 0)} to ${pct(t.max, 0)}` },
      ticks, t.value != null && el("b", { style: { left: `${(t.value / top) * 100}%` } })),
    el("div", { class: "scale-ends" }, el("span", {}, "0%"), el("span", {}, `aim for ${pct(t.preferred[0], 0)} to ${pct(t.preferred[1], 0)}`), el("span", {}, pct(top, 0)))];
}

const words = (h) => h.target_text.replace(/^>=/, "at least").replace(/^<=/, "at most").replace(/^>/, "above").replace(/^</, "below");

function hurdlesPanel(out, cls) {
  const h = Object.fromEntries(out.evaluation.hurdles.map((x) => [x.name, x])), t = out.gauges.turnover;
  const arc = (x) => el("div", { class: "inset tile" }, el("h3", {}, x.label),
    arcGauge(x.value, x.threshold, x.value_text, x.label), el("div", { class: "tile-foot" }, el("span", {}, `Target ${words(x)}`), statusTag(x.status)));
  const small = (x) => el("div", { class: "inset tile" }, el("h3", {}, x.label),
    el("div", { class: "tile-num small" }, x.value == null ? "Not given" : x.value_text), el("div", { class: "tile-foot" }, el("span", {}, `Target ${words(x)}`), statusTag(x.status)));
  const notes = [...(out.warnings || []).map((w) => note("warn", w)), ...out.evaluation.notes.map((n) => note("info", sentence(n)))];
  return el("section", { class: `panel wash-olive ${cls}` },
    el("h2", { class: "sec-title", style: { marginBottom: "12px" } }, "Against the hurdles"),
    el("div", { class: "tiles" },
      arc(h.sharpe), arc(h.fitness),
      el("div", { class: "inset tile" }, el("h3", {}, "Turnover"), turnoverScale(t),
        el("div", { class: "tile-num" }, t.value_text),
        el("div", { class: "tile-foot" }, el("span", {}, `Allowed ${pct(t.min, 0)} to ${pct(t.max, 0)}`), statusTag(t.status))),
      small(h.sub_universe_sharpe), small(h.self_correlation), small(h.max_weight)),
    notes.length > 0 && el("div", { class: "notes mt" }, notes));
}

/* Every tested alpha by turnover and Sharpe, with the area where both pass. */
function sharpeMap(rows, sharpeMin, t) {
  const box = el("div", { class: "plot" });
  const draw = () => {
    const W = box.clientWidth, H = box.clientHeight;
    if (!W || !H) return;
    const p = { l: 44, r: 16, t: 16, b: 48 };
    const xMax = Math.max(0.8, ...rows.map((r) => r.turnover || 0));
    const ys = rows.map((r) => r.sharpe);
    const lo = Math.min(0, Math.floor(Math.min(...ys) * 2 - 0.2) / 2), hi = Math.max(2, Math.ceil(Math.max(...ys) * 2 + 0.2) / 2);
    const x = (v) => p.l + (v / xMax) * (W - p.l - p.r), y = (v) => p.t + (1 - (v - lo) / (hi - lo)) * (H - p.t - p.b);
    const s = sv("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}` });
    for (let v = lo; v <= hi + 1e-9; v += 0.5) s.append(
      sv("line", { x1: p.l, x2: W - p.r, y1: y(v), y2: y(v), class: "grid-line", style: Math.abs(v) < 1e-9 ? "stroke: var(--ctl)" : null }),
      sv("text", { x: p.l - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(1)));
    for (let v = 0; v <= xMax + 1e-9; v += 0.1) s.append(sv("line", { x1: x(v), x2: x(v), y1: H - p.b, y2: H - p.b + 5, stroke: "var(--ctl)" }),
      sv("text", { x: x(v), y: H - p.b + 20, "text-anchor": "middle" }, pct(v, 0)));
    s.append(sv("text", { x: (p.l + W - p.r) / 2, y: H - 6, "text-anchor": "middle" }, "Turnover per day"));
    s.append(sv("rect", { class: "region", x: x(t.min), y: y(hi), width: x(t.max) - x(t.min), height: y(sharpeMin) - y(hi) }),
      sv("text", { class: "region-label", x: x(t.min) + 12, y: y(hi) + 22 }, `Sharpe above ${sharpeMin} and turnover allowed`));
    // A label is written only where it covers no dot and no other label, best Sharpe first. The
    // others appear when the dot is pointed at or focused.
    const dots = rows.map((r) => ({ r, cx: x(r.turnover || 0), cy: y(r.sharpe) })).sort((a, b) => b.r.sharpe - a.r.sharpe);
    const taken = [{ x: x(t.min) + 12, y: y(hi) + 8, w: 260, h: 18 }];
    const free = (b, own) => b.x > p.l && b.x + b.w < W && !taken.some((o) => b.x < o.x + o.w && o.x < b.x + b.w && b.y < o.y + o.h && o.y < b.y + b.h)
      && !dots.some((d) => d !== own && d.cx + 8 > b.x && d.cx - 8 < b.x + b.w && d.cy + 8 > b.y && d.cy - 8 < b.y + b.h);
    const marks = dots.map((d) => {
      const { r, cx, cy } = d, g = GRADES[r.grade] || UNTESTED, w = 62;
      const sides = [{ x: cx + 13, y: cy - 8, w, h: 16 }, { x: cx - 13 - w, y: cy - 8, w, h: 16 }];
      const spot = sides.find((b) => free(b, d));
      if (spot) taken.push(spot);
      const left = spot ? spot === sides[1] : cx > W - 100;
      return sv("a", { class: "pt", href: `#/results?alpha=${r.id}`, "aria-label": `Alpha ${r.id}, Sharpe ${fx(r.sharpe)}, turnover ${pct(r.turnover)}, ${g.label}` },
        sv("title", {}, `#${r.id} ${r.version}: Sharpe ${fx(r.sharpe)}, fitness ${fx(r.fitness)}, turnover ${pct(r.turnover)}, ${g.label}`),
        sv("circle", { cx, cy, r: 7, class: `c-${g.c}` }),
        sv("text", { class: spot ? null : "spare", x: cx + (left ? -13 : 13), y: cy + 5, "text-anchor": left ? "end" : "start" }, `#${r.id}  ${fx(r.sharpe)}`));
    });
    s.append(...marks.reverse()); // the best ones on top
    box.replaceChildren(s);
  };
  new ResizeObserver(draw).observe(box);
  return box;
}

/* ---- app state & router ---------------------------------------------------------------- */
const S = {
  meta: null,
  gen: { tier: null, n: 5, family: "auto", dry: false, result: null, error: null, loading: false },
  res: { alphaId: null, tab: "paste", text: "", metrics: {}, save: true, out: null },
  write: { code: "", family: "auto", parent: "", note: "" },
  hist: { q: "", family: "", dataset: "", grade: "" },
  brain: null,
};

const ROUTES = [
  { id: "overview", label: "Overview", icon: "overview", render: pageOverview },
  { id: "generate", label: "Generate ideas", short: "Generate", icon: "generate", render: pageGenerate },
  { id: "write", label: "Write your own", short: "Write", icon: "write", render: pageWrite },
  { id: "results", label: "Results", icon: "results", render: pageResults },
  { id: "brain", label: "BRAIN", icon: "queue", render: pageBrain },
  { id: "submit", label: "Submission plan", short: "Submit", icon: "submit", render: pageSubmit },
  { id: "history", label: "History", icon: "history", render: pageHistory },
  { id: "record", label: "Track record", short: "Record", icon: "record", render: pageRecord },
  { id: "hurdles", label: "Hurdles", icon: "hurdles", render: pageHurdles },
  { id: "quota", label: "Quota", icon: "quota", render: pageQuota },
];

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, query] = raw.split("?");
  return { id: path || "overview", params: new URLSearchParams(query || "") };
}

function buildNav() {
  document.getElementById("nav").replaceChildren(...ROUTES.map((r) =>
    el("a", { class: "rail-btn", href: `#/${r.id}`, "aria-label": r.label, id: `nav-${r.id}` }, icon(r.icon), el("span", { class: "rail-text" }, r.short || r.label))));
}

let renderToken = 0;
async function route() {
  const { id, params } = parseHash();
  const r = ROUTES.find((x) => x.id === id) || ROUTES[0];
  for (const x of ROUTES) {
    const a = document.getElementById(`nav-${x.id}`);
    if (x === r) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  document.title = `${r.label} - Alpha research`;
  const main = document.getElementById("main");
  const token = ++renderToken;
  const page = el("div", {});
  try {
    await r.render(page, params);
  } catch (e) {
    page.replaceChildren(pageHead(r.label), el("div", { class: "panel" }, note("err", e.message)));
  }
  if (token !== renderToken) return;
  main.replaceChildren(page);
  window.scrollTo({ top: 0 });
}

const statusBar = el("div", { class: "status-bar" });
const brainChip = el("a", { href: "#/brain" }, "BRAIN");

function pageHead(title, sub) {
  return el("header", { class: "page-head" },
    el("div", {}, el("h1", { class: "page-title" }, title), sub && el("p", { class: "page-sub" }, sub)), statusBar);
}

async function loadMeta(force = false) {
  if (!S.meta || force) S.meta = await api("/api/meta");
  if (S.meta.demo && !document.getElementById("demo-bar")) {
    document.body.prepend(el("p", { id: "demo-bar", class: "demo-bar" }, el("b", {}, "Demo data."), " Every number, field and expression is invented. Nothing is sent to BRAIN or Gemini, and waiting times are shortened."));
  }
  statusBar.replaceChildren(brainChip, S.meta.demo ? el("span", {}, "Demo data") : S.meta.keys.gemini_api_key === "set" ? el("span", {}, "Gemini key set") : el("span", { class: "tag warn" }, "Gemini key missing"));
  refreshBrainChip();
  return S.meta;
}

async function refreshBrainChip(data) {
  try { S.brain = data || await api("/api/brain"); } catch { return; }
  const b = S.brain;
  const running = b.jobs && b.jobs.find((j) => j.status === "running");
  if (!b.logged_in) { brainChip.replaceChildren("Sign in to BRAIN"); return; }
  brainChip.replaceChildren(
    running ? `BRAIN: simulating #${running.alpha_id}, ` : b.session_active ? "BRAIN: signed in, " : "BRAIN: signs in on the next run, ",
    el("b", { class: "num" }, `${plural(b.remaining, "run")} left today`));
}
setInterval(() => { if (statusBar.isConnected && !document.hidden) refreshBrainChip(); }, 15000);

/* One button that queues an alpha on BRAIN (the server runs one simulation at a time). */
function simulateButton(alphaId, { label = "Simulate on BRAIN", cls = "btn sm", before } = {}) {
  const b = el("button", { class: cls, type: "button", title: "Queues a simulation on BRAIN. One runs at a time; nothing is ever submitted." }, label);
  b.addEventListener("click", async () => {
    b.disabled = true;
    b.replaceChildren(el("span", { class: "spinner" }), "Queueing");
    try {
      const id = before ? await before() : alphaId;
      const r = await api("/api/brain/simulate", { method: "POST", body: { alpha_id: id } });
      toast(r.created ? `Alpha #${id} queued on BRAIN` : `Alpha #${id} is already in the queue`);
      b.replaceWith(el("a", { class: cls, href: "#/brain" }, r.created ? "Queued, view it" : "In the queue, view it"));
      refreshBrainChip();
    } catch (e) {
      toast(e.message, "err");
      b.disabled = false;
      b.replaceChildren(label);
    }
  });
  return b;
}

/* ---- Overview: the best alpha, what to do with it, and how all of them compare ---------- */
/* The alpha a page is about: its Sharpe, then the one thing to do next. */
function leadPanel(out, { cls = "", title, about, heading, code }) {
  const sharpe = out.evaluation.hurdles.find((x) => x.name === "sharpe");
  return el("section", { class: `panel wash-blue lead ${cls}` },
    el("div", { class: "row spread" }, el("span", {}, title), gradeTag(out.evaluation.grade)),
    el("div", { class: "big" }, sharpe.value_text, el("span", { class: "unit" }, "Sharpe")),
    el("p", {}, about), codeBlock(code, { scroll: true }),
    nextStep(out, heading));
}

const VIEW = { order: "latest", family: "" };
function miniSelect(label, options, current, onPick) {
  const s = el("select", { class: "select mini", "aria-label": label }, options.map(([v, t]) => el("option", { value: v, selected: v === current }, t)));
  s.addEventListener("change", () => onPick(s.value));
  return s;
}

async function pageOverview(page) {
  const [d, log] = await Promise.all([api("/api/overview"), api("/api/history"), loadMeta()]);
  const k = d.kpis;
  const tested = log.rows.filter((r) => r.sharpe != null).sort((a, b) => b.sharpe - a.sharpe);
  const lead = tested.find((r) => r.grade === "PASS") || tested.find((r) => r.grade === "CHECK") || tested[0];
  page.append(pageHead("Overview", !k.alphas ? null
    : `${k.tested} of ${plural(k.alphas, "alpha")} tested. ${k.passing ? `${k.passing} ${k.passing === 1 ? "passes" : "pass"} every hurdle.` : "None passes every hurdle yet."}${k.to_check ? ` ${k.to_check} ${k.to_check === 1 ? "waits" : "wait"} for BRAIN's own check.` : ""}`));

  if (!lead) {
    page.append(el("section", { class: "panel wash-blue" }, emptyState(k.alphas ? "Simulate your first alpha" : "Start with a round of ideas",
      k.alphas ? `${plural(k.alphas, "alpha")} saved, none tested yet. The hurdles and the comparison appear here after the first run.` : "Gemini writes a round of ideas for you, or you write your own expression.",
      el("div", { class: "row wrap" },
        k.alphas ? el("a", { class: "btn primary", href: "#/results" }, "Choose an alpha") : el("a", { class: "btn primary", href: "#/generate" }, "Generate ideas"),
        el("a", { class: "btn", href: "#/write" }, "Write your own")))));
    return;
  }

  if (d.next) page.append(el("section", { class: "panel next-line" }, el("p", {}, el("b", {}, "Next step. "), d.next.text), el("a", { class: "btn primary", href: d.next.href }, d.next.button)));

  const best = await api(`/api/alphas/${lead.id}/latest`);
  const heading = { pass: best.next.title, check: best.next.title, fix: best.next.title, reverse: "Reverse it", drop: "Drop it and move on", none: "Write the next version yourself" }[best.next.kind];
  page.append(el("div", { class: "grid" },
    leadPanel(best, { cls: "s4", heading, code: lead.code, title: lead.grade === "PASS" ? "Passing alpha" : "Best alpha so far",
      about: [el("a", { class: "link", href: `#/results?alpha=${lead.id}` }, `Alpha #${lead.id} ${lead.version}`), el("span", { class: "muted" }, ` ${[lead.family, best.recorded && shortDate(best.recorded)].filter(Boolean).join(", ")}`)] }),
    hurdlesPanel(best, "s8")));

  const list = el("ul", { class: "list" });
  const drawList = () => {
    const rows = VIEW.order === "best" ? tested : tested.slice().sort((a, b) => b.id - a.id);
    list.replaceChildren(...rows.slice(0, 7).map((r) => el("li", {}, el("a", { href: `#/results?alpha=${r.id}` },
      el("span", { class: "n" }, fx(r.sharpe)),
      el("span", {}, `Alpha #${r.id} ${r.version}`, el("small", {}, `${cap(r.family) || "No family"}, turnover ${pct(r.turnover)}`)), gradeTag(r.grade)))));
  };
  drawList();
  const mapWrap = el("div", { style: { height: "100%" } });
  const drawMap = () => {
    const rows = tested.filter((r) => !VIEW.family || r.family === VIEW.family);
    mapWrap.replaceChildren(rows.length ? sharpeMap(rows, d.sharpe_min, best.gauges.turnover) : emptyState("Nothing tested in this family", "Choose another family."));
  };
  if (!tested.some((r) => r.family === VIEW.family)) VIEW.family = "";
  drawMap();
  page.append(el("div", { class: "grid" },
    sec("Tested alphas", { cls: "s4", right: miniSelect("Order", [["latest", "Latest first"], ["best", "Best first"]], VIEW.order, (v) => { VIEW.order = v; drawList(); }) }, list),
    sec("Where each alpha stands", { cls: "s8", right: miniSelect("Family", [["", "All families"], ...[...new Set(tested.map((r) => r.family).filter(Boolean))].map((f) => [f, cap(f)])], VIEW.family, (v) => { VIEW.family = v; drawMap(); }) }, mapWrap)));
  page.append(sec("Signal families", { right: el("span", { class: "hint" }, "Used up after three dead ideas in a row. A failed idea that a blend can use is not dead") },
    table([["Family"], ["Ideas", "r"], ["Tested", "r"], ["Best Sharpe", "r"], ["Dead in a row", "r"], ["Status", "r"]],
      d.families.map((f) => [cap(f.family), f.ideas, f.tested, fx(f.best_sharpe), `${f.dead} of ${f.dead_limit}`,
        f.exhausted ? tag("Used up", "fail") : f.tested ? "Open" : tag("Not tested")]), "Signal families")));
}

/* ---- Generate ---------------------------------------------------------------------- */
function choiceList(label, options, current, onPick) {
  const box = el("div", { class: "choices", role: "group", "aria-label": label }, options.map(([value, text, small, disabled]) => {
    const b = el("button", { type: "button", "aria-pressed": String(value === current), disabled }, text, small && el("small", {}, small));
    b.addEventListener("click", () => {
      onPick(value);
      box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    });
    return b;
  }));
  return box;
}

/* The two halves of the method: find single signals, then blend the ones that work. */
function pathChoice(current) {
  const card = (id, href, title, text) => el("a", { href, "aria-current": id === current ? "true" : null }, el("b", {}, title), el("span", {}, text));
  return el("nav", { class: "paths", "aria-label": "What to do" },
    card("find", "#/generate", "Find new signals", "Gemini writes simple ideas. Test each one alone."),
    card("blend", "#/generate?tab=blend", "Blend tested signals", "See which of your signals may work well together."));
}

/* ---- one-click research round -------------------------------------------------------- */
const ROUND = { running: ["Running", "warn"], done: ["Finished", "pass"], stopped: ["Stopped early", "warn"], interrupted: ["Cut off", "warn"] };
const STEP = { waiting: ["Not started", "grey"], running: ["Now", "warn"], done: ["Done", "pass"], stopped: ["Stopped here", "warn"] };
const alphaLink = (id) => el("a", { class: "link", href: `#/results?alpha=${id}` }, `#${id}`);

/* What the click will do, before it is made. */
function roundPlan(d, start) {
  const p = d.plan;
  const go = el("button", { class: "btn primary", type: "button", disabled: !!d.why_not }, "Start research round");
  go.addEventListener("click", () => { go.disabled = true; start(p.max_runs).catch((e) => { toast(e.message, "err"); go.disabled = false; }); });
  return [
    el("p", {}, `One click finds ideas and tests the best ${p.ideas || 5} on BRAIN one at a time.${p.follow_ups ? ` Then up to ${plural(p.follow_ups, "promising signal")} ${p.follow_ups === 1 ? "gets" : "get"} a new version with one change.` : ""} The other runs go to the best blends.`),
    el("dl", { class: "figures mt" },
      el("div", {}, el("dt", {}, "Runs it may use"), el("dd", {}, `Up to ${p.max_runs}`, el("small", {}, "fewer if no blend looks good"))),
      el("div", {}, el("dt", {}, "Left today"), el("dd", {}, String(p.remaining), el("small", {}, `of ${p.cap}`))),
      el("div", {}, el("dt", {}, "Submits"), el("dd", {}, "Never", el("small", {}, "you do that on BRAIN")))),
    el("div", { class: "row wrap" }, go, el("span", { class: "hint" }, d.why_not || "You can stop it at any time. It never starts another round by itself.")),
  ];
}

/* What the next round will ask Gemini for: worked out from the log, before anything is asked. */
function nextPlan(mix, closing, coverage) {
  const rows = (list, name) => list.map((x) => [name(x), String(x.slots), x.exploring ? String(x.exploring) : "", x.why]);
  const head = (first) => [[first], ["Ideas", "r"], ["Exploring", "r"], ["Why"]];
  const share = (v) => `${Math.round(v * 100)}%`;
  return fold("What the next round will ask for", false,
    el("p", { class: "hint" }, "Most ideas go to the kinds of data and formulas that added something to your alphas so far. The exploring ones go to what was tried least, whatever the results were. A signal counts with its own Sharpe or with what it adds to your alphas, whichever is lower. Only this mix changes by itself, never a hurdle or a limit."),
    table(head("Kind of data"), rows(mix.datasets, (x) => `${cap(x.label)} (${x.name})`), "Ideas by kind of data"),
    el("div", { class: "mt" }, table(head("Formula"), rows(mix.forms, (x) => cap(x.label)), "Ideas by formula")),
    closing.length > 0 && el("div", { class: "mt" }, table([["Kind of data"], ["Open or closed, and why"]], closing.map((x) => [`${cap(x.label)} (${x.name})`, x.why]), "Why each kind of data is open or closed")),
    coverage.length > 0 && el("div", { class: "mt" },
      el("p", { class: "hint" }, "Your own runs showed that these fields cover more or fewer stocks than your notes say. The new figure is used, and your notes stay as they are."),
      table([["Field"], ["Stocks it covers", "r"], ["In your notes", "r"], ["Shown by"]], coverage.map((x) => [x.field, share(x.share), x.noted == null ? "Not noted" : share(x.noted), alphaLink(x.alpha)]), "Fields whose coverage your own runs corrected")),
    mix.notes.map((t) => el("p", { class: "hint" }, t)));
}

function roundSteps(r) {
  const line = (x) => el("li", {}, tag({ kept: "Kept", dropped: "Dropped", result: "Result", info: "Note" }[x.tone], x.tone === "kept" ? "pass" : "grey"),
    el("div", {}, x.id != null && [alphaLink(x.id), " "], x.text && sentence(x.text), x.why.length > 0 && el("small", {}, sentence(x.why.join("; ")))));
  return el("ol", { class: "steps" }, r.steps.map((s) => {
    const [label, kind] = STEP[s.status] || STEP.waiting;
    const kept = s.lines.filter((x) => x.tone !== "dropped"), out = s.lines.filter((x) => x.tone === "dropped");
    return el("li", { "data-step": s.key }, el("div", { class: "row wrap spread" }, el("b", {}, s.title), tag(label, kind)),
      s.note && el("p", { class: "hint" }, sentence(s.note)),
      s.status === "running" && r.now && el("p", { class: "row", role: "status" }, el("span", { class: "spinner" }), sentence(r.now)),
      kept.length > 0 && el("ul", { class: "log" }, kept.map(line)),
      out.length > 0 && fold(`${out.length} dropped`, false, el("ul", { class: "log" }, out.map(line))));
  }));
}

/* Opens the version of an alpha with the gaps in its data filled, ready to save as its next one. */
const filledLink = (id, code) => el("a", { class: "link", href: `#/write?parent=${id}&note=${encodeURIComponent("gaps in the data filled")}&code=${encodeURIComponent(code)}` }, "Open the filled version");

function roundSummary(r) {
  const s = r.summary;
  const rows = r.results.map((x) => [alphaLink(x.id), { blend: "Blend", "follow-up": "New version" }[x.what] || "Single", gradeTag(x.grade), fx(x.sharpe), fx(x.fitness), pct(x.turnover), x.missed.join("; ") || "Nothing"]);
  return [
    r.stop && note("info", sentence(r.stop.reason)),
    s.next.length > 0 && [el("h3", { class: "sub-title" }, "What to do next"), el("ul", { class: "plain" }, s.next.map((n) => el("li", {}, n.text, n.id != null && [" ", n.code ? filledLink(n.id, n.code) : el("a", { class: "link", href: `#/results?alpha=${n.id}` }, `Open #${n.id}`)])))],
    rows.length > 0 && [el("h3", { class: "sub-title" }, "Results"),
      table([["Alpha", "nowrap"], ["Kind"], ["Result", "nowrap"], ["Sharpe", "r"], ["Fitness", "r"], ["Turnover", "r"], ["Missed"]], rows, "Results of this round")],
    s.learned.length > 0 && [el("h3", { class: "sub-title" }, "What was learned"), el("ul", { class: "plain" }, s.learned.map((t) => el("li", {}, sentence(t))))],
  ];
}

/* A round, the stock and the single tests wait for each other: when one starts or ends, the others
   ask the server again whether their button works. */
const workChanged = () => document.dispatchEvent(new Event("work-changed"));
function onWorkChanged(box, reload) {
  const again = () => { if (box.isConnected) reload().catch(() => {}); else document.removeEventListener("work-changed", again); };
  document.addEventListener("work-changed", again);
}

/* Redraws itself while a round runs; what is on the page always comes from the server. */
function researchPanel(first) {
  const box = el("div", { class: "round-box" });
  let data = first, seen = "";
  const draw = () => {
    const sig = JSON.stringify(data);
    if (sig === seen) return;
    seen = sig;
    const open = new Set([...box.querySelectorAll("li[data-step] details[open]")].map((x) => x.closest("li").dataset.step));
    const r = data.round, running = r && r.status === "running";
    const runs = r && el("span", { class: "hint" }, `${r.runs_used} of ${r.max_runs} runs used`);
    const kids = [];
    if (running) {
      const stop = el("button", { class: "btn", type: "button", disabled: r.stopping }, r.stopping ? "Stopping" : "Stop");
      stop.addEventListener("click", () => { stop.disabled = true; send("/api/research/stop", {}).catch((e) => toast(e.message, "err")); });
      kids.push(sec("Research round", { right: tag(...ROUND.running) },
        el("div", { class: "row wrap spread" }, runs, stop),
        el("div", { class: "meter mt" }, el("div", { style: { width: `${(100 * r.runs_used) / Math.max(r.max_runs, 1)}%` } })),
        r.stopping && el("p", { class: "hint mt" }, "It finishes the current step, starts nothing new and keeps every result."),
        roundSteps(r)));
    } else {
      kids.push(sec("Research round", {}, ...roundPlan(data, (n) => send("/api/research/start", { max_runs: n }))));
      if (r) kids.push(sec(`Last round, ${shortDate(r.started)}`, { right: el("div", { class: "row" }, runs, tag(...(ROUND[r.status] || ROUND.stopped))) },
        roundSummary(r), el("div", { class: "mt" }, fold("Every step, with reasons", r.status !== "done", roundSteps(r)))));
    }
    box.replaceChildren(...kids);
    for (const key of open) { const d = box.querySelector(`li[data-step="${key}"] details`); if (d) d.open = true; }
  };
  const send = async (path, body) => { data = await api(path, { method: "POST", body }); draw(); watch(); refreshBrainChip(); workChanged(); };
  let timer = null;
  const watch = () => {
    if (timer || !(data.round && data.round.status === "running")) return;
    timer = setInterval(async () => {
      if (!box.isConnected) { clearInterval(timer); timer = null; return; }
      try {
        data = await api("/api/research");
        const over = data.round.status !== "running";
        if (over) { clearInterval(timer); timer = null; loadMeta(true); refreshBrainChip(); }
        draw();
        if (over) workChanged();
      } catch { /* server gone: try again on the next tick */ }
    }, 2000);
  };
  draw();
  onWorkChanged(box, async () => { data = await api("/api/research"); draw(); watch(); });
  setTimeout(watch, 0);
  return box;
}

/* Ideas written ahead: one click asks a strong model once, and nothing is simulated. */
function stockPanel(first) {
  const box = el("section", { class: "panel mt" });
  let data = first, timer = null;
  const draw = () => {
    const open = box.querySelector("details[open]") !== null, n = data.ideas.length;
    const go = el("button", { class: "btn", type: "button", disabled: data.busy || !!data.why_not }, data.busy ? "Preparing" : "Prepare ideas");
    go.addEventListener("click", async () => {
      go.disabled = true;
      try { data = await api("/api/stock/prepare", { method: "POST", body: {} }); } catch (e) { toast(e.message, "err"); }
      draw(); watch(); workChanged();
    });
    box.replaceChildren(...[
      el("div", { class: "row spread wrap" }, el("h2", { class: "sec-title" }, "Stock of ideas"), go),
      el("p", {}, n ? `${plural(n, "idea")} ${n === 1 ? "waits" : "wait"} for a round.` : "No ideas are waiting.", " ",
        n >= data.enough ? "The next round chooses from these first." : `With ${data.enough} that fit, a round does not need Gemini.`),
      el("p", { class: "hint" }, "One click asks a strong model once and stores the ideas that pass every check. It uses no simulations."),
      data.busy && note("info", `${data.say} ${data.seconds >= 60 ? `${Math.floor(data.seconds / 60)} min` : `${data.seconds} s`} so far.`),
      !data.busy && data.last && note(data.last.ok ? "info" : "warn", data.last.text),
      !data.busy && data.why_not && el("p", { class: "hint" }, data.why_not),
      n > 0 && fold("See the ideas", open, el("div", { class: "stack mt" }, data.ideas.map((i) => el("div", {},
        el("div", { class: "row wrap" }, el("b", {}, cap(i.about.join(", ") || i.fields.join(", "))), i.theme && tag(i.theme)),
        el("p", { class: "hint" }, [i.form && cap(i.form), `${i.family}`, `written by ${i.model} ${i.age}`].filter(Boolean).join(", ")),
        el("p", { class: "muted" }, i.intuition), codeBlock(i.expression, { copy: false, plain: true }))))),
    ].filter(Boolean));
  };
  const watch = () => {
    if (timer || !data.busy) return;
    timer = setInterval(async () => {
      if (!box.isConnected) { clearInterval(timer); timer = null; return; }
      try { data = await api("/api/stock"); } catch { return; }
      if (!data.busy) { clearInterval(timer); timer = null; workChanged(); }
      draw();
    }, 2000);
  };
  draw();
  onWorkChanged(box, async () => { data = await api("/api/stock"); draw(); watch(); });
  setTimeout(watch, 0);
  return box;
}

/* The user's list of tests with a published reason: each runs once, as written. */
function singlesPanel(first) {
  const box = el("section", { class: "panel mt" });
  let data = first, timer = null;
  const STATES = { waits: ["Waits", "grey"], queued: ["In the queue", "grey"], running: ["Running", "warn"], blocked: ["Cannot run", "fail"] };
  const outcome = (t) => [
    `Sharpe ${fx(t.sharpe)}, Fitness ${fx(t.fitness)}. `,
    t.useful == null ? "Load its daily profits on the blend page to see if a blend can use it. " : t.useful ? "Useful in a blend. " : "No use for a blend. ",
    alphaLink(t.alpha_id)];
  const draw = () => {
    const open = box.querySelector("details[open]") !== null, n = data.waiting, left = data.tests.filter((t) => t.state === "queued").length;
    const go = el("button", { class: "btn", type: "button", disabled: data.busy || !!data.why_not || !data.next }, data.busy ? "Testing" : data.next > 1 ? `Test the next ${data.next}` : "Test the next one");
    go.addEventListener("click", async () => {
      go.disabled = true;
      try { data = await api("/api/single-tests/run", { method: "POST", body: { max_runs: data.next } }); } catch (e) { toast(e.message, "err"); }
      draw(); watch(); refreshBrainChip(); workChanged();
    });
    const stop = left > 0 && el("button", { class: "btn", type: "button" }, "Stop after this one");
    if (stop) stop.addEventListener("click", async () => {
      stop.disabled = true;
      try { await api("/api/brain/cancel-waiting", { method: "POST", body: {} }); data = await api("/api/single-tests"); } catch (e) { toast(e.message, "err"); }
      draw();
    });
    box.replaceChildren(...[
      el("div", { class: "row spread wrap" }, el("h2", { class: "sec-title" }, "Single tests"),
        el("div", { class: "row wrap" }, !data.busy && data.next > 0 && el("span", { class: "hint" }, `Uses up to ${plural(data.next, "run")}.`), stop, (n > 0 || data.busy) && go)),
      el("p", {}, data.busy ? `Testing one at a time, ${left} more to go.` : n ? `${plural(n, "single test")} ${n === 1 ? "waits" : "wait"}. Each has a published reason and fixed code. It is tested once and never changed.` : "No single test waits."),
      !data.busy && n > 0 && data.why_not && el("p", { class: "hint" }, data.why_not),
      fold("See the tests", open, el("div", { class: "stack mt" }, data.tests.map((t) => el("div", {},
        el("div", { class: "row wrap" }, el("b", {}, t.name), t.state === "tested" ? gradeTag(t.grade) : tag(...STATES[t.state])),
        t.state === "tested" && el("p", {}, outcome(t)),
        t.why && el("p", {}, sentence(t.why)),
        t.reason && el("p", { class: "muted" }, sentence(t.reason)), codeBlock(t.code, { copy: false, plain: true }))))),
    ].filter(Boolean));
  };
  const watch = () => {
    if (timer || !data.busy) return;
    timer = setInterval(async () => {
      if (!box.isConnected) { clearInterval(timer); timer = null; return; }
      try { data = await api("/api/single-tests"); } catch { return; }
      if (!data.busy) { clearInterval(timer); timer = null; refreshBrainChip(); workChanged(); }
      draw();
    }, 3000);
  };
  draw();
  onWorkChanged(box, async () => { data = await api("/api/single-tests"); draw(); watch(); });
  setTimeout(watch, 0);
  return box;
}

async function pageGenerate(page, params) {
  if (params.get("tab") === "blend") return pageBlend(page);
  const [meta, quota, themes, used, research, plan, stock, singles] = await Promise.all([loadMeta(), api("/api/quota"), api("/api/themes").catch(() => null), api("/api/used-up").catch(() => []), api("/api/research").catch(() => null), api("/api/plan").catch(() => null), api("/api/stock").catch(() => null), api("/api/single-tests").catch(() => null)]);
  const g = S.gen;
  if (!g.tier && meta.models.length) g.tier = meta.models[0].tier;
  page.append(pageHead("Generate", "Let one click run a whole round, or do the two steps yourself. Every idea is checked, and only the best are kept."),
    ...(research ? [researchPanel(research), plan && plan.mix && plan.mix.datasets.length > 1 && el("div", { class: "panel mt" }, nextPlan(plan.mix, plan.closing || [], plan.coverage || [])), stock && stockPanel(stock), singles && singles.tests.length > 0 && singlesPanel(singles), el("h2", { class: "sec-title by-hand" }, "Step by step")].filter(Boolean) : []), pathChoice("find"));

  const hint = el("p", { class: "hint" });
  const updateHint = () => {
    const m = quota.models.find((x) => x.tier === g.tier);
    hint.textContent = g.dry ? "Builds the prompt only, without calling Gemini."
      : m ? `Uses 1 call. ${m.remaining} of ${m.budget} left today for this model.` : "Uses 1 Gemini call.";
  };
  const models = choiceList("Model", ["lite", "strong", "second", "fallback"].map((tier) => {
    const m = meta.models.find((x) => x.tier === tier);
    return [tier, tierName(tier), m ? m.model : "not configured", !m];
  }), g.tier, (tier) => { g.tier = tier; updateHint(); });

  const out = el("output", { "aria-live": "polite" }, g.n);
  const step = (d) => { g.n = Math.max(1, Math.min(meta.max_ideas, g.n + d)); out.textContent = g.n; };
  const stepper = el("div", { class: "stepper" },
    el("button", { type: "button", "aria-label": "Keep fewer ideas", onclick: () => step(-1) }, icon("minus")), out,
    el("button", { type: "button", "aria-label": "Keep more ideas", onclick: () => step(1) }, icon("plus")));
  const family = el("select", { class: "select", id: "family" },
    ["auto", ...meta.families].map((f) => el("option", { value: f, selected: g.family === f }, f === "auto" ? "Let the planner choose" : cap(f))));
  family.addEventListener("change", () => { g.family = family.value; });
  const dry = el("input", { type: "checkbox", id: "dry" });
  dry.checked = g.dry;
  dry.addEventListener("change", () => { g.dry = dry.checked; updateHint(); });
  updateHint();

  const go = el("button", { class: "btn", type: "button" }, "Generate");
  const results = el("div", { class: "s8 stack" });
  page.append(el("div", { class: "grid" },
    el("section", { class: "panel s4 stack", style: { alignSelf: "start" } },
      el("div", { class: "field" }, el("span", { class: "label" }, "Model"), models),
      el("div", { class: "field" }, el("span", { class: "label" }, "Ideas to keep"), stepper, el("p", { class: "hint" }, `The best of ${meta.candidates || 12} that Gemini writes.`)),
      el("div", { class: "field" }, el("label", { for: "family" }, "Signal family"), family),
      yieldSwitches(used),
      el("label", { class: "check", for: "dry" }, dry, el("span", {}, "Dry run", el("span", { class: "hint" }, "Show the prompt instead of sending it"))),
      !meta.models.length && note("warn", "No model configured. Set LLM_MODEL in credentials.env, then reload."),
      el("div", { class: "row" }, go, hint),
      el("p", { class: "hint" }, `Fields come from the ${meta.kb_fields.toLocaleString()} in your knowledge base.`)),
    results));
  if (themes && themes.themes.length) {
    const closed = new Set((plan && plan.closed_themes) || []);
    const state = (t) => t.tried ? "Tried" : t.missing ? "No field for it" : t.single ? "One test planned" : closed.has(t.name) ? "Its data is closed" : "New";
    const open = themes.themes.filter((t) => state(t) === "New").length;
    page.append(el("div", { class: "panel mt" }, fold(`Idea themes (${open} not tried yet)`, false,
      el("p", { class: "hint" }, `Published ideas that Gemini may start from. Edit them in ${themes.path}.`),
      themes.note && note("info", themes.note),
      el("div", { class: "stack mt" }, themes.themes.map((t) => el("div", {}, el("div", { class: "row wrap" }, el("b", {}, t.name), tag(state(t), state(t) === "New" ? "pass" : "grey"), t.evidence && tag(`${cap(t.evidence)} evidence`), (t.alphas || []).map((a) => el("a", { class: "link", href: `#/results?alpha=${a}` }, `#${a}`))), el("p", { class: "muted" }, t.text)))))));
  }
  const droppedSlot = el("div", { class: "mt" });
  page.append(droppedSlot);
  showDropped(droppedSlot);

  const render = () => results.replaceChildren(...renderGenerated(g).filter(Boolean));
  go.addEventListener("click", async () => {
    g.loading = true; g.error = null; g.result = null; g.since = Date.now();
    go.disabled = true;
    render();
    try {
      g.result = await api("/api/generate", { method: "POST",
        body: { tier: g.tier, n: g.n, family: g.family, dry_run: g.dry } });
      if (!g.dry) { toast(`${plural(g.result.ideas.filter((i) => i.kept).length, "idea")} saved to the log`); loadMeta(true); }
    } catch (e) {
      g.error = e;
    } finally {
      g.loading = false; go.disabled = false;
      render();
      updateQuota();
      showDropped(droppedSlot);
    }
  });
  const updateQuota = async () => {
    try { const q = await api("/api/quota"); quota.models = q.models; updateHint(); } catch { /* keep the old numbers */ }
  };
  render();
}

/* Kinds of signal that the submitted alphas already use, and the user's own say in it. */
function yieldSwitches(used, onChange) {
  return used.map((u, i) => {
    const box = el("input", { type: "checkbox", id: `avoid-${i}` });
    box.checked = u.avoid;
    box.addEventListener("change", async () => {
      box.disabled = true;
      try { await api("/api/used-up", { method: "POST", body: { family: u.family, avoid: box.checked } }); if (onChange) onChange(); } catch (e) { box.checked = !box.checked; toast(e.message, "err"); }
      box.disabled = false;
    });
    return el("label", { class: "check", for: `avoid-${i}` }, box, el("span", {}, `Leave out ${u.family} over price`, el("span", { class: "hint" }, "Your best alphas already use this signal")));
  });
}

/* ---- Blend tested signals ------------------------------------------------------------ */
async function pageBlend(page) {
  page.append(pageHead("Generate", "Estimates how your tested signals would do together, from their saved daily profit. Nothing runs until you start it."), pathChoice("blend"));
  let p, r, used;
  try { [p, r, used] = await Promise.all([api("/api/profits"), api("/api/blends"), api("/api/used-up"), loadMeta()]); } catch (e) {
    page.append(el("div", { class: "panel" }, note("err", e.message === "Not Found" ? "Restart the dashboard to use this page." : e.message)));
    return;
  }
  page.append(el("div", { class: "grid", style: { alignItems: "start" } },
    el("div", { class: "s4" }, profitSection(p, page), signalSection(r, used), checkSection(r), r.luck && luckSection(r.luck)),
    el("div", { class: "s8" }, blendSection(r, p))));
}

function profitSection(p, page) {
  const body = el("div", { class: "stack" });
  const running = p.status === "running";
  const wait = (s) => (s < 60 ? `${s} seconds` : `about ${Math.ceil(s / 60)} minutes`);
  const post = (path) => async (e) => {
    e.target.disabled = true;
    try { await api(path, { method: "POST", body: {} }); route(); } catch (err) { toast(err.message, "err"); e.target.disabled = false; }
  };
  if (running) {
    const line = el("p", { role: "status" }), fill = el("div", {});
    const show = (x) => { line.textContent = `${x.done} of ${x.total} saved.`; fill.style.width = `${(100 * x.done) / Math.max(x.total, 1)}%`; };
    show(p);
    append(body, [line, el("div", { class: "meter" }, fill), el("div", { class: "row" }, el("button", { class: "btn sm", type: "button", onclick: post("/api/profits/stop") }, "Stop"))]);
    const tick = setInterval(async () => {
      if (!page.isConnected) { if (page.dataset.shown) clearInterval(tick); return; }
      page.dataset.shown = "1";
      try { const x = await api("/api/profits"); if (x.status !== "running") { clearInterval(tick); route(); } else show(x); } catch { /* try again */ }
    }, 2000);
  } else if (p.missing) {
    append(body, [
      p.status === "error" && note("err", p.message), p.status === "stopped" && note("info", p.message),
      el("p", { class: "muted" }, "The day-by-day profit of your own alphas. Each one is read from BRAIN once and then kept on this computer."),
      el("p", {}, `${plural(p.missing, "request")} to BRAIN${p.missing > 1 ? `, one every ${p.gap} seconds: ${wait(p.seconds)}` : ""}. More if BRAIN asks to wait or to sign in.`),
      el("div", { class: "row" }, el("button", { class: "btn primary", type: "button", onclick: post("/api/profits/fetch") }, `Get ${p.missing === 1 ? "1 history" : `${p.missing} histories`}`))]);
  } else body.append(el("p", { class: "muted" }, p.own ? "Every history is saved. New alphas appear here after their run." : "Run an alpha on BRAIN first."));
  return sec("Profit history", { right: el("span", { class: "hint num" }, `${p.have} of ${p.own} saved`) }, body);
}

/* Which tested signals the suggestions are made from, and the user's own say in it. */
function signalSection(r, used) {
  if (!r.pool || !(r.pool.length || r.left_out.length)) return null;
  const choose = (id, use, label) => el("button", { class: "btn sm ghost", type: "button", "aria-label": `${label}: #${id}`, onclick: async (e) => {
    e.target.disabled = true;
    try { await api(`/api/alphas/${id}/blend-use`, { method: "POST", body: { use } }); route(); } catch (err) { toast(err.message, "err"); e.target.disabled = false; }
  } }, label);
  const link = (id) => el("a", { class: "link", href: `#/results?alpha=${id}` }, `#${id}`);
  const line = (head, text, button) => el("li", {}, el("div", { class: "row spread" }, head, button), el("p", { class: "hint" }, text));
  return sec("Signals to blend", { right: el("span", { class: "hint num" }, `${r.pool.length} in use`) },
    r.pool.length > 0 && el("ul", { class: "signals" }, r.pool.map((s) => line(el("span", {}, link(s.id), s.reversed ? " reversed" : "", el("span", { class: "muted" }, `  Sharpe ${fx(Math.abs(s.sharpe))}`)), s.code, choose(s.id, false, "Don't use")))),
    r.left_out.length > 0 && fold(`${r.left_out.length} left out`, r.left_out.some((s) => s.by_user || s.filled), el("ul", { class: "signals" },
      r.left_out.map((s) => line(link(s.id), [sentence(s.why), s.filled && [" Similar data on more stocks would be better. Filling its gaps helps only where values come and go. ", filledLink(s.id, s.filled)]], s.by_user && choose(s.id, true, "Use again"))))),
    used.length > 0 && el("div", { class: "mt" }, yieldSwitches(used, route)));
}

/* How far the same estimate was off on blends that were really run. */
function checkSection(r) {
  const c = r.check;
  const kids = [];
  if (c.sharpe_error == null) kids.push(el("p", { class: "muted" }, "Not checked yet. It needs the profit history of blends you have run and of their parts."));
  else {
    kids.push(el("p", {}, `On ${plural(c.blends.length, "blend")} you really ran, the estimated Sharpe was off by ${fx(c.sharpe_error)} on average.`),
      c.recent_bias != null && Math.abs(c.recent_bias) >= 0.05 && el("p", {}, `The last 3 came out ${fx(Math.abs(c.recent_bias))} ${c.recent_bias > 0 ? "lower" : "higher"} than estimated on average.`),
      c.discounts && el("p", {}, `So the expected Sharpe is ${fx(c.discounts.base)} below the estimate, ${fx(c.discounts.base + c.discounts.moved)} when a part moves to another group, ${fx(c.discounts.reversed)} more when a part is turned round, and ${fx(c.discounts.tilted)} more when a part leans towards the most traded stocks.${c.expected_error == null ? "" : ` After that it was off by ${fx(c.expected_error)} on average.`}`),
      !c.trusted && note("warn", c.blends.length < 2 ? "One blend is too few to trust it." : "That is too far off to rank by."),
      table([["Alpha"], ["Sharpe", "r"], ["Real", "r"], ["Turnover", "r"], ["Real", "r"]], c.blends.slice().sort((a, b) => b.id - a.id).map((b) => [`#${b.id}`, fx(b.sharpe), fx(b.real_sharpe), pct(b.turnover, 0), pct(b.real_turnover, 0)]), "Estimates against real runs"));
  }
  if (c.sub_universe_error != null) kids.push(el("p", { class: "hint" }, `The sub-universe number is only a rough guide: on these blends it was off by ${fx(c.sub_universe_error)} on average.${c.discounts?.seen?.sub_universe ? ` So ${fx(c.discounts.sub_universe)} is taken off, worked out from ${plural(c.discounts.seen.sub_universe, "real blend")}.` : ""}`));
  if (c.correlations.length) kids.push(table([["Correlation"], ["Estimate", "r"], ["BRAIN", "r"]], c.correlations.map((x) => [`#${x.id} with #${x.other}`, fx(x.estimate, 3), fx(x.real, 3)]), "Correlation against BRAIN"));
  if (r.unused.length) kids.push(fold(`${plural(r.unused.length, "history")} not used`.replace("historys", "histories"), false, r.unused.map((u) => el("p", { class: "hint" }, `#${u.id}: ${sentence(u.why)}`))));
  return sec("How good are the estimates?", {}, el("div", { class: "stack" }, kids));
}

function blendSection(r, p) {
  const intro = [];
  if (r.problems.length) {
    return sec("Suggested blends", {}, emptyState("No suggestions yet", r.problems.join(" "), p.missing ? null : el("a", { class: "btn", href: "#/generate" }, "Find new signals")));
  }
  if (r.blends.length && !r.check.trusted) intro.push(note("warn", "The estimates are not proven, so this list is not in order of quality. It starts with the blends least like what you already have."));
  intro.push(...r.notes.map((n) => note("info", n)));
  if (r.blends.length) intro.push(el("p", { class: "hint" }, `The best of ${r.tried} combinations, so the best ones look a little too good. That is why something is taken off. How close they are to other people's alphas is a rough guess from the lists BRAIN gives with every result.`));
  return sec("Suggested blends", { right: r.blends.length > 0 && tag("Estimate", "warn") }, el("div", { class: "notes" }, intro),
    el("div", { class: r.blends.length ? "mt" : null }, r.blends.map((b) => blendItem(b))));
}

const chanceText = (p) => (p < 0.005 ? "fewer than 1 of 100 tries" : `about ${Math.round(100 * p)} of 100 tries`);

/* How good the best pick would look if no signal were worth anything. Only for information. */
function luckSection(l) {
  const s = l.single;
  return sec("How much could be luck?", {}, el("div", { class: "stack" },
    el("p", {}, `You tested ${plural(l.signals, "single signal")} with a saved history. If none of them were worth anything, the best one would still show a Sharpe of about ${fx(s.typical)}, and the best blend about ${fx(l.blend.typical)}.`),
    el("p", {}, `Your best single signal, #${l.best_id}, shows ${fx(l.best_sharpe)}. Luck alone reaches that in ${chanceText(s.chance)}. Its cautious Sharpe is ${fx(s.cautious)}.`),
    el("p", { class: "hint" }, `Signals that nearly repeat each other count as one: this is like the best of ${s.tries.toLocaleString("en-GB")} unrelated signals. The cautious Sharpe is what one alpha, tried once, would need to be as hard to reach by luck.`),
    el("p", { class: "hint" }, "It says something about the years to come, not about BRAIN's test: that uses the same past years, so it holds the same luck. No hurdle and no order of blends uses these numbers. An alpha with a good reason behind it deserves more trust than they show.")));
}

function blendItem(b) {
  const e = b.estimate, near = b.closest_submitted, last = Object.keys(e.yearly).sort().at(-1);
  let savedId = null;
  const btn = el("button", { class: "btn sm ghost", type: "button" }, "Save only");
  const save = async () => {
    if (savedId) return savedId;
    const a = await api("/api/alphas", { method: "POST", body: { code: b.code, change_note: b.change_note } });
    savedId = a.id;
    btn.disabled = true;
    btn.textContent = `Saved as #${a.id}`;
    return a.id;
  };
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try { toast(`Alpha #${await save()} is in the log`); } catch (err) { toast(err.message, "err"); btn.disabled = false; }
  });
  const fig = (label, value, small) => el("div", {}, el("dt", {}, label), el("dd", {}, value, small && el("small", {}, small)));
  return el("article", { class: "item" },
    el("div", { class: "item-head" }, el("h3", {}, b.parts.map((x, i) => [i ? " + " : "", `${Math.round(x.weight * 100)}% `, el("a", { class: "link", href: `#/results?alpha=${x.id}` }, `#${x.id}`), x.reversed ? " reversed" : ""]))),
    el("dl", { class: "figures" }, fig("Sharpe", `~${fx(e.expected ?? e.sharpe)}`, e.expected != null && `estimate ${fx(e.sharpe)}, less ${fx(e.discount)}`), fig(`In ${last}`, e.yearly[last] == null ? "-" : `~${fx(e.yearly[last])}`, "Sharpe, that year alone"),
      fig("Fitness", e.fitness == null ? "-" : `~${fx(e.expected_fitness ?? e.fitness)}`), fig("Turnover", e.turnover == null ? "-" : pct(e.turnover, 0), "at most, as a rule"),
      near && fig("Correlation", `~${fx(near.correlation)}`, `with your #${near.id}`),
      e.sub_universe != null && fig("Sub-universe", `~${fx(e.expected_sub_universe ?? e.sub_universe)}`, `${e.expected_sub_universe != null ? `rough guide ${fx(e.sub_universe)}, less ${fx(e.sub_discount)}` : "rough guide"}; needs ${fx(b.sub_universe_needed)}`)),
    codeBlock(b.code), el("p", {}, b.reason),
    b.luck && el("p", { class: "hint" }, `Luck alone often reaches ${fx(b.luck.typical)} here, and this estimate in ${chanceText(b.luck.chance)}. Cautious Sharpe after that: ${b.luck.cautious > 0 ? fx(b.luck.cautious) : "none, it is no better than luck"}.`),
    b.warnings.length > 0 && el("div", { class: "notes mt" }, b.warnings.map((w) => note("warn", w))),
    fold("Estimated Sharpe by year", false, table(Object.keys(e.yearly).map((y) => [y, "r"]), [Object.values(e.yearly).map((v) => fx(v))], "Estimated Sharpe by year")),
    el("div", { class: "row wrap mt" }, simulateButton(null, { label: "Save and simulate", cls: "btn sm", before: save }), btn));
}

function renderGenerated(g) {
  if (g.loading) {
    const m = S.meta.models.find((x) => x.tier === g.tier);
    const timer = el("span", { class: "num muted" }, "0 s");
    const text = el("span", {}, g.dry ? "Building the prompt." : `Asking ${m ? m.model : "Gemini"} for ${S.meta.candidates || 12} ideas. This usually takes 30 to 90 seconds.`);
    const iv = setInterval(() => {
      if (!timer.isConnected) return clearInterval(iv);
      const s = Math.round((Date.now() - g.since) / 1000);
      timer.textContent = `${s} s`;
      if (s >= 60 && !g.dry) text.textContent = "Still waiting for Gemini. If this model is busy, the next one is tried.";
    }, 500);
    return [el("div", { class: "panel row", role: "status" }, el("span", { class: "spinner" }),
      text, timer)];
  }
  if (g.error) {
    const technical = g.error.data && g.error.data.technical;
    return [el("div", { class: "panel" }, note(technical ? "warn" : "err", g.error.message, technical && "No ideas this time."), technical && fold("Details", false, el("p", { class: "hint" }, technical)))];
  }
  const r = g.result;
  if (!r) return [el("div", { class: "panel" }, emptyState("No round yet in this session", "The ideas appear here with their code, the reasoning and the code check. Earlier ones are in History."))];

  const notes = [...r.plan.notes.map((n) => note("info", sentence(n))), r.answered && el("p", {}, r.answered),
    r.attempts.length > (r.answered ? 1 : 0) && fold("Details", false, el("p", { class: "hint" }, r.attempts.join("; ")))];
  const slots = `Planned families: ${r.plan.slots.map((s) => s.family).join(", ")}.`;
  if (r.dry_run) {
    return [sec("Prompt preview", {}, el("p", { class: "muted" }, slots), el("div", { class: "notes mt" }, notes),
      fold(`User prompt, ${r.prompt.length.toLocaleString()} characters`, true, codeBlock(r.prompt, { plain: true, scroll: true })),
      fold(`System prompt, ${r.system.length.toLocaleString()} characters`, false, codeBlock(r.system, { plain: true, scroll: true })))];
  }
  const order = (i) => (i.kept ? 0 : i.outranked ? 1 : 2);
  const ideas = r.ideas.slice().sort((a, b) => order(a) - order(b) || (a.alpha_id || 0) - (b.alpha_id || 0));
  const kept = r.ideas.filter((i) => i.kept).length;
  const slot = el("div", { class: "round-slot mt" });
  if (kept) {
    api("/api/rounds").then((d) => {
      const mine = d.rounds.find((x) => x.round_id === r.round_id);
      if (mine) slot.append(roundRun(mine, d.runs_free));
    }).catch(() => {});
  }
  return [sec(`Round ${r.round_id}: ${kept} of ${plural(r.ideas.length, "idea")} kept`, { right: r.model && el("span", { class: "mono muted" }, r.model) },
    el("p", { class: "muted" }, slots), el("div", { class: "notes mt" }, notes), slot),
  ...ideas.map((idea, i) => el("div", { class: "panel" }, ideaItem(idea, i, r.settings)))];
}

/* The generator stores the reasoning and the buys/shorts line together. */
function whyLines(text) {
  const [why, position] = (text || "").split("\nPosition: ");
  return [position && el("p", {}, el("b", {}, "Position. "), position), why && el("p", { class: "muted" }, why)];
}

/* Ideas of every round that were not saved, with the reason. */
async function showDropped(slot) {
  let rows;
  try { rows = await api("/api/dropped"); } catch { return; }
  if (!rows.length) return;
  slot.replaceChildren(el("div", { class: "panel" }, fold(`Ideas not saved (${rows.length})`, false,
    el("div", { class: "stack" }, rows.map((d) => el("article", { class: "item" },
      el("div", { class: "item-head" }, el("h3", {}, cap(d.family || "Unreadable idea")), el("span", { class: "muted" }, [d.dataset, `round ${d.round_id}`, shortDate(d.created)].filter(Boolean).join(", "))),
      d.expression && codeBlock(d.expression),
      el("div", { class: "notes mt" }, d.reasons.map((r) => note(d.outranked ? "info" : "err", sentence(r)))),
      ...whyLines(d.intuition)))))));
}

function lintNotes(lint) {
  if (!lint.issues.length) return el("p", {}, tag("Pass", "pass"), " No errors or warnings in the code check.");
  return el("div", { class: "notes" }, lint.issues.map((i) => note(i.level === "error" ? "err" : "warn",
    el("span", {}, sentence(i.message), i.fix && el("span", { class: "muted" }, ` Fix: ${sentence(i.fix).replace(/^./, (x) => x.toLowerCase())}`)), `${i.level === "error" ? "Error" : "Warning"} ${i.code}.`)));
}

function ideaItem(idea, i, settings) {
  const about = [cap(idea.family), idea.dataset, idea.horizon && `${idea.horizon} horizon`].filter(Boolean).join(", ");
  if (!idea.kept) {
    return el("article", { class: "item" },
      el("div", { class: "item-head" }, el("h3", {}, `Idea ${i + 1}`), idea.outranked ? tag("Set aside") : tag("Dropped", "fail"), el("span", { class: "muted" }, about)),
      codeBlock(idea.expression), el("div", { class: "notes mt" }, idea.problems.map((p) => note(idea.outranked ? "info" : "err", sentence(p)))));
  }
  return el("article", { class: "item" },
    el("div", { class: "item-head" }, el("h3", {}, `Idea ${i + 1}, v${idea.version}`), el("span", { class: "muted" }, about),
      el("span", { class: "muted" }, idea.duplicate_of ? `Same code as alpha #${idea.duplicate_of}` : `Saved as alpha #${idea.alpha_id}`)),
    codeBlock(idea.expression),
    idea.position && el("p", {}, el("b", {}, "Position. "), idea.position),
    el("p", {}, el("b", {}, "Why it might work. "), idea.intuition),
    (idea.why || []).length > 0 && el("p", {}, el("b", {}, "Why it was kept. "), sentence(idea.why.join("; ")), idea.against.length > 0 && el("span", { class: "muted" }, ` But ${idea.against.join("; ")}.`)),
    idea.theme && el("p", {}, el("b", {}, "Theme. "), idea.theme),
    idea.fields.length > 0 && el("p", {}, el("b", {}, "Fields. "), el("span", { class: "mono" }, idea.fields.join(", "))),
    idea.notes.length > 0 && el("div", { class: "notes mt" }, idea.notes.map((n) => note("info", n))),
    el("div", { class: "mt" }, lintNotes(idea.lint)),
    el("div", { class: "row wrap mt" },
      idea.alpha_id && idea.lint.ok && simulateButton(idea.alpha_id, { cls: "btn sm" }),
      idea.alpha_id && el("a", { class: "link", href: `#/results?alpha=${idea.alpha_id}` }, "Enter a result by hand")),
    el("div", { class: "mt" }, settingsFold(settings)));
}

/* ---- Results ----------------------------------------------------------------------- */
const METRIC_FIELDS = [
  ["sharpe", "Sharpe", ""], ["fitness", "Fitness", ""], ["turnover", "Turnover", "%"],
  ["sub_universe_sharpe", "Sub-universe Sharpe", ""], ["self_correlation", "Self-correlation", ""],
  ["max_weight", "Max weight", "%"], ["correlated_sharpe", "Sharpe of correlated alpha", ""],
];

async function pageResults(page, params) {
  const [alphas] = await Promise.all([api("/api/alphas"), loadMeta()]);
  const st = S.res;
  const wanted = Number(params.get("alpha"));
  if (wanted && alphas.some((a) => a.id === wanted)) st.alphaId = wanted;
  if (!alphas.some((a) => a.id === st.alphaId)) st.alphaId = alphas.length ? alphas[0].id : null;
  page.append(pageHead("Results"));

  if (!alphas.length) {
    page.append(el("div", { class: "panel" }, emptyState("No alphas yet", "Generate ideas, or write your own expression.",
      el("div", { class: "row" }, el("a", { class: "btn primary", href: "#/generate" }, "Generate ideas"), el("a", { class: "btn", href: "#/write" }, "Write your own")))));
    return;
  }

  const select = el("select", { class: "select", id: "alpha" },
    alphas.map((a) => el("option", { value: a.id, selected: a.id === st.alphaId },
      `#${a.id} v${a.version}${a.sharpe == null ? ", untested" : `, Sharpe ${fx(a.sharpe)}`}: ${truncate(a.code, 90)}`)));
  const again = el("span", { style: { flex: "none" } });
  const chosen = () => alphas.find((x) => x.id === st.alphaId);

  const ta = el("textarea", { class: "textarea", id: "paste", "aria-label": "BRAIN results",
    placeholder: "Paste the IS Summary from the BRAIN results page, for example:\n\nSharpe 1.32   Turnover 26.75%   Fitness 1.08\nReturns 9.6%  Drawdown 6.1%   Margin 7.2 bps\nSub-universe Sharpe of 0.61 is above cutoff of 0.57" });
  ta.value = st.text;
  ta.addEventListener("input", () => { st.text = ta.value; });
  const formView = el("div", { class: "form-grid" }, METRIC_FIELDS.map(([key, label, unit]) => {
    const input = el("input", { class: "input num", type: "number", step: "any", id: `m-${key}`, inputmode: "decimal" });
    if (st.metrics[key] != null) input.value = st.metrics[key];
    input.addEventListener("input", () => { st.metrics[key] = input.value === "" ? null : Number(input.value); });
    return el("div", { class: "field" }, el("label", { for: `m-${key}` }, label),
      unit ? el("div", { class: "input-wrap" }, input, el("span", { class: "suffix" }, unit)) : input);
  }));
  const pasteView = el("div", {}, ta);
  const tabs = el("div", { class: "tabs", role: "tablist" });
  const setTab = (t) => {
    st.tab = t;
    tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === t)));
    pasteView.hidden = t !== "paste"; formView.hidden = t !== "form";
  };
  [["paste", "Paste from BRAIN"], ["form", "Type the numbers"]].forEach(([t, label]) =>
    tabs.append(el("button", { type: "button", role: "tab", "data-tab": t, onclick: () => setTab(t) }, label)));
  setTab(st.tab);

  const save = el("input", { type: "checkbox", id: "save" });
  save.checked = st.save;
  save.addEventListener("change", () => { st.save = save.checked; });
  const go = el("button", { class: "btn", type: "button" }, "Grade result");
  const outWrap = el("div", {});
  const manual = fold("Enter a result by hand", false, tabs, pasteView, formView,
    el("div", { class: "row wrap spread mt" },
      el("label", { class: "check", for: "save" }, save, el("span", {}, "Save to the log", el("span", { class: "hint" }, "Untick to preview only"))), go));

  page.append(el("div", { class: "row", style: { marginBottom: "16px" } }, el("label", { for: "alpha", class: "muted" }, "Alpha"), select, again),
    outWrap, el("div", { class: "panel mt" }, manual));

  const show = (out) => { manual.open = false; outWrap.replaceChildren(...resultView(out, chosen().code, (latest) => { st.out = null; chosen().grade = latest.evaluation.grade; show(latest); }).filter(Boolean)); };
  const renderOut = async () => {
    again.replaceChildren(chosen().sharpe == null ? "" : simulateButton(st.alphaId, { label: "Simulate it again", cls: "btn" }));
    if (st.out && st.out.alpha.id === st.alphaId) { show(st.out); return; }
    const mine = st.alphaId;
    outWrap.replaceChildren();
    let latest = null;
    try { latest = await api(`/api/alphas/${mine}/latest`); } catch { /* no saved result yet */ }
    if (st.alphaId !== mine || (st.out && st.out.alpha.id === mine)) return;
    if (latest && latest.evaluation) { show(latest); return; }
    outWrap.replaceChildren(sec("Not tested yet", {}, codeBlock(chosen().code), el("div", { class: "row wrap mt" }, simulateButton(mine, { cls: "btn primary" }), el("span", { class: "hint" }, "Or enter a result you already have below."))));
    manual.open = true;
  };
  select.addEventListener("change", () => { st.alphaId = Number(select.value); st.out = null; renderOut(); });
  go.addEventListener("click", async () => {
    const body = { alpha_id: st.alphaId, save: st.save };
    if (st.tab === "paste") {
      if (!st.text.trim()) { toast("Paste a results block first", "err"); ta.focus(); return; }
      body.text = st.text;
    } else {
      const m = Object.fromEntries(Object.entries(st.metrics).filter(([, v]) => v != null && !Number.isNaN(v)));
      if (!Object.keys(m).length) { toast("Enter at least one number", "err"); return; }
      body.metrics = m;
    }
    go.disabled = true;
    go.replaceChildren(el("span", { class: "spinner" }), "Grading");
    try {
      st.out = await api("/api/results", { method: "POST", body });
      if (st.out.saved) toast(`Recorded for alpha #${st.alphaId}`);
    } catch (e) {
      outWrap.replaceChildren(el("div", { class: "panel" }, note("err", e.message)));
      return;
    } finally {
      go.disabled = false;
      go.replaceChildren("Grade result");
    }
    renderOut();
    outWrap.scrollIntoView({ block: "start" });
  });
  await renderOut();
}

/* The alphas BRAIN compared this one with; over the limit, our Sharpe has to beat every one. */
function matchesSection(out, cls) {
  const over = out.correlated.filter((c) => c.over).length;
  const row = (c) => el("tr", {},
    el("td", {}, c.url ? el("a", { class: "link", target: "_blank", rel: "noopener noreferrer", href: c.url }, c.name || c.id) : c.name || "Unnamed", c.name && c.id && el("span", { class: "muted" }, ` ${c.id}`)),
    el("td", {}, c.over ? tag(fx(c.correlation, 3), "warn") : fx(c.correlation, 3)),
    el("td", {}, fx(c.sharpe)), el("td", {}, c.over ? fx(c.needed) : "-"), el("td", {}, fx(c.fitness)), el("td", {}, pct(c.returns)), el("td", {}, pct(c.turnover)));
  return sec("Alphas BRAIN compared it with", { cls, right: out.correlated.length > 0 && el("span", { class: "hint" }, over ? `${over} of ${out.correlated.length} over the limit` : "None over the limit") },
    out.correlated.length
      ? el("div", { style: { overflowX: "auto" } }, el("table", { class: "matches" },
        el("thead", {}, el("tr", {}, ["Alpha", "Correlation", "Sharpe", "You need", "Fitness", "Returns", "Turnover"].map((t) => el("th", { scope: "col" }, t)))),
        el("tbody", {}, out.correlated.map(row))))
      : el("p", { class: "muted" }, out.self_correlation == null ? "BRAIN gave no self-correlation for this run."
        : `Highest correlation ${fx(out.self_correlation, 3)}. The list of matching alphas was not saved with this result. Open the Correlation box on BRAIN to see it.`));
}

/* What BRAIN's submission check said, typed in by the user. */
function verdictSection(out, cls, onSaved) {
  const v = out.verdict;
  const why = el("input", { class: "input", id: "verdict-why", maxlength: "500", placeholder: "Copy the red line from BRAIN", value: v ? v.reason : "" });
  const which = el("select", { class: "select", id: "verdict-test" },
    el("option", { value: "self_correlation" }, "Self-correlation"), el("option", { value: "", selected: v && v.outcome === "failed" && !v.test }, "Another test"));
  const send = (outcome) => async (e) => {
    e.target.disabled = true;
    try {
      const latest = await api(`/api/alphas/${out.alpha.id}/submission`, { method: "POST",
        body: { outcome, test: outcome === "failed" ? which.value || null : null, reason: outcome === "failed" ? why.value : "" } });
      toast(`Recorded for alpha #${out.alpha.id}`);
      onSaved(latest);
    } catch (err) { toast(err.message, "err"); e.target.disabled = false; }
  };
  return sec("BRAIN's submission check", { cls, right: v && tag(v.outcome === "passed" ? "Passed" : "Failed", v.outcome === "passed" ? "pass" : "fail") },
    el("p", { class: "muted" }, "Run Check Submission on the BRAIN website, then record here what it said. Nothing is sent to BRAIN."),
    el("div", { class: "field mt" }, el("label", { for: "verdict-test" }, "If it failed, on which test?"), which),
    el("div", { class: "field mt" }, el("label", { for: "verdict-why" }, "Reason (optional)"), why),
    el("div", { class: "row wrap mt" }, el("button", { class: "btn", type: "button", onclick: send("passed") }, "It passed"), el("button", { class: "btn", type: "button", onclick: send("failed") }, "It failed")),
    out.submitted !== undefined && submittedRow(out, onSaved));
}

/* Passing the check and submitting are two steps on BRAIN, so they are two marks here. */
function submittedRow(out, onSaved) {
  const b = el("button", { class: "btn sm", type: "button" }, out.submitted ? "Take the mark back" : "Mark as submitted");
  b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      const latest = await api(`/api/alphas/${out.alpha.id}/submitted`, { method: "POST", body: { submitted: !out.submitted } });
      toast(out.submitted ? "Mark removed" : `Alpha #${out.alpha.id} is marked as submitted`);
      onSaved(latest);
    } catch (e) { toast(e.message, "err"); b.disabled = false; }
  });
  return el("div", { class: "mt", style: { borderTop: "1px solid var(--line)", paddingTop: "16px" } },
    el("div", { class: "row spread wrap" }, out.submitted ? tag("Submitted", "pass") : out.ready ? tag("Ready to submit", "pass") : el("span", {}, "Not marked as submitted"), b),
    el("p", { class: "hint mt" }, "Mark it after you press Submit Alpha on BRAIN. New ideas and blends then stay away from it."));
}

function resultView(out, code, onSaved) {
  const ev = out.evaluation, plan = out.plan;
  const source = out.source === "brain" ? `BRAIN simulation${out.recorded ? `, ${shortDate(out.recorded)}` : ""}`
    : out.recorded ? `Entered by hand, ${shortDate(out.recorded)}` : out.saved ? "Saved to the log" : "Preview, not saved";
  const kids = [];
  if (!plan) kids.push(note("err", "The stored code no longer passes the code check, so no fix is suggested."), el("div", { class: "mt" }, lintNotes(out.lint)));
  else if (plan.refused) kids.push(note("warn", sentence(plan.refused), "Stop."));
  else {
    kids.push(el("div", { class: "notes", style: { marginBottom: plan.notes.length ? "16px" : 0 } }, plan.notes.map((n) => note("info", sentence(n)))));
    if (!plan.candidates.length) kids.push(ev.grade === "PASS" || ev.grade === "CHECK"
      ? emptyState("Nothing to fix", ev.grade === "PASS" ? "Every hurdle passed." : "Run BRAIN's submission check first, then record what it said.") : emptyState("No rule applies", "Nothing failed that the repair rules can address."));
    kids.push(...plan.candidates.map((c) => candidateItem(c, out.alpha.id)));
    kids.push(el("div", { class: "mt" }, settingsFold(out.settings)));
  }
  return [
    el("div", { class: "grid" },
      leadPanel(out, { cls: "s4", title: `Alpha #${out.alpha.id} v${out.alpha.version}`, about: el("span", { class: "muted" }, source), code }),
      hurdlesPanel(out, "s8")),
    out.correlated && (out.self_correlation != null || out.correlated.length > 0 || out.verdict || ev.grade === "PASS") && el("div", { class: "grid", style: { alignItems: "start" } }, matchesSection(out, "s7"), verdictSection(out, "s5", onSaved)),
    el("div", { class: "grid", style: { alignItems: "start" } },
      out.yearly.length > 0 && yearlySection(out.yearly, "s5"),
      sec("Suggested next versions", { cls: out.yearly.length ? "s7" : "s12", id: "next-versions",
        right: plan && plan.order.length > 0 && el("span", { class: "hint" }, `Fix order: ${plan.order.join(", then ").replace("sharpe", "Sharpe")}`) }, kids))];
}

/* The one thing to do after a run, with its button. */
function nextStep(out, heading) {
  const n = out.next, id = out.alpha.id;
  const actions = el("div", { class: "row wrap" });
  const own = el("a", { class: "btn", href: `#/write?parent=${id}` }, "Write my own");
  if (n.kind === "pass" || n.kind === "check") {
    if (out.brain_url) actions.append(el("a", { class: "btn primary", target: "_blank", rel: "noopener noreferrer", href: out.brain_url }, "Open it on BRAIN"));
  } else if (n.kind === "done") {
    actions.append(el("a", { class: "btn", href: "#/generate" }, "Find new signals"), el("a", { class: "btn", href: "#/generate?tab=blend" }, "Blend signals"));
  } else if (n.kind === "reverse" || n.kind === "fix") {
    const c = out.plan.candidates[0], more = out.plan.candidates.length;
    actions.append(simulateButton(null, { label: n.kind === "reverse" ? "Simulate it reversed" : `Simulate ${c.label}`, cls: "btn primary",
      before: async () => (await api(`/api/alphas/${id}/children`, { method: "POST", body: { code: c.code, change_note: c.saved_note } })).id }));
    if (more > 1) actions.append(heading ? el("a", { class: "btn", href: `#/results?alpha=${id}` }, `Compare ${more} options`)
      : el("button", { class: "btn", type: "button", onclick: () => document.getElementById("next-versions").scrollIntoView({ behavior: "smooth", block: "start" }) }, `Compare ${more} options`));
    actions.append(own);
  } else {
    const slot = el("span", {});
    actions.append(slot, el("a", { class: "btn", href: "#/generate" }, "Generate new ideas"));
    if (n.kind === "none") actions.append(own);
    api("/api/alphas").then((all) => {
      const next = all.find((a) => a.ready && a.id !== id);
      if (next) slot.replaceWith(el("a", { class: "btn primary", href: `#/results?alpha=${next.id}` }, `Go to untested #${next.id}`)); else slot.remove();
    }).catch(() => {});
  }
  return el("div", { class: "lead-next" },
    el("h2", {}, heading || n.title), el("p", {}, n.text),
    out.tried.length > 0 && el("p", {}, "Already tried from here: ",
      out.tried.map((t, i) => [i ? ", " : "", el("a", { class: "link", href: `#/results?alpha=${t.id}` }, `#${t.id} (${t.version}, Sharpe ${fx(t.sharpe)})`)])),
    actions);
}

/* Sharpe per year as bars around zero, with returns and turnover lined up underneath. */
function yearlySection(years, cls) {
  const neg = years.filter((y) => y.sharpe != null && y.sharpe < 0);
  const top = Math.max(0.5, ...years.map((y) => y.sharpe || 0));
  const low = Math.min(0, ...years.map((y) => y.sharpe || 0));
  const span = top - low, H = 150;
  const px = (v) => (Math.abs(v) / span) * H;
  const row = (label, f, bad = () => false) => [el("div", { class: "yr-label" }, label), years.map((y) => el("div", { class: `yr-cell${bad(y) ? " neg" : ""}` }, f(y)))];
  return sec("Sharpe by year", { cls, right: neg.length ? tag(`${plural(neg.length, "negative year")}: ${neg.map((y) => y.year).join(", ")}`, "fail") : tag("Positive every year", "pass") },
    el("div", { class: "yr", style: { gridTemplateColumns: `72px repeat(${years.length}, minmax(0, 1fr))` } },
      el("div", { class: "yr-label yr-axis" }, "Sharpe"),
      years.map((y) => {
        const v = y.sharpe, down = v != null && v < 0;
        return el("div", { class: "yr-col", style: { height: `${H + 48}px` } },
          el("i", { class: "yr-zero", style: { top: `${24 + px(top)}px` } }),
          v != null && el("span", { class: `yr-bar${down ? " neg" : ""}`, style: { height: `${Math.max(px(v), 1)}px`, top: `${24 + (down ? px(top) : px(top) - px(v))}px` } }),
          el("b", { class: `yr-val${down ? " neg" : ""}`, style: { top: `${down ? 27 + px(top) + px(v) : 2 + px(top) - px(v || 0)}px` } }, fx(v)));
      }),
      row("Year", (y) => y.year), row("Returns", (y) => pct(y.returns), (y) => y.returns < 0), row("Turnover", (y) => pct(y.turnover))));
}

function candidateItem(c, parentId) {
  let savedId = null;
  const btn = el("button", { class: "btn sm ghost", type: "button" }, `Save as ${c.label} only`);
  const saveChild = async () => {
    if (savedId) return savedId;
    const r = await api(`/api/alphas/${parentId}/children`, { method: "POST", body: { code: c.code, change_note: c.saved_note } });
    savedId = r.id;
    btn.disabled = true;
    btn.textContent = r.existed ? `Already saved as #${r.id}` : `Saved as #${r.id}`;
    return r.id;
  };
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    try { toast(`Alpha #${await saveChild()} is in the log`); }
    catch (e) { toast(e.message, "err"); btn.disabled = false; }
  });
  return el("article", { class: "item" },
    el("div", { class: "item-head" }, el("h3", {}, `${c.label}: ${cap(c.rung)}`), el("span", { class: "muted" }, `Targets ${c.target.replace("sharpe", "Sharpe").replaceAll("_", " ")}`)),
    codeBlock(c.code),
    el("p", {}, el("b", {}, "Change. "), sentence(c.change_note)),
    el("p", {}, el("b", {}, "Self-correlation. "), sentence(c.correlation_note)),
    c.warnings.length > 0 && el("div", { class: "notes mt" }, c.warnings.map((w) => note("warn", w))),
    el("div", { class: "row wrap mt" }, simulateButton(null, { label: "Save and simulate", cls: "btn sm", before: saveChild }), btn));
}

/* ---- Write your own ---------------------------------------------------------------- */
async function pageWrite(page, params) {
  const [meta, alphas] = await Promise.all([loadMeta(), api("/api/alphas")]);
  const w = S.write;
  const wanted = alphas.find((a) => a.id === Number(params.get("parent")));
  if (wanted && w.parent !== String(wanted.id)) { w.parent = String(wanted.id); w.code = wanted.code; w.note = ""; w.family = "auto"; }
  if (wanted && params.get("code")) {
    w.code = params.get("code"); w.note = params.get("note") || "";
    history.replaceState(null, "", `#/write?parent=${wanted.id}`); // so that a refresh keeps later edits
  }
  page.append(pageHead("Write your own", "Checked while you type. Nothing leaves this computer until you simulate it."));

  const code = el("textarea", { class: "textarea editor", id: "code", spellcheck: "false", autocapitalize: "off",
    placeholder: "group_neutralize(rank(0.5 * rank(first signal) + 0.5 * rank(second signal)), subindustry)" });
  code.value = w.code;
  const parent = el("select", { class: "select", id: "parent" },
    el("option", { value: "" }, "Nothing, this is a new idea (v1)"),
    alphas.map((a) => el("option", { value: a.id, selected: String(a.id) === w.parent },
      `#${a.id} v${a.version}${a.sharpe == null ? "" : `, Sharpe ${fx(a.sharpe)}`}: ${truncate(a.code, 56)}`)));
  const noteInput = el("input", { class: "input", id: "note", maxlength: 300, placeholder: "For example: reversed, longer decay" });
  noteInput.value = w.note;
  noteInput.addEventListener("input", () => { w.note = noteInput.value; });
  const noteField = el("div", { class: "field" }, el("label", { for: "note" }, "What did you change?"), noteInput);
  const family = el("select", { class: "select", id: "w-family" },
    ["auto", ...meta.families].map((f) => el("option", { value: f, selected: w.family === f }, f === "auto" ? "Work it out from the data" : cap(f))));
  family.addEventListener("change", () => { w.family = family.value; });
  const familyField = el("div", { class: "field" }, el("label", { for: "w-family" }, "Signal family"), family);
  const savesAs = el("div", { class: "saves-as", role: "status" });
  let near = null;
  const showSavesAs = () => {
    const p = alphas.find((a) => String(a.id) === w.parent);
    savesAs.replaceChildren(...[
      el("p", {}, "Saves as ", el("b", {}, p ? `v${p.version + 1} of #${p.id}` : "a new idea (v1)"), "."),
      !p && near && el("div", { class: "row wrap" }, el("span", {}, `It uses nearly the same data as #${near.id} (v${near.version}). Is it a new version of that?`),
        el("button", { class: "btn sm", type: "button", onclick: () => { parent.value = String(near.id); parent.dispatchEvent(new Event("change")); } }, `Yes, save as v${near.version + 1} of #${near.id}`)),
    ].filter(Boolean));
  };
  const linked = () => { showSavesAs(); noteField.hidden = !w.parent; family.options[0].textContent = w.parent ? "Keep the family of this idea" : "Work it out from the data"; };
  parent.addEventListener("change", () => { w.parent = parent.value; w.family = family.value = "auto"; linked(); });
  linked();

  let ok = false;
  const saveNow = async () => {
    const r = await api("/api/alphas", { method: "POST", body: { code: code.value, family: w.family,
      parent_id: w.parent ? Number(w.parent) : null, change_note: w.parent ? w.note : null } });
    if (r.existed) toast(`This is already alpha #${r.id} (v${r.version})`);
    else { toast(`Saved as alpha #${r.id} (v${r.version})`); w.code = ""; w.parent = ""; w.note = ""; w.family = "auto"; }
    return r;
  };
  const saveBtn = el("button", { class: "btn", type: "button", disabled: true }, "Save");
  saveBtn.addEventListener("click", async () => {
    saveBtn.disabled = true;
    try { const r = await saveNow(); location.hash = `#/results?alpha=${r.id}`; }
    catch (e) { toast(e.message, "err"); saveBtn.disabled = !ok; }
  });
  const simBtn = simulateButton(null, { label: "Save and simulate", cls: "btn primary", before: async () => (await saveNow()).id });
  simBtn.disabled = true;

  const outWrap = el("div", { class: "s5 stack" });
  const showCheck = (d) => {
    if (!d) { outWrap.replaceChildren(sec("Code check", {}, el("p", { class: "muted" }, "Errors, warnings and the datasets you use appear here."))); return; }
    const info = d.info;
    outWrap.replaceChildren(sec("Code check", { right: tag(d.lint.ok ? "Ready to simulate" : "Needs a fix", d.lint.ok ? "pass" : "fail") },
      d.existing && el("p", { style: { marginBottom: "12px" } }, "Already in your log as ", el("a", { class: "link", href: `#/results?alpha=${d.existing.id}` }, `#${d.existing.id} (v${d.existing.version})`), "."),
      lintNotes(d.lint),
      info && info.fields.length > 0 && el("div", { class: "mt" }, kv([
        ["Datasets", info.datasets.join(" + ") || "-"], ["Family", info.families.map(cap).join(" + ") || "-"],
        ["Horizon", cap(info.horizon)], ["Fields", el("span", { class: "mono" }, info.fields.join(", "))]]))),
    el("div", { class: "panel", style: { flex: "none" } }, settingsFold(meta.settings)));
  };
  let timer = null, turn = 0;
  const check = async () => {
    const mine = ++turn;
    if (!code.value.trim()) { ok = false; saveBtn.disabled = simBtn.disabled = true; showCheck(null); return; }
    try {
      const d = await api("/api/check", { method: "POST", body: { code: code.value } });
      if (mine !== turn) return;
      ok = d.lint.ok; near = d.similar; showSavesAs(); saveBtn.disabled = simBtn.disabled = !ok; showCheck(d);
    } catch (e) { if (mine === turn) outWrap.replaceChildren(sec("Code check", {}, note("err", e.message))); }
  };
  code.addEventListener("input", () => { w.code = code.value; saveBtn.disabled = simBtn.disabled = true; clearTimeout(timer); timer = setTimeout(check, 350); });

  page.append(el("div", { class: "grid", style: { alignItems: "start" } },
    sec("Expression", { cls: "s7" }, el("div", { class: "stack" },
      el("div", { class: "field" }, el("label", { for: "code", class: "sr" }, "Alpha expression"), code),
      el("div", { class: "field" }, el("label", { for: "parent" }, "Next version of"), parent),
      familyField, noteField, savesAs,
      el("div", { class: "row wrap spread" }, el("span", { class: "hint" }, "Already ran it on the website? Save it, then enter the result."),
        el("div", { class: "row" }, saveBtn, simBtn)))),
    outWrap));
  showCheck(null);
  check();
}

/* ---- BRAIN ------------------------------------------------------------------------- */
/* One round: how many runs it needs, then a second click to start them. */
function roundRun(r, free, showName = false) {
  const n = Math.min(r.ready.length, free);
  const left = [r.tested.length && `${r.tested.length} already tested`, r.blocked.length && `${r.blocked.length} blocked by the code check`,
    r.queued.length && `${r.queued.length} in the queue`].filter(Boolean).join(", ");
  const text = el("div", {},
    showName && el("div", {}, `Round ${r.round_id}`, el("span", { class: "muted" }, `, ${shortDate(r.created)}`)),
    el("div", { class: "hint" }, `${r.ready.length} ready: ${r.ready.map((i) => `#${i}`).join(", ") || "none"}${left ? `. ${cap(left)}.` : ""}`));
  const act = el("div", { class: "row wrap" });
  const ask = el("button", { class: "btn sm", type: "button", disabled: !n }, "Simulate whole round");
  ask.addEventListener("click", () => {
    const go = el("button", { class: "btn sm primary", type: "button" }, `Start ${plural(n, "run")}`);
    go.addEventListener("click", async () => {
      go.disabled = true;
      try {
        const out = await api(`/api/rounds/${r.round_id}/simulate`, { method: "POST", body: {} });
        toast(`${out.queued.length} queued, one at a time`);
        refreshBrainChip();
        if (location.hash === "#/brain") route(); else location.hash = "#/brain";
      } catch (e) { toast(e.message, "err"); go.disabled = false; }
    });
    act.replaceChildren(el("span", { class: "hint" }, `Uses ${n} of the ${free} left today${n < r.ready.length ? `; ${r.ready.length - n} must wait` : ""}`),
      el("button", { class: "btn sm ghost", type: "button", onclick: () => act.replaceChildren(ask) }, "Not now"), go);
    go.focus();
  });
  append(act, [!free && el("span", { class: "hint" }, "No runs left today"), r.ready.length > 0 && ask]);
  return el("div", { class: "round-run" }, text, act);
}

function cancelAllButton(active) {
  const waiting = active.filter((j) => j.status === "queued").length;
  if (waiting < 2) return null;
  return el("button", { class: "btn sm ghost", type: "button", onclick: async () => {
    try { const r = await api("/api/brain/cancel-waiting", { method: "POST", body: {} }); toast(`${r.cancelled} cancelled`); route(); }
    catch (e) { toast(e.message, "err"); }
  } }, `Cancel ${waiting} waiting`);
}

/* Sign-in: the password goes from this form to the local server once and is not kept here. */
function connectionView(d) {
  if (S.meta.demo) return el("p", { class: "muted" }, "The demo uses a made-up account. There is nothing to sign in to.");
  const box = el("div", {});
  const problem = el("div", { class: "notes", "aria-live": "polite" });
  const send = async (path, body, button) => {
    problem.replaceChildren();
    button.disabled = true;
    const before = [...button.childNodes];
    button.replaceChildren(el("span", { class: "spinner" }), "Asking BRAIN");
    try {
      const r = await api(path, { method: "POST", body });
      if (r.status === "verify") { verify(r.url, path.endsWith("/confirm")); return; }
      toast("Signed in to BRAIN");
      document.activeElement && document.activeElement.blur();
      route();
    } catch (e) {
      problem.replaceChildren(note("err", e.message));
      button.disabled = false;
      button.replaceChildren(...before);
    }
  };
  const verify = (url, again) => {
    const done = el("button", { class: "btn primary", type: "button" }, "I've finished it");
    done.addEventListener("click", () => send("/api/brain/login/confirm", {}, done));
    box.replaceChildren(el("div", { class: "stack" },
      again ? note("warn", "BRAIN says the check isn't finished yet.", "Not yet.") : note("info", "Your login was accepted. BRAIN wants one more check to confirm it's you."),
      el("div", { class: "row wrap" }, el("a", { class: "btn", href: url, target: "_blank", rel: "noopener noreferrer" }, "Open the check"), done), problem));
  };
  const form = () => {
    const email = el("input", { class: "input", id: "b-email", type: "email", autocomplete: "off", required: true });
    const pw = el("input", { class: "input", id: "b-pw", type: "password", autocomplete: "off", required: true });
    const go = el("button", { class: "btn primary", type: "submit" }, "Sign in");
    const f = el("form", { method: "post", autocomplete: "off", class: "stack" },
      el("div", { class: "field" }, el("label", { for: "b-email" }, "BRAIN email"), email),
      el("div", { class: "field" }, el("label", { for: "b-pw" }, "Password"), pw),
      problem, el("div", { class: "row spread" }, el("span", { class: "hint" }, "Kept by Windows Credential Manager"), go));
    f.addEventListener("submit", (e) => {
      e.preventDefault();
      const body = { email: email.value, password: pw.value };
      pw.value = "";
      send("/api/brain/login", body, go);
    });
    box.replaceChildren(f);
  };
  if (!d.logged_in) { form(); return box; }
  const now = el("button", { class: "btn sm", type: "button" }, "Sign in now");
  now.addEventListener("click", () => send("/api/brain/login", {}, now));
  const out = el("button", { class: "btn sm ghost", type: "button" }, "Sign out");
  out.addEventListener("click", () => {
    const yes = el("button", { class: "btn sm", type: "button" }, "Remove saved login");
    yes.addEventListener("click", async () => {
      try { await api("/api/brain/logout", { method: "POST", body: {} }); toast("Signed out of BRAIN"); route(); }
      catch (e) { problem.replaceChildren(note("err", e.message)); }
    });
    out.replaceWith(yes);
  });
  box.append(kv([["Account", d.email || "-"], ["Session", d.session_active ? `Until ${shortDate(d.session_expires)}` : "Signs in on the next run"], ["Password", "Windows Credential Manager"]]),
    el("div", { class: "row wrap mt" }, !d.session_active ? now : "", el("button", { class: "btn sm", type: "button", onclick: form }, "Use another login"), out), problem);
  return box;
}

const JOB = {
  queued: { c: "grey", label: "Waiting" },
  running: { c: "warn", label: "Running" },
  done: { c: "pass", label: "Done" },
  error: { c: "fail", label: "Error" },
  cancelled: { c: "grey", label: "Cancelled" },
};

function secs(v) {
  if (v == null) return "-";
  const s = Math.round(v);
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} m ${String(s % 60).padStart(2, "0")} s`;
}

function jobTable(jobs, label) {
  return table([["Alpha", "nowrap"], ["Status", "nowrap"], ["What happened"], ["Sharpe", "r"], ["Time", "r nowrap"], ["", "r nowrap"]], jobs.map((j) => {
    const m = JOB[j.status] || JOB.queued;
    const cancel = j.status === "queued" && el("button", { class: "btn sm ghost", type: "button" }, "Cancel");
    if (cancel) cancel.addEventListener("click", async () => {
      try { await api(`/api/brain/jobs/${j.id}/cancel`, { method: "POST", body: {} }); toast(`Removed alpha #${j.alpha_id} from the queue`); route(); }
      catch (e) { toast(e.message, "err"); }
    });
    const what = [j.error || (j.status === "running" ? j.phase : j.status === "queued" ? "Waits for the run ahead" : j.grade && ["Graded ", gradeTag(j.grade)]),
      j.rejected_fields && j.rejected_fields.length > 0 && ` Now on the rejected list: ${j.rejected_fields.join(", ")}.`];
    return [`#${j.alpha_id}`, tag(m.label, m.c), el("span", {}, what), fx(j.sharpe), el("span", { "data-elapsed": j.id }, secs(j.elapsed)),
      cancel || (j.status === "done" ? el("a", { href: `#/results?alpha=${j.alpha_id}` }, "Next step") : "")];
  }), label);
}

async function pageBrain(page) {
  const [d, rounds] = await Promise.all([api("/api/brain"), api("/api/rounds"), loadMeta()]);
  refreshBrainChip(d);
  page.append(pageHead("BRAIN", "Runs go one at a time and are graded and saved for you. Submitting stays on the website."));

  const jobs = d.jobs || [];
  const active = jobs.filter((j) => j.status === "running" || j.status === "queued").reverse();
  const done = jobs.filter((j) => j.status !== "running" && j.status !== "queued");
  const open = rounds.rounds.filter((r) => r.ready.length);
  const L = d.limits;
  const reset = new Date(d.reset_iso).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });

  page.append(el("div", { class: "grid" },
    el("div", { class: "s8" },
      sec("Queue", { right: cancelAllButton(active) }, active.length ? jobTable(active, "Queue")
        : emptyState("Nothing is running", open.length ? "Start a round below, or one alpha from its result page." : "Start one alpha from its result page, or generate a new round.",
          !open.length && el("a", { class: "btn", href: "#/generate" }, "Generate ideas"))),
      open.length > 0 && sec("Rounds with untested ideas", {}, open.slice(0, 5).map((r) => roundRun(r, rounds.runs_free, true))),
      done.length > 0 && sec("Finished since the dashboard started", {}, jobTable(done, "Finished runs"))),
    el("div", { class: "s4" },
      sec("Runs left today", { wash: "blue" },
        arcGauge(d.remaining, null, String(d.remaining), "Runs left today", d.cap),
        el("p", { class: "muted", style: { textAlign: "center", marginTop: "12px" } }, `${d.used_today} of ${d.cap} used. Resets at ${reset}.`)),
      sec("Connection", { right: !d.logged_in ? tag("Not signed in", "fail") : d.session_active ? tag("Signed in", "pass") : tag("Login saved") }, connectionView(d)),
      el("div", { class: "panel mt" }, fold("Limits that protect your account", false, kv([
        ["At once", plural(L.in_flight, "simulation")], ["Asks BRAIN", `every ${L.poll_seconds} s or slower`], ["When refused", `waits, then ${L.max_retries} retries`],
        ["Stops after", `${L.max_consecutive_errors} failed runs in a row`], ["Submitting", "Never"]]))))));

  // live refresh while this page is open (local server only)
  const tick = setInterval(async () => {
    if (!page.isConnected) return clearInterval(tick);
    try {
      const n = await api("/api/brain");
      const sig = (x) => JSON.stringify((x.jobs || []).map((j) => [j.id, j.status, j.phase]));
      const f = page.querySelector("form");
      if (!(f && f.contains(document.activeElement)) && (sig(n) !== sig(d) || n.used_today !== d.used_today)) { clearInterval(tick); route(); return; }
      const run = (n.jobs || []).find((j) => j.status === "running");
      const cell = run && page.querySelector(`[data-elapsed="${run.id}"]`);
      if (cell) cell.textContent = secs(run.elapsed);
    } catch { /* server gone: the next route() will say so */ }
  }, 2500);
}

/* ---- Track record ------------------------------------------------------------------- */
/* One row per blend: the estimate as a ring, what BRAIN measured as a dot. */
function blendGaps(d) {
  const all = d.blends.flatMap((b) => [b.estimate, b.real, d.sharpe_min]);
  const lo = Math.min(0, ...all), hi = Math.max(...all) * 1.05, at = (v) => `${(100 * (v - lo)) / (hi - lo)}%`;
  const row = (b) => el("div", { class: "gap-row", role: "img", "aria-label": `Alpha ${b.id}: estimated ${fx(b.estimate)}, real ${fx(b.real)}` },
    el("a", { class: "link", href: `#/results?alpha=${b.id}` }, `#${b.id}`),
    el("div", { class: "gap-line" }, el("s", { style: { left: at(d.sharpe_min) } }),
      el("u", { style: { left: at(Math.min(b.estimate, b.real)), width: `${(100 * Math.abs(b.gap)) / (hi - lo)}%` } }),
      el("i", { style: { left: at(b.estimate) } }), el("b", { style: { left: at(b.real) } })),
    el("span", {}, `${fx(b.estimate)} to ${fx(b.real)}`), el("span", { class: "muted" }, signed(b.gap)));
  return el("div", { class: "gaps" }, el("p", { class: "gap-key hint" }, el("i"), "Estimate", el("b"), "BRAIN's result", el("s"), `Hurdle, ${fx(d.sharpe_min)}`), d.blends.map(row));
}

async function pageRecord(page) {
  const d = await api("/api/track-record");
  const by = Object.fromEntries(d.stages.map((s) => [s.key, s.total]));
  page.append(pageHead("Track record", "What came of every idea and blend so far. All numbers are counted from your own log."));
  if (!by.written) {
    page.append(el("div", { class: "panel" }, emptyState("Nothing to count yet", "Start with a round of ideas.", el("a", { class: "btn primary", href: "#/generate" }, "Generate ideas"))));
    return;
  }
  const fig = (label, value, small) => el("div", {}, el("dt", {}, label), el("dd", {}, value, small && el("small", {}, small)));
  const day = (iso) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "long" });
  const share = (n, of) => (of ? `${Math.round((100 * n) / of)}% of ${of}` : "");
  page.append(el("div", { class: "panel" }, el("dl", { class: "figures big-figures" },
    fig("Written", String(by.written), d.since && `since ${day(d.since)}`),
    fig("Dropped by the checks", String(by.dropped), "before using a run"),
    fig("Simulated", String(by.tested), share(by.tested, by.written)),
    fig("Passed every hurdle", String(by.passed_here), share(by.passed_here, by.tested)),
    fig("Submitted", String(by.submitted), by.passed_check > by.submitted ? `${by.passed_check} passed BRAIN's check` : "after BRAIN's check"))));

  const sources = d.sources.filter((s) => s.written);
  page.append(sec("Where they came from", { cls: "mt" }, table([["Source"], ...d.stages.map((s) => [s.label, "r"])],
    sources.map((s) => [s.label, ...d.stages.map((x) => String(s[x.key]))]), "Results by source")));

  if (d.slots && d.slots.length) page.append(sec("Does following the results help?", { cls: "mt" },
    el("p", { class: "muted" }, `Most ideas of a round follow what worked before, the others explore. A signal is usable when it adds at least 0.4 Sharpe to your alphas.`),
    table([["Ideas"], ["Tested", "r"], ["Usable", "r"], ["Average added Sharpe", "r"]], d.slots.map((s) => [s.label, String(s.tested), String(s.usable), fx(s.average)]), "Ideas that follow the results against those that explore")));

  if (d.models && d.models.length) page.append(sec("Which model writes better ideas?", { cls: "mt" },
    el("p", { class: "muted" }, "Wrong way round: the formula did the opposite of its text. When only the sign was wrong, it is turned and kept."),
    table([["Model"], ["Written", "r"], ["Dropped, wrong way round", "r"], ["Turned and kept", "r"], ["Simulated", "r"], ["Usable", "r"]], d.models.map((m) => [m.model, String(m.written), String(m.direction), String(m.turned), String(m.tested), String(m.usable)]), "Results by model")));

  const most = Math.max(1, ...d.caught.map((c) => c.count));
  const caught = sec("What the checks caught", { cls: "s5" }, d.caught.length
    ? [el("p", { class: "muted" }, `Mistakes in Gemini's ideas, found before a run was spent on them. Kept since ${day(d.caught_since)}.`),
      el("ul", { class: "bars" }, d.caught.map((c) => el("li", {}, el("div", { class: "row spread" }, el("span", {}, c.label), el("b", {}, String(c.count))), el("div", { class: "meter" }, el("div", { style: { width: `${(100 * c.count) / most}%` } })))))]
    : el("p", { class: "muted" }, "Nothing was dropped so far."));
  const gap = d.average_gap;
  const blends = sec("Estimated Sharpe against the real one", { cls: "s7" }, d.blends.length
    ? [el("p", { class: "muted" }, `The estimate comes from the profit histories of the parts. On average BRAIN's result was ${fx(Math.abs(gap))} ${gap <= 0 ? "lower" : "higher"}, so new blends are judged on a reduced number.`),
      blendGaps(d)]
    : el("p", { class: "muted" }, "This needs a blend that was simulated and the profit histories of its parts."));
  page.append(el("div", { class: "grid mt" }, caught, blends));
}

/* ---- Submission plan: which waiting alpha to submit when. Only notes, no call to BRAIN ---- */
async function pageSubmit(page) {
  let d = await api("/api/submissions");
  const box = el("div", {});
  page.append(pageHead("Submission plan", "Alphas that passed BRAIN's check, in the order to submit them."), box);
  const dayName = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
  const send = async (path, body, focus) => {
    try { d = await api(path, { method: "POST", body }); } catch (e) { toast(e.message, "err"); }
    draw();
    const f = focus && document.getElementById(focus);
    if (f) f.focus();
  };
  const like = (x) => (x ? [fx(x.value), " ", el("a", { href: `#/results?alpha=${x.id}` }, `#${x.id}`)] : "not known");
  const draw = () => {
    const ids = d.rows.map((r) => r.id);
    const move = (i, by) => { const o = ids.slice(); [o[i], o[i + by]] = [o[i + by], o[i]]; return o; };
    const rows = d.rows.flatMap((r, i) => [
      el("tr", {},
        el("td", { class: "nowrap" }, r.day === d.today ? el("b", {}, "Today") : dayName(r.day)),
        el("td", { class: "nowrap" }, el("a", { href: `#/results?alpha=${r.id}` }, `#${r.id}`), " ", r.url ? el("a", { href: r.url, target: "_blank", rel: "noopener noreferrer", "aria-label": `Open #${r.id} on BRAIN` }, r.brain_id) : el("span", { class: "muted" }, r.brain_id || "")),
        el("td", { class: "r" }, fx(r.sharpe)), el("td", { class: "r" }, fx(r.fitness)),
        el("td", { class: "r nowrap" }, r.weakest ? `${fx(r.weakest.sharpe)} in ${r.weakest.year}` : "not known"),
        el("td", { class: "r nowrap" }, like(r.submitted)), el("td", { class: "r nowrap" }, like(r.waiting)),
        el("td", { class: "r nowrap" },
          [["up", -1, "earlier", i === 0], ["down", 1, "later", i === ids.length - 1]].map(([key, by, word, off]) =>
            el("button", { class: "btn sm", type: "button", id: `${key}-${r.id}`, disabled: off, "aria-label": `Submit #${r.id} ${word}`, onclick: () => send("/api/submissions/order", { order: move(i, by), per_day: d.per_day }, `${key}-${r.id}`) }, cap(word))))),
      r.warnings.length ? el("tr", { class: "warn-row" }, el("td", { colspan: 8 }, r.warnings.join(" "))) : null,
    ].filter(Boolean));
    const perDay = el("div", { class: "row" }, [1, 2].map((n) => el("button", { class: `btn sm${d.per_day === n ? " primary" : ""}`, type: "button", "aria-pressed": String(d.per_day === n), onclick: () => send("/api/submissions/order", { order: d.own_order ? ids : [], per_day: n }) }, `${n} a day`)));
    const plan = sec(d.rows.length ? `${plural(d.rows.length, "alpha")} waiting` : "Nothing is waiting", { right: d.rows.length ? perDay : null },
      d.rows.length ? [
        el("p", { class: "muted" }, d.sent_today ? `${plural(d.sent_today, "alpha")} marked as submitted today.` : "Nothing is marked as submitted today.", ` You submit on BRAIN yourself; this page only keeps the plan. BRAIN's next day starts at ${d.starts} UK time. Run Check Submission again just before you submit: the other alphas on BRAIN change.`),
        table([["Day"], ["Alpha"], ["Sharpe", "r"], ["Fitness", "r"], ["Weakest year", "r"], ["Closest submitted", "r"], ["Closest waiting", "r"], ["", "r"]], rows, "Plan of submissions"),
        el("p", { class: "hint mt" }, "Closest: the highest correlation of daily profits, from the saved histories. BRAIN allows 0.70, or more when the new alpha's Sharpe is at least 10% higher."),
        d.own_order && el("button", { class: "btn sm mt", type: "button", onclick: () => send("/api/submissions/order", { order: [], per_day: d.per_day }) }, "Back to the suggested order"),
      ].filter(Boolean) : el("p", { class: "muted" }, "An alpha appears here when you record that it passed BRAIN's check."));

    const day = el("input", { class: "input", type: "date", id: "score-day", value: d.today, max: d.today });
    const score = el("input", { class: "input", type: "number", id: "score-value", min: "0", step: "any", inputmode: "decimal" });
    const form = el("form", { class: "row wrap form-row" }, el("div", { class: "field" }, el("label", { for: "score-day" }, "Date"), day),
      el("div", { class: "field" }, el("label", { for: "score-value" }, "Score"), score), el("button", { class: "btn", type: "submit" }, "Save"));
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (!day.value || score.value === "") { toast("Fill in the date and the score.", "err"); return; }
      send("/api/submissions/score", { day: day.value, score: Number(score.value) });
    });
    const num = (x) => Math.round(x).toLocaleString("en-GB");
    const s = d.scores;
    const log = sec("Your score", { cls: "mt" },
      el("p", {}, s.per_day == null ? "Points per submission day appear after two scores with a submission in between." : ["About ", el("b", {}, `${num(s.per_day)} points`), ` for each of ${plural(s.days, "submission day")}.`]),
      form,
      s.rows.length > 0 && table([["Date"], ["Score", "r"], ["Gain", "r"], ["Submission days", "r"], ["Points a day", "r"], ["", "r"]], s.rows.map((x) => [dayName(x.day), num(x.score), x.gain == null ? "" : num(x.gain), x.gain == null ? "" : String(x.days), x.per_day == null ? "" : num(x.per_day),
        el("button", { class: "btn sm", type: "button", "aria-label": `Remove the score of ${dayName(x.day)}`, onclick: () => send("/api/submissions/score", { day: x.day, score: null }) }, "Remove")]), "Scores"),
      el("p", { class: "hint" }, "Read the score on BRAIN and type it in. A gain counts for the submission days from the score before it up to the day before the new one."));
    box.replaceChildren(plan, log);
  };
  draw();
}

/* ---- History ----------------------------------------------------------------------- */
async function pageHistory(page) {
  const [d] = await Promise.all([api("/api/history"), loadMeta()]);
  const st = S.hist;
  page.append(pageHead("History", "Every alpha you generated or wrote. Open a row to see all versions of its idea."));
  if (!d.rows.length) {
    page.append(el("div", { class: "panel" }, emptyState("No alphas yet", "Generated ideas and your own expressions build up here.", el("a", { class: "btn primary", href: "#/generate" }, "Generate ideas"))));
    return;
  }
  const search = el("input", { class: "input", type: "search", placeholder: "Search code, number, family or dataset", "aria-label": "Search" });
  search.value = st.q;
  const mk = (key, label, options) => {
    const s = el("select", { class: "select", "aria-label": cap(label) }, el("option", { value: "" }, `All ${label}`),
      options.map((o) => el("option", { value: o, selected: st[key] === o }, key === "dataset" ? o : (GRADES[o] || {}).label || cap(o))));
    s.addEventListener("change", () => { st[key] = s.value; draw(); });
    return s;
  };
  const count = el("span", { class: "muted num" });
  const wrap = el("div", {});
  search.addEventListener("input", () => { st.q = search.value; draw(); });
  page.append(el("section", { class: "panel" },
    el("div", { class: "filters" }, search, mk("family", "families", d.families), mk("dataset", "datasets", d.datasets), mk("grade", "grades", d.grades), count), wrap));

  function draw() {
    const q = st.q.trim().toLowerCase();
    const rows = d.rows.filter((r) =>
      (!st.family || (r.family || "unknown") === st.family) &&
      (!st.dataset || (r.dataset || "unknown") === st.dataset) &&
      (!st.grade || (r.grade || "untested") === st.grade) &&
      (!q || `#${r.id} ${r.code} ${r.family || ""} ${r.dataset || ""} ${r.version}`.toLowerCase().includes(q)));
    count.textContent = `${rows.length} of ${d.rows.length}`;
    if (!rows.length) { wrap.replaceChildren(emptyState("Nothing matches", "Try a shorter search or clear a filter.")); return; }
    const cols = [["Alpha", "nowrap"], ["Family", "nowrap"], ["Dataset", "nowrap"], ["Grade", "nowrap"], ["Sharpe", "r"], ["Fitness", "r"], ["Turnover", "r"], ["Expression", "code-cell"], ["Created", "nowrap"]];
    wrap.replaceChildren(table(cols, rows.slice().reverse().map((r) => {
      const cells = [`#${r.id} ${r.version}`, cap(r.family) || "-", r.dataset || "-", r.submitted ? tag("Submitted", "pass") : r.ready ? tag("Ready to submit", "pass") : gradeTag(r.grade), fx(r.sharpe), fx(r.fitness), pct(r.turnover), r.code, shortDate(r.created)];
      const tr = el("tr", { class: "go", tabindex: 0, "aria-label": `Open all versions of alpha ${r.id}` }, cells.map((c, i) => el("td", { class: cols[i][1], title: i === 7 ? r.code : null }, c)));
      const open = () => openLineage(r);
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
      return tr;
    }), "All alphas"));
  }
  draw();
}

async function openLineage(row) {
  const d = await api(`/api/lineage/${row.lineage}`).catch((e) => { toast(e.message, "err"); return null; });
  if (!d) return;
  const opener = document.activeElement;
  const scrim = el("div", { class: "drawer-scrim" });
  const close = () => { scrim.remove(); drawer.remove(); document.removeEventListener("keydown", onKey); opener && opener.focus && opener.focus(); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  const closeBtn = el("button", { class: "btn sm", type: "button", onclick: close }, "Close");
  const first = d.versions[0];
  const drawer = el("aside", { class: "drawer", role: "dialog", "aria-modal": "true", "aria-label": `All versions of idea ${first.id}` },
    el("div", { class: "drawer-head" },
      el("div", {}, el("h2", {}, `Idea #${first.id}`),
        el("p", { class: "muted" }, [cap(first.family), first.dataset, plural(d.versions.length, "version")].filter(Boolean).join(", "))), closeBtn),
    el("div", { class: "drawer-body" }, d.versions.map((v) => el("article", { class: "item" },
      el("div", { class: "item-head" }, el("h3", {}, `Alpha #${v.id} ${v.version}`), gradeTag(v.grade), el("span", { class: "muted" }, shortDate(v.created))),
      v.sharpe != null && el("div", { class: "facts" }, el("span", {}, `Sharpe ${fx(v.sharpe)}`), el("span", {}, `Fitness ${fx(v.fitness)}`), el("span", {}, `Turnover ${pct(v.turnover)}`), el("span", {}, plural(v.results, "run"))),
      codeBlock(v.code),
      v.change && el("p", {}, el("b", {}, "Change. "), sentence(v.change)),
      ...whyLines(v.intuition),
      el("div", { class: "row wrap mt" },
        el("a", { class: "btn sm", href: `#/results?alpha=${v.id}`, onclick: close }, v.sharpe == null ? "Open it" : "Result and next step"),
        el("a", { class: "btn sm", href: `#/write?parent=${v.id}`, onclick: close }, "Write a next version"))))));
  scrim.addEventListener("click", close);
  document.addEventListener("keydown", onKey);
  document.body.append(scrim, drawer);
  closeBtn.focus();
}

/* ---- Hurdles ----------------------------------------------------------------------- */
async function pageHurdles(page) {
  const [d, meta] = await Promise.all([api("/api/hurdles"), loadMeta(true)]);
  page.append(pageHead("Hurdles", "The targets every result is graded against. Check BRAIN Learn when unsure, because the tests can change."));

  const inputs = {};
  const groups = {};
  for (const f of d.fields) (groups[f.group] ||= []).push(f);
  const num = (id, value, unit) => {
    const i = el("input", { class: "input num", type: "number", step: "any", id, inputmode: "decimal" });
    i.value = value;
    return unit ? el("div", { class: "input-wrap" }, i, el("span", { class: "suffix" }, unit)) : i;
  };
  const toPct = (v) => Number((v * 100).toFixed(4));
  const formBody = el("div", {});
  for (const [group, fields] of Object.entries(groups)) {
    const grid = el("div", { class: "form-grid" });
    for (const f of fields) {
      const v = d.values[f.key];
      let control;
      if (f.kind === "pct") control = num(`h-${f.key}`, toPct(v), "%");
      else if (f.kind === "pair") {
        control = el("div", { class: "row", style: { gap: "8px" } }, num(`h-${f.key}-0`, toPct(v[0]), "%"), el("span", { class: "muted" }, "to"), num(`h-${f.key}-1`, toPct(v[1]), "%"));
      } else if (f.kind === "delay") {
        control = el("select", { class: "select", id: `h-${f.key}` }, [0, 1].map((x) => el("option", { value: x, selected: v === x }, `Delay ${x}`)));
      } else control = num(`h-${f.key}`, v);
      inputs[f.key] = f;
      grid.append(el("div", { class: "field" }, el("label", { for: f.kind === "pair" ? `h-${f.key}-0` : `h-${f.key}` }, f.label), control));
    }
    formBody.append(el("h3", { class: "sub-title" }, group), grid);
  }
  const status = el("div", { class: "notes mt" });
  const read = () => {
    const values = {};
    const bad = [];
    for (const [key, f] of Object.entries(inputs)) {
      const get = (id) => {
        const node = document.getElementById(id);
        const x = Number(node.value);
        const ok = node.value !== "" && Number.isFinite(x);
        node.classList.toggle("invalid", !ok);
        if (!ok) bad.push(f.label);
        return x;
      };
      if (f.kind === "pct") values[key] = get(`h-${key}`) / 100;
      else if (f.kind === "pair") values[key] = [get(`h-${key}-0`) / 100, get(`h-${key}-1`) / 100];
      else if (f.kind === "int" || f.kind === "delay") values[key] = Math.round(get(`h-${key}`));
      else values[key] = get(`h-${key}`);
    }
    return { values, bad };
  };
  const saveBtn = el("button", { class: "btn primary", type: "button" }, "Save hurdles");
  saveBtn.addEventListener("click", async () => {
    const { values, bad } = read();
    if (bad.length) { status.replaceChildren(note("err", `Enter a number for: ${bad.join(", ")}`)); return; }
    saveBtn.disabled = true;
    try {
      const r = await api("/api/hurdles/values", { method: "PUT", body: { values } });
      status.replaceChildren(note("ok", "Saved. The previous file is kept as hurdles.toml.bak."), note("info", r.summary));
      toast("Hurdles saved");
      const fresh = await api("/api/hurdles");
      raw.value = fresh.text;
    } catch (e) {
      status.replaceChildren(...(e.data?.problems || [e.message]).map((p) => note("err", p)));
    } finally { saveBtn.disabled = false; }
  });

  const raw = el("textarea", { class: "textarea", "aria-label": "hurdles.toml", style: { minHeight: "320px" } });
  raw.value = d.text;
  const rawStatus = el("div", { class: "notes mt" });
  const validateRaw = el("button", { class: "btn sm", type: "button" }, "Check it");
  validateRaw.addEventListener("click", async () => {
    const r = await api("/api/hurdles/validate", { method: "POST", body: { text: raw.value } });
    rawStatus.replaceChildren(...(r.ok ? [note("ok", "The file is valid."), note("info", r.summary)] : r.problems.map((p) => note("err", p))));
  });
  const saveRaw = el("button", { class: "btn sm", type: "button" }, "Save file");
  saveRaw.addEventListener("click", async () => {
    try {
      await api("/api/hurdles", { method: "PUT", body: { text: raw.value } });
      toast("hurdles.toml saved");
      route();
    } catch (e) {
      rawStatus.replaceChildren(...(e.data?.problems || [e.message]).map((p) => note("err", p)));
    }
  });

  page.append(el("div", { class: "grid", style: { alignItems: "start" } },
    el("div", { class: "s7" },
      sec("Targets", { right: el("span", { class: "mono muted" }, d.path) },
        d.problems.length > 0 && el("div", { class: "notes", style: { marginBottom: "16px" } }, d.problems.map((p) => note("warn", `Current file: ${p}`))),
        formBody, status,
        el("div", { class: "row mt" }, saveBtn, el("button", { class: "btn ghost", type: "button", onclick: () => route() }, "Discard changes"))),
      el("div", { class: "panel mt" }, fold("Edit the file as text", false, raw, el("div", { class: "row mt" }, validateRaw, saveRaw), rawStatus))),
    el("div", { class: "s5" },
      sec("Simulation settings", {}, kv(meta.settings.map((s) => [s.name, s.value])), el("p", { class: "hint mt" }, "Decay and neutralization are written in the expression itself.")),
      sec("Gemini models", {}, meta.models.length
        ? table([["Tier"], ["Model"], ["Per day", "r"], ["Per minute", "r"]], meta.models.map((m) => [tierName(m.tier), el("span", { class: "mono" }, m.model), m.daily_budget, m.rpm]), "Gemini models")
        : note("warn", "No models configured in credentials.env.")),
      sec("API keys", {}, kv(Object.entries(meta.keys).map(([k, v]) => [el("span", { class: "mono" }, k.toUpperCase()), v === "set" ? tag("Set", "pass") : tag("Not set")])),
        el("p", { class: "hint mt" }, "Change them in credentials.env. Their values are never shown.")))));
}

/* ---- Quota ------------------------------------------------------------------------- */
async function pageQuota(page) {
  const [d] = await Promise.all([api("/api/quota"), loadMeta()]);
  const left = (iso) => {
    const min = Math.max(0, Math.floor((new Date(iso) - Date.now()) / 6e4));
    return `${Math.floor(min / 60)} h ${String(min % 60).padStart(2, "0")} m`;
  };
  const countdown = el("span", { class: "num" }, left(d.reset_iso));
  const iv = setInterval(() => { if (!countdown.isConnected) return clearInterval(iv); countdown.textContent = left(d.reset_iso); }, 30000);
  page.append(pageHead("Gemini quota", ["Daily calls reset in ", countdown, `, at ${d.reset_uk} (${d.reset_pacific}). Counted on this computer.`]));
  if (!d.models.length) {
    page.append(el("div", { class: "panel" }, emptyState("No models configured", "Set LLM_MODEL, and if you like LLM_MODEL_STRONG and LLM_MODEL_FALLBACK, in credentials.env.")));
    return;
  }
  page.append(el("div", { class: "grid" }, d.models.map((m) => sec(tierName(m.tier || "other"), { cls: d.models.length > 3 ? "s3" : "s4", right: el("span", { class: "mono muted" }, m.model) },
    arcGauge(m.remaining, null, String(m.remaining), `Calls left for ${m.model}`, m.budget),
    el("div", { class: "mt" }, kv([["Used today", `${m.used} of ${m.budget}`], ["Last minute", `${m.last_minute} of ${m.rpm}`],
      ["Failed calls", m.errors ? tag(String(m.errors), "fail") : "0"], ["Status", m.skipped ? tag("Skipped today", "fail") : m.remaining > 0 ? tag("Available", "pass") : tag("Used up", "fail")]])),
    m.skipped && el("p", { class: "hint mt" }, `This model ${m.skipped}. It is not asked again until the reset.`)))));
  if (d.calls.length) page.append(sec("Latest calls today", { cls: "mt" }, table([["Start"], ["Model"], ["Seconds", "r"], ["Result"]], d.calls.map((c) => [
    el("span", { class: "num" }, c.at), el("span", { class: "mono" }, c.model), c.seconds ?? "",
    c.ok && !c.status ? "No answer yet" : c.ok ? (c.error ? `Partly answered: ${c.error}` : "Answered") : cap(c.error) || "Failed"]), "Latest Gemini calls")));
}

/* ---- boot -------------------------------------------------------------------------- */
buildNav();
loadMeta().catch(() => {}); // the status line, and the label of the demo
window.addEventListener("hashchange", route);
route();
