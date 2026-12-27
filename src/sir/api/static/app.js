"use strict";
// Spend It Right UI. Every number on screen comes from the API (the planner's tools);
// this file only formats and draws them.

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const state = { session: null, meta: null, plan: null, cands: [], niches: new Set() };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ---------- Indian number formatting ----------
function indian(n, d = 1) {
  const f = (x) => x.toFixed(d).replace(/\.0+$/, "");
  // decide the unit after rounding, so ₹99,99,800 reads "1 Cr", not "100 L"
  const a = Math.abs(n), r = (u) => Math.abs(+(n / u).toFixed(d)) * u;
  if (r(1e5) >= 1e7) return f(n / 1e7) + " Cr";
  if (r(1e3) >= 1e5) return f(n / 1e5) + " L";
  if (a >= 1e3) return f(n / 1e3) + "k";
  return String(Math.round(n));
}
const inr = (n) => "₹" + indian(n);
const pct = (n) => (n > 0 ? "+" : "") + Number(n).toFixed(1) + "%";
const words = (b) => b >= 1e7 ? `${+(b / 1e7).toFixed(2)} crore` : `${+(b / 1e5).toFixed(2)} lakh`;
function parseBudget(s) {
  // accept "Rs 10 lakh", "INR 6L", "10 lakh rupees", "₹10,00,000"
  s = String(s).toLowerCase().replace(/^\s*(rs\.?|inr|₹)/, "").replace(/(rupees?|rupaye|rs\.?|inr)\s*$/, "").replace(/[₹,\s]/g, "");
  const m = s.match(/^([\d.]+)(cr|crore|crores|l|lakh|lakhs|lac|k)?$/);
  if (!m) return NaN;
  const mult = { cr: 1e7, crore: 1e7, crores: 1e7, l: 1e5, lakh: 1e5, lakhs: 1e5, lac: 1e5, k: 1e3 }[m[2]] || 1;
  return Math.round(parseFloat(m[1]) * mult);
}

// ---------- API ----------
async function api(path, body, run) {
  const inBody = path === "/chat" || path === "/plan";
  if (inBody && state.session) body = { ...body, session_id: state.session };
  const url = state.session && !inBody && path !== "/meta"
    ? path + (path.includes("?") ? "&" : "?") + "session_id=" + state.session : path;
  const r = await fetch(url, {
    method: body ? "POST" : "GET",
    headers: { ...(body ? { "Content-Type": "application/json" } : {}), ...(run ? { "X-Run": run } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || r.statusText));
  if (j.session_id) state.session = j.session_id;
  return j;
}
const tool = (name, args = {}, run) => api(`/tool/${name}`, args, run).then((j) => j.result);

// ---------- live trace: what the server is doing right now ----------
// The planner reports its real milestones (agents' verdicts, posts bought so far, swaps,
// second opinions); we poll them while a request runs and show them like a thought
// process. When done it folds into one line that can be opened again.
const rid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
const secs = (t) => (t < 10 ? t.toFixed(1) : Math.round(t)) + " s";
const SLOW_HINT_S = 7;
async function traced(host, title, doneVerb, fn, keepFast = false) {
  const run = rid(), t0 = performance.now();
  const el = document.createElement("div");
  el.className = "trace"; el.dataset.state = "run";
  el.innerHTML = `<button type="button" class="tr-head" aria-expanded="true"><span class="tr-dot" aria-hidden="true"></span><span class="tr-title">${esc(title)}</span><span class="tr-time mono">0.0 s</span><span class="tr-chev" aria-hidden="true">▾</span></button>
    <ol class="tr-steps" role="status" aria-live="polite"><li class="active"><span class="tr-ic"><i class="tr-spin"></i></span><div><div class="tr-l shimmer">Sending to the planner</div></div></li></ol>
    <p class="tr-hint" hidden>The live demo runs on a small free server, so a new brief takes 10–20 s here. Anything already asked comes back instantly.</p>`;
  host.replaceChildren(el);
  const head = el.querySelector(".tr-head"), list = el.querySelector(".tr-steps"), time = el.querySelector(".tr-time");
  head.onclick = () => { const open = head.getAttribute("aria-expanded") !== "true"; head.setAttribute("aria-expanded", open); el.classList.toggle("closed", !open); };
  let steps = [], polling = false, finished = false;
  const draw = () => {   // update rows in place: only a new step animates in
    if (!steps.length) return;
    if (list.dataset.live !== "1") { list.innerHTML = ""; list.dataset.live = "1"; }
    steps.forEach((st, i) => {
      let li = list.children[i];
      if (!li) {
        li = document.createElement("li");
        li.innerHTML = `<span class="tr-ic"></span><div><div class="tr-l"><span class="tr-lt"></span><span class="tr-dt"></span></div><div class="tr-d"></div></div>`;
        list.append(li);
      }
      const done = st.state === "done" || finished, dt = st.end != null ? secs(Math.max(st.end - st.start, 0)) : "";
      const cls = done ? "done" : "active";
      if (li.className !== cls) {
        li.className = cls;
        li.querySelector(".tr-ic").innerHTML = done ? "✓" : `<i class="tr-spin"></i>`;
        li.querySelector(".tr-lt").classList.toggle("shimmer", !done);
      }
      li.querySelector(".tr-lt").textContent = st.label;
      li.querySelector(".tr-dt").textContent = done && dt ? dt : "";
      const d = li.querySelector(".tr-d"); d.textContent = st.detail || ""; d.hidden = !st.detail;
    });
    while (list.children.length > steps.length) list.lastElementChild.remove();
  };
  const poll = async () => {
    if (polling || !state.session) return; polling = true;
    try {
      const r = await fetch(`/progress?session_id=${state.session}&run=${run}`);
      if (r.ok) { const j = await r.json(); if (j.steps && j.steps.length) { steps = j.steps; draw(); } }
    } catch { /* progress is a nicety; the request itself decides */ }
    polling = false;
  };
  const tick = setInterval(() => {
    const t = (performance.now() - t0) / 1000; time.textContent = secs(t);
    if (t > SLOW_HINT_S && !finished) el.querySelector(".tr-hint").hidden = false;
  }, 100);
  const pol = setInterval(poll, 350);
  const end = async (ok, msg) => {
    clearInterval(tick); clearInterval(pol); polling = false;
    await poll(); finished = true; draw();
    const t = (performance.now() - t0) / 1000;
    el.dataset.state = ok ? "done" : "fail"; el.querySelector(".tr-hint").hidden = true;
    el.querySelector(".tr-dot").textContent = ok ? "✓" : "!";
    el.querySelector(".tr-title").textContent = ok
      ? `${doneVerb} in ${secs(t)}${steps.length ? ` · ${steps.length} step${steps.length > 1 ? "s" : ""}` : ""}`
      : `Stopped after ${secs(t)}${msg ? ": " + msg : ""}`;
    time.textContent = ""; head.setAttribute("aria-expanded", "false"); el.classList.add("closed");
  };
  try {
    const out = await fn(run);
    if (!keepFast && performance.now() - t0 < 600) {   // instant: nothing worth narrating
      clearInterval(tick); clearInterval(pol); el.remove(); return out;
    }
    await end(true); return out;
  }
  catch (e) { await end(false, e.message); throw e; }
}
// an output area that keeps its trace above the result
function traceOut(out) {
  out.innerHTML = `<div class="tr-host"></div><div class="tr-res"></div>`;
  return { trace: out.firstElementChild, res: out.lastElementChild };
}
function busy(btn, on, label = "Working") {
  if (on) { btn.dataset.l = btn.innerHTML; btn.innerHTML = `<span class="spinner"></span>${label}`; btn.disabled = true; }
  else if (btn.dataset.l) { btn.innerHTML = btn.dataset.l; btn.disabled = false; }
}
const agents = (cls) => ["#ag-intel", "#ag-trend", "#ag-audit"].forEach((id) => {
  const el = $(id); el.classList.remove("busy");
  if (cls === "busy") el.classList.add("busy");
});

// ---------- tooltip ----------
const tip = $("#tip");
function showTip(e, html) {
  tip.innerHTML = html; tip.hidden = false;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
}
const hideTip = () => { tip.hidden = true; };

// ---------- brief ----------
const FORMATS = [["any", "any format"], ["long", "long videos"], ["short", "Shorts"]];
const RISKS = [[0.3, "balanced"], [0.7, "safe"], [0, "bold"]];

async function init() {
  state.session = state.session || "s" + rid();   // named up front so its progress can be watched
  document.documentElement.dataset.theme = "light"; localStorage.removeItem("sir-theme");   // light only
  $$("#try button").forEach((t) => t.onclick = () => {
    $("#budget").value = t.dataset.b;
    const f = FORMATS.find((x) => x[0] === t.dataset.f), r = RISKS.find((x) => String(x[0]) === t.dataset.r);
    const fb = $("#fmt-btn"); fb.dataset.v = f[0]; fb.textContent = f[1];
    const rb = $("#risk-btn"); rb.dataset.v = r[0]; rb.textContent = r[1];
    $("#go").click();
  });
  $("#fmt-btn").onclick = (e) => cycle(e.currentTarget, FORMATS);
  $("#risk-btn").onclick = (e) => cycle(e.currentTarget, RISKS);
  $("#niche-btn").onclick = (e) => { e.stopPropagation(); const p = $("#niche-pop"); p.hidden = !p.hidden; placePop(); };
  document.addEventListener("click", (e) => { if (!$("#niche-pop").contains(e.target)) $("#niche-pop").hidden = true; });
  $("#budget").addEventListener("keydown", (e) => { if (e.key === "Enter") makePlan(); });
  const fit = () => { $("#budget").style.width = Math.max(4, $("#budget").value.length + 0.5) + "ch"; };
  $("#budget").addEventListener("input", fit); fit(); state.fit = fit;
  $("#go").onclick = makePlan;
  $("#sens").onclick = sensitivity;
  $("#wn-pick").onchange = () => explain($("#wn-pick").value);
  $("#mid-go").onclick = midUpdate;
  $("#bslider").oninput = sliderMove;
  $("#bslider").onchange = rebudget;
  $("#chat-open").onclick = () => { $("#drawer").hidden = false; $("#chat-open").hidden = true; $("#q").focus(); };
  $("#chat-close").onclick = () => { $("#drawer").hidden = true; $("#chat-open").hidden = false; };
  $("#ask").onsubmit = (e) => { e.preventDefault(); chat($("#q").value); };
  $("#approve").onclick = review;
  $("#ap-back").onclick = $("#ap-close").onclick = closeApproval;
  $("#ap-ok").onclick = approve;
  $("#ap-csv").onclick = downloadCsv;
  $("#ap-print").onclick = () => print();
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#approval").hidden) closeApproval(); });
  addMsg("bot", "Hi! Ask in English or Hinglish: <em>why not a creator, cut the budget, a safer plan</em>. I take every number from the planner's tools, and a check confirms it.");

  try { state.meta = await api("/meta"); }
  catch (e) { $("#empty").innerHTML = `<p>API not reachable: ${esc(e.message)}</p>`; return; }
  const m = state.meta, ev = m.evidence || {};
  $("#ag-intel").classList.add("on");
  $("#ag-trend").classList.add(ev.trend_available === false ? "off" : "on");
  $("#ag-audit").classList.add(ev.audit_available === false ? "off" : "on");
  const pop = $("#niche-pop");
  pop.innerHTML = `<button data-all="1" class="on">all niches</button>` +
    m.niches.map((n) => `<button data-n="${esc(n)}">${esc(n.replace(/_/g, " "))}</button>`).join("");
  pop.querySelectorAll("button").forEach((b) => b.onclick = (e) => {
    e.stopPropagation();
    if (b.dataset.all) state.niches.clear(); else state.niches.has(b.dataset.n) ? state.niches.delete(b.dataset.n) : state.niches.add(b.dataset.n);
    pop.querySelectorAll("button[data-n]").forEach((x) => x.classList.toggle("on", state.niches.has(x.dataset.n)));
    pop.querySelector("[data-all]").classList.toggle("on", !state.niches.size);
    const ns = [...state.niches].map((n) => n.replace(/_/g, " "));
    $("#niche-btn").textContent = !ns.length ? "all niches" : ns.length <= 2 ? ns.join(" & ") : `${ns.length} niches`;
  });
  const rc = m.rate_card;
  state.assumeText = `${m.candidates} creators · prices are an assumed rate card (₹${rc.cpm_inr.long} per 1,000 usual views for long videos, ₹${rc.cpm_inr.short} for Shorts, minimum ₹${rc.min_fee_inr.toLocaleString("en-IN")}) until real quotes are loaded.`;
  $("#assume").textContent = state.assumeText;
  if (!m.llm_key_set) addMsg("bot", "Chat needs a language-model key on the server (ANTHROPIC_API_KEY, or GEMINI_API_KEY as the backup). Everything else works without it.");
}
function cycle(btn, opts) {
  const i = opts.findIndex(([v]) => String(v) === btn.dataset.v);
  const [v, label] = opts[(i + 1) % opts.length];
  btn.dataset.v = v; btn.textContent = label;
}
function placePop() {
  const r = $("#niche-btn").getBoundingClientRect(), b = $(".brief").getBoundingClientRect();
  $("#niche-pop").style.left = (r.left - b.left) + "px"; $("#niche-pop").style.top = (r.bottom - b.top + 8) + "px";
}

async function makePlan() {
  const budget = parseBudget($("#budget").value);
  const warn = (t) => { $("#assume").innerHTML = `<span class="delta-down">${t}</span>`; };
  if (!(budget > 0)) return warn("Write the budget like “10 lakh”, “6L”, “1.5 crore” or 600000.");
  const m = state.meta || {}, minB = m.min_budget_inr || 15000, fee = m.rate_card?.min_fee_inr || 3000;
  if (budget < minB) return warn(`The smallest plan is ₹${minB.toLocaleString("en-IN")}: one post costs at least ₹${fee.toLocaleString("en-IN")}, and no creator may take more than ${Math.round(100 * (m.max_budget_share || 0.2))}% of the budget.`);
  $("#assume").textContent = state.assumeText || "";   // clear an earlier warning
  $("#budget").value = words(budget); state.fit();
  const btn = $("#go"); busy(btn, true, "Planning"); agents("busy");
  try {
    const body = { budget_inr: budget, format: $("#fmt-btn").dataset.v, risk: +$("#risk-btn").dataset.v };
    if (state.niches.size) body.niches = [...state.niches];
    const j = await traced($("#trace-plan"), "Planning", "Planned", (run) => api("/plan", body, run), true);
    await show(j.plan);
  } catch (e) { $("#assume").innerHTML = `<span class="delta-down">${esc(e.message)}</span>`; }
  busy(btn, false); agents();
}

// keep the brief sentence in step with the plan on screen (it may come from the chat)
function syncBrief(p) {
  $("#budget").value = words(p.budget); state.fit && state.fit();
  const [v, label] = RISKS.reduce((a, c) => Math.abs(c[0] - p.risk) < Math.abs(a[0] - p.risk) ? c : a);
  const rb = $("#risk-btn"); rb.dataset.v = v; rb.textContent = label;
}

async function show(p) {
  if (state.approved && state.approved.key !== planKey(p)) {   // the plan changed: approval no longer holds
    state.approved = null;
    $("#approved-badge").innerHTML = "plan changed since the last approval · review it again";
  }
  state.plan = p; syncBrief(p);
  state.cands = (await api("/candidates")).candidates;
  $("#empty").hidden = true; $("#hero").hidden = false; $("#results").hidden = false;
  hero(p); scatter(); council(p); lineup(p.allocation); midForm(p.allocation); pickList(); chips();
  $("#rebudget-out").innerHTML = ""; $("#wn-out").innerHTML = ""; $("#mid-out").innerHTML = "";
  loadCurve();
  $("#hero").classList.remove("fade-in"); void $("#hero").offsetWidth; $("#hero").classList.add("fade-in");
}

// ---------- hero ----------
function hero(p) {
  const [lo, mid, hi] = p.total_views_p10_p50_p90, max = hi * 1.08;
  countUp($("#h-views"), mid);
  $("#h-range").innerHTML = `<div class="band" style="left:${100 * lo / max}%;width:${100 * (hi - lo) / max}%"></div><div class="p50" style="left:${100 * mid / max}%"></div>`;
  $("#h-range-cap").innerHTML = `<span>bad case (P10) <b class="num">${indian(lo)}</b></span><span class="mid-cap">80% of outcomes fall in the blue band</span><span>good case (P90) <b class="num">${indian(hi)}</b></span>`;
  const st = [
    ["Spend", inr(p.spent), !p.unspent ? "full budget used"
      : p.unspent > 0.05 * p.budget
        ? `${inr(p.unspent)} unspent: ${p.posts >= 2.9 * p.creators ? "every eligible creator is already at its post limit" : "no further post fits the budget limits"}`
      : `${inr(p.unspent)} unspent`],
    ["Cost per 1,000 views", "₹" + p.cost_per_1000_views_p50, "at the P50 outcome"],
    ["Creators", p.creators, `${p.posts} posts`],
    ["Niches", Object.keys(p.niches).length, `risk setting ${p.risk}`],
  ];
  $("#h-stats").innerHTML = st.map(([k, v, s]) => `<div class="stat"><span>${k}</span><b>${esc(v)}</b><small>${esc(s)}</small></div>`).join("");
  $("#plan-sum").textContent = `${p.creators} creators · ${p.posts} posts · ${inr(p.spent)}. Click one for details.`;
}
function countUp(el, to) {
  const t0 = performance.now(), dur = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 700;
  const step = (t) => {
    const k = dur ? Math.min(1, (t - t0) / dur) : 1, e = 1 - (1 - k) ** 3;
    el.textContent = indian(to * e) + (k === 1 ? "" : "");
    if (k < 1) requestAnimationFrame(step); else el.textContent = indian(to);
  };
  requestAnimationFrame(step);
}

// ---------- creator map (price vs views, log-log) ----------
// ---------- creator map ----------
// Background: every creator left out, as a quiet layer of small dots. Foreground: the
// plan, larger and blue (size = posts bought). The legend chips are the filters; the
// zone above the dashed line is where a rupee buys more views than the plan's average.
state.mapShow = { plan: true, out: true, ex: false };
state.mapZoom = "all";
const vyOf = (c) => c.adj_views_p50 ?? c.views_p50;
const kindOf = (c) => c.in_plan ? "plan" : c.status === "excluded" ? "ex" : "out";
function mapControls(counts) {
  const chip = (k, sw, label) => `<button type="button" class="mchip" data-k="${k}" aria-pressed="${state.mapShow[k]}"><i class="sw ${sw}"></i>${label}<b>${counts[k].toLocaleString("en-IN")}</b></button>`;
  $("#map-ctl").innerHTML = `<div class="mchips" role="group" aria-label="show creators">${chip("plan", "sw-plan", "In the plan")}${chip("out", "sw-out", "Left out")}${chip("ex", "sw-ex", "Excluded by a rule")}</div>
    <div class="seg" role="group" aria-label="zoom"><span>Fit</span><button type="button" data-z="all" aria-pressed="${state.mapZoom === "all"}">all creators</button><button type="button" data-z="plan" aria-pressed="${state.mapZoom === "plan"}">the plan</button></div>`;
  $$("#map-ctl .mchip").forEach((btn) => btn.onclick = () => { state.mapShow[btn.dataset.k] = !state.mapShow[btn.dataset.k]; scatter(); });
  $$("#map-ctl .seg button").forEach((btn) => btn.onclick = () => { state.mapZoom = btn.dataset.z; scatter(); });
}
function scatter() {
  const p = state.plan;
  const all = state.cands.filter((c) => c.cost > 0 && vyOf(c) > 0);
  const counts = { plan: 0, out: 0, ex: 0 }; all.forEach((c) => counts[kindOf(c)]++);
  mapControls(counts);
  const posts = Object.fromEntries(p.allocation.map((a) => [a.creator, a.posts]));
  const fit = state.mapZoom === "plan" ? all.filter((c) => c.in_plan) : all;
  const pad = state.mapZoom === "plan" ? 2.2 : 1.3;
  const cw = $("#scatter").clientWidth || 760, W = Math.max(340, Math.min(760, cw)), H = W < 600 ? Math.round(W * 0.95) : 440;
  const L = 58, R = 16, T = 12, B = 46;
  const xs = fit.map((c) => c.cost), ys = fit.map(vyOf);
  const x0 = Math.log10(Math.min(...xs) / pad), x1 = Math.log10(Math.max(...xs) * pad);
  const y0 = Math.log10(Math.min(...ys) / pad), y1 = Math.log10(Math.max(...ys) * pad);
  const x = (v) => L + (W - L - R) * (Math.log10(v) - x0) / (x1 - x0);
  const y = (v) => T + (H - T - B) * (1 - (Math.log10(v) - y0) / (y1 - y0));
  const inside = (c) => { const u = Math.log10(c.cost), w = Math.log10(vyOf(c)); return u >= x0 && u <= x1 && w >= y0 && w <= y1; };
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="creator price versus expected views; ${counts.plan} creators in the plan">
    <defs><clipPath id="plot"><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}"/></clipPath></defs>`;
  for (const t of logTicks(x0, x1)) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - B}"/><text x="${x(t)}" y="${H - B + 17}" text-anchor="middle">${inr(t)}</text>`;
  for (const t of logTicks(y0, y1)) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${indian(t)}</text>`;
  s += `<text class="axt" x="${W - R}" y="${H - 6}" text-anchor="end">price per post (assumed rate card) →</text>`;
  s += `<text class="axt" transform="translate(13 ${T}) rotate(-90)" text-anchor="end">expected views per post (P50) →</text>`;
  // the value zone: above the plan's average price of views
  // the line is the plan's typical creator, on the same per-creator P50 as the dots
  // (the headline ₹/1,000 is total spend over the plan's total P50, a different measure)
  const med = (arr) => { const v = [...arr].sort((u, w) => u - w); return v.length ? v[Math.floor(v.length / 2)] : null; };
  const per1k = (c) => 1000 * c.cost / vyOf(c);
  const mp = med(all.filter((c) => c.in_plan).map(per1k)), mo = med(all.filter((c) => kindOf(c) === "out").map(per1k));
  const cpm = Math.round(mp || p.cost_per_1000_views_p50), a = 10 ** x0, b = 10 ** x1, va = a / cpm * 1000, vb = b / cpm * 1000;
  s += `<g clip-path="url(#plot)"><polygon class="zone" points="${x(a)},${y(va)} ${x(b)},${y(vb)} ${x(b)},${T - 400} ${x(a)},${T - 400}"/>
    <line x1="${x(a)}" y1="${y(va)}" x2="${x(b)}" y2="${y(vb)}" class="cpm"/></g>`;
  // label the zone where it is visible: near the left end of the line, inside the plot
  s += `<text class="zone-l halo" x="${L + 12}" y="${T + 20}">${W < 600 ? `↖ Cheaper than the plan's typical (₹${cpm}/1,000)` : `↖ Cheaper than the plan's typical creator (₹${cpm} per 1,000 views)`}</text>`;
  // the minimum fee makes a column of small creators at one price: say so
  const minFee = state.meta?.rate_card?.min_fee_inr;
  if (minFee && Math.log10(minFee) > x0 && Math.log10(minFee) < x1 && state.mapShow.out)
    s += `<text class="note-l halo" x="${x(minFee) + 10}" y="${H - B - 8}">₹${(minFee / 1000).toFixed(0)}k minimum fee: small creators share one price</text>`;
  // points: quiet background first, the plan on top
  const pts = [];
  const order = ["out", "ex", "plan"];
  s += `<g clip-path="url(#plot)">`;
  for (const k of order) {
    if (!state.mapShow[k]) continue;
    for (const c of all) {
      if (kindOf(c) !== k || !inside(c)) continue;
      const cx = x(c.cost), cy = y(vyOf(c));
      const r = k === "plan" ? 4.5 + 1.6 * (posts[c.creator] || 1) : k === "ex" ? 3.2 : 2.4;
      pts.push({ c, cx, cy, r, k });
      s += k === "plan" ? `<circle class="pt-plan" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}"/>`
        : k === "ex" ? `<circle class="pt-ex" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}"/>`
        : `<circle class="pt-out" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}"/>`;
    }
  }
  s += `</g>`;
  // hover layer: crosshair, axis pills, focus ring; one hit area for the whole plot
  s += `<g id="hov" visibility="hidden"><line id="hx" class="xh" y1="${T}" y2="${H - B}"/><line id="hy" class="xh" x1="${L}" x2="${W - R}"/>
    <circle id="hring" r="9" class="ring"/>
    <g id="hpx"><rect rx="4" height="18" y="${H - B + 4}"/><text y="${H - B + 17}" text-anchor="middle"></text></g>
    <g id="hpy"><rect rx="4" height="18" x="2" width="${L - 6}"/><text x="${L - 8}" text-anchor="end"></text></g></g>
    <circle id="lring" r="11" class="ring pulse" visibility="hidden"/>
    <rect id="hit" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/></svg>`;
  const el = $("#scatter"); el.innerHTML = s;
  $("#map-sum").innerHTML = mp && mo ? `<div><b>₹${Math.round(mp)}</b><span>per 1,000 views, typical creator in the plan (dashed line)</span></div>
    <div><b>₹${Math.round(mo)}</b><span>per 1,000 views, typical creator left out</span></div>
    <div><b>${(mo / mp).toFixed(1)}×</b><span>more views per rupee for the plan's typical pick</span></div>` : "";
  $("#map-fine").textContent = `These compare creators one by one. The headline ₹${p.cost_per_1000_views_p50} per 1,000 views divides the spend by the plan's total P50, which is higher than the sum of each post's P50 because a few posts usually beat their median.`;
  state.mapPts = pts;
  const svg = el.querySelector("svg"), hit = el.querySelector("#hit"), hov = el.querySelector("#hov");
  const near = (e) => {
    const rc = svg.getBoundingClientRect(), k = W / rc.width;
    const vx = (e.clientX - rc.left) * k, vy = (e.clientY - rc.top) * k;
    let best = null, bd = (16 * k) ** 2;
    for (const q of pts) {   // the plan wins ties: it is what the manager asks about
      const d = (q.cx - vx) ** 2 + (q.cy - vy) ** 2 - (q.k === "plan" ? 30 : 0);
      if (d < bd) { bd = d; best = q; }
    }
    return best;
  };
  hit.onmousemove = (e) => {
    const q = near(e);
    if (!q) { hov.setAttribute("visibility", "hidden"); hideTip(); hit.style.cursor = ""; return; }
    hit.style.cursor = "pointer";
    const c = q.c, set = (id, at) => Object.entries(at).forEach(([k2, v]) => el.querySelector(id).setAttribute(k2, v));
    set("#hx", { x1: q.cx, x2: q.cx }); set("#hy", { y1: q.cy, y2: q.cy }); set("#hring", { cx: q.cx, cy: q.cy, r: q.r + 4 });
    const px = el.querySelector("#hpx"), py = el.querySelector("#hpy"), tx = inr(c.cost), ty = indian(vyOf(c));
    px.querySelector("text").textContent = tx; px.querySelector("text").setAttribute("x", q.cx);
    px.querySelector("rect").setAttribute("width", tx.length * 7 + 12); px.querySelector("rect").setAttribute("x", q.cx - (tx.length * 7 + 12) / 2);
    py.querySelector("text").textContent = ty; py.querySelector("text").setAttribute("y", q.cy + 4); py.querySelector("rect").setAttribute("y", q.cy - 9);
    hov.setAttribute("visibility", "visible");
    const st = c.in_plan ? `in the plan · ${posts[c.creator] || 1} post${(posts[c.creator] || 1) > 1 ? "s" : ""}` : c.status === "excluded" ? "excluded by a rule" : "left out";
    const per1k = Math.round(1000 * c.cost / vyOf(c));
    showTip(e, `<b>${esc(c.creator)}</b> · ${esc(c.niche.replace(/_/g, " "))} · ${esc(c.main_format)}<br>${st}<br>Price ${inr(c.cost)} per post · ₹${per1k} per 1,000 views<br>Views P50 <b>${indian(vyOf(c))}</b>` +
      (c.adj_views_p10 != null ? ` (80%: ${indian(c.adj_views_p10)} – ${indian(c.adj_views_p90)})` : "") + `<br><i>click: why ${c.in_plan ? "" : "not "}this creator?</i>`);
  };
  hit.onmouseleave = () => { hov.setAttribute("visibility", "hidden"); hideTip(); };
  hit.onclick = (e) => { const q = near(e); if (q) { $("#wn-pick").value = q.c.creator; explain(q.c.creator); } };
}
// the line-up points at its creator on the map
function mapFocus(creator) {
  const ring = $("#lring"); if (!ring) return;
  const q = creator && (state.mapPts || []).find((z) => z.c.creator === creator);
  if (!q) { ring.setAttribute("visibility", "hidden"); return; }
  ring.setAttribute("cx", q.cx); ring.setAttribute("cy", q.cy); ring.setAttribute("r", q.r + 6); ring.setAttribute("visibility", "visible");
}
function logTicks(l0, l1) {
  const out = [];
  for (let e = Math.floor(l0); e <= Math.ceil(l1); e++) for (const m of [1, 2, 5]) {
    const v = m * 10 ** e; if (Math.log10(v) >= l0 && Math.log10(v) <= l1) out.push(v);
  }
  return out.length > 7 ? out.filter((v) => String(v)[0] === "1") : out;
}

// ---------- agent council ----------
function council(p) {
  const rc = p.rule_counts || {}, ev = p.evidence || state.meta.evidence || {};
  const n = (k) => rc[k] || 0;
  const tw = ev.trend_creator_spearman;
  const conflicts = (p.conflicts || []).filter((c) => c.rule !== "audit_closer_look");
  const card = (name, tag, verdict, items) => `<div class="agent-card"><h3>${name} ${tag}</h3><p class="verdict">${verdict}</p>${items.length ? `<ul>${items.join("")}</ul>` : ""}</div>`;
  let h = card("Influencer Intel", `<span class="tag good">trained model</span>`,
    `Forecast 30-day views for ${p.candidates.total} creators, each with a calibrated 80% range.`,
    [n("cold_start") && `<li>${n("cold_start")} with little history: ranges widened, niche average used</li>`].filter(Boolean));
  h += card("Trend Scout", `<span class="tag">${tw != null && Math.abs(tw) < 0.15 ? "tie-breaker" : "signal"}</span>`,
    tw != null ? `Niche trends link only weakly to creator views (Spearman ${tw}), so they nudge, never override.` : `No trend data loaded.`,
    [n("trend") && `<li>${n("trend")} creators nudged by their niche's outlook</li>`].filter(Boolean));
  h += card("Campaign Auditor", n("audit_closer_look") ? `<span class="tag bad">${n("audit_closer_look")} held back</span>` : n("audit_minor") ? `<span class="tag warn">${n("audit_minor")} notes</span>` : `<span class="tag good">clear</span>`,
    `Unusual patterns are reasons to look closer before booking, not evidence of wrongdoing.`,
    [n("audit_closer_look") && `<li>${n("audit_closer_look")} left out until reviewed (“closer look advised”)</li>`,
     n("audit_minor") && `<li>${n("audit_minor")} kept with a 10% haircut and a wider range (“minor note”)</li>`].filter(Boolean));
  const brief = ["brief_niche", "brief_format", "kids_content", "inactive"].filter(n);
  if (brief.length) h += card("Brief & safety rules", "", "Creators who do not fit the brief:",
    brief.map((k) => `<li>${n(k)} · ${{ brief_niche: "other niche", brief_format: "other format", kids_content: "made for kids", inactive: "inactive over 60 days" }[k]}</li>`));
  h += conflicts.length
    ? (() => {
      const li = (c) => `<li><b>${esc(c.creator)}</b>: ${esc((c.agents || []).join(" vs "))}. ${esc(c.says || "")} → <span class="res">${esc(c.resolution || "forecast wins")}</span></li>`;
      const more = conflicts.length - 3;
      return `<div class="agent-card"><h3>Disagreements <span class="tag warn">${conflicts.length}</span></h3><p class="verdict">When Trend Scout and Influencer Intel point different ways, the trained forecast decides and the trend only nudges.</p><ul>${conflicts.slice(0, 3).map(li).join("")}</ul>` +
        (more > 0 ? `<details class="more"><summary>Show ${more} more</summary><ul>${conflicts.slice(3).map(li).join("")}</ul></details>` : "") + `</div>`;
    })()
    : `<p class="muted">No disagreement changed a decision in this plan.</p>`;
  $("#council").innerHTML = h;
}

// ---------- budget curve ----------
async function loadCurve() {
  const b = state.plan.budget;
  $("#bslider").disabled = true; state.curvePts = null;
  const budgets = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2].map((f) => Math.round(b * f / 1000) * 1000);
  try {
    const { curve: pts } = await traced($("#curve-trace"), `Re-planning at ${budgets.length} budgets`, "Budget curve built",
      (run) => tool("budget_curve", { budgets_inr: budgets }, run));
    state.curvePts = pts; curve(pts);
    const s = $("#bslider"); s.min = budgets[0]; s.max = budgets[budgets.length - 1];
    s.step = Math.max(10000, Math.round(b / 100 / 10000) * 10000); s.value = b; s.disabled = false; sliderMove();
  } catch (e) { $("#curve").innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
}
function curve(pts, mark) {
  if (!pts) return;
  const b = state.plan.budget, W = 1000, H = 260, L = 60, R = 20, T = 14, B = 30;
  const maxX = pts[pts.length - 1].budget, minX = pts[0].budget * 0.9;
  const maxY = Math.max(...pts.map((p) => p.views_p10_p50_p90[2])) * 1.06;
  const x = (v) => L + (W - L - R) * (v - minX) / (maxX - minX), y = (v) => T + (H - T - B) * (1 - v / maxY);
  const band = pts.map((p) => `${x(p.budget)},${y(p.views_p10_p50_p90[2])}`).join(" ") + " " +
    [...pts].reverse().map((p) => `${x(p.budget)},${y(p.views_p10_p50_p90[0])}`).join(" ");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="total views by budget">`;
  for (const t of niceTicks(maxY, 4)) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${indian(t)}</text>`;
  for (const p of pts) s += `<text x="${x(p.budget)}" y="${H - 8}" text-anchor="middle">${inr(p.budget)}</text>`;
  s += `<polygon points="${band}" fill="var(--series-1-soft)"/>`;
  s += `<polyline points="${pts.map((p) => `${x(p.budget)},${y(p.views_p10_p50_p90[1])}`).join(" ")}" fill="none" stroke="var(--series-1)" stroke-width="2"/>`;
  s += `<line x1="${x(b)}" x2="${x(b)}" y1="${T}" y2="${H - B}" stroke="var(--muted)" stroke-dasharray="3 4"/><text class="lbl" x="${x(b) + 6}" y="${T + 10}">current plan</text>`;
  pts.forEach((p) => { s += `<circle cx="${x(p.budget)}" cy="${y(p.views_p10_p50_p90[1])}" r="4.5" fill="var(--series-1)" stroke="var(--panel)" stroke-width="2"/>`; });
  if (mark) s += `<line x1="${x(mark)}" x2="${x(mark)}" y1="${T}" y2="${H - B}" stroke="var(--accent)" stroke-width="2"/>`;
  s += `<line id="xh" y1="${T}" y2="${H - B}" stroke="var(--muted)" visibility="hidden"/><rect id="hitc" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/></svg>`;
  const el = $("#curve"); el.innerHTML = s;
  const svg = el.querySelector("svg"), xh = el.querySelector("#xh"), hit = el.querySelector("#hitc");
  hit.onmousemove = (e) => {
    const r = svg.getBoundingClientRect(), vx = (e.clientX - r.left) * W / r.width;
    const p = pts.reduce((a, c) => Math.abs(x(c.budget) - vx) < Math.abs(x(a.budget) - vx) ? c : a), v = p.views_p10_p50_p90;
    xh.setAttribute("x1", x(p.budget)); xh.setAttribute("x2", x(p.budget)); xh.setAttribute("visibility", "visible");
    showTip(e, `Budget <b>${inr(p.budget)}</b><br>Views P50 <b>${indian(v[1])}</b> (${indian(v[0])} – ${indian(v[2])})<br>${p.creators} creators · ₹${p.cost_per_1000_views} / 1,000 views` +
      (p.extra_views_per_extra_1000_inr != null ? `<br>each extra ₹1,000 here buys ${indian(p.extra_views_per_extra_1000_inr)} views` : ""));
  };
  hit.onmouseleave = () => { hideTip(); xh.setAttribute("visibility", "hidden"); };
}
function sliderMove() {
  if (!state.curvePts) return;
  const v = +$("#bslider").value;
  $("#bslider-val").textContent = "re-plan at " + inr(v);
  curve(state.curvePts, v);
}
async function rebudget() {
  if (!state.curvePts) return;
  const v = +$("#bslider").value;
  if (v === state.plan.budget) { $("#rebudget-out").innerHTML = ""; return; }
  const o = traceOut($("#rebudget-out"));
  try {
    const r = await traced(o.trace, `Re-planning at ${inr(v)}`, "Re-planned", (run) => tool("change_budget", { new_budget_inr: v }, run));
    const [, b1] = [r.views_before_p10_p50_p90, r.views_after_p10_p50_p90];
    const ch = r.changes.filter((c) => c.posts_after !== c.posts_before).slice(0, 10);
    o.res.innerHTML = `<div class="note fade-in">${inr(r.budget_before)} → <b>${inr(r.budget_after)}</b> (${pct(r.budget_change_pct)}) gives
      <b>${indian(b1[1])}</b> views (<span class="${r.views_change_pct_p50 < 0 ? "delta-down" : "delta-up"}">${pct(r.views_change_pct_p50)}</span>), 80% range ${indian(b1[0])} – ${indian(b1[2])};
      ₹${r.cost_per_1000_views_before} → ₹${r.cost_per_1000_views_after} per 1,000 views.
      ${ch.length ? `<ul>${ch.map((c) => `<li>${esc(c.creator)}: ${c.posts_before} → ${c.posts_after} posts</li>`).join("")}</ul>` : ""}</div>`;
  } catch (e) { o.res.innerHTML = `<div class="note">${esc(e.message)}</div>`; }
}
async function sensitivity() {
  const btn = $("#sens"); busy(btn, true);
  const o = traceOut($("#rebudget-out"));
  try {
    const r = await traced(o.trace, "Re-planning at other prices", "Price check done", (run) => tool("price_sensitivity", {}, run));
    const row = (k, t) => `<li>${t}: ${indian(r[k].views_p50)} views, ${Math.round(100 * r[k].same_creators_share)}% of creators unchanged</li>`;
    o.res.innerHTML = `<div class="note fade-in">If the assumed prices are wrong:<ul>${row("prices_lower", "all 20% cheaper")}${row("prices_higher", "all 20% dearer")}${row("prices_noisy", "each off by ~20% at random")}</ul></div>`;
  } catch (e) { o.res.innerHTML = `<div class="note">${esc(e.message)}</div>`; }
  busy(btn, false);
}

// ---------- line-up ----------
function lineup(alloc) {
  const max = Math.max(...alloc.map((a) => a.views_p90));
  $("#lineup").innerHTML = alloc.map((a, i) => `<div class="lu" data-c="${esc(a.creator)}" style="animation-delay:${i * 25}ms">
    <div class="avatar">${esc(a.creator.slice(-2).toUpperCase())}</div>
    <div><div class="who">${esc(a.creator)} ${auditTag(a.audit_review)}</div>
      <div class="meta">${esc(a.niche.replace(/_/g, " "))} · ${esc(a.main_format)} · ${a.posts} post${a.posts > 1 ? "s" : ""}</div>
      <div class="minibar" title="80% range of views from this creator's posts"><i style="left:${100 * a.views_p10 / max}%;width:${100 * (a.views_p90 - a.views_p10) / max}%"></i></div></div>
    <div class="lu-num"><b>${indian(a.views_p50)}</b> views${a.posts > 1 ? ` · ${a.posts} posts` : ""}<small>${inr(a.spend)}</small></div></div>`).join("");
  $$("#lineup .lu").forEach((d) => {
    d.classList.add("fade-in");
    d.onclick = () => { $("#wn-pick").value = d.dataset.c; explain(d.dataset.c); };
    d.onmouseenter = () => mapFocus(d.dataset.c); d.onmouseleave = () => mapFocus(null);
  });
}
const auditTag = (r) => r === "closer look advised" ? `<span class="tag bad">closer look</span>` : r === "minor note" ? `<span class="tag warn">minor note</span>` : "";

// ---------- why (not) ----------
function pickList() {
  const vy = (c) => c.adj_views_p50 ?? c.views_p50 ?? 0;
  const ins = state.cands.filter((c) => c.in_plan), outs = state.cands.filter((c) => !c.in_plan).sort((a, b) => vy(b) - vy(a));
  const opt = (c) => `<option value="${esc(c.creator)}">${esc(c.creator)} · ${esc(c.niche)} · ${indian(vy(c))} views · ${inr(c.cost)}${c.status === "excluded" ? " · excluded" : ""}</option>`;
  const top = [...ins].sort((a, b) => vy(b) - vy(a))[0], big = outs.find((c) => c.status !== "excluded");
  const ex = state.cands.find((c) => c.status === "excluded");
  const q = (c, t) => c ? `<button type="button" class="wn-q" data-c="${esc(c.creator)}"><b>${t}</b><span>${esc(c.creator)} · ${esc(c.niche.replace(/_/g, " "))} · ${indian(vy(c))} views · ${inr(c.cost)}</span></button>` : "";
  $("#wn-empty").innerHTML = `<p class="muted">Good first questions:</p>` + q(top, "Why is the biggest pick in the plan?") +
    q(big, "Why not the biggest creator left out?") + q(ex, "Why was this creator excluded?");
  $$("#wn-empty .wn-q").forEach((b) => b.onclick = () => { $("#wn-pick").value = b.dataset.c; explain(b.dataset.c); });
  $("#wn-pick").innerHTML = `<option value="">Choose a creator…</option><optgroup label="Left out">${outs.map(opt).join("")}</optgroup><optgroup label="In the plan">${ins.map(opt).join("")}</optgroup>`;
}
async function explain(creator) {
  if (!creator) return;
  $("#wn-empty").hidden = true;
  const out = $("#wn-out"); out.innerHTML = `<div class="note"><span class="spinner"></span>asking the planner…</div>`;
  out.scrollIntoView({ behavior: "smooth", block: "nearest" });
  try {
    const inPlan = state.plan.allocation.some((a) => a.creator === creator);
    if (inPlan) {
      const d = await tool("creator_details", { creator });
      const dec = (d.decisions || []).map((x) => `<li>${esc(x.rule.replace(/_/g, " "))}: ${esc(x.says || "")}${x.resolution ? " → " + esc(x.resolution) : ""}</li>`).join("");
      const a = state.plan.allocation.find((z) => z.creator === creator);
      out.innerHTML = `<div class="note fade-in"><b>${esc(d.creator)}</b> · ${esc(d.niche)} · ${esc(d.main_format)} ${auditTag(d.audit_review)}<br>
        <b>In the plan:</b> ${a.posts} post${a.posts === 1 ? "" : "s"} for ${inr(a.spend)}.<br>Usually gets ${indian(d.usual_views || 0)} views; forecast ${indian(d.adj_views_p50 ?? d.views_p50)} per post (80%: ${indian(d.adj_views_p10 ?? d.views_p10)} – ${indian(d.adj_views_p90 ?? d.views_p90)}).<br>
        Price ${inr(d.cost)} per post (${esc(d.price_source)}).${dec ? `<ul>${dec}</ul>` : ""}</div>`;
      return;
    }
    const o = traceOut(out);
    const w = await traced(o.trace, `Why not ${creator}? Re-planning with it forced in`, `Checked ${creator}`,
      (run) => tool("why_not", { creator }, run));
    let h = `<div class="note fade-in"><b>${esc(w.creator)}</b>${w.niche ? " · " + esc(w.niche) : ""}<br><b>${esc(w.answer)}</b>`;
    if (w.forecast_views_p10_p50_p90) { const f = w.forecast_views_p10_p50_p90; h += `<br>Forecast ${indian(f[1])} views/post (80%: ${indian(f[0])} – ${indian(f[2])}) for ${inr(w.cost_per_post)} per post (${esc(w.price_source)}).`; }
    if (w.rule) h += `<br>Rule: ${esc(String(w.rule.rule).replace(/_/g, " "))}${w.rule.says ? ", " + esc(w.rule.says) : ""}.`;
    if (w.if_forced_in) {
      const f = w.if_forced_in, dv = f.expected_views_change;
      h += `<br>Forcing it in: expected views <span class="${dv < 0 ? "delta-down" : "delta-up"}">${dv >= 0 ? "+" : "−"}${indian(Math.abs(dv))}</span>`;
      if (f.posts_dropped && Object.keys(f.posts_dropped).length) h += `, dropping ${Object.entries(f.posts_dropped).map(([k, v]) => `${esc(k)} (${v})`).join(", ")}`;
      h += ".";
    }
    const g = w.would_make_the_plan_if;
    if (g && g.price_at_most) h += `<br><b>It gets in</b> at a price of at most ${inr(g.price_at_most)}, or with P50 views of at least ${indian(g.or_views_p50_at_least)}.`;
    o.res.innerHTML = h + "</div>";
  } catch (e) { out.insertAdjacentHTML("beforeend", `<div class="note">${esc(e.message)}</div>`); }
}

// ---------- live campaign ----------
function midForm(alloc) {
  $("#mid-form").innerHTML = alloc.slice(0, 12).map((a) => `<label>${esc(a.creator)} · expects ${indian(a.views_p50)}
    <input type="number" min="0" placeholder="views so far" data-c="${esc(a.creator)}"></label>`).join("");
}
async function midUpdate() {
  const age = +$("#mid-age").value;
  const readings = $$("#mid-form input[data-c]").filter((i) => i.value !== "").map((i) => ({ creator: i.dataset.c, views: +i.value, age_days: age }));
  if (!readings.length) { $("#mid-out").innerHTML = `<div class="note">Enter views for at least one live post.</div>`; return; }
  const btn = $("#mid-go"); busy(btn, true, "Updating");
  const o = traceOut($("#mid-out"));
  try {
    const args = { readings };
    if ($("#mid-left").value !== "") args.budget_left_inr = +$("#mid-left").value;
    const r = await traced(o.trace, "Updating the plan with early views", "Updated",
      (run) => tool("mid_campaign_update", args, run)), s = r.simulation, win = Math.round(100 * s.p_new_beats_old);
    const head = r.keep_old_plan
      ? `<b>Keep the current plan.</b> The best move beats it in only ${win}% of simulations (median ${pct(s.median_gain_pct)}).`
      : `<b>Move budget.</b> The new plan beats the old in ${win}% of simulations (median ${pct(s.median_gain_pct)}).`;
    const rows = r.creators.filter((c) => c.change !== 0 || c.readings).map((c) => `<tr><td>${esc(c.creator)}</td>
      <td class="num">${c.early_projection_views != null ? indian(c.early_projection_views) : "—"}</td>
      <td class="num">${indian(c.prior_views_p50)} → <b>${indian(c.posterior_views_p10_p50_p90[1])}</b></td>
      <td class="num">${c.posts_left_before} → ${c.posts_left_after} <span class="${c.change > 0 ? "delta-up" : c.change < 0 ? "delta-down" : ""}">${c.change > 0 ? "▲" : c.change < 0 ? "▼" : ""}</span></td></tr>`).join("");
    o.res.innerHTML = `<div class="note fade-in">${head} Uses ${inr(r.budget_used_after)} of ${inr(r.budget_left)} left.${r.warning ? `<br><span class="delta-down">${esc(r.warning)}</span>` : ""}
      <table><tr><th>Creator</th><th class="num">30-day projection from early views</th><th class="num">Views/post: before → after</th><th class="num">Posts left</th></tr>${rows}</table></div>`;
  } catch (e) { o.res.innerHTML = `<div class="note">${esc(e.message)}</div>`; }
  busy(btn, false);
}

// ---------- review & approve ----------
// The approval page only re-arranges what the planner returned; the one figure it adds
// (price sensitivity) comes from the planner's own tool.
const planKey = (p) => JSON.stringify([p.budget, p.risk, p.allocation.map((a) => [a.creator, a.posts])]);
const SIM = `<span class="sim" title="simulated: an assumed rate card, not real quotes">simulated</span>`;
async function review() {
  const p = state.plan; if (!p) return;
  const done = state.approved && state.approved.key === planKey(p);
  $("#ap-body").innerHTML = approvalHtml(p, done ? state.approved : null, null);
  $("#ap-review").hidden = done; $("#ap-done").hidden = !done;
  $("#approval").hidden = false; (done ? $("#ap-close") : $("#ap-ok")).focus();
  try {   // what could prove the plan wrong: the prices, measured by re-planning at other prices
    const s = await tool("price_sensitivity");
    if (!$("#approval").hidden && planKey(state.plan) === planKey(p)) {
      state.sens = s; $("#ap-body").innerHTML = approvalHtml(p, done ? state.approved : null, s);
    }
  } catch (e) { /* the page stands without it */ }
}
function approve() {
  const p = state.plan, at = new Date();
  state.approved = { key: planKey(p), at, ref: "SIR-" + hash(planKey(p)) };
  $("#ap-body").innerHTML = approvalHtml(p, state.approved, state.sens);
  $("#ap-review").hidden = true; $("#ap-done").hidden = false; $("#ap-close").focus();
  $("#approved-badge").innerHTML = `<span class="approved">✓ Approved</span> ${at.toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" })} · ${state.approved.ref}`;
}
function closeApproval() { $("#approval").hidden = true; $("#approve").focus(); }
function hash(s) { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return (h >>> 0).toString(36).toUpperCase().slice(0, 6); }

function approvalHtml(p, ap, sens) {
  const m = state.meta || {}, rc = m.rate_card, ev = p.evidence || m.evidence || {}, n = (k) => (p.rule_counts || {})[k] || 0;
  const [lo, mid, hi] = p.total_views_p10_p50_p90;
  const picked = new Set(p.allocation.map((a) => a.creator));
  const thin = state.cands.filter((c) => picked.has(c.creator) && c.forecast_source === "niche_prior").map((c) => c.creator);
  const noted = p.allocation.filter((a) => a.audit_review === "minor note").map((a) => a.creator);
  const stamp = ap ? `<span class="ap-stamp ok">✓ Approved ${esc(ap.at.toLocaleString("en-IN", { dateStyle: "medium", timeStyle: "short" }))} · ${esc(ap.ref)}</span>`
    : `<span class="ap-stamp">Draft · not approved yet</span>`;
  const rows = p.allocation.map((a) => `<tr><td>${esc(a.creator)}</td><td>${esc(a.niche.replace(/_/g, " "))}</td><td>${esc(a.main_format)}</td>
    <td class="num">${a.posts}</td><td class="num">${inr(a.spend)}</td>
    <td class="num"><b>${indian(a.views_p50)}</b> <small class="muted">(${indian(a.views_p10)} – ${indian(a.views_p90)})</small></td>
    <td>${["minor note", "closer look advised"].includes(a.audit_review) ? esc(a.audit_review) : ""}</td></tr>`).join("");
  const wrong = [
    `<b>Real prices.</b> Every price is an assumed rate card${rc ? ` (₹${rc.cpm_inr.long} / ₹${rc.cpm_inr.short} per 1,000 usual views, long / Shorts, minimum ₹${rc.min_fee_inr.toLocaleString("en-IN")})` : ""} ${SIM}.` +
      (sens ? ` If quotes come in 20% dearer, the same budget buys about ${indian(sens.prices_higher.views_p50)} views (P50) and ${Math.round(100 * sens.prices_higher.same_creators_share)}% of the line-up stays; 20% cheaper gives ${indian(sens.prices_lower.views_p50)}.` : " Replace them with real quotes before booking."),
    `<b>The total falls below ${indian(lo)}.</b> That is the bad case (P10): it should happen in about 1 campaign in 10. Lower than that, or several campaigns in a row near it, means the forecast is off.`,
    `<b>Early views.</b> Three days after posts go live, enter their views under <i>Live campaign</i>; remaining budget moves only if the new plan beats the old in most simulations.`,
    thin.length && `<b>Thin history.</b> ${thin.length} of these creators had too little history for the model, so their forecast is their niche's average with a wider range: ${thin.map(esc).join(", ")}.`,
    noted.length && `<b>Audit notes.</b> ${noted.length} of these creators carry a minor audit note (kept with a 10% haircut and a wider range): ${noted.map(esc).join(", ")}. Check them before booking.`,
    ev.trend_creator_spearman != null && `<b>Trends.</b> Niche trends link only weakly to creator views (Spearman ${ev.trend_creator_spearman}), so they were used as a tie-breaker, not a reason.`,
  ].filter(Boolean);
  const given = [
    n("audit_closer_look") && `${n("audit_closer_look")} creator(s) left out until a person reviews their numbers (“closer look advised”: something to check, not an accusation).`,
    n("brief_niche") && `${n("brief_niche")} outside the chosen niches.`, n("brief_format") && `${n("brief_format")} on the other format.`,
    n("kids_content") && `${n("kids_content")} making content for kids.`, n("inactive") && `${n("inactive")} inactive for over 60 days.`,
    p.unspent ? `${inr(p.unspent)} left unspent: no further post was worth its price.` : "",
    `Wider reach for less certainty: the <i>risk</i> setting (${p.risk}) trades the average for a better bad case.`,
  ].filter(Boolean);
  return `<div class="ap-head"><div><h2 id="ap-title">Campaign plan · ${inr(p.budget)}</h2>
      <div class="muted">${p.creators} creators · ${p.posts} posts${m.as_of ? ` · data as of ${esc(m.as_of)}` : ""}</div></div>${stamp}</div>
    <div class="ap-kpis"><div><span>Spend</span><b>${inr(p.spent)}</b></div>
      <div><span>Expected views (P50)</span><b>${indian(mid)}</b></div>
      <div><span>80% range</span><b>${indian(lo)} – ${indian(hi)}</b></div>
      <div><span>Cost per 1,000 views</span><b>₹${p.cost_per_1000_views_p50}</b> ${SIM}</div></div>
    <h3>Who to back</h3>
    <div class="ap-table"><table><tr><th>Creator</th><th>Niche</th><th>Format</th><th class="num">Posts</th><th class="num">Spend ${SIM}</th><th class="num">Views from these posts · P50 (80%)</th><th>Audit</th></tr>${rows}</table></div>
    <p class="muted">Views are 30-day forecasts from the trained Influencer Intel model, summed over each creator's posts; creators are pseudonyms. Prices are simulated.</p>
    <h3>What could prove this plan wrong</h3><ul>${wrong.map((x) => `<li>${x}</li>`).join("")}</ul>
    <h3>What was given up</h3><ul>${given.map((x) => `<li>${x}</li>`).join("")}</ul>`;
}
function downloadCsv() {
  const p = state.plan, ap = state.approved || {}, q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const head = ["creator", "niche", "format", "posts", "spend_inr_simulated", "views_p10", "views_p50", "views_p90", "audit"];
  const lines = [
    `# Spend It Right plan ${ap.ref || "(draft)"}${ap.at ? " approved " + ap.at.toISOString() : ""}`,
    `# budget_inr ${p.budget}, spent ${p.spent}, total views p10/p50/p90 ${p.total_views_p10_p50_p90.join("/")}; prices are a simulated rate card`,
    head.join(","),
    ...p.allocation.map((a) => [a.creator, a.niche, a.main_format, a.posts, a.spend, a.views_p10, a.views_p50, a.views_p90, a.audit_review || ""].map(q).join(",")),
  ];
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  const el = Object.assign(document.createElement("a"), { href: url, download: `spend-it-right-${ap.ref || "draft"}.csv` });
  document.body.appendChild(el); el.click(); el.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------- chat ----------
function addMsg(who, html, cls = "") {
  const d = document.createElement("div");
  d.className = `msg ${who} ${cls}`; d.innerHTML = html;
  $("#log").appendChild(d); $("#log").scrollTop = $("#log").scrollHeight;
  return d;
}
// Show a long answer from its first line, not its last.
const scrollToStart = (el) => { $("#log").scrollTop = el.offsetTop - 8; };

// Small, safe markdown: text is escaped first, then bold/italic/code, lists, tables, headings.
function md(src) {
  const inline = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/(^|[^*])\*([^*\s][^*]*?)\*/g, "$1<i>$2</i>").replace(/`([^`]+)`/g, "<code>$1</code>");
  const lines = String(src).split(/\r?\n/), out = [];
  for (let i = 0; i < lines.length;) {
    const l = lines[i];
    if (/^\s*\|.*\|\s*$/.test(l)) {
      const rows = [];
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|\s*$/.test(r));
      const [head, ...rest] = body;
      out.push(`<div class="md-table"><table><tr>${cells(head).map((c) => `<th>${inline(c)}</th>`).join("")}</tr>` +
        rest.map((r) => `<tr>${cells(r).map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("") + "</table></div>");
    } else if (/^\s*([-*•]|\d+\.)\s+/.test(l)) {
      const ordered = /^\s*\d+\./.test(l), items = [];
      while (i < lines.length && /^\s*([-*•]|\d+\.)\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*([-*•]|\d+\.)\s+/, ""));
      out.push(`<${ordered ? "ol" : "ul"}>${items.map((x) => `<li>${inline(x)}</li>`).join("")}</${ordered ? "ol" : "ul"}>`);
    } else if (/^#{1,4}\s/.test(l)) { out.push(`<p><b>${inline(l.replace(/^#+\s*/, ""))}</b></p>`); i++; }
    else if (!l.trim()) i++;
    else {
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(\||[-*•]\s|\d+\.\s|#)/.test(lines[i])) para.push(lines[i++]);
      if (!para.length) para.push(lines[i++]);
      out.push(`<p>${para.map(inline).join("<br>")}</p>`);
    }
  }
  return out.join("");
}
function chips() {
  const vy = (c) => c.adj_views_p50 ?? c.views_p50 ?? 0;
  const top = state.cands.filter((c) => !c.in_plan && c.status !== "excluded").sort((a, b) => vy(b) - vy(a))[0];
  const lower = Math.round(state.plan.budget * 0.6 / 1e5 * 2) / 2;
  const qs = [top && `Why not ${top.creator}?`, `Budget ${lower} lakh kar do`, "Safer plan dikhao", "Which niche gives the cheapest views?"].filter(Boolean);
  $("#chips").innerHTML = qs.map((q) => `<button type="button">${esc(q)}</button>`).join("");
  $$("#chips button").forEach((b) => b.onclick = () => chat(b.textContent));
}
async function chat(q) {
  q = (q || "").trim(); if (!q) return;
  $("#drawer").hidden = false; $("#chat-open").hidden = true;
  $("#q").value = ""; addMsg("user", esc(q));
  const wait = addMsg("bot", `<div class="tr-host"></div>`);
  const host = wait.firstElementChild;
  try {
    const r = await traced(host, "Working", "Worked", (run) => api("/chat", { message: q }, run));
    const tools = r.tool_calls.map((t) => `${esc(t.tool)}(${esc(JSON.stringify(t.input))})${t.error ? " ✗" : ""}`).join("<br>");
    const check = r.stop_reason === "api_error" ? "" : r.unsupported_numbers.length
      ? `<span class="badge no">not traced to a tool: ${esc(r.unsupported_numbers.join(", "))}</span>`
      : `<span class="badge ok">✓ every number traced to a tool</span>`;
    wait.className = "msg bot" + (r.stop_reason === "api_error" ? " err" : "");
    const backup = (r.models || []).some((x) => x.startsWith("gemini"));
    const who = backup ? `<span class="badge warn" title="The Claude API could not answer, so the backup model did, with the same tools and the same number check.">answered by Gemini (backup)</span>` : "";
    wait.replaceChildren(host);
    const body = r.stop_reason === "api_error"
      ? `<p>The co-pilot can't reach a language model right now (no API key on the server, or the provider is busy). Every button on this page still works: the plan, the map, why (not), what-if and approval.</p><details><summary>technical detail</summary>${esc(r.answer)}</details>`
      : md(r.answer);
    wait.insertAdjacentHTML("beforeend", body + check + who + (tools ? `<details><summary>${r.tool_calls.length} tool call(s) · $${r.usd}</summary>${tools}</details>` : ""));
    scrollToStart(wait);
    if (r.plan) await show(r.plan);
    scrollToStart(wait);
  } catch (e) { wait.className = "msg bot err"; wait.insertAdjacentHTML("beforeend", `<p>${esc(e.message)}</p>`); }
}

function niceTicks(max, n) {
  const step0 = max / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = []; for (let v = 0; v <= max; v += step) out.push(v); return out;
}

init();

// redraw the map at the new width when the window is resized
let mapResize;
window.addEventListener("resize", () => {
  clearTimeout(mapResize);
  mapResize = setTimeout(() => { if (state.plan && state.cands && !$("#results").hidden) scatter(); }, 200);
});
