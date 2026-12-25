"use strict";
// Spend It Right UI. Every number shown comes from the API (planner tools); this file
// only formats and draws them.

const $ = (s) => document.querySelector(s);
const state = { session: null, meta: null, plan: null, niches: new Set(), format: "any" };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ---------- formatting (Indian units) ----------
function indian(n, digits = 1) {
  const a = Math.abs(n);
  if (a >= 1e7) return (n / 1e7).toFixed(digits).replace(/\.0$/, "") + " Cr";
  if (a >= 1e5) return (n / 1e5).toFixed(digits).replace(/\.0$/, "") + " L";
  if (a >= 1e3) return (n / 1e3).toFixed(digits).replace(/\.0$/, "") + "k";
  return String(Math.round(n));
}
const inr = (n) => "₹" + indian(n);
const views = (n) => indian(n);
const pct = (n) => (n > 0 ? "+" : "") + Number(n).toFixed(1) + "%";
function words(b) {
  if (b >= 1e7) return `₹${(b / 1e7).toFixed(2).replace(/\.?0+$/, "")} crore`;
  return `₹${(b / 1e5).toFixed(2).replace(/\.?0+$/, "")} lakh`;
}

// ---------- API ----------
async function api(path, body, method) {
  // /chat and /plan take the session in the body; GET and /tool/* in the query
  const inBody = path === "/chat" || path === "/plan";
  if (inBody && state.session) body = { ...body, session_id: state.session };
  const url = state.session && !inBody && path !== "/meta"
    ? path + (path.includes("?") ? "&" : "?") + "session_id=" + state.session : path;
  const r = await fetch(url, {
    method: method || (body ? "POST" : "GET"),
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail ? (typeof j.detail === "string" ? j.detail
    : JSON.stringify(j.detail)) : r.statusText);
  if (j.session_id) state.session = j.session_id;
  return j;
}
const tool = (name, args = {}) => api(`/tool/${name}`, args).then((j) => j.result);

function busy(btn, on, label) {
  if (on) { btn.dataset.l = btn.innerHTML; btn.innerHTML = `<span class="spinner"></span>${label || "Working"}`; btn.disabled = true; }
  else { btn.innerHTML = btn.dataset.l; btn.disabled = false; }
}

// ---------- tooltip ----------
const tip = $("#tip");
function showTip(e, html) {
  tip.innerHTML = html; tip.hidden = false;
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
  const y = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.hidden = true; };

// ---------- brief ----------
async function init() {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme").onclick = () => {
    const dark = getComputedStyle(document.documentElement).colorScheme === "dark";
    const t = dark ? "light" : "dark";
    document.documentElement.dataset.theme = t; localStorage.setItem("theme", t);
    if (state.plan) render(state.plan);
  };
  $("#budget").oninput = () => { $("#budget-words").textContent = words(+$("#budget").value); };
  const riskWords = (v) => v <= 0.1 ? "max expected views" : v >= 0.8 ? "protect the bad case" : "balanced";
  $("#risk").oninput = () => { $("#risk-words").textContent = riskWords(+$("#risk").value); };
  document.querySelectorAll("#format button").forEach((b) => b.onclick = () => {
    document.querySelectorAll("#format button").forEach((x) => x.classList.remove("on"));
    b.classList.add("on"); state.format = b.dataset.v;
  });
  $("#go").onclick = makePlan;
  $("#rebudget").onclick = rebudget;
  $("#sens").onclick = sensitivity;
  $("#wn-go").onclick = () => whyNot($("#wn-pick").value);
  $("#mid-go").onclick = midUpdate;
  $("#ask").onsubmit = (e) => { e.preventDefault(); chat(); };
  try {
    state.meta = await api("/meta");
  } catch (e) { $("#empty").textContent = "API not reachable: " + e.message; return; }
  const box = $("#niches");
  for (const n of state.meta.niches) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = n.replace(/_/g, " ");
    b.onclick = () => { b.classList.toggle("on"); b.classList.contains("on") ? state.niches.add(n) : state.niches.delete(n); };
    box.appendChild(b);
  }
  const rc = state.meta.rate_card;
  $("#assume").textContent = `Prices are an assumed rate card (₹${rc.cpm_inr.long}/1,000 usual views for long videos, ₹${rc.cpm_inr.short} for Shorts, min ₹${rc.min_fee_inr.toLocaleString("en-IN")}). ${state.meta.candidates} creators.`;
  if (!state.meta.llm_key_set) addMsg("bot", "Chat needs a Claude API key on the server. Everything else works without it.");
  renderAudit();
}

async function makePlan() {
  const btn = $("#go"); busy(btn, true, "Planning");
  try {
    const body = { budget_inr: +$("#budget").value, format: state.format, risk: +$("#risk").value };
    if (state.niches.size) body.niches = [...state.niches];
    const j = await api("/plan", body);
    state.plan = j.plan;
    render(j.plan);
    curve();
    pickList();
  } catch (e) { alert(e.message); }
  busy(btn, false);
}

// ---------- render ----------
function render(p) {
  $("#empty").hidden = true; $("#results").hidden = false;
  const [lo, mid, hi] = p.total_views_p10_p50_p90;
  $("#tiles").innerHTML = [
    ["Total views (P50)", views(mid), `80% range ${views(lo)} – ${views(hi)}`],
    ["Cost per 1,000 views", "₹" + p.cost_per_1000_views_p50, "at the P50 outcome"],
    ["Creators", p.creators, `${p.posts} posts · ${Object.keys(p.niches).length} niches`],
    ["Spent", inr(p.spent), p.unspent ? `${inr(p.unspent)} left unspent` : "full budget"],
    ["Candidates", p.candidates.total, `${p.candidates.excluded} excluded · ${p.candidates.adjusted} adjusted`],
  ].map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v">${esc(v)}</div><div class="s">${esc(s)}</div></div>`).join("");
  $("#plan-sum").textContent = `${p.creators} creators, ${inr(p.spent)} · risk ${p.risk}`;
  rangeChart(p.allocation);
  nicheBars(p.allocation);
  table(p.allocation);
  conflicts(p.conflicts);
  midForm(p.allocation);
}

function rangeChart(alloc) {
  const rows = alloc.slice(0, 15);
  const W = 560, rowH = 24, L = 130, R = 16, T = 8, H = T + rows.length * rowH + 26;
  const max = Math.max(...rows.map((a) => a.views_p90)) * 1.05;
  const x = (v) => L + (W - L - R) * v / max;
  const ticks = niceTicks(max, 4);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="80% view range per creator">`;
  for (const t of ticks) s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H - 22}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${views(t)}</text>`;
  rows.forEach((a, i) => {
    const y = T + i * rowH + rowH / 2;
    s += `<text class="lbl" x="${L - 8}" y="${y + 4}" text-anchor="end">${esc(a.creator.slice(0, 11))}…</text>`;
    s += `<line x1="${x(a.views_p10)}" x2="${x(a.views_p90)}" y1="${y}" y2="${y}" stroke="var(--series-1)" stroke-width="2" stroke-linecap="round"/>`;
    s += `<circle cx="${x(a.views_p50)}" cy="${y}" r="5" fill="var(--series-1)" stroke="var(--surface-1)" stroke-width="2"/>`;
    s += `<rect class="hit" data-i="${i}" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" fill="transparent"/>`;
  });
  s += "</svg>";
  const el = $("#ranges"); el.innerHTML = s;
  el.querySelectorAll(".hit").forEach((r) => {
    const a = rows[+r.dataset.i];
    r.onmousemove = (e) => showTip(e, `<b>${esc(a.creator)}</b> · ${esc(a.niche)}<br>${a.posts} post(s), ${inr(a.spend)}<br>Views P50 <b>${views(a.views_p50)}</b><br>80% range ${views(a.views_p10)} – ${views(a.views_p90)}`);
    r.onmouseleave = hideTip;
    r.onclick = () => details(a.creator);
  });
}

function nicheBars(alloc) {
  const by = {};
  for (const a of alloc) by[a.niche] = (by[a.niche] || 0) + a.spend;
  const rows = Object.entries(by).sort((a, b) => b[1] - a[1]);
  const total = rows.reduce((t, r) => t + r[1], 0);
  const W = 460, rowH = 22, L = 150, R = 70, H = rows.length * rowH + 6;
  const max = rows[0][1];
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="spend by niche">`;
  rows.forEach(([n, v], i) => {
    const y = 3 + i * rowH, w = (W - L - R) * v / max;
    s += `<text class="lbl" x="${L - 8}" y="${y + 14}" text-anchor="end">${esc(n.replace(/_/g, " "))}</text>`;
    s += `<rect x="${L}" y="${y + 4}" width="${Math.max(w, 2)}" height="${rowH - 8}" rx="4" fill="var(--series-1)"><title>${esc(n)}: ${inr(v)}</title></rect>`;
    s += `<text x="${L + w + 6}" y="${y + 14}">${inr(v)} · ${Math.round(100 * v / total)}%</text>`;
  });
  $("#niche-bars").innerHTML = s + "</svg>";
}

function table(alloc) {
  const head = `<tr><th>Creator</th><th>Niche</th><th>Format</th><th class="num">Posts</th><th class="num">Spend</th><th class="num">Views P10</th><th class="num">P50</th><th class="num">P90</th><th>Audit</th><th>Price</th></tr>`;
  $("#alloc").innerHTML = head + alloc.map((a) => `<tr class="clickable" data-c="${esc(a.creator)}">
    <td>${esc(a.creator)}</td><td>${esc(a.niche)}</td><td>${esc(a.main_format)}</td>
    <td class="num">${a.posts}</td><td class="num">${inr(a.spend)}</td>
    <td class="num">${views(a.views_p10)}</td><td class="num"><b>${views(a.views_p50)}</b></td><td class="num">${views(a.views_p90)}</td>
    <td>${auditPill(a.audit_review)}</td><td><span class="pill">${esc(a.price_source)}</span></td></tr>`).join("");
  $("#alloc").querySelectorAll("tr.clickable").forEach((tr) => tr.onclick = () => details(tr.dataset.c));
}
const auditPill = (r) => r === "closer look advised" ? `<span class="pill bad">closer look</span>`
  : r === "minor note" ? `<span class="pill warn">minor note</span>` : `<span class="pill">${esc(r || "—")}</span>`;

function conflicts(list) {
  $("#conflicts").innerHTML = list.length ? list.map((c) => `<div class="box"><b>${esc(c.creator)}</b> · ${esc((c.agents || []).join(" vs "))}<br>${esc(c.says)}<br><b>Decision:</b> ${esc(c.resolution || "")} ${c.why ? "— " + esc(c.why) : ""}</div>`).join("")
    : `<p class="fine">No disagreements that changed a decision in this plan. Trend link to creator views: ${state.meta.evidence.trend_creator_spearman ?? "n/a"} (Spearman), so trends only break ties.</p>`;
}

function renderAudit() {
  const a = state.meta.audit;
  $("#audit").innerHTML = a.length ? a.slice(0, 12).map((x) => {
    let notes = []; try { notes = JSON.parse(x.notes); } catch { notes = []; }
    return `<div class="box">${auditPill(x.review)} <b>${esc(x.creator)}</b> · ${esc(x.niche)}<ul>${notes.map((n) => `<li>${esc(n)}</li>`).join("") || "<li>unusual overall pattern</li>"}</ul></div>`;
  }).join("") : `<p class="fine">No notes.</p>`;
}

// ---------- budget curve ----------
async function curve() {
  const b = state.plan.budget;
  const budgets = [0.25, 0.5, 0.75, 1, 1.5, 2].map((f) => Math.round(b * f / 1000) * 1000);
  const { curve: pts } = await tool("budget_curve", { budgets_inr: budgets });
  const W = 900, H = 240, L = 56, R = 20, T = 12, B = 30;
  const maxX = pts[pts.length - 1].budget, maxY = Math.max(...pts.map((p) => p.views_p10_p50_p90[2])) * 1.05;
  const x = (v) => L + (W - L - R) * v / maxX, y = (v) => T + (H - T - B) * (1 - v / maxY);
  const band = pts.map((p) => `${x(p.budget)},${y(p.views_p10_p50_p90[2])}`).join(" ") + " " +
    pts.slice().reverse().map((p) => `${x(p.budget)},${y(p.views_p10_p50_p90[0])}`).join(" ");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="total views by budget">`;
  for (const t of niceTicks(maxY, 4)) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/><text x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${views(t)}</text>`;
  for (const p of pts) s += `<text x="${x(p.budget)}" y="${H - 8}" text-anchor="middle">${inr(p.budget)}</text>`;
  s += `<polygon points="${band}" fill="var(--series-1-soft)" opacity="0.8"/>`;
  s += `<polyline points="${pts.map((p) => `${x(p.budget)},${y(p.views_p10_p50_p90[1])}`).join(" ")}" fill="none" stroke="var(--series-1)" stroke-width="2"/>`;
  s += `<line x1="${x(b)}" x2="${x(b)}" y1="${T}" y2="${H - B}" stroke="var(--text-secondary)" stroke-dasharray="3 3"/><text class="lbl" x="${x(b) + 6}" y="${T + 12}">your budget</text>`;
  pts.forEach((p) => { s += `<circle cx="${x(p.budget)}" cy="${y(p.views_p10_p50_p90[1])}" r="4" fill="var(--series-1)" stroke="var(--surface-1)" stroke-width="2"/>`; });
  s += `<line id="xh" class="grid" y1="${T}" y2="${H - B}" stroke="var(--text-secondary)" visibility="hidden"/>`;
  s += `<rect id="hitc" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/></svg>`;
  const el = $("#curve"); el.innerHTML = s;
  const svg = el.querySelector("svg"), xh = el.querySelector("#xh");
  el.querySelector("#hitc").onmousemove = (e) => {
    const r = svg.getBoundingClientRect(), vx = (e.clientX - r.left) * W / r.width;
    const p = pts.reduce((a, c) => Math.abs(x(c.budget) - vx) < Math.abs(x(a.budget) - vx) ? c : a);
    xh.setAttribute("x1", x(p.budget)); xh.setAttribute("x2", x(p.budget)); xh.setAttribute("visibility", "visible");
    const v = p.views_p10_p50_p90;
    showTip(e, `Budget <b>${inr(p.budget)}</b><br>Views P50 <b>${views(v[1])}</b> (${views(v[0])} – ${views(v[2])})<br>${p.creators} creators · ₹${p.cost_per_1000_views}/1,000 views` +
      (p.extra_views_per_extra_1000_inr != null ? `<br>Extra ₹1,000 buys ${views(p.extra_views_per_extra_1000_inr)} views` : ""));
  };
  el.querySelector("#hitc").onmouseleave = () => { hideTip(); xh.setAttribute("visibility", "hidden"); };
  $("#newbudget").value = Math.round(b * 0.6 / 10000) * 10000;
}

async function rebudget() {
  const btn = $("#rebudget"); busy(btn, true);
  try {
    const r = await tool("change_budget", { new_budget_inr: +$("#newbudget").value });
    const [b0, b1] = [r.views_before_p10_p50_p90, r.views_after_p10_p50_p90];
    const removed = r.changes.filter((c) => c.posts_after < c.posts_before);
    const added = r.changes.filter((c) => c.posts_after > c.posts_before);
    $("#rebudget-out").innerHTML = `<div class="box">Budget ${inr(r.budget_before)} → <b>${inr(r.budget_after)}</b> (${pct(r.budget_change_pct)}).
      Views P50 ${views(b0[1])} → <b>${views(b1[1])}</b> (<span class="${r.views_change_pct_p50 < 0 ? "down" : "up"}">${pct(r.views_change_pct_p50)}</span>), 80% range ${views(b1[0])} – ${views(b1[2])}.
      Cost per 1,000 views ₹${r.cost_per_1000_views_before} → ₹${r.cost_per_1000_views_after}.
      <ul>${removed.slice(0, 8).map((c) => `<li>${esc(c.creator)}: ${c.posts_before} → ${c.posts_after} posts</li>`).join("")}
      ${added.slice(0, 4).map((c) => `<li>${esc(c.creator)}: ${c.posts_before} → ${c.posts_after} posts</li>`).join("")}</ul></div>`;
  } catch (e) { $("#rebudget-out").innerHTML = `<div class="box">${esc(e.message)}</div>`; }
  busy(btn, false);
}

async function sensitivity() {
  const btn = $("#sens"); busy(btn, true);
  try {
    const r = await tool("price_sensitivity");
    const row = (k, n) => `<li>${n}: views P50 ${views(r[k].views_p50)}, ${Math.round(100 * r[k].same_creators_share)}% same creators</li>`;
    $("#rebudget-out").innerHTML = `<div class="box">If the assumed prices are off:<ul>${row("prices_lower", "all 20% cheaper")}${row("prices_higher", "all 20% dearer")}${row("prices_noisy", "each off by ~20% at random")}</ul></div>`;
  } catch (e) { $("#rebudget-out").innerHTML = `<div class="box">${esc(e.message)}</div>`; }
  busy(btn, false);
}

// ---------- why not / details ----------
async function pickList() {
  const { candidates } = await api("/candidates");
  const out = candidates.filter((c) => !c.in_plan)
    .sort((a, b) => (b.adj_views_p50 ?? b.views_p50 ?? 0) - (a.adj_views_p50 ?? a.views_p50 ?? 0));
  $("#wn-pick").innerHTML = out.map((c) => `<option value="${esc(c.creator)}">${esc(c.creator)} · ${esc(c.niche)} · ${views(c.adj_views_p50 ?? c.views_p50 ?? 0)} views · ${inr(c.cost)}${c.status === "excluded" ? " · excluded" : ""}</option>`).join("");
}

async function whyNot(creator) {
  if (!creator) return;
  const btn = $("#wn-go"); busy(btn, true);
  try {
    const w = await tool("why_not", { creator });
    let h = `<div class="box"><b>${esc(w.creator)}</b>${w.niche ? " · " + esc(w.niche) : ""}<br><b>${esc(w.answer)}</b>`;
    if (w.forecast_views_p10_p50_p90) { const f = w.forecast_views_p10_p50_p90; h += `<br>Forecast ${views(f[1])} views/post (${views(f[0])} – ${views(f[2])}), ${inr(w.cost_per_post)} per post (${esc(w.price_source)})`; }
    if (w.rule) h += `<br>Rule: ${esc(w.rule.rule)}${w.rule.says ? " — " + esc(w.rule.says) : ""}`;
    if (w.if_forced_in) {
      const f = w.if_forced_in;
      h += `<br>If forced in: expected views ${f.expected_views_change >= 0 ? "+" : ""}${views(f.expected_views_change)}`;
      if (f.posts_dropped) h += `, would drop ${Object.entries(f.posts_dropped).map(([k, v]) => `${esc(k)} (${v})`).join(", ")}`;
    }
    if (w.would_make_the_plan_if && w.would_make_the_plan_if.price_at_most)
      h += `<br><b>Gets in at</b> a price ≤ ${inr(w.would_make_the_plan_if.price_at_most)} or P50 views ≥ ${views(w.would_make_the_plan_if.or_views_p50_at_least)}`;
    $("#wn-out").innerHTML = h + "</div>";
  } catch (e) { $("#wn-out").innerHTML = `<div class="box">${esc(e.message)}</div>`; }
  busy(btn, false);
}

async function details(creator) {
  const d = await tool("creator_details", { creator });
  const dec = (d.decisions || []).map((x) => `<li>${esc(x.rule)}: ${esc(x.says || "")}${x.resolution ? " → " + esc(x.resolution) : ""}</li>`).join("");
  $("#wn-out").innerHTML = `<div class="box"><b>${esc(d.creator)}</b> · ${esc(d.niche)} · ${esc(d.main_format)}<br>
    Usual views ${views(d.usual_views || 0)} · forecast ${views(d.adj_views_p50 || d.views_p50)} (${views(d.adj_views_p10 || d.views_p10)} – ${views(d.adj_views_p90 || d.views_p90)})<br>
    Price ${inr(d.cost)} (${esc(d.price_source)}) · audit ${auditPill(d.audit_review)}${d.in_current_plan ? " · <b>in plan</b>" : ""}
    ${dec ? `<ul>${dec}</ul>` : ""}</div>`;
  $("#wn-out").scrollIntoView({ behavior: "smooth", block: "center" });
}

// ---------- mid-campaign ----------
function midForm(alloc) {
  $("#mid-form").innerHTML = alloc.slice(0, 12).map((a, i) => `<label>${esc(a.creator)} · expected ${views(a.adj_views_p50)}
    <input type="number" min="0" placeholder="views so far" data-c="${esc(a.creator)}" data-i="${i}"></label>`).join("") +
    `<label>Age of those posts (days)<input id="mid-age" type="number" min="0.5" step="0.5" value="3"></label>`;
  $("#mid-left").value = "";
  $("#mid-left").placeholder = "same as booked posts";
}

async function midUpdate() {
  const readings = [...document.querySelectorAll("#mid-form input[data-c]")].filter((i) => i.value !== "")
    .map((i) => ({ creator: i.dataset.c, views: +i.value, age_days: +$("#mid-age").value }));
  if (!readings.length) { $("#mid-out").innerHTML = `<div class="box">Enter views for at least one live post.</div>`; return; }
  const btn = $("#mid-go"); busy(btn, true);
  try {
    const args = { readings };
    if ($("#mid-left").value !== "") args.budget_left_inr = +$("#mid-left").value;
    const r = await tool("mid_campaign_update", args);
    const s = r.simulation;
    const rows = r.creators.filter((c) => c.change !== 0 || c.readings).map((c) => `<tr><td>${esc(c.creator)}</td>
      <td class="num">${c.early_projection_views != null ? views(c.early_projection_views) : "—"}</td>
      <td class="num">${views(c.prior_views_p50)} → <b>${views(c.posterior_views_p10_p50_p90[1])}</b></td>
      <td class="num">${c.posts_left_before} → ${c.posts_left_after} <span class="${c.change > 0 ? "up" : c.change < 0 ? "down" : ""}">${c.change > 0 ? "▲" : c.change < 0 ? "▼" : ""}</span></td></tr>`).join("");
    const head = r.keep_old_plan
      ? `<b>Keep the current plan</b> — the moves below beat it in only ${Math.round(100 * s.p_new_beats_old)}% of simulations (median change ${pct(s.median_gain_pct)}).`
      : `<b>Move budget</b> — the new plan beats the old in ${Math.round(100 * s.p_new_beats_old)}% of simulations (median change ${pct(s.median_gain_pct)}).`;
    $("#mid-out").innerHTML = `<div class="box">${head} Budget used: ${inr(r.budget_used_after)} of ${inr(r.budget_left)}.${r.warning ? `<br><span class="down">${esc(r.warning)}</span>` : ""}
      <table><tr><th>Creator</th><th class="num">Early → 30-day projection</th><th class="num">Expected views/post</th><th class="num">Posts left</th></tr>${rows}</table></div>`;
  } catch (e) { $("#mid-out").innerHTML = `<div class="box">${esc(e.message)}</div>`; }
  busy(btn, false);
}

// ---------- chat ----------
function addMsg(who, html, cls = "") {
  const d = document.createElement("div");
  d.className = `msg ${who} ${cls}`; d.innerHTML = html;
  $("#log").appendChild(d); $("#log").scrollTop = $("#log").scrollHeight;
  return d;
}
async function chat() {
  const q = $("#q").value.trim(); if (!q) return;
  $("#q").value = ""; addMsg("user", esc(q));
  const wait = addMsg("bot", `<span class="spinner"></span>thinking…`);
  try {
    const r = await api("/chat", { message: q });
    const tools = r.tool_calls.map((t) => `${esc(t.tool)}(${esc(JSON.stringify(t.input))})${t.error ? " ✗" : ""}`).join("<br>");
    const check = r.stop_reason === "api_error" ? "" : r.unsupported_numbers.length
      ? `<span class="badge no">numbers not traced: ${esc(r.unsupported_numbers.join(", "))}</span>`
      : `<span class="badge ok">all numbers traced to tools</span>`;
    wait.className = "msg bot" + (r.stop_reason === "api_error" ? " err" : "");
    wait.innerHTML = esc(r.answer) + "<br>" + check + (tools ? `<details><summary>${r.tool_calls.length} tool call(s) · $${r.usd}</summary>${tools}</details>` : "");
    if (r.tool_calls.some((t) => ["make_plan", "change_budget"].includes(t.tool) && !t.error)) refreshFromTools(r.tool_calls);
  } catch (e) { wait.className = "msg bot err"; wait.textContent = e.message; }
}
function refreshFromTools(calls) {
  const last = calls.filter((t) => t.tool === "make_plan" && !t.error).pop();
  if (!last) return;
  try { state.plan = JSON.parse(last.output); render(state.plan); curve(); pickList(); } catch { /* trace was truncated */ }
}

// ---------- helpers ----------
function niceTicks(max, n) {
  const step0 = max / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = []; for (let v = 0; v <= max; v += step) out.push(v); return out;
}

init();
