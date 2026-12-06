/* Mosaic poster viewer. The poster is a pan/zoom surface; figures, task pictures and the solvers in the bottom
   legend are tap targets that open a sheet with the numbers behind them (data.js, written by export_data.py). */
const M = window.MOSAIC, R = window.RECTS, S = M.solvers, ORDER = Object.keys(S);
const $ = (q, el = document) => el.querySelector(q);
const el = (tag, attrs = {}, html = '') => { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; };
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const INK = '#1c2127', INK2 = '#57606b', RULE = '#dde2e8';

// ───────────────────────────────────────────────────────────── numbers
const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const sup = e => String(e).split('').map(c => SUP[c]).join('');
function fmt(v, p = 3) {
  if (v == null || !isFinite(v)) return '–';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e6 || a < 1e-3) { const e = Math.floor(Math.log10(a)); return `${+(v / 10 ** e).toPrecision(Math.min(p, 3))}×10${sup(e)}`; }
  if (a >= 1000) return Math.round(v).toLocaleString('en-US');
  return String(+v.toPrecision(p));
}
const pct = (v, p = 3) => (v > 0 ? '+' : v < 0 ? '−' : '') + fmt(Math.abs(v), p) + '%';
const secs = t => t >= 60 ? `${fmt(t / 60)} min` : t >= 1 ? `${fmt(t)} s` : `${fmt(t * 1000)} ms`;
const name = id => S[id] ? S[id].label : id;
const sortSolvers = ids => [...ids].sort((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b));
const last = a => a[a.length - 1];

// ───────────────────────────────────────────────────────────── small builders
function sample(id, w = 22) {
  const s = S[id] || { color: INK2, dash: '' };
  return `<svg viewBox="0 0 ${w} 10"><line x1="1" x2="${w - 1}" y1="5" y2="5" stroke="${s.color}" stroke-width="2.4" stroke-dasharray="${scaleDash(s.dash, 1.2)}"/></svg>`;
}
const scaleDash = (d, k) => d ? d.split(' ').map(v => +v * k).join(' ') : '';
function table(cols, rows, o = {}) {
  const w = el('div', { className: 'tw' });
  w.innerHTML = `<table><thead><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map(r =>
    `<tr class="${r.ref ? 'ref' : ''}">${r.cells.map((c, i) => i === 0 && S[c]
      ? `<td class="name" data-solver="${c}"><span class="sw" style="background:${S[c].color}"></span>${name(c)}</td>` : `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  w.addEventListener('click', e => { const t = e.target.closest('[data-solver]'); if (t && !o.noLink) open('solver:' + t.dataset.solver); });
  return w;
}
// Where the complete numbers of each view (and tab) are in the benchmark docs.
const DOCS_BASE = location.hostname === 'docs.pasteurlabs.ai' ? '../../' : 'https://docs.pasteurlabs.ai/projects/mosaic/latest/';
const RES = { H: 'results/heat.html', S: 'results/structural.html', F3: 'results/ns-3d.html', per: 'results/ns-2d-periodic.html', cyl: 'results/ns-2d-cylinder.html', kol: 'results/ns-2d-kolmogorov.html' };
const DOCS_FOR = {
  index: 'results/index.html',
  forward: [RES.kol + '#exp-forward-kolmogorov', RES.kol + '#exp-forward-kolmogorov', RES.per + '#exp-forward-baseline', RES.cyl + '#exp-forward-cylinder'],
  time: [RES.F3 + '#suite-cost', RES.F3 + '#suite-cost', RES.S + '#suite-cost', RES.S + '#suite-cost'],
  loc: 'solvers.html#all-solvers',
  fd: [RES.per + '#exp-gradient-analytic-check', RES.per + '#exp-gradient-fd-check', RES.F3 + '#exp-gradient-fd-check', RES.H + '#exp-gradient-fd-check', RES.S + '#exp-gradient-fd-check'],
  rollout: RES.F3 + '#exp-gradient-horizon-sweep-limits',
  inflow: RES.cyl + '#exp-optimization-drag-opt',
  traj: [RES.H + '#suite-optimization', RES.cyl + '#exp-optimization-drag-opt', RES.F3 + '#suite-optimization', RES.S + '#suite-optimization'],
  interventions: 'solvers.html#all-solvers',
  'task:H': RES.H, 'task:S': RES.S, 'task:F2': RES.cyl, 'task:F3': RES.F3,
};
const SOLVER_DOC = { 'jax-cfd': 'navier-stokes-grid-jax-cfd', PhiFlow: 'navier-stokes-grid-phiflow', 'INS.jl': 'navier-stokes-grid-ins-jl', XLB: 'navier-stokes-grid-xlb', PICT: 'navier-stokes-grid-pict', 'Warp-NS': 'navier-stokes-grid-warp-ns', Exponax: 'navier-stokes-grid-exponax', OpenFOAM: 'navier-stokes-grid-openfoam',
  'JAX-FEM': 'structural-mesh-jax-fem', 'TopOpt.jl': 'structural-mesh-topopt-jl', 'deal.II': 'structural-mesh-dealii-structural', FEniCS: 'structural-mesh-fenics-structural', Firedrake: 'structural-mesh-firedrake-structural', 'torch-fem': 'structural-mesh-torch-fem-structural' };
let CUR = null, CURTAB = 0;
function docsLink() {
  if (typeof sBody === 'undefined' || !CUR) return;
  let f = sBody.querySelector(':scope > .docs');
  const d = CUR.startsWith('solver:') ? 'solvers.html#' + (SOLVER_DOC[CUR.slice(7)] || 'all-solvers') : DOCS_FOR[CUR];
  const path = Array.isArray(d) ? d[Math.min(CURTAB, d.length - 1)] : d;
  const html = CUR === 'sil' ? `The study is described in the <a href="${DOCS_BASE}paper/index.html" target="_blank" rel="noopener">paper</a> (appendix, solver-in-the-loop study).`
    : path ? `Complete numbers: <a href="${DOCS_BASE}${path}" target="_blank" rel="noopener">${CUR.startsWith('solver:') ? 'this solver' : CUR === 'loc' || CUR === 'interventions' ? 'solver pages' : 'results'} in the Mosaic docs</a>.` : '';
  if (!html) { if (f) f.remove(); return; }
  if (!f) { f = el('p', { className: 'note docs' }); }
  f.innerHTML = html;
  sBody.append(f);
}
let TAB0 = 0;  // tab a tap target asks for ("view@2"); used by the first tabs() of the opened view
function tabs(host, items, start = Math.min(TAB0, items.length - 1)) {
  TAB0 = 0;
  const bar = el('div', { className: 'tabs' }), body = el('div');
  host.append(bar, body);
  const show = i => { [...bar.children].forEach((b, k) => b.classList.toggle('on', k === i)); body.innerHTML = ''; items[i][1](body); if (host === sBody) { CURTAB = i; docsLink(); } };
  items.forEach(([label], i) => bar.append(el('button', { textContent: label, onclick: () => show(i) })));
  show(start);
}
const note = t => el('p', { className: 'note' }, t);
const h2 = t => el('h2', { textContent: t });
const lead = t => el('p', { className: 'lead' }, t);
/* Collapsed block with the experiment's settings (setup.js): domain, boundary conditions, parameters, optimizer. */
function setup(...keys) {
  const f = document.createDocumentFragment();
  for (const k of keys) {
    const e = (window.SETUP || {})[k];
    if (!e) continue;
    const d = el('details', { className: 'setup' }, `<summary>Setup: ${e.title}</summary><dl>${e.rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl>`);
    f.append(d);
  }
  return f;
}

// ───────────────────────────────────────────────────────────── line chart
function ticks(d, log) {
  if (log) {
    let t = [];
    for (let e = Math.ceil(d[0] - 1e-9); e <= Math.floor(d[1] + 1e-9); e++) t.push(10 ** e);
    if (t.length > 6) t = t.filter((_, i) => i % Math.ceil(t.length / 5) === 0);
    if (t.length < 3) { t = []; for (let e = Math.floor(d[0]); e <= Math.ceil(d[1]); e++) for (const k of [1, 2, 5]) { const v = k * 10 ** e, l = Math.log10(v); if (l >= d[0] && l <= d[1]) t.push(v); } }
    return t;
  }
  const raw = (d[1] - d[0]) / 5, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(k => k * p).find(s => s >= raw);
  const t = [];
  for (let v = Math.ceil(d[0] / step) * step; v <= d[1] + 1e-9; v += step) t.push(+v.toPrecision(10));
  return t;
}
function tickLabel(v, log) {
  if (log) { const e = Math.round(Math.log10(v)); if (Math.abs(v - 10 ** e) < 1e-9 * v && (e >= 4 || e < 0)) return '10' + sup(e); }
  if (Math.abs(v) >= 1e4 && Math.abs(v) < 1e6) return Math.round(v / 1000) + 'k';
  return fmt(v);
}
/* o: {series:[{id,pts:[[x,y],…],color?,dash?,label?}], xlog, ylog, xlabel, ylabel, xfmt, yfmt, hline:{y,label}, h, chips} */
function lineChart(host, o) {
  const box = el('div', { className: 'chart' });
  host.append(box);
  const W = 360, H = o.h || 250, m = { l: 48, r: 14, t: 10, b: 38 };
  const ok = (p) => isFinite(p[0]) && isFinite(p[1]) && (!o.xlog || p[0] > 0) && (!o.ylog || p[1] > 0);
  const series = o.series.map(s => ({ ...s, pts: s.pts.filter(ok), color: s.color || (S[s.id] || {}).color || INK2, dash: s.dash ?? (S[s.id] || {}).dash ?? '', label: s.label || name(s.id) }));
  const dom = (i, log) => {
    let v = series.flatMap(s => s.pts.map(p => p[i]));
    if (i === 1 && o.hline) v.push(o.hline.y);
    let lo = Math.min(...v), hi = Math.max(...v);
    if (log) { lo = Math.log10(lo); hi = Math.log10(hi); }
    if (hi === lo) { hi += 1; lo -= 1; }
    const pad = (hi - lo) * 0.06;
    return [lo - pad, hi + pad];
  };
  const dx = dom(0, o.xlog), dy = dom(1, o.ylog);
  const X = v => m.l + ((o.xlog ? Math.log10(v) : v) - dx[0]) / (dx[1] - dx[0]) * (W - m.l - m.r);
  const Y = v => H - m.b - ((o.ylog ? Math.log10(v) : v) - dy[0]) / (dy[1] - dy[0]) * (H - m.t - m.b);
  const id = 'c' + Math.random().toString(36).slice(2, 8);
  let g = `<defs><clipPath id="${id}"><rect x="${m.l}" y="0" width="0" height="${H}"/></clipPath></defs>`;
  for (const t of ticks(dy, o.ylog)) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="${RULE}"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${tickLabel(t, o.ylog)}</text>`;
  for (const t of ticks(dx, o.xlog)) g += `<line x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${H - m.b}" stroke="${RULE}"/><text x="${X(t)}" y="${H - m.b + 15}" text-anchor="middle">${tickLabel(t, o.xlog)}</text>`;
  g += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="${INK}"/><line x1="${m.l}" x2="${m.l}" y1="${m.t}" y2="${H - m.b}" stroke="${INK}"/>`;
  g += `<text class="lab" x="${(m.l + W - m.r) / 2}" y="${H - 5}" text-anchor="middle">${o.xlabel || ''}</text>`;
  g += `<text class="lab" transform="translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${o.ylabel || ''}</text>`;
  if (o.hline) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(o.hline.y)}" y2="${Y(o.hline.y)}" stroke="${INK2}" stroke-dasharray="3 3"/><text x="${m.l + 5}" y="${Y(o.hline.y) - 4}">${o.hline.label}</text>`;
  g += `<g clip-path="url(#${id})">`;
  for (const s of series) {
    if (!s.pts.length) continue;
    const d = s.pts.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join('');
    const e = last(s.pts);
    g += `<g class="ser" data-id="${s.id}"><path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-dasharray="${scaleDash(s.dash, 1.1)}"/>`
      + (s.pts.length < 30 ? s.pts.map(p => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="2.2" fill="${s.color}"/>`).join('') : `<circle cx="${X(e[0])}" cy="${Y(e[1])}" r="3" fill="${s.color}" stroke="#fff"/>`) + '</g>';
  }
  g += `</g><circle class="cur" r="5" fill="none" stroke="${INK}" stroke-width="1.6" style="display:none"/>`;
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${g}</svg><div class="tip"></div>`;
  const svg = $('svg', box), tip = $('.tip', box), cur = $('.cur', box), clip = $('clipPath rect', box);
  // reveal from the left
  const full = W - m.l;
  if (still) clip.setAttribute('width', full);
  else { const t0 = performance.now(); (function step(t) { const f = clamp((t - t0) / 700, 0, 1); clip.setAttribute('width', full * (1 - (1 - f) ** 2)); if (f < 1 && box.isConnected) requestAnimationFrame(step); })(t0); }
  // focus by chip
  const focus = new Set();
  const paint = () => box.querySelectorAll('.ser').forEach(n => n.style.opacity = !focus.size || focus.has(n.dataset.id) ? 1 : 0.1);
  if (o.chips !== false && series.length > 1) {
    const chips = el('div', { className: 'chips' });
    for (const s of series) {
      const b = el('button', {}, `<svg viewBox="0 0 22 10"><line x1="1" x2="21" y1="5" y2="5" stroke="${s.color}" stroke-width="2.4" stroke-dasharray="${scaleDash(s.dash, 1.2)}"/></svg>${s.label}`);
      b.onclick = () => { focus.has(s.id) ? focus.delete(s.id) : focus.add(s.id); [...chips.children].forEach((c, i) => c.classList.toggle('dim', focus.size && !focus.has(series[i].id))); paint(); };
      chips.append(b);
    }
    host.append(chips);
  }
  // nearest point
  const pick = ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W, py = (ev.clientY - r.top) / r.height * H;
    let best = null;
    for (const s of series) { if (focus.size && !focus.has(s.id)) continue; for (const p of s.pts) { const d = (X(p[0]) - px) ** 2 + (Y(p[1]) - py) ** 2; if (!best || d < best.d) best = { d, s, p }; } }
    if (!best) return;
    const cx = X(best.p[0]), cy = Y(best.p[1]);
    cur.setAttribute('cx', cx); cur.setAttribute('cy', cy); cur.style.display = '';
    tip.innerHTML = `<b style="color:${best.s.color === INK2 ? '#fff' : best.s.color}">${best.s.label}</b><br>${o.xname || o.xlabel}: ${(o.xfmt || fmt)(best.p[0])}<br>${o.yname || o.ylabel}: ${(o.yfmt || fmt)(best.p[1])}`;
    tip.style.display = 'block';
    const tx = cx / W * r.width, ty = cy / H * r.height, tw = tip.offsetWidth;
    tip.style.left = clamp(tx > r.width / 2 ? tx - tw - 10 : tx + 10, 0, r.width - tw) + 'px';
    tip.style.top = Math.max(0, ty - tip.offsetHeight - 8) + 'px';
  };
  svg.addEventListener('pointermove', pick);
  svg.addEventListener('pointerdown', pick);
  svg.addEventListener('pointerleave', ev => { if (ev.pointerType === 'mouse') { tip.style.display = 'none'; cur.style.display = 'none'; } });
  return box;
}
const solverSeries = obj => sortSolvers(Object.keys(obj)).map(id => ({ id, pts: obj[id] }));

// ───────────────────────────────────────────────────────────── animations
function player(host, n, draw, labelOf, seconds = 7) {
  const row = el('div', { className: 'play' }, `<button aria-label="Play or pause">▶</button><input type="range" min="0" max="${n - 1}" step="0.01" value="0"><span></span>`);
  host.append(row);
  const [btn, rng, lab] = row.children;
  let playing = false, t = 0;
  const set = v => { t = clamp(v, 0, n - 1); rng.value = t; lab.textContent = labelOf(t); draw(t); };
  const loop = (prev) => requestAnimationFrame(now => {
    if (!playing || !row.isConnected) return;
    set(t + (now - prev) / 1000 * (n - 1) / seconds);
    if (t >= n - 1) { playing = false; btn.textContent = '▶'; return; }
    loop(now);
  });
  btn.onclick = () => { playing = !playing; btn.textContent = playing ? '❚❚' : '▶'; if (playing) { if (t >= n - 1) set(0); loop(performance.now()); } };
  rng.oninput = () => { playing = false; btn.textContent = '▶'; set(+rng.value); };
  set(0);
  if (!still) setTimeout(() => { if (row.isConnected && !playing) btn.onclick(); }, 350);
  return { redraw: () => set(t) };
}
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
function ramp(stops) {
  const c = stops.map(hex);
  return v => { const x = clamp(v, 0, 1) * (c.length - 1), i = Math.min(c.length - 2, Math.floor(x)), f = x - i; return c[i].map((a, k) => a + (c[i + 1][k] - a) * f); };
}
function paintField(cv, vals, nx, ny, lo, hi, cmap) {
  cv.width = nx; cv.height = ny;
  const ctx = cv.getContext('2d'), im = ctx.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const c = cmap((vals[j * nx + i] - lo) / (hi - lo)), k = 4 * ((ny - 1 - j) * nx + i);
    im.data[k] = c[0]; im.data[k + 1] = c[1]; im.data[k + 2] = c[2]; im.data[k + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}
/* a: {nx, ny, init, truth?, iters, frames:{solver:[…]}}; o: {cmap, range:[lo,hi], current, target} */
function fieldAnim(host, a, o) {
  const ids = sortSolvers(Object.keys(a.frames));
  let cur = ids[0];
  const chips = el('div', { className: 'chips' });
  const grid = el('div', { className: 'fields' + (a.truth ? '' : ' one') }, `<figure><canvas></canvas><figcaption></figcaption></figure>` + (a.truth ? `<figure><canvas></canvas><figcaption>${o.target}</figcaption></figure>` : ''));
  host.append(chips, grid);
  const cvs = grid.querySelectorAll('canvas'), cap = $('figcaption', grid);
  const [lo, hi] = o.range;
  if (a.truth) paintField(cvs[1], a.truth, a.nx, a.ny, lo, hi, o.cmap);
  const iters = [0, ...a.iters];
  const draw = t => {
    const seq = [a.init, ...a.frames[cur]], i = Math.min(seq.length - 2, Math.floor(t)), f = t - i, A = seq[i], B = seq[i + 1];
    paintField(cvs[0], A.map((v, k) => v + (B[k] - v) * f), a.nx, a.ny, lo, hi, o.cmap);
    cap.textContent = `${o.current}, ${name(cur)}`;
  };
  const p = player(host, iters.length, draw, t => `iteration ${Math.round(iters[Math.floor(t)] + (iters[Math.min(iters.length - 1, Math.floor(t) + 1)] - iters[Math.floor(t)]) * (t - Math.floor(t)))}`);
  ids.forEach(id => { const b = el('button', { className: id === cur ? '' : 'dim' }, sample(id) + name(id)); b.onclick = () => { cur = id; [...chips.children].forEach((c, k) => c.classList.toggle('dim', ids[k] !== cur)); p.redraw(); }; chips.append(b); });
}
function profileAnim(host) {
  const P = M.opt.profiles, ids = sortSolvers(Object.keys(P.final));
  const seqs = Object.fromEntries(ids.map(id => [id, [P.initial, ...(P.history[id] || []), P.final[id]]]));
  const n = P.initial.length, W = 360, H = 230, m = { l: 44, r: 12, t: 10, b: 38 };
  const ymax = Math.max(...ids.flatMap(id => seqs[id].flat())) * 1.06;
  const X = i => m.l + i / (n - 1) * (W - m.l - m.r), Y = v => H - m.b - v / ymax * (H - m.t - m.b);
  const path = a => a.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join('');
  let g = '';
  for (const t of ticks([0, ymax], false)) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}" stroke="${RULE}"/><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${fmt(t)}</text>`;
  g += `<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}" stroke="${INK}"/><text x="${m.l}" y="${H - m.b + 15}" text-anchor="middle">wall</text><text x="${W - m.r}" y="${H - m.b + 15}" text-anchor="middle">wall</text>`;
  g += `<text class="lab" x="${(m.l + W - m.r) / 2}" y="${H - 5}" text-anchor="middle">Position across the channel</text><text class="lab" transform="translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">Inflow speed</text>`;
  g += `<path d="${path(P.initial)}" fill="none" stroke="${INK2}" stroke-width="1.4" stroke-dasharray="4 3"/>`;
  g += ids.map(id => `<path class="ser" data-id="${id}" fill="none" stroke="${S[id].color}" stroke-width="2" stroke-dasharray="${scaleDash(S[id].dash, 1.1)}"/>`).join('');
  const box = el('div', { className: 'chart' }, `<svg viewBox="0 0 ${W} ${H}">${g}</svg>`);
  host.append(box);
  const paths = box.querySelectorAll('.ser');
  const steps = Math.max(...ids.map(id => seqs[id].length));
  const draw = t => ids.forEach((id, k) => {
    const s = seqs[id], u = t / (steps - 1) * (s.length - 1), i = Math.min(s.length - 2, Math.floor(u)), f = u - i;
    paths[k].setAttribute('d', path(s[i].map((v, j) => v + (s[i + 1][j] - v) * f)));
  });
  player(host, steps, draw, t => t >= steps - 1 ? 'optimized' : t <= 0 ? 'initial parabola' : 'optimizing', 5);
  host.append(el('div', { className: 'key' }, ids.map(id => `<span>${sample(id).replace('<svg', '<svg style="width:22px;height:10px;vertical-align:middle;margin-right:5px"')}${name(id)}</span>`).join('') + '<span>dashed grey: initial parabola</span>'));
}

// ───────────────────────────────────────────────────────────── views
const VIEWS = {};
VIEWS.forward = { title: 'Forward accuracy', render(b) {
  const T = M.forward.tgv, C = M.forward.cylinder, ref = M.forward.cylinder_ref;
  const K = M.forward.kolmogorov, pc = v => fmt(v * 100, 2) + '%';
  tabs(b, [
    ['Forced turbulence (F2)', h => {
      h.append(lead('Relative ℓ₂ error on forced 2D Kolmogorov flow at t = 1, against a 1024² reference run, by grid size. This is the panel on the poster.'));
      lineChart(h, { series: solverSeries(Object.fromEntries(Object.entries(K).map(([s, v]) => [s, v.filter(p => p[1] !== null)]))), xlog: true, ylog: true, xlabel: 'Grid size N', ylabel: 'Relative ℓ₂ error', xname: 'N' });
      const Ns = [...new Set(Object.values(K).flatMap(v => v.map(p => p[0])))].sort((a, b) => a - b);
      h.append(table(['Solver', ...Ns.map(n => 'N = ' + n)], sortSolvers(Object.keys(K)).map(s => ({ cells: [s, ...Ns.map(n => { const p = K[s].find(q => q[0] === n); return !p ? '–' : p[1] === null ? 'non-finite' : pc(p[1]); })] }))));
      h.append(note('Warp-NS is non-finite at t = 1 on the 256² grid, and on every grid by t = 3. OpenFOAM is not part of this test.'));
      h.append(setup('kolmogorov'));
    }],
    ['Error over time (F2)', h => {
      const KT = M.forward.kolmogorov_time;
      h.append(lead('The same forced-turbulence runs at 64² cells, followed in time: relative ℓ₂ error at t = 1 to 4, against the 1024² reference run.'));
      lineChart(h, { series: solverSeries(Object.fromEntries(Object.entries(KT).map(([s, v]) => [s, v.filter(p => p[1] !== null)]))), ylog: true, xlabel: 'Time t', ylabel: 'Relative ℓ₂ error', xname: 't' });
      h.append(table(['Solver', 't = 1', 't = 2', 't = 3', 't = 4'], sortSolvers(Object.keys(KT)).map(s => ({ cells: [s, ...KT[s].map(p => p[1] === null ? 'non-finite' : pc(p[1]))] }))));
      h.append(note('The error grows by a factor of 1.6 to 2 per time unit on every solver. Exponax and XLB stay lowest and swap places after t = 1. Warp-NS is non-finite from t = 2. OpenFOAM is not part of this test.'));
      h.append(setup('kolmogorov'));
    }],
    ['Exact vortex (F2)', h => {
      h.append(lead('Relative ℓ₂ error against the exact Taylor–Green vortex, by grid size.'));
      lineChart(h, { series: solverSeries(T), xlog: true, ylog: true, xlabel: 'Grid size N', ylabel: 'Relative ℓ₂ error', xname: 'N' });
      const Ns = [...new Set(Object.values(T).flatMap(v => v.map(p => p[0])))].sort((a, b) => a - b);
      h.append(table(['Solver', ...Ns.map(n => 'N = ' + n)], sortSolvers(Object.keys(T)).map(s => ({ cells: [s, ...Ns.map(n => { const p = T[s].find(q => q[0] === n); return p ? fmt(p[1]) : '–'; })] }))));
      h.append(setup('tgv'));
    }],
    ['Cylinder drag (F2)', h => {
      h.append(lead('Drag coefficient of the cylinder benchmark at 10 and 20 cells per diameter, against the reference value.'));
      const rows = sortSolvers(Object.keys(C)).map(s => { const a = C[s]['10'], c = C[s]['20']; return { cells: [s, a ? fmt(a.cd, 4) : '–', a ? pct(a.cd_err_pct) : '–', c ? fmt(c.cd, 4) : '–', c ? pct(c.cd_err_pct) : '–', c ? fmt(c.dp, 4) : '–', c ? fmt(c.cl, 3) : '–'] }; });
      rows.push({ ref: true, cells: ['Reference', '', '', fmt(ref.cd, 5), '', fmt(ref.dp, 4), fmt(ref.cl, 3)] });
      h.append(table(['Solver', 'C<sub>D</sub> at 10', 'error', 'C<sub>D</sub> at 20', 'error', 'Δp at 20', 'C<sub>L</sub> at 20'], rows));
      h.append(note('Channel: Schäfer and Turek (1996), test 2D-1. The drag error is against the reference value C<sub>D</sub> = 5.5795 of Nabh (1998). JAX-CFD and Exponax cannot run the channel with a cylinder.'));
      h.append(setup('cylinder'));
    }],
  ]);
} };
VIEWS.time = { title: 'Cost: forward time and gradient cost', render(b) {
  const items = [];
  for (const p of M.cost.panels) {
    const unit = p.xlabel.toLowerCase();
    items.push([`${p.id} forward time`, h => {
      h.append(lead(`Median wall time of one forward solve of the ${p.title.split(' · ')[1]} problem, by problem size.`));
      lineChart(h, { series: solverSeries(p.fwd), xlog: true, ylog: true, xlabel: p.xlabel, ylabel: 'Seconds', yname: 'time', yfmt: secs });
      h.append(table(['Solver', 'Device', 'Largest size', 'Time there', 'First failure'], sortSolvers(Object.keys(p.fwd)).filter(s => p.fwd[s].length).map(s => {
        const e = last(p.fwd[s]); return { cells: [s, p.gpu[s] ? 'GPU' : 'CPU', fmt(e[0]) + ' ' + unit, secs(e[1]), p.fail[s] ? 'at ' + fmt(p.fail[s]) : '–'] };
      })));
      h.append(setup('cost_' + p.id));
    }]);
    items.push([`${p.id} gradient ÷ forward`, h => {
      h.append(lead('Time of one gradient (vector–Jacobian product) divided by the time of one forward solve.'));
      lineChart(h, { series: solverSeries(p.ratio), xlog: true, xlabel: p.xlabel, ylabel: 'Gradient ÷ forward', yname: 'ratio', hline: { y: 1, label: 'one forward solve' } });
      h.append(table(['Solver', 'Smallest', 'Largest', 'Range'], sortSolvers(Object.keys(p.ratio)).filter(s => p.ratio[s].length).map(s => {
        const v = p.ratio[s].map(q => q[1]); return { cells: [s, fmt(p.ratio[s][0][1]) + '×', fmt(last(p.ratio[s])[1]) + '×', `${fmt(Math.min(...v))}–${fmt(Math.max(...v))}×`] };
      })));
      h.append(setup('cost_' + p.id));
    }]);
  }
  tabs(b, items);
} };
const LOC_PARTS = [['Numerics', '#2a6fb0'], ['Gradient', '#c4423a'], ['Setup', '#d9a53b'], ['IO', '#aab2bd']];
function locBars(host, rows) {
  const max = Math.max(...rows.map(r => r.c.total));
  const w = el('div', { className: 'bars' });
  w.innerHTML = rows.sort((a, b) => b.c.total - a.c.total).map(r => `<div class="row"><span>${r.label}</span><div class="track">${LOC_PARTS.map(([k, col]) =>
    r.c[k] ? `<div class="seg" style="width:${r.c[k] / max * 78}%;background:${col}" title="${k}: ${r.c[k]}"></div>` : '').join('')}<span class="val">${fmt(r.c.total)}</span></div></div>`).join('');
  host.append(w);
}
VIEWS.loc = { title: 'Cost: lines of code per wrapper', render(b) {
  const L = M.cost.loc;
  b.append(lead('Lines of code needed to put each solver behind the shared interface, split by purpose.'));
  b.append(el('div', { className: 'key' }, LOC_PARTS.map(([k, c]) => `<span><span class="sw" style="background:${c}"></span>${k}</span>`).join('')));
  const cols = ['Solver', 'Numerics', 'Gradient', 'Setup', 'I/O', 'Total'], cells = (s, c) => [s, c.Numerics, c.Gradient, c.Setup, c.IO, fmt(c.total)];
  tabs(b, [
    ['Flow solvers', h => { locBars(h, Object.keys(L.flow).map(s => ({ label: name(s), c: L.flow[s] }))); h.append(table(cols, sortSolvers(Object.keys(L.flow)).map(s => ({ cells: cells(s, L.flow[s]) })))); }],
    ['Mesh solvers, S', h => { const k = Object.keys(L.mesh).filter(s => L.mesh[s].S); locBars(h, k.map(s => ({ label: name(s), c: L.mesh[s].S }))); h.append(table(cols, sortSolvers(k).map(s => ({ cells: cells(s, L.mesh[s].S) })))); }],
    ['Mesh solvers, H', h => { const k = Object.keys(L.mesh).filter(s => L.mesh[s].H); locBars(h, k.map(s => ({ label: name(s), c: L.mesh[s].H }))); h.append(table(cols, sortSolvers(k).map(s => ({ cells: cells(s, L.mesh[s].H) })))); }],
  ]);
  b.append(setup('loc'));
} };
const fdBest = c => c.reduce((a, p) => p[1] < a[1] ? p : a);
VIEWS.fd = { title: 'Gradients: checks against exact gradients and finite differences', render(b) {
  const X = M.grad.exact, order = ['F2', 'F3', 'H', 'S'];
  const fdTabs = [...M.grad.fd].sort((p, q) => order.indexOf(p.title.split(' · ')[0]) - order.indexOf(q.title.split(' · ')[0])).map(t => [t.title.split(' · ')[0] + ' · ' + t.title.split(' · ')[1], h => {
    h.append(lead('Relative difference between each solver’s gradient and a central finite difference, by step size ε. The minimum of each curve is the agreement reached.' + (/^[HS] /.test(t.title) ? ' Not shown on the poster.' : '')));
    lineChart(h, { series: solverSeries(Object.fromEntries(Object.entries(t.curves).map(([s, c]) => [s, c.map(p => [p[0], p[1]])]))), xlog: true, ylog: true, xlabel: 'Step size ε', ylabel: 'Error vs finite differences', xname: 'ε', yname: 'error' });
    h.append(table(['Solver', 'Best ε', 'Smallest error', '1 − cosine'], sortSolvers(Object.keys(t.curves)).map(s => { const p = fdBest(t.curves[s]); return { cells: [s, fmt(p[0]), fmt(p[1]), fmt(p[2])] }; })));
    h.append(setup('fd', 'fd_' + t.title.split(' · ')[0]));
  }]);
  tabs(b, [
    ['F2 · Exact gradient', h => {
      h.append(lead('Relative error of each solver’s gradient against the exact gradient of the Taylor–Green vortex on a 32² grid, by viscosity ν.'));
      lineChart(h, { series: solverSeries(Object.fromEntries(Object.entries(X).map(([s, v]) => [s, v.ic]))), xlog: true, ylog: true, xlabel: 'Viscosity ν', ylabel: 'Error vs exact gradient', xname: 'ν', yname: 'error' });
      const at = (v, n) => { const p = (v || []).find(q => q[0] === n); return p ? fmt(p[1], 2) : '–'; };
      h.append(table(['Solver', 'Initial state, ν = 0.01', 'dJ/dν, ν = 0.01'], sortSolvers(Object.keys(X)).map(s => ({ cells: [s, at(X[s].ic, 0.01), at(X[s].nu, 0.01)] }))));
      h.append(note('The chart shows the gradient with respect to the initial state; the table adds the gradient with respect to viscosity. JAX-CFD, INS.jl and PhiFlow share one discretization and agree to four digits: their error is in amplitude only, the discretization error of the forward scheme at this grid, not a wrong gradient.'));
      h.append(setup('exact'));
    }],
    ...fdTabs,
  ]);
} };
VIEWS.rollout = { title: 'Gradients: how long a rollout stays differentiable', render(b) {
  const Rl = M.grad.rollout, ids = sortSolvers(Object.keys(Rl)), Hs = M.grad.horizons, hmax = last(Hs);
  b.append(lead(`One gradient through a 3D flow rollout of 40 to ${fmt(hmax)} steps on a 20³ grid, on one ${M.grad.device_gb} GB GPU. Longest rollout with a finite gradient:`));
  const lo = Math.log10(20), span = Math.log10(hmax) - lo;
  const longest = s => Rl[s].ok.length ? last(Rl[s].ok)[0] : 0;
  const w = el('div', { className: 'bars' });
  w.innerHTML = [...ids].sort((a, c) => longest(c) - longest(a)).map(s => `<div class="row"><span>${name(s)}</span><div class="track"><div class="seg" style="width:${longest(s) ? (Math.log10(longest(s)) - lo) / span * 52 : 0}%;background:${S[s].color}"></div><span class="val">${fmt(longest(s))} steps${Rl[s].fail ? ', then ' + Rl[s].fail[1] : ', all'}</span></div></div>`).join('');
  b.append(w);
  const ser = k => ids.map(s => ({ id: s, pts: Rl[s].ok.map(p => [p[0], p[k]]) }));
  tabs(b, [
    ['Peak memory', h => lineChart(h, { series: ser(1), xlog: true, ylog: true, xlabel: 'Rollout steps', ylabel: 'Peak GPU memory (GB)', yname: 'memory', yfmt: v => fmt(v) + ' GB', hline: { y: M.grad.device_gb, label: `${M.grad.device_gb} GB device limit` } })],
    ['Wall time', h => lineChart(h, { series: ser(2), xlog: true, ylog: true, xlabel: 'Rollout steps', ylabel: 'Seconds per gradient', yname: 'time', yfmt: secs })],
    ['Gradient norm', h => lineChart(h, { series: ser(3), xlog: true, ylog: true, xlabel: 'Rollout steps', ylabel: 'Gradient norm', yname: 'norm' })],
  ]);
  b.append(table(['Solver', 'Longest finite', 'Fails at', 'Reason', 'Memory there', 'Time there'], ids.map(s => { const e = last(Rl[s].ok) || []; return { cells: [s, fmt(e[0]), Rl[s].fail ? fmt(Rl[s].fail[0]) : '–', Rl[s].fail ? Rl[s].fail[1] : 'completes all', e[1] ? fmt(e[1]) + ' GB' : '–', e[2] ? secs(e[2]) : '–'] }; })));
  b.append(note('Wall times after the first rollout length include compilation.'));
  b.append(setup('rollout'));
} };
function dragTable() {
  const Dg = M.opt.F2_drag;
  return table(['Solver', 'Initial C<sub>D</sub>', 'Optimized C<sub>D</sub>', 'Change'], sortSolvers(Object.keys(Dg)).map(s => ({ cells: [s, fmt(Dg[s][0], 4), fmt(Dg[s][1], 4), '−' + fmt(Dg[s][2], 3) + '%'] })));
}
VIEWS.inflow = { title: 'Optimization: inflow profile and drag (F2)', render(b) {
  b.append(lead('The optimizer reshapes the inflow velocity profile, starting from a parabola, to lower the drag on the cylinder. Every solver arrives at the same shape: the flow is steered around the cylinder.'));
  profileAnim(b);
  b.append(h2('Drag coefficient before and after'), dragTable());
  b.append(setup('drag_opt'));
} };
function f3Tabs(host, start = 3) {
  const F = M.opt.F3;
  tabs(host, Object.keys(F).map(k => [k, h => {
    lineChart(h, { series: solverSeries(F[k]), xlog: true, ylog: true, xlabel: 'Gradient evaluations', ylabel: 'Initial-condition error (%)', xname: 'evaluations', yname: 'error', yfmt: v => fmt(v) + '%' });
    h.append(table(['Solver', 'Final error', 'Evaluations'], sortSolvers(Object.keys(F[k])).map(s => ({ cells: [s, fmt(last(F[k][s])[1]) + '%', fmt(last(F[k][s])[0])] }))));
  }]), start);
}
const idx = (a, k = 1) => a.map((v, i) => [i * k, v]);
function hCurves(h) {
  const O = M.opt.H;
  lineChart(h, { series: sortSolvers(Object.keys(O)).map(s => ({ id: s, pts: idx(O[s]) })), ylog: true, xlabel: 'L-BFGS iteration', ylabel: 'Temperature misfit', xname: 'iteration', yname: 'misfit' });
  h.append(table(['Solver', 'Initial misfit', 'Final misfit'], sortSolvers(Object.keys(O)).map(s => ({ cells: [s, fmt(O[s][0]), fmt(last(O[s]))] }))));
}
function hField(h) {
  const a = M.anim.H, lo = Math.min(...a.truth, ...a.init), hi = Math.max(...a.truth);
  fieldAnim(h, a, { cmap: ramp(['#f6e7c1', '#eab95c', '#d9730d', '#c4423a', '#5e1420']), range: [lo, hi], current: 'Recovered conductivity', target: 'True conductivity' });
}
function sCurves(h) {
  const O = M.opt.S;
  lineChart(h, { series: sortSolvers(Object.keys(O)).map(s => ({ id: s, pts: idx(O[s], 5) })), ylog: true, xlabel: 'Adam iteration', ylabel: 'Compliance', xname: 'iteration', yname: 'compliance' });
  h.append(table(['Solver', 'Initial compliance', 'Final compliance'], sortSolvers(Object.keys(O)).map(s => ({ cells: [s, fmt(O[s][0], 4), fmt(last(O[s]), 4)] }))));
}
function sField(h) {
  fieldAnim(h, M.anim.S, { cmap: ramp(['#ffffff', '#e9b3ae', '#c4423a']), range: [0, 1], current: 'Material density from the side' });
}
function f2Curves(h) {
  const O = M.opt.F2;
  lineChart(h, { series: sortSolvers(Object.keys(O)).map(s => ({ id: s, pts: idx(O[s]) })), xlabel: 'Adam iteration', ylabel: 'Drag (% of initial)', xname: 'iteration', yname: 'drag', yfmt: v => fmt(v, 4) + '%' });
  h.append(dragTable());
}
VIEWS.traj = { title: 'Optimization: convergence on each task', render(b) {
  tabs(b, [
    ['H · Conductivity', h => { h.append(lead('Temperature misfit over 1,000 L-BFGS iterations.')); hCurves(h); h.append(h2('Conductivity field during the optimization')); hField(h); h.append(setup('conductivity')); }],
    ['F2 · Drag', h => { h.append(lead('Drag on the cylinder relative to its initial value.')); f2Curves(h); h.append(setup('drag_opt')); }],
    ['F3 · Recovery', h => { h.append(lead('Error of the recovered initial condition against gradient evaluations, for four optimizer variants.')); f3Tabs(h); h.append(setup('recovery')); }],
    ['S · Compliance', h => { h.append(lead('Compliance of the cantilever over the optimization (not shown on the poster).')); sCurves(h); h.append(h2('Material layout during the optimization')); sField(h); h.append(setup('topopt')); }],
  ]);
} };
const solversOn = ids => `<p class="note">Solvers with a result: ${sortSolvers(ids).map(name).join(', ')}.</p>`;
VIEWS['task:H'] = { title: 'H · Conductivity inversion', render(b) {
  b.append(lead('A 2 × 1 plate with 16 × 8 cells. The temperature is fixed at the left edge and heat enters through the right edge. The optimizer changes the conductivity of every cell until the simulated temperature matches the target at every mesh node. L-BFGS, 1,000 iterations.'));
  hField(b); b.append(h2('Temperature misfit')); hCurves(b); b.append(setup('conductivity'));
} };
VIEWS['task:S'] = { title: 'S · Compliance minimization', render(b) {
  b.append(lead('A 2 × 1 × 1 beam of 16 × 2 × 8 hexahedral elements, clamped at the left face and loaded at a lower corner of the right face. The optimizer distributes 50% material to make the beam as stiff as possible. Adam, up to 2,500 iterations.'));
  sField(b); b.append(h2('Compliance')); sCurves(b); b.append(setup('topopt'));
} };
VIEWS['task:F2'] = { title: 'F2 · Drag minimization', render(b) {
  b.append(lead('2D channel flow past a cylinder. The optimizer changes the inflow velocity profile, starting from a parabola, to lower the drag coefficient of the cylinder. Adam.'));
  profileAnim(b); b.append(h2('Drag over the optimization')); f2Curves(b); b.append(setup('drag_opt'));
} };
VIEWS['task:F3'] = { title: 'F3 · Initial condition recovery', render(b) {
  b.append(lead('3D flow on a periodic grid. The optimizer recovers the initial velocity field from the state at the end of the rollout. Four optimizer variants are compared: Adam and L-BFGS, each with and without projection.'));
  f3Tabs(b); b.append(setup('recovery'));
} };

/* What it took to run a solver: the intervention records of the benchmark (interventions.js). */
const IV = window.INTERVENTIONS || { solvers: {}, levels: {} };
const esc = t => String(t).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const linkify = t => esc(t).replace(/https?:\/\/[^\s)]+[^\s).,;]/g, u => `<a href="${u}" target="_blank" rel="noopener">${u.replace(/^https?:\/\//, '')}</a>`);
const badge = l => `<span class="lvl ${l}" title="${esc(IV.levels[l] || '')}">${l}</span>`;
function interventions(id) {
  const f = document.createDocumentFragment(), r = IV.solvers[id];
  if (!r) return f;
  f.append(h2('What it took to run it'));
  f.append(lead(`Everything the wrapper does beyond calling the solver as intended${r.abstraction ? ` (abstraction level: ${r.abstraction.replace('-', ' ')})` : ''}. ` +
    Object.entries(IV.levels).map(([l, t]) => `${badge(l)} ${t}`).join(' · ') + '.'));
  for (const w of r.wrappers) {
    if (r.wrappers.length > 1) f.append(el('h3', { textContent: w.domain }));
    if (!w.interventions.length && !w.deviations.length) f.append(note('No interventions recorded.'));
    for (const i of w.interventions) {
      const why = i.why.map(y => `<dt>${esc(y.setup)}</dt><dd>${esc(y.symptom)}${y.consequences.length ? ` <span class="cons">${y.consequences.map(c => c.replace(/-/g, ' ')).join(', ')}</span>` : ''}</dd>`).join('');
      f.append(el('details', { className: 'setup iv' }, `<summary>${badge(i.level)} ${esc(i.title)}<span class="nec">${esc(i.necessity)}</span></summary>` +
        `<p>${esc(i.what)}</p>${why ? `<h4>Without it</h4><dl>${why}</dl>` : ''}${i.upstream ? `<h4>Upstream</h4><p>${linkify(i.upstream)}</p>` : ''}`));
    }
    for (const d of w.deviations)
      f.append(el('details', { className: 'setup iv' }, `<summary><span class="lvl dev">deviation</span> ${esc(d.title)}</summary>` +
        `<p>${esc(d.what)}</p><h4>Effect${d.setups.length ? ' · ' + d.setups.map(esc).join(', ') : ''}</h4><p>${esc(d.effect)}</p>`));
  }
  f.append(note(`Records from the benchmark's main branch (commit ${IV.commit}, ${IV.date}); they also cover setups that are not on the poster. The poster's results are from the paper's tag.`));
  return f;
}
VIEWS.interventions = { title: 'Interventions per solver', render(b) {
  b.append(lead('What it took to run each solver, beyond calling it as intended. Counts per level; tap a solver for the records. ' +
    Object.entries(IV.levels).map(([l, t]) => `${badge(l)} ${t}`).join(' · ') + '.'));
  const rows = ORDER.filter(id => IV.solvers[id]).map(id => {
    const all = IV.solvers[id].wrappers.flatMap(w => w.interventions), n = l => all.filter(i => i.level === l).length || '';
    return { id, cells: [id, (IV.solvers[id].abstraction || '').replace('-', ' '), n('L0'), n('L1'), n('L2'), n('L3'),
      IV.solvers[id].wrappers.reduce((a, w) => a + w.deviations.length, 0) || ''] };
  });
  b.append(table(['Solver', 'Abstraction', 'L0', 'L1', 'L2', 'L3', 'Deviations'], rows));
  b.append(note(`Records from the benchmark's main branch (commit ${IV.commit}, ${IV.date}). Mesh solvers: structural and thermal wrappers together.`));
} };
function solverCard(id) {
  const s = S[id], m = s.meta || {};
  return { title: s.label, render(b) {
    const rows = [], add = (k, v) => v != null && v !== '' && rows.push(`<dt>${k}</dt><dd>${v}</dd>`);
    const DISC = { FD: 'Finite differences', FV: 'Finite volumes', FE: 'Finite elements', LBM: 'Lattice Boltzmann', Spectral: 'Spectral' };
    const BACK = { jax: 'JAX', pytorch: 'PyTorch', julia: 'Julia', warp: 'NVIDIA Warp', cpp: 'C++', fenics: 'FEniCS', firedrake: 'Firedrake' };
    const GRAD = { autodiff: 'Automatic differentiation', adjoint: 'Adjoint', hybrid: 'Hybrid' };
    b.append(el('div', { className: 'card-head' }, `<img src="${s.logo}" alt=""><div><div class="tagline">${[DISC[m.discretization] || m.discretization, BACK[m.backend] || m.backend, m.uses_gpu ? 'GPU' : 'CPU'].filter(Boolean).join(' · ')}</div><div class="swatch">${sample(id, 60).replace('<svg', '<svg style="width:60px;height:10px;vertical-align:middle;margin-right:6px"')}line on the poster</div></div>`));
    add('Tasks', (m.problems || []).map(p => ({ 'ns-grid': 'F2', 'ns-3d-grid': 'F3', 'structural-mesh': 'S', 'thermal-mesh': 'H' }[p])).join(', '));
    add('Backend', BACK[m.backend] || m.backend); add('Discretization', DISC[m.discretization] || m.discretization); add('Numerics', m.numerics);
    add('Gradient', m.ad_strategy ? GRAD[m.ad_strategy] || m.ad_strategy : 'None (forward only)'); add('Device', m.uses_gpu == null ? '' : m.uses_gpu ? 'GPU' : 'CPU'); add('Precision', m.internal_dtype);
    add('Project', m.doc_url ? `<a href="${m.doc_url}" target="_blank" rel="noopener">${m.doc_url.replace(/^https?:\/\//, '')}</a>` : '');
    b.append(el('dl', {}, rows.join('')));
    // Results by poster column. Where solvers can be ranked on a number, the rank among those with a value is shown.
    const groups = { 'Forward accuracy': [], 'Cost': [], 'Gradients': [], 'Optimization': [] };
    const rank = (v, all, lower = true) => {
      const xs = all.filter(x => x != null && isFinite(x));
      if (v == null || !isFinite(v) || xs.length < 2) return '';
      return `${1 + xs.filter(x => lower ? x < v : x > v).length} of ${xs.length}`;
    };
    const row = (g, k, v, view, rk = '') => groups[g].push({ cells: [view ? `<a href="#" data-view="${view}">${k}</a>` : k, v, rk ? `<span class="rk">${rk}</span>` : ''] });
    const K = M.forward.kolmogorov || {};
    if (K[id]) { const at = s2 => (K[s2].find(v => v[0] === 64) || [])[1]; const q = at(id); row('Forward accuracy', 'Forced turbulence, error at N = 64', q == null ? 'non-finite' : fmt(q * 100, 2) + '%', 'forward@0', rank(q, Object.keys(K).map(at))); }
    const T = M.forward.tgv; if (T[id] && T[id].length) row('Forward accuracy', `Exact vortex, error at N = ${last(T[id])[0]}`, fmt(last(T[id])[1]), 'forward@2', rank(last(T[id])[1], Object.values(T).filter(v => v.length && last(v)[0] === last(T[id])[0]).map(v => last(v)[1])));
    const C = M.forward.cylinder; if (C[id] && C[id]['20']) row('Forward accuracy', 'Cylinder drag error at 20 cells per diameter', pct(C[id]['20'].cd_err_pct), 'forward@3', rank(Math.abs(C[id]['20'].cd_err_pct), Object.values(C).filter(v => v['20']).map(v => Math.abs(v['20'].cd_err_pct))));
    M.cost.panels.forEach((p, i) => {
      const f = p.fwd[id];
      if (f && f.length) { const n = last(f)[0]; row('Cost', `${p.id} forward time at ${fmt(n)} ${p.xlabel.toLowerCase()}`, secs(last(f)[1]), 'time@' + 2 * i, rank(last(f)[1], Object.values(p.fwd).map(v => (v.find(q => q[0] === n) || [])[1]))); }
      const q = p.ratio[id]; if (q && q.length) row('Cost', `${p.id} gradient ÷ forward`, `${fmt(Math.min(...q.map(v => v[1])))}–${fmt(Math.max(...q.map(v => v[1])))}×`, 'time@' + (2 * i + 1));
      if (p.fail[id]) row('Cost', `${p.id} first failure`, 'at ' + fmt(p.fail[id]) + ' ' + p.xlabel.toLowerCase(), 'time@' + 2 * i);
    });
    const L = M.cost.loc; if (L.flow[id]) row('Cost', 'Wrapper lines of code', fmt(L.flow[id].total), 'loc@0');
    if (L.mesh[id]) for (const k of ['S', 'H']) if (L.mesh[id][k]) row('Cost', `Wrapper lines of code, ${k}`, fmt(L.mesh[id][k].total), 'loc@1');
    const X = M.grad.exact || {}; if (X[id]) { const at = s2 => ((X[s2].ic || []).find(v => v[0] === 0.01) || [])[1]; row('Gradients', 'F2 error against the exact gradient, ν = 0.01', fmt(at(id), 2), 'fd@0', rank(at(id), Object.keys(X).map(at))); }
    const fdTab = { F2: 1, F3: 2, H: 3, S: 4 };
    for (const t of M.grad.fd) if (t.curves[id]) { const k = t.title.split(' · ')[0]; row('Gradients', `${k} smallest error against finite differences`, fmt(fdBest(t.curves[id])[1]), 'fd@' + fdTab[k]); }
    const Rl = M.grad.rollout; if (Rl[id]) { const lo = v => v.ok.length ? last(v.ok)[0] : 0; row('Gradients', 'F3 longest differentiable rollout', fmt(lo(Rl[id])) + ' steps' + (Rl[id].fail ? ', then ' + Rl[id].fail[1] : ' (all)'), 'rollout', rank(lo(Rl[id]), Object.values(Rl).map(lo), false)); }
    const O = M.opt;
    if (O.H[id]) row('Optimization', 'H final temperature misfit', fmt(last(O.H[id])), 'task:H', rank(last(O.H[id]), Object.values(O.H).map(last)));
    if (O.S[id]) row('Optimization', 'S final compliance', fmt(last(O.S[id]), 4), 'task:S', rank(last(O.S[id]), Object.values(O.S).map(last)));
    if (O.F2_drag[id]) row('Optimization', 'F2 drag reduction', fmt(O.F2_drag[id][2], 3) + '%', 'inflow', rank(O.F2_drag[id][2], Object.values(O.F2_drag).map(v => v[2]), false));
    for (const k of Object.keys(O.F3)) if (O.F3[k][id]) row('Optimization', `F3 final error, ${k}`, fmt(last(O.F3[k][id])[1]) + '%', 'traj@2', rank(last(O.F3[k][id])[1], Object.values(O.F3[k]).map(v => last(v)[1])));
    const Z = (M.sil || {}).rows || {}; if (Z[id]) { const mean = a2 => a2.reduce((x, y) => x + y, 0) / a2.length; row('Optimization', 'Corrector test error: supervised / stopped / through solver', [Z[id].sup, Z[id].stop, Z[id].sil].map(a2 => fmt(mean(a2) * 100, 2) + '%').join(' / '), 'sil'); }
    let any = false;
    for (const [g, rows2] of Object.entries(groups)) {
      if (!rows2.length) continue;
      any = true;
      b.append(h2(g));
      const t = table(['Measurement', 'Value', 'Rank'], rows2, { noLink: true });
      t.addEventListener('click', e => { const a2 = e.target.closest('[data-view]'); if (a2) { e.preventDefault(); open(a2.dataset.view); } });
      b.append(t);
    }
    if (any) b.append(note('Rank: 1 is best among the solvers with a value for that measurement. Tap a measurement for all solvers.'));
    else b.append(note('No results in the archive for this solver.'));
    b.append(interventions(id));
    const fam = ORDER.filter(o => o !== id && (S[o].meta || {}).problems && (m.problems || []).some(p => S[o].meta.problems.includes(p)));
    if (fam.length) { b.append(h2('Other solvers on the same tasks')); const c = el('div', { className: 'key' }, fam.map(o => `<span data-solver="${o}" style="cursor:pointer">${sample(o).replace('<svg', '<svg style="width:22px;height:10px;vertical-align:middle;margin-right:5px"')}${name(o)}</span>`).join('')); c.addEventListener('click', e => { const t2 = e.target.closest('[data-solver]'); if (t2) open('solver:' + t2.dataset.solver); }); b.append(c); }
  } };
}
VIEWS.sil = { title: 'Training through the solver', render(b) {
  const L = M.sil.rows, ids = sortSolvers(Object.keys(L)), mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const pc = v => fmt(v * 100, 2) + '%', seeds = a => a.map(v => fmt(v * 100, 3)).join(' · ');
  b.append(lead('A small CNN corrects each solver’s 64² run of forced 2D Kolmogorov flow towards the solver’s own 256² run. Three ways to train it: on fixed one-step pairs (supervised), on a 16-interval rollout with the gradient stopped at every solver call, and on the same rollout differentiated through the solver.'));
  tabs(b, [
    ['Test error', h => {
      h.append(lead('Relative test error over 40 intervals, mean of three network seeds. Lower is better.'));
      h.append(table(['Solver', 'Uncorrected', 'Supervised', 'Gradient stopped', 'Through solver'], ids.map(s => ({ cells: [s, pc(L[s].unc), pc(mean(L[s].sup)), pc(mean(L[s].stop)), pc(mean(L[s].sil))] }))));
      h.append(note('Supervised training gives the lowest error on every solver except Exponax. Training through the solver is on average never better than the stopped-gradient rollout. JAX-CFD and INS.jl give the same numbers.'));
    }],
    ['Per seed', h => {
      h.append(lead('Test error in percent for each of the three seeds.'));
      h.append(table(['Solver', 'Supervised', 'Gradient stopped', 'Through solver'], ids.map(s => ({ cells: [s, seeds(L[s].sup), seeds(L[s].stop), seeds(L[s].sil)] }))));
    }],
    ['Cost', h => {
      h.append(lead('Wall time of one training update at a 16-interval rollout. A supervised update takes about 0.02 s, because the solver outputs are computed once in advance.'));
      h.append(table(['Solver', 'Gradient stopped', 'Through solver'], ids.map(s => ({ cells: [s, secs(L[s].s_stop), secs(L[s].s_sil)] }))));
    }],
  ]);
  b.append(note('Corrector: about 2,600 parameters, 256 Adam updates, no curriculum and no tuning per variant, so this is not a fair test of training through the solver. Not run: PICT (updates take 12 times as long as JAX-CFD’s), Warp-NS (diverges on this flow), PhiFlow (its 256² run turns non-finite), OpenFOAM (no gradients). The study is not one of the benchmark suites.'));
} };
const FIG_VIEW = { r_forward: 'forward', r_time: 'time', r_loc: 'loc', r_fd: 'fd', r_rollout: 'rollout', r_inflow: 'inflow', r_trajectories: 'traj' };
VIEWS.index = { title: 'Mosaic poster', render(b) {
  b.className = 'index';
  b.append(lead('A Benchmark Suite for Differentiable Physics Solvers. NeurIPS 2026, Evaluations and Datasets track. Every number on the poster, by figure, task and solver. <a href="../index.html">Paper page</a>. Contact: <a href="https://www.linkedin.com/in/andrin-rehmann-824490127/" target="_blank" rel="noopener">Andrin Rehmann on LinkedIn</a>.'));
  b.append(h2('Figures'));
  for (const k of [...Object.values(FIG_VIEW), 'sil']) b.append(el('button', { textContent: VIEWS[k].title, onclick: () => open(k) }));
  b.append(h2('Tasks'));
  for (const k of ['H', 'S', 'F2', 'F3']) b.append(el('button', { textContent: VIEWS['task:' + k].title, onclick: () => open('task:' + k) }));
  b.append(h2('Solvers'));
  const g = el('div', { className: 'grid' });
  for (const id of ORDER) g.append(el('button', { onclick: () => open('solver:' + id) }, `<span class="sw" style="background:${S[id].color}"></span>${name(id)}`));
  b.append(g);
  b.append(el('button', { textContent: VIEWS.interventions.title, onclick: () => open('interventions') }));
} };

// ───────────────────────────────────────────────────────────── sheet
const sheet = $('#sheet'), sBody = $('#s-body'), sTitle = $('#s-title');
function open(key) {
  const [base, tab] = key.startsWith('solver:') ? [key] : key.split('@');
  const v = base.startsWith('solver:') ? solverCard(base.slice(7)) : VIEWS[base];
  if (!v) return;
  TAB0 = +tab || 0; CUR = base; CURTAB = TAB0;
  sTitle.textContent = v.title;
  sBody.className = ''; sBody.innerHTML = ''; sBody.scrollTop = 0;
  v.render(sBody);
  docsLink();
  sheet.classList.add('open'); sheet.setAttribute('aria-hidden', 'false');
  document.querySelectorAll('.hot').forEach(h => h.classList.toggle('on', h.dataset.view === key));
  $('#hint').classList.add('off');
}
function close() { sheet.classList.remove('open'); sheet.setAttribute('aria-hidden', 'true'); document.querySelectorAll('.hot.on').forEach(h => h.classList.remove('on')); }
$('#s-close').onclick = close;
addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
$('#b-index').onclick = () => open('index');

// ───────────────────────────────────────────────────────────── poster surface
const stage = $('#stage'), poster = $('#poster');
function hot(rect, view, cls = '') {
  const [x, y, w, h] = rect;
  const d = el('div', { className: 'hot ' + cls, style: `left:${x}px;top:${y}px;width:${w}px;height:${h}px` });
  d.dataset.view = view;
  poster.append(d);
}
// One tap target per panel: [x, y, w, h] as fractions of the figure, and the view (and tab) it opens.
const SUB = {
  r_forward: [[0, 0, 1, .321, 'forward@0'], [0, .321, 1, .207, 'forward@1'], [0, .528, 1, .472, 'forward@3']],
  r_time: [[0, 0, .54, .47, 'time@0'], [0, .47, .54, .53, 'time@1'], [.54, 0, .46, .47, 'time@2'], [.54, .47, .46, .53, 'time@3']],
  r_loc: [[0, 0, .44, 1, 'loc@0'], [.44, 0, .56, 1, 'loc@1']],
  r_fd: [[0, 0, .25, 1, 'fd@0'], [.25, 0, .385, 1, 'fd@1'], [.635, 0, .365, 1, 'fd@2']],
  r_rollout: [[0, 0, 1, .335, 'rollout'], [0, .335, .345, .665, 'rollout@0'], [.345, .335, .32, .665, 'rollout@1'], [.665, .335, .335, .665, 'rollout@2']],
  r_trajectories: [[0, 0, .5, .485, 'traj@0'], [.5, 0, .5, .485, 'traj@1'], [0, .485, 1, .515, 'traj@2']],
};
for (const [fig, view] of Object.entries(FIG_VIEW)) {
  const r = R.figs[fig];
  if (!r) continue;
  if (SUB[fig]) for (const [fx, fy, fw, fh, key] of SUB[fig]) hot([r[0] + fx * r[2], r[1] + fy * r[3], fw * r[2], fh * r[3]], key);
  else hot(r, view);
}
if (R.sil) hot(R.sil, 'sil');
['H', 'S', 'F2', 'F3'].forEach((k, i) => hot(R.tasks[i], 'task:' + k));
{ // solvers in the legend strip (geometry of plots/r_legend.py)
  const [fx, fy, fw, fh] = R.footer, k = fw / 1340, ew = (1340 - 14 - 2 * 46 - 2) / 14;
  let x = 1;
  for (const g of ['flow', 'mesh']) { x += 46; for (const id of ORDER.filter(s => S[s].group === g)) { hot([fx + x * k + 2, fy, ew * k - 4, fh], 'solver:' + id, 'sol'); x += ew; } x += 14; }
}
// vector figures over the bitmap, shown once zoomed in far enough for the difference to show
let vectors = false;
function addVectors() {
  vectors = true;
  for (const [fig, [x, y, w, h]] of [...Object.entries(R.figs), ['r_legend', R.footer]])
    poster.insertBefore(el('img', { className: 'vec', src: `fig/${fig}.svg`, alt: '', draggable: false, style: `left:${x}px;top:${y}px;width:${w}px;height:${h}px` }), poster.children[1]);
}
let sc = 1, tx = 0, ty = 0, minS = 0.1;
const wide = () => innerWidth >= 900;
function apply() {
  poster.style.transform = `translate(${tx}px,${ty}px) scale(${sc})`;
  const sharp = sc * (devicePixelRatio || 1) > 3.2;
  if (sharp && !vectors) addVectors();
  poster.classList.toggle('sharp', sharp);
}
function fit() {
  // size of the stage itself: on phones window.innerHeight can be stale or include browser bars at load
  const r = stage.getBoundingClientRect();
  const w = r.width - (wide() && sheet.classList.contains('open') ? 520 : 0), h = r.height;
  if (!w || !h) return;
  sc = Math.min(w / 1400, h / 900) * 0.96; minS = sc * 0.6;
  tx = (w - 1400 * sc) / 2;
  // portrait: the poster is a thin band, so it sits in the upper part, clear of the hint and the buttons
  const free = h - 900 * sc;
  ty = h > w ? Math.min(free / 2, Math.max(64, free * 0.22)) : free / 2;
  apply();
}
function zoomAt(cx, cy, f) {
  const n = clamp(sc * f, minS, 16);
  tx = cx - (cx - tx) * n / sc; ty = cy - (cy - ty) * n / sc; sc = n; apply();
}
function glide(cx, cy, f) {
  if (still) return zoomAt(cx, cy, f);
  const from = sc, to = clamp(sc * f, minS, 16), t0 = performance.now();
  (function step(t) { const u = clamp((t - t0) / 220, 0, 1), e = 1 - (1 - u) ** 3; zoomAt(cx, cy, (from + (to - from) * e) / sc); if (u < 1) requestAnimationFrame(step); })(t0);
}
const pts = new Map();
let tap = null, lastTap = 0, pinch = null;
stage.addEventListener('pointerdown', e => {
  stage.setPointerCapture(e.pointerId);
  pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  moved = true;
  tap = pts.size === 1 ? { x: e.clientX, y: e.clientY, t: performance.now() } : null;
  pinch = null; stage.classList.add('drag');
});
stage.addEventListener('pointermove', e => {
  const p = pts.get(e.pointerId); if (!p) return;
  if (pts.size === 1) { tx += e.clientX - p.x; ty += e.clientY - p.y; p.x = e.clientX; p.y = e.clientY; apply(); }
  else if (pts.size === 2) {
    p.x = e.clientX; p.y = e.clientY;
    const [a, b] = [...pts.values()], d = Math.hypot(a.x - b.x, a.y - b.y), mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
    if (pinch) { tx += mx - pinch.mx; ty += my - pinch.my; zoomAt(mx, my, d / pinch.d); }
    pinch = { d, mx, my };
  }
  if (tap && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) > 8) tap = null;
});
const up = e => {
  pts.delete(e.pointerId); pinch = null;
  if (!pts.size) stage.classList.remove('drag');
  if (tap && e.type === 'pointerup' && performance.now() - tap.t < 450) {
    const target = document.elementFromPoint(e.clientX, e.clientY), h = target && target.closest('.hot');
    if (h) open(h.dataset.view);
    else { const now = performance.now(); if (now - lastTap < 320) glide(e.clientX, e.clientY, 2.2); else if (!wide()) close(); lastTap = now; }
  }
  tap = null;
};
stage.addEventListener('pointerup', up);
stage.addEventListener('pointercancel', up);
stage.addEventListener('wheel', e => { e.preventDefault(); moved = true; zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * (e.ctrlKey ? 0.012 : 0.0018))); }, { passive: false });
for (const ev of ['gesturestart', 'gesturechange']) document.addEventListener(ev, e => e.preventDefault());
$('#b-fit').onclick = () => { moved = false; fit(); };
$('#b-in').onclick = () => glide(innerWidth / 2, innerHeight / 2, 1.6);
$('#b-out').onclick = () => glide(innerWidth / 2, innerHeight / 2, 1 / 1.6);
let moved = false;
new ResizeObserver(() => { if (!moved) fit(); }).observe(stage);
addEventListener('orientationchange', () => { moved = false; setTimeout(fit, 200); });
fit();
setTimeout(() => $('#hint').classList.add('off'), 6000);
if (location.hash.length > 1) open(decodeURIComponent(location.hash.slice(1)));
