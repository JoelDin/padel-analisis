// Pista: calibración. Se arrastran los puntos a su sitio y las líneas se recalculan al momento.
import { html, put, icon, make, $, $$, dialog, toast, oops, plural, WEB } from '../core.js';
import { ctx, get, putJ, run, busy, step, courtLost, BASE } from '../ctx.js';

const LINES = [[[0, 0], [10, 0]], [[0, 20], [10, 20]], [[0, 0], [0, 20]], [[10, 0], [10, 20]], [[0, 3.05], [10, 3.05]], [[0, 16.95], [10, 16.95]], [[5, 3.05], [5, 16.95]], [[0, 10], [10, 10]]];
const NAME = { fondo: 'Fondo', saque: 'Línea de saque', red: 'Red', lejano: 'lejano', cercano: 'cercano', izq: 'izquierda', der: 'derecha', T: 'centro', centro: 'centro', arriba: 'arriba', cristal: 'Cristal' };
const label = n => n.split('_').map(w => w === 'fondo' && n.startsWith('cristal') ? 'del fondo' : NAME[w] || w).join(' ').replace('Línea de saque lejano', 'Línea de saque lejana').replace('Línea de saque cercano', 'Línea de saque cercana');

// mínimos cuadrados por ecuaciones normales
function lsq(A, b) {
  const n = A[0].length, M = Array.from({ length: n }, () => new Array(n + 1).fill(0));
  A.forEach((r, k) => { for (let i = 0; i < n; i++) { for (let j = 0; j < n; j++) M[i][j] += r[i] * r[j]; M[i][n] += r[i] * b[k]; } });
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]]; if (Math.abs(M[c][c]) < 1e-12) return null;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let j = c; j <= n; j++) M[r][j] -= f * M[c][j]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
// homografía por mínimos cuadrados (h33 = 1) de src → dst
function homography(src, dst) {
  const A = [], b = [];
  src.forEach(([x, y], i) => { const [u, v] = dst[i]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u); A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v); });
  const h = lsq(A, b); return h && [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
}
const apply = (H, [x, y]) => { const w = H[2][0] * x + H[2][1] * y + H[2][2]; return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w]; };
const proj = (P, [X, Y, Z]) => { const w = P[2][0] * X + P[2][1] * Y + P[2][2] * Z + P[2][3];
  return [1000 * (P[0][0] * X + P[0][1] * Y + P[0][2] * Z + P[0][3]) / w, 1000 * (P[1][0] * X + P[1][1] * Y + P[1][2] * Z + P[1][3]) / w]; };

let cv, c2, loupe, lc, PW, PH, bg, CP, HP, WALLS, cal, saved, sel, V, undo, drag, pan, pts, root, off, ready = false, okImg = false;
const round = v => Math.round(v * 10) / 10;
const snap = () => JSON.stringify(cal);
const changed = () => ready && snap() !== saved;

// cámara completa (3x4) por mínimos cuadrados con P[2][3] = 1, en píxeles/1000 para que esté bien condicionado
function cameraP(names) {
  const W3 = n => CP[n] ? [CP[n][0], CP[n][1], 0] : HP[n], A = [], b = [];
  for (const n of names) { const [X, Y, Z] = W3(n), u = cal[n][0] / 1000, v = cal[n][1] / 1000;
    A.push([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z]); b.push(u); A.push([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z]); b.push(v); }
  const p = lsq(A, b); return p && [[p[0], p[1], p[2], p[3]], [p[4], p[5], p[6], p[7]], [p[8], p[9], p[10], 1]];
}
function clampView() { V.s = Math.min(12, Math.max(1, V.s)); V.x = Math.min(PW - PW / V.s, Math.max(0, V.x)); V.y = Math.min(PH - PH / V.s, Math.max(0, V.y)); }
// fondo, líneas, paredes y puntos en el contexto c con zoom s y origen (x0, y0) en píxeles de la imagen
function scene(c, s, x0, y0, w, h) {
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, w, h); c.imageSmoothingEnabled = s < 2;
  c.setTransform(s, 0, 0, s, -x0 * s, -y0 * s); if (okImg) c.drawImage(bg, 0, 0, PW, PH);
  const lw = Math.max(0.5, 2 / s) * (s > 2 ? 0.75 : 1), all = Object.keys(cal), names = all.filter(n => CP[n]), high = all.filter(n => HP[n]);
  if (high.length >= 2 && all.length >= 6) { const P = cameraP(all);
    if (P) { c.strokeStyle = 'rgba(80,190,255,.9)'; c.lineWidth = lw;
      for (const w3 of WALLS) { c.beginPath(); w3.forEach((a, i) => { if (!i) { c.moveTo(...proj(P, a)); return; } const b = w3[i - 1]; for (let t = 0.05; t <= 1.0001; t += 0.05) c.lineTo(...proj(P, [0, 1, 2].map(j => b[j] + (a[j] - b[j]) * t))); }); c.stroke(); } } }
  let msg = null;
  if (names.length >= 4) { const H = homography(names.map(n => CP[n]), names.map(n => cal[n]));      // metros → imagen
    if (H) { c.strokeStyle = 'rgba(255,82,86,.95)'; c.lineWidth = lw;
      for (const [a, b] of LINES) { c.beginPath(); for (let t = 0; t <= 1.0001; t += 0.025) { const p = apply(H, [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]); t ? c.lineTo(...p) : c.moveTo(...p); } c.stroke(); }
      const err = names.map(n => { const p = apply(H, CP[n]); return [Math.hypot(p[0] - cal[n][0], p[1] - cal[n][1]), n]; }).sort((a, b) => b[0] - a[0]);
      msg = { n: names.length, max: err[0][0], worst: err[0][1] }; } }
  const rad = Math.max(1.5, 6 / s);
  for (const n of all) { const [x, y] = cal[n]; c.beginPath(); c.arc(x, y, n === sel ? rad * 1.5 : rad, 0, 7);
    c.strokeStyle = n === sel ? '#ff5fd6' : HP[n] ? '#50beff' : '#dcea3d'; c.lineWidth = Math.max(0.4, (n === sel ? 2.4 : 1.8) / s); c.stroke();
    c.beginPath(); c.arc(x, y, Math.max(0.4, 1.2 / s), 0, 7); c.fillStyle = c.strokeStyle; c.fill(); }
  c.setTransform(1, 0, 0, 1, 0, 0); return msg;
}
function draw() {
  if (!ready) return;
  clampView(); const m = scene(c2, V.s, V.x, V.y, PW, PH), n = Object.keys(cal).filter(k => CP[k]).length;
  put($('#calmsg', root), m ? html`<span class="${m.max > 12 ? 'warn' : 'ok'}">${icon(m.max > 12 ? 'alert' : 'check')}</span> ${m.max > 12 ? html`Desajuste de ${m.max.toFixed(0)} píxeles: mira «${label(m.worst)}».` : `Las líneas encajan (desajuste máximo de ${m.max.toFixed(1).replace('.', ',')} píxeles).`}` : n < 4 ? html`<b>${n ? `Faltan ${plural(4 - n, 'punto', 'puntos')} del suelo` : 'Coloca al menos 4 puntos del suelo'}</b> para dibujar las líneas.` : 'Estos puntos no bastan: elige otros que no estén en la misma línea.');
  $('#zfit', root).disabled = V.s <= 1; $('#zval', root).textContent = `×${V.s.toFixed(1).replace('.', ',')}`; $('#undo', root).disabled = !undo.length; $('#del', root).disabled = !sel || !cal[sel];
  $('#save', root).disabled = n < 4 || busy(); $('#dirty', root).textContent = busy() ? 'Espera a que acabe el análisis para guardar' : changed() ? 'Hay cambios sin guardar' : '';
}
function list() {
  const it = n => html`<button type="button" class="pt ${cal[n] ? 'set' : ''}" data-n="${n}" aria-pressed="${n === sel}">${label(n)}${cal[n] ? icon('check') : html`<span class="small nw">sin poner</span>`}</button>`;
  put($('#pts', root), html`<p class="lbl" style="padding:4px 9px">Suelo (amarillo): mínimo 4</p>${Object.keys(CP).map(it)}<p class="lbl" style="padding:12px 9px 4px">En alto (azul): opcional</p>${Object.keys(HP).map(it)}`);
  $$('.pt', root).forEach(e => e.onclick = () => { sel = e.dataset.n; list(); draw(); });
  $('.pt[aria-pressed=true]', root)?.scrollIntoView({ block: 'nearest' });
  const free = sel && !cal[sel]; $('#hint', root).textContent = free ? `Haz clic en la imagen donde esté: ${label(sel).toLowerCase()}` : matchMedia('(pointer: coarse)').matches ? 'Arrastra cada punto. Pellizca para acercar.' : 'Arrastra cada punto a su sitio. Rueda para acercar, botón derecho para moverte.';
}
const keep = () => { undo.push(snap()); if (undo.length > 100) undo.shift(); };
const toImg = e => { const r = cv.getBoundingClientRect(); return [V.x + (e.clientX - r.left) / r.width * PW / V.s, V.y + (e.clientY - r.top) / r.height * PH / V.s]; };
function lens(e, p) {
  const S = 220, Z = Math.max(6, V.s * 2.5); loupe.style.display = 'block';
  // con el dedo, encima (si no, lo tapa la mano); con el ratón, al lado
  const touch = e.pointerType === 'touch';
  loupe.style.left = (touch ? Math.min(innerWidth - S - 8, Math.max(8, e.clientX - S / 2)) : e.clientX + 24 + S > innerWidth ? e.clientX - S - 24 : e.clientX + 24) + 'px';
  loupe.style.top = Math.max(4, Math.min(innerHeight - S - 4, touch ? e.clientY - S - 50 : e.clientY - S / 2)) + 'px';
  scene(lc, Z, p[0] - S / Z / 2, p[1] - S / Z / 2, S, S);
  lc.strokeStyle = 'rgba(255,255,255,.8)'; lc.lineWidth = 1; lc.beginPath();
  for (const [a, b, c, d] of [[.5, 0, .5, .47], [.5, .53, .5, 1], [0, .5, .47, .5], [.53, .5, 1, .5]]) { lc.moveTo(a * S, b * S); lc.lineTo(c * S, d * S); } lc.stroke();
}
const unlens = () => { loupe.style.display = 'none'; };
function zoomAt(p, f) { const ns = Math.min(12, Math.max(1, V.s * f)); V.x = p[0] - (p[0] - V.x) * V.s / ns; V.y = p[1] - (p[1] - V.y) * V.s / ns; V.s = ns; draw(); }

function events() {
  cv.addEventListener('wheel', e => { e.preventDefault(); if (!ready) return; zoomAt(toImg(e), e.deltaY < 0 ? 1.25 : 0.8); lens(e, toImg(e)); }, { passive: false });
  cv.addEventListener('contextmenu', e => e.preventDefault());
  cv.addEventListener('pointerleave', () => { if (!drag) unlens(); });
  cv.addEventListener('pointerdown', e => {
    if (!ready) return; e.preventDefault(); cv.setPointerCapture(e.pointerId); pts.set(e.pointerId, e);
    if (pts.size === 2) {                       // dos dedos: acercar y mover
      if (drag) { cal = JSON.parse(undo.pop()); list(); } drag = null; unlens();
      const [a, b] = [...pts.values()]; pan = { two: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), s: V.s, at: toImg({ clientX: (a.clientX + b.clientX) / 2, clientY: (a.clientY + b.clientY) / 2 }) }; draw(); return;
    }
    if (e.button) { pan = { cx: e.clientX, cy: e.clientY, x: V.x, y: V.y }; unlens(); return; }
    const p = toImg(e), k = V.s * cv.getBoundingClientRect().width / PW; let best = null, bd = e.pointerType === 'touch' ? 28 : 13;
    for (const [n, q] of Object.entries(cal)) { const d = Math.hypot(q[0] - p[0], q[1] - p[1]) * k; if (d < bd) { bd = d; best = n; } }
    if (best) { keep(); drag = { n: best, dx: cal[best][0] - p[0], dy: cal[best][1] - p[1] }; sel = best; list(); draw(); }
    else if (sel && !cal[sel]) { keep(); cal[sel] = p.map(round); drag = { n: sel, dx: 0, dy: 0 }; list(); draw(); lens(e, p); }
    else if (V.s > 1) pan = { cx: e.clientX, cy: e.clientY, x: V.x, y: V.y };
  });
  cv.addEventListener('pointermove', e => {
    if (!ready) return; if (pts.has(e.pointerId)) pts.set(e.pointerId, e);
    if (pan?.two && pts.size === 2) { const [a, b] = [...pts.values()], r = cv.getBoundingClientRect(), mx = (a.clientX + b.clientX) / 2, my = (a.clientY + b.clientY) / 2;
      V.s = Math.min(12, Math.max(1, pan.s * Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) / pan.two)); V.x = pan.at[0] - (mx - r.left) / r.width * PW / V.s; V.y = pan.at[1] - (my - r.top) / r.height * PH / V.s; draw(); return; }
    if (pan && !pan.two) { const r = cv.getBoundingClientRect(); V.x = pan.x - (e.clientX - pan.cx) / r.width * PW / V.s; V.y = pan.y - (e.clientY - pan.cy) / r.height * PH / V.s; draw(); return; }
    const p = toImg(e);
    if (drag) { const q = [round(Math.min(PW + 40, Math.max(-40, p[0] + drag.dx))), round(Math.min(PH + 40, Math.max(-40, p[1] + drag.dy)))]; cal[drag.n] = q; draw(); lens(e, q); return; }
    if (e.pointerType !== 'touch') lens(e, p);
  });
  const up = e => { pts.delete(e.pointerId); if (drag) { if (undo.at(-1) === snap()) undo.pop(); drag = null; draw(); } if (!pts.size || pan?.two) pan = null; if (e.pointerType === 'touch') unlens(); };
  cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  const mid = () => [V.x + PW / V.s / 2, V.y + PH / V.s / 2];
  $('#zin', root).onclick = () => zoomAt(mid(), 1.5); $('#zout', root).onclick = () => zoomAt(mid(), 1 / 1.5);
  $('#zfit', root).onclick = () => { V = { s: 1, x: 0, y: 0 }; draw(); }; $('#undo', root).onclick = back; $('#del', root).onclick = del; $('#save', root).onclick = save;
}
const back = () => { if (undo.length) { cal = JSON.parse(undo.pop()); list(); draw(); } };
const del = () => { if (sel && cal[sel]) { keep(); delete cal[sel]; list(); draw(); } };
async function save() {
  const b = $('#save', root), sent = snap(), same = !changed(); b.disabled = true; let r;
  try { r = await putJ('/court', { points: cal }); } catch (e) { oops(e); draw(); return false; }
  saved = sent; draw(); ctx.refresh();
  if (r.resumed) { toast('Calibración guardada: el análisis sigue solo', { action: 'Verlo', onAction: () => ctx.go('resumen') }); return true; }
  if (!ctx.status.has.players || !ctx.status.has.points || same && !r.players_stale) { toast('Calibración guardada'); return true; }
  if (WEB) { toast('Calibración guardada. Para volver a detectar los puntos con ella hace falta el programa del ordenador', { ms: 6000 }); return true; }
  const far = r.players_stale;
  const go = await dialog({ title: 'Calibración guardada', body: html`<p>${far ? 'La pista ha cambiado bastante, así que hay que volver a localizar a los jugadores y los puntos. Puede tardar horas.' : 'Conviene volver a detectar los puntos con la pista bien colocada. Tarda unos minutos.'} Tus respuestas se conservan.</p>`, actions: [{ label: 'Ahora no' }, { label: far ? 'Volver a analizar' : 'Volver a detectar los puntos', value: true, kind: 'main' }] });
  if (go && await run(far ? ['jugadores', 'puntos', 'identidad'] : ['puntos', 'identidad'], true)) ctx.go('resumen');
  return true;
}
export default {
  id: 'pista',
  shortcuts: [['Rueda', 'Acercar o alejar'], ['Botón derecho', 'Arrastrar para moverte por la imagen'], ['← ↑ ↓ →', 'Mover el punto elegido un píxel'], ['Supr', 'Quitar el punto elegido'], ['Z', 'Deshacer'], ['0', 'Ver la imagen entera']],
  async enter(el, { alive }) {
    root = null; ready = okImg = false; V = { s: 1, x: 0, y: 0 }; undo = []; drag = pan = null; pts = new Map(); sel = null; cal = {}; saved = '{}';
    if (!ctx.status.has.background && !ctx.status.has.proxy) { put(el, html`<div class="page"><div class="card empty">${icon('court')}<h2>Aún no hay imagen de la pista</h2><p>Sale del vídeo en el primer paso del análisis. ${busy() ? 'Ya está en marcha.' : ''}</p><a class="btn main" href="#resumen">Ver el análisis</a></div></div>`); return; }
    const r = await get('/court'); if (!alive()) return;
    root = el; [PW, PH] = r.size; CP = r.court_points; HP = r.height_points; WALLS = r.walls; cal = Object.fromEntries(Object.entries(r.court?.points || {}).filter(([n]) => CP[n] || HP[n])); saved = snap();
    const auto = /^automática/.test(step('pista')?.msg || '');
    put(el, html`<div class="calib"><div class="vmain"><div class="vhead"><h1>Pista</h1><span class="muted ell" id="hint"></span></div>
      ${!r.court ? html`<div class="note warn">${icon('alert')}<div class="grow"><b>${courtLost() ? 'No he podido encontrar la pista solo' : 'Todavía no he buscado la pista'}</b>${courtLost() ? '' : 'Se coloca sola durante el análisis. Si prefieres hacerlo tú: '}${courtLost() ? 'E' : 'e'}lige un punto de la lista y haz clic en la imagen donde esté. Con 4 bien repartidos ya se dibujan las líneas.</div></div>` : auto ? html`<div class="note">${icon('info')}<div class="grow"><b>La he colocado automáticamente</b>Si las líneas rojas caen encima de las de verdad, pulsa «Está bien». Si no, arrastra los puntos.</div></div>` : ''}
      <div class="cvbox"><canvas id="cv"></canvas><div class="zoomer"><button class="btn icon sm" id="zout" title="Alejar" aria-label="Alejar">${icon('minus')}</button><button class="btn sm num" id="zfit" title="Ver la imagen entera"><span id="zval"></span></button><button class="btn icon sm" id="zin" title="Acercar" aria-label="Acercar">${icon('plus')}</button></div></div></div>
      <div class="vside"><div class="pad"><p id="calmsg"></p><div class="row"><button class="btn sm grow" id="undo">${icon('undo')}Deshacer</button><button class="btn sm grow" id="del">${icon('x')}Quitar punto</button></div>${r.court?.height_auto ? html`<p class="small muted">Los puntos azules los he calculado yo: ajústalos solo si las líneas azules no caen en la red y los cristales.</p>` : ''}</div>
      <div class="vlist" style="padding:6px" id="pts"></div><div class="pad" style="border-top:1px solid var(--line)"><button class="btn main" id="save">${icon('check')}${auto ? 'Está bien, guardar' : 'Guardar la pista'}</button><span class="small muted" id="dirty" aria-live="polite"></span></div></div></div>`);
    loupe = make(html`<canvas id="loupe" width="220" height="220"></canvas>`); el.append(loupe); lc = loupe.getContext('2d'); cv = $('#cv', el); c2 = cv.getContext('2d'); cv.width = PW; cv.height = PH;
    // el lienzo ocupa todo el hueco sin deformarse
    const box = $('.cvbox', el), fit = () => { const w = box.clientWidth, tall = getComputedStyle(el.firstElementChild).display === 'block', k = Math.min(w / PW, (tall ? 1e9 : box.clientHeight) / PH); cv.style.width = PW * k + 'px'; cv.style.height = PH * k + 'px'; };
    off = new ResizeObserver(fit); off.observe(box); fit();
    ready = true; events(); if (!r.court) sel = Object.keys(CP)[0]; list(); draw();
    bg = new Image();
    bg.onload = () => { if (alive()) { okImg = true; draw(); } };
    bg.onerror = () => { if (alive()) toast('No se puede cargar la imagen de la pista', { kind: 'bad' }); };
    bg.src = `${BASE}/background.jpg`;
  },
  dirty: changed,
  async leave() {
    if (!changed()) return true;
    const r = await dialog({ title: 'La pista tiene cambios sin guardar', body: html`<p>Si sales ahora se pierden.</p>`, actions: [{ label: 'Salir sin guardar', value: 'no', kind: 'danger' }, { label: 'Seguir aquí' }, { label: 'Guardar', value: 'si', kind: 'main' }] });
    if (r === 'si') return save(); if (r === 'no') { saved = snap(); return true; } return false;
  },
  out() { off?.disconnect(); off = null; ready = false; loupe?.remove(); },
  onStatus(st, prev) { if (!root) { if (st.has.background && !prev?.has.background) ctx.reload(); return; } draw(); },
  keys(e) {
    if (!ready) return false; const k = e.key.toLowerCase(), d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d && sel && cal[sel]) { keep(); const m = (e.shiftKey ? 5 : 1) / Math.max(1, V.s / 2); cal[sel] = [round(cal[sel][0] + d[0] * m), round(cal[sel][1] + d[1] * m)]; draw(); }
    else if (k === 'z') back(); else if (k === 'delete' || k === 'backspace') del(); else if (k === '0') $('#zfit', root).click(); else return false;
    return true;
  },
};
