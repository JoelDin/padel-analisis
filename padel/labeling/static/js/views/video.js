// Vídeo completo: el partido entero con su línea de tiempo, saltando los descansos si se quiere, y las marcas de los sets.
import { html, put, icon, make, $, $$, clock, toast, oops, remember } from '../core.js';
import { ctx, get, post, putJ, videoOpts, noVideo } from '../ctx.js';
import { player, Timeline } from '../player.js';

let root, T, tl, skip, cur, gone, busyMark;
const P = () => T?.points || [];
const setOf = t => (T.set_times || []).findIndex(([a, b]) => (a !== null || b !== null) && t >= (a ?? 0) && t <= (b ?? Infinity));

function draw() {
  if (T?.duration) {
    const D = T.duration;
    tl.set(0, D, () => html`${T.parts.slice(1).map(p => tl.mark(p.start, 'part'))}${T.set_times.map(([a, b], i) => a === null && b === null ? '' : tl.seg(a ?? b - 1, b ?? D, 'set', `Set ${i + 1}`, 0.6))}${P().map(([a, b]) => tl.seg(a, b, 'p', '', 0.1))}`);
  }
  put($('#sets', root), Array.from({ length: T.n_sets }, (_, i) => { const s = T.set_times[i] || [null, null];
    const c = (k, name) => html`<div class="row" style="gap:6px"><button class="btn sm grow" data-m="${i}${k}" title="Marcar aquí">${name}${s[k] === null ? html`<span class="muted">sin marcar</span>` : ''}</button>${s[k] !== null ? html`<button class="btn sm ghost num tmb" data-g="${s[k]}" title="Ir a ese momento">${clock(s[k])}</button><button class="btn sm ghost icon" data-x="${i}${k}" title="Borrar la marca" aria-label="Borrar la marca">${icon('x')}</button>` : ''}</div>`;
    return html`<div class="stack tight" style="gap:6px"><b>Set ${i + 1}</b>${c(0, 'Empieza aquí')}${c(1, 'Acaba aquí')}</div>`; }));
  $$('[data-m]', root).forEach(b => b.onclick = () => mark(+b.dataset.m[0], +b.dataset.m[1], Math.round(player.t * 10) / 10));
  $$('[data-x]', root).forEach(b => b.onclick = () => mark(+b.dataset.x[0], +b.dataset.x[1], null));
  $$('[data-g]', root).forEach(b => b.onclick = () => player.seek(+b.dataset.g));
  put($('#plist', root), P().length ? P().map(([a, b], i) => html`<button class="item" data-p="${i}"><span class="no">${i + 1}</span><span class="grow num">${clock(a)}</span><span class="sub">${Math.round(b - a)} s</span></button>`) : html`<p class="muted" style="padding:14px">Los puntos aparecerán aquí cuando acabe el análisis.</p>`);
  $$('[data-p]', root).forEach(b => b.onclick = () => { player.seek(P()[+b.dataset.p][0] - 0.8); if (player.paused) player.toggle(); });
  cur = -2; tick(player.t);
}
async function mark(set, edge, t) {
  if (busyMark || (t !== null && noVideo())) return; busyMark = true;
  const old = T.set_times[set]?.[edge] ?? null;
  try {
    T.set_times = (await putJ('/set_time', { set: set + 1, edge: edge ? 'end' : 'start', t })).set_times;
    const r = await get('/timeline'); if (!root) return; T = r; draw(); ctx.refresh();        // los puntos de fuera de los sets dejan de contar
    toast(t === null ? 'Marca borrada' : `El set ${set + 1} ${edge ? 'acaba' : 'empieza'} en ${clock(t)}`, { action: 'Deshacer', onAction: () => mark(set, edge, old) });
  } catch (e) { oops(e); } finally { busyMark = false; }
}
function tick(t) {
  if (!T || !root) return; tl.cursor(t);
  const i = P().findLastIndex(([a, b]) => t >= a - 1 && t <= b + 1), n = i >= 0 ? i : null;
  // saltar los descansos: al salir de un punto, al siguiente (solo mientras corre el vídeo)
  if (skip && !player.paused && i < 0 && P().length) { const nx = P().find(([a]) => a > t); if (nx && nx[0] - t > 2.5) { player.seek(nx[0] - 0.8); return; } if (!nx && t > P().at(-1)[1] + 1 && gone !== t) { gone = t; player.pause(); return; } }
  if (n === cur) return; cur = n;
  $$('[data-p]', root).forEach(b => { const on = +b.dataset.p === n; b.setAttribute('aria-current', on); if (on) { const L = $('#plist', root), r = b.getBoundingClientRect(), q = L.getBoundingClientRect(); if (r.top < q.top || r.bottom > q.bottom) L.scrollTop += r.top - q.top - q.height / 3; } });
  const s = T.set_times.length ? setOf(t) : -1; $('#where', root).textContent = n === null ? (P().length ? 'Entre puntos' : '') : `Punto ${n + 1} de ${P().length}${s >= 0 ? `, set ${s + 1}` : ''}`;
}
const near = d => { const t = player.t, S = P().map(p => p[0]), x = d > 0 ? S.find(a => a > t + 1) : S.findLast(a => a < t - 2); if (x !== undefined) player.seek(x - 0.8); };
async function add() {
  if (noVideo()) return; const t = Math.round(player.t * 100) / 100; player.pause();
  try { const r = await post('/review/add', { t }); T = await get('/timeline'); if (!root) return; draw(); ctx.refresh(); toast(r.key[0] === '+' ? 'Punto añadido: dura 10 s hasta que lo ajustes' : 'Había un punto aquí: lo he partido en dos', { action: 'Ajustarlo', onAction: () => ctx.go('dudosos', r.key) }); } catch (e) { oops(e); }
}
const setSkip = v => { skip = v; remember.set('saltar', v ? '1' : '0'); const b = $('#skip'); if (b) { b.classList.toggle('on', v); b.setAttribute('aria-pressed', v); } };

export default {
  id: 'video',
  shortcuts: [['Espacio', 'Pausar o seguir'], ['← →', 'Cinco segundos atrás o adelante'], ['Mayús ← →', 'Un minuto atrás o adelante'], ['+ −', 'Más rápido o más lento'], [', .', 'Punto anterior o siguiente'], ['S', 'Saltar los descansos'], ['N', 'Añadir un punto que empieza aquí']],
  async enter(el, { arg, alive }) {
    const r = await get('/timeline'); if (!alive()) return; T = r; root = el; busyMark = false; gone = null; skip = remember.get('saltar', '1') === '1';
    put(el, html`<div class="vlay"><div class="vmain"><div id="slot"></div><div class="tl" id="tl"></div>
      <div class="tlrow"><span id="where" class="num"></span><span><span class="sw" style="background:var(--point)"></span>Puntos <span class="sw" style="background:var(--court);margin-left:12px"></span>Sets</span></div></div>
      <div class="vside"><div class="pad"><div class="vhead"><h1>Vídeo completo</h1></div><p class="small muted">Marca dónde empieza y acaba cada set: lo de fuera, calentamiento y descansos, deja de contar como punto.</p><div id="sets" class="stack" style="gap:12px"></div>
        <button class="btn" id="add">${icon('plus')}<span class="grow" style="text-align:left">Falta un punto: empieza aquí</span><kbd>N</kbd></button></div><div class="vlist" id="plist"></div></div></div>`);
    const extra = make(html`<span class="x"><button class="btn icon sm" id="pv" title="Punto anterior ( , )" aria-label="Punto anterior">${icon('prevp')}</button><button class="btn icon sm" id="nx" title="Punto siguiente ( . )" aria-label="Punto siguiente">${icon('nextp')}</button><button class="btn sm" id="skip" title="Al acabar un punto, pasar al siguiente (S)">Saltar descansos</button></span>`);
    player.mount($('#slot', el), videoOpts({ extra, fps: T.fps })); tl = new Timeline($('#tl', el), { onSeek: t => player.seek(t) });
    $('#pv').onclick = () => near(-1); $('#nx').onclick = () => near(1); $('#skip').onclick = () => setSkip(!skip); setSkip(skip); $('#add', el).onclick = add;
    player.on(tick); draw();
    if (arg && !isNaN(+arg)) { player.seek(+arg); player.toggle(); }
  },
  out() { root = null; },
  onStatus(st, prev) { if (root && prev && (prev.has.proxy !== st.has.proxy || prev.steps.ingest.state !== st.steps.ingest.state || prev.steps.puntos.t !== st.steps.puntos.t)) ctx.reload(); },
  keys(e) {
    const k = e.key.toLowerCase();
    if (e.key === ',' || e.key === '.') near(e.key === '.' ? 1 : -1); else if (k === 's') setSkip(!skip); else if (k === 'n') { if (!e.repeat) add(); }
    else return player.keys(e, { step: 5, big: 60 });
    return true;
  },
};
