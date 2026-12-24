// Puntos dudosos: lo que el detector no tiene claro. Se responde con una tecla y se ajusta sobre la barra de tiempo.
import { html, put, icon, $, $$, clock, clock1, toast, oops, plural, line, unsaved } from '../core.js';
import { ctx, get, post, putJ, videoOpts, waitPoints } from '../ctx.js';
import { player, Timeline, PLAY_KEYS } from '../player.js';

// cada tecla cuenta en el instante en que se pulsa, aunque la anterior aún se esté guardando
const fila = line(); let when = null;
const q = f => { const t = player.t, d = cur(); return fila(async () => { if (!root || !$('.vlay', root) || [start, end, split].includes(f) && cur() !== d) return; when = t; try { return await f(); } finally { when = null; } }); };
let root, L, di, DTL, tl, zoom, undo, busy, only;
const cur = () => L[di], num = (a, b) => a - b;
const zoomWin = d => { const a = d.answer || {}, s = a.start ?? d.start, e = a.end ?? d.end; return [Math.max(0, Math.min(s, d.start, ...(a.splits || [])) - 4), Math.max(e, d.end, ...(a.splits || [])) + 4]; };
const span = d => { const a = d.answer || {}; return [a.start ?? d.start, a.end ?? d.end]; };
// los trozos que quedan de un tramo con los cortes y finales puestos
function pieces(d) {
  const a = d.answer || {}, [s, e] = span(d), ends = [...(a.ends || [])].sort(num), cuts = [s, ...(a.splits || []).filter(x => x > s && x < e).sort(num), e];
  return cuts.slice(0, -1).map((c, i) => [c, ends.find(x => x > c && x < cuts[i + 1]) ?? cuts[i + 1]]);
}
const tag = a => !a ? '' : a.verdict === 'join' ? html`<span class="tag ed">sigue el anterior</span>` : a.verdict === 'no' ? html`<span class="tag no">no es punto</span>` : a.splits?.length ? html`<span class="tag ed">${a.splits.length + 1} puntos</span>` : a.start !== undefined || a.end !== undefined ? html`<span class="tag ed">ajustado</span>` : html`<span class="tag ok">es punto</span>`;

function list() {
  const left = L.filter(d => !d.answer).length, vis = L.map((d, i) => [d, i]).filter(([d, i]) => !only || !d.answer || i === di);
  $('#prog', root).textContent = left ? `Quedan ${left} de ${L.length}` : 'Todos revisados';
  put($('#dlist', root), vis.map(([d, i]) => html`<button class="item" data-i="${i}" aria-current="${i === di}"><span class="no">${d.added ? icon('plus') : d.n}</span><span class="grow"><span class="num">${clock(d.start)}</span> <span class="sub">· ${Math.round(d.end - d.start)} s</span></span>${tag(d.answer)}</button>`));
  $$('[data-i]', root).forEach(b => b.onclick = () => { di = +b.dataset.i; list(); show(true); });
  const box = $('#dlist', root), el = $('[aria-current=true]', box); if (el) { const b = box.getBoundingClientRect(), r = el.getBoundingClientRect(); if (r.top < b.top) box.scrollTop -= b.top - r.top; else if (r.bottom > b.bottom) box.scrollTop += r.bottom - b.bottom; }
}
function bars() {
  const d = cur(); if (!d) return; const a = d.answer || {}, no = a.verdict === 'no';
  if (DTL?.duration) tl.set(0, DTL.duration, () => html`${DTL.points.map(([s, e]) => tl.seg(s, e, 'p', '', 0.08))}${tl.seg(...zoomWin(d), 'now-win', '', 0.7)}`);
  const [z0, z1] = zoomWin(d), others = (DTL?.points || []).filter(([s, e]) => e > z0 && s < z1 && !(e > d.start && s < d.end));
  zoom.set(z0, z1, () => html`${others.map(([s, e]) => zoom.seg(s, e, 'p'))}${pieces(d).map(([s, e]) => zoom.seg(s, e, no ? 'p none' : 'p me', '', 0.4))}${(a.splits || []).map(t => zoom.mark(t, 'cut'))}${(a.ends || []).map(t => zoom.mark(t, 'cut end'))}`);
  zoom.clearGrips(); $('#z0', root).textContent = clock1(z0); $('#z1', root).textContent = clock1(z1);
  if (no) return;
  const [s, e] = span(d), inner = [...(a.splits || []), ...(a.ends || [])];
  zoom.addGrip(s, 's', 'Arrastra: aquí empieza', () => [z0, Math.min(e, ...inner) - 1], t => player.seek(t), t => answer(a => ({ ...a, verdict: 'ok', start: t }), false));
  zoom.addGrip(e, 'e', 'Arrastra: aquí acaba', () => [Math.max(s, ...inner) + 1, z1], t => player.seek(t), t => answer(a => ({ ...a, verdict: 'ok', end: t }), false));
}
function info() {
  const d = cur(), a = d.answer, bits = a ? [a.verdict === 'join' ? 'es la continuación del punto anterior' : a.verdict === 'no' ? 'no es un punto' : 'es un punto', a.start !== undefined && `empieza en ${clock1(a.start)}`, a.end !== undefined && `acaba en ${clock1(a.end)}`, a.splits?.length && `partido en ${a.splits.map(clock1).join(' y ')}`, a.ends?.length && `tiempo muerto desde ${a.ends.map(clock1).join(' y ')}`].filter(Boolean) : [];
  put($('#why', root), html`<h3>${d.added ? 'Punto añadido a mano' : d.maybe ? '¿Falta un punto?' : `Punto ${d.n}`} <span class="muted num" style="font-weight:400">${clock(d.start)} a ${clock(d.end)}</span></h3>${d.why.map(w => html`<p>${w[0].toUpperCase() + w.slice(1)}</p>`)}`);
  put($('#ans', root), a ? html`<b>Tu respuesta:</b> ${bits.join(', ')}` : html`<span class="muted">Sin responder</span>`);
  $('#ok', root).classList.toggle('on', a?.verdict === 'ok'); $('#no', root).classList.toggle('on', a?.verdict === 'no'); $('#jo', root).classList.toggle('on', a?.verdict === 'join'); $('#jo', root).disabled = !!(d.added || d.maybe); $('#clear', root).disabled = !a; $('#undo', root).disabled = !undo.length;
}
function show(go) { const d = cur(); if (!d) return; info(); bars(); if (go) replay(); }
const replay = () => { const d = cur(); if (d) { const [s, e] = span(d); player.range(Math.max(0, Math.min(s, d.start) - (d.blind ? 8 : 1.5)), Math.max(e, d.end) + 1.5); } };
const timeline = async () => { const mine = root; try { const r = await get('/timeline'); if (root === mine && root) { DTL = r; bars(); } } catch { /* la barra se queda como estaba */ } };

// Guarda antes de avanzar: si falla, se ve y la respuesta no se da por buena.
async function send(d, next, advance) {
  if (busy) return false; busy = true; if (root) root.style.cursor = 'progress';
  const prev = d.answer ? { ...d.answer } : null;
  try { await putJ(`/review/${encodeURIComponent(d.key)}`, next); } catch (e) { unsaved(e); return false; } finally { busy = false; if (root) root.style.cursor = ''; }
  if (!root) return true;
  undo.push({ key: d.key, prev }); d.answer = next; ctx.refresh();
  if (advance) { const n = L.findIndex((x, i) => i > di && !x.answer), m = n >= 0 ? n : L.findIndex(x => !x.answer); if (m >= 0) di = m; else if (prev && di < L.length - 1) di++;      // repasando: al siguiente
    else { list(); show(false); timeline(); player.pause(); finish(); return true; } }
  list(); show(advance); timeline(); return true;
}
function answer(fn, advance) {
  const d = cur(); if (!d) return; const a = fn({ ...(d.answer || { verdict: 'ok' }) }); if (!a) return; delete a.orig_end; return send(d, a, advance);
}
const at = () => Math.round((when ?? player.t) * 100) / 100;
// El orden de las teclas no importa: partir después de un «acaba aquí» convierte ese final en el de un punto de
// en medio, y «empieza aquí» después de un corte mueve ese corte (lo de antes queda como tiempo muerto).
const split = () => answer(a => {
  const t = at(), s0 = a.start ?? cur().start;
  if (a.end !== undefined && t >= a.end) { const { end, ...rest } = a; return { ...rest, verdict: 'ok', ends: [...(a.ends || []), end], splits: [...(a.splits || []), t] }; }
  if (t <= s0 + 0.2 || t >= Math.max(a.end ?? cur().end, cur().end)) { toast('Para partirlo, pon el vídeo en medio del tramo', { kind: 'info' }); return null; }
  return { ...a, verdict: 'ok', splits: [...(a.splits || []), t] };
}, false);
const start = () => answer(a => {
  const t = at(), s0 = a.start ?? cur().start, sp = [...(a.splits || [])].sort(num);
  if (a.end !== undefined && t >= a.end) { const { end, ...rest } = a; return { ...rest, verdict: 'ok', ends: [...(a.ends || []), end], splits: [...sp, t] }; }   // un punto nuevo después del final marcado
  const prev = sp.filter(x => x > s0 && x <= t).pop();
  if (prev === undefined) return { ...a, verdict: 'ok', start: t };
  const before = Math.max(s0, ...sp.filter(x => x < prev)), ends = [...(a.ends || [])];
  if (!ends.some(x => x > before && x < prev)) ends.push(prev);        // el punto anterior acababa en el corte
  return { ...a, verdict: 'ok', splits: sp.map(x => x === prev ? t : x), ends };
}, false);
// «Acaba aquí» termina el punto que se está viendo: si hay cortes después, es uno de en medio; si no, el último.
const end = () => answer(a => {
  const t = at(), sp = [...(a.splits || [])].sort(num), next = sp.find(x => x > t);
  if (next === undefined) { if (t <= (a.start ?? cur().start)) { toast('El final tiene que ir después del principio', { kind: 'info' }); return null; } return { ...a, verdict: 'ok', end: t }; }
  const prev = Math.max(a.start ?? cur().start, ...sp.filter(x => x <= t));
  return { ...a, verdict: 'ok', ends: [...(a.ends || []).filter(x => x <= prev || x >= next), t] };
}, false);
async function reload(key) { const r = await get('/doubts'); if (!root) return; const k = key ?? cur()?.key; L = r; const i = L.findIndex(d => d.key === k); di = i >= 0 ? i : Math.min(di, Math.max(0, L.length - 1)); if (!L.length) return finish(); if ($('.vlay', root)) { list(); show(key !== undefined); timeline(); } else layout(); }
async function add() {
  if (busy) return; busy = true; const t = at(); player.pause();
  try { const r = await post('/review/add', { t }), old = L.find(d => d.key === r.key); undo.push({ key: r.key, prev: old?.answer ? { ...old.answer } : null }); busy = false; toast(r.key[0] === '+' ? 'Punto añadido: marca dónde acaba con F' : 'Punto partido en dos'); await reload(r.key); player.seek(t); ctx.refresh(); } catch (e) { oops(e); } finally { busy = false; }
}
async function clear() { const d = cur(); if (!d?.answer || busy) return; if (await send(d, null, false) && d.added) { const u = undo.at(-1); if (u) u.prev = { ...u.prev }; await reload(); } }
async function back() {
  if (busy || !undo.length) return; const u = undo.pop(); busy = true;
  try { await putJ(`/review/${encodeURIComponent(u.key)}`, u.prev); busy = false; toast('Deshecho', { kind: 'info' }); await reload(u.key); ctx.refresh(); } catch (e) { undo.push(u); oops(e); return false; } finally { busy = false; }
}
function finish() {
  player.unmount(); const s = ctx.status;
  put(root, html`<div class="page"><div class="card empty"><span class="ok">${icon('check')}</span><h2>${L.length ? 'No queda ningún punto dudoso' : 'No hay puntos dudosos'}</h2><p>${L.length ? `Has revisado ${plural(L.length, 'punto', 'puntos')}. Ahora di quién ganó cada uno.` : 'El detector lo tiene todo claro. Si falta algún punto, añádelo desde el vídeo completo.'}</p>
    <div class="row wrap"><a class="btn main big" href="#ganador">Ir a ¿Quién ganó?${icon('next')}</a>${L.length ? html`<button class="btn big" id="again">Repasar mis respuestas</button>` : html`<a class="btn big" href="#video">Vídeo completo</a>`}</div></div></div>`);
  $('#again', root)?.addEventListener('click', () => { only = false; layout(); });
}
const move = d => { const vis = L.map((x, i) => i).filter(i => !only || !L[i].answer || i === di), n = vis[vis.indexOf(di) + d]; if (n !== undefined) { di = n; list(); show(true); } };

function layout() {
  const B = (id, ic, text, key, cls = '', title = '') => html`<button class="btn ${cls}" id="${id}" title="${title}"><span class="l">${icon(ic)}${text}</span><kbd>${key}</kbd></button>`;
  put(root, html`<div class="vlay"><div class="vmain"><div id="slot"></div><div class="tl zoom" id="zoom"></div><div class="tlrow num"><span id="z0"></span><span><span class="sw" style="background:var(--now)"></span>Este punto <span class="sw" style="background:var(--point);margin-left:12px"></span>Otros puntos. Arrastra los tiradores para ajustar</span><span id="z1"></span></div><div class="tl mini" id="tl"></div></div>
    <div class="vside"><div class="pad"><div class="vhead"><h1>Puntos dudosos</h1><span class="pill num" id="prog"></span></div><div id="why"></div>
      <div class="acts">${B('ok', 'check', 'Es un punto', 'S', 'tall yes')}${B('no', 'x', 'No es un punto', 'X', 'tall no')}
        ${B('st', 'flag', 'Empieza aquí', 'I')}${B('en', 'stop', 'Acaba aquí', 'F')}${B('sp', 'cut', 'Partir aquí en dos', 'D')}${B('jo', 'back', 'Sigue el anterior', 'J', '', 'El rally no había terminado: se une al punto de antes')}${B('ad', 'plus', 'Empieza otro punto', 'N', '', 'En el saque: si estaba junto con otro los separa; si no se había detectado, lo añade')}</div>
      <p id="ans" class="small"></p><div class="row"><button class="btn sm" id="re" title="Volver a ver (R)">${icon('redo')}Repetir</button><button class="btn sm" id="undo" title="Deshacer (Z)">${icon('undo')}Deshacer</button><button class="btn sm ghost" id="clear">Borrar</button></div>
      <label class="switch small"><input type="checkbox" id="only" ${only ? html`checked` : ''}><i></i>Ver solo los que faltan</label></div><div class="vlist" id="dlist"></div></div></div>`);
  player.mount($('#slot', root), videoOpts({ fps: DTL?.fps }));
  tl = new Timeline($('#tl', root), { onSeek: t => player.seek(t), label: 'Partido entero' }); zoom = new Timeline($('#zoom', root), { onSeek: t => player.seek(t), label: 'El punto que revisas' });
  player.on(t => { tl.cursor(t); zoom.cursor(t); });
  const on = (id, f) => { $('#' + id, root).onclick = () => f === replay ? f() : q(f); };
  on('ok', yes); on('no', nope); on('jo', join); on('sp', split); on('st', start); on('en', end); on('ad', add); on('re', replay); on('undo', back); on('clear', clear);
  $('#only', root).onchange = e => { only = e.target.checked; list(); };
  list(); show(true);
}
const yes = () => answer(a => ({ ...a, verdict: 'ok' }), true), nope = () => answer(a => ({ ...a, verdict: 'no' }), true);
const join = () => cur()?.added || cur()?.maybe ? undefined : answer(() => ({ verdict: 'join' }), true);
export default {
  id: 'dudosos',
  shortcuts: [['S', 'Es un punto (y pasa al siguiente)'], ['X', 'No es un punto (y pasa al siguiente)'], ['J', 'Es la continuación del punto anterior (y pasa al siguiente)'], ['I', 'El punto empieza aquí'], ['F', 'El punto acaba aquí'], ['D', 'Partir en dos puntos aquí'], ['N', 'Aquí empieza otro punto'], ['R', 'Volver a verlo'], ['Z', 'Deshacer lo último'], ['↑ ↓', 'Punto anterior o siguiente'], ...PLAY_KEYS],
  async enter(el, { arg, alive }) {
    if (!ctx.status.has.points) { root = null; put(el, waitPoints('Aún no hay puntos que revisar')); return; }
    const [d, t] = await Promise.all([get('/doubts'), get('/timeline')]); if (!alive()) return;
    root = el; L = d; DTL = t; undo = []; busy = false; only = false;
    di = arg ? L.findIndex(x => x.key === arg) : L.findIndex(x => !x.answer);
    if (!L.length || (di < 0 && !arg)) { di = 0; return finish(); }
    di = Math.max(0, di); layout();
  },
  out() { root = null; },
  onStatus(st, prev) { if (prev && (prev.has.points !== st.has.points || prev.steps.puntos.t !== st.steps.puntos.t || prev.has.proxy !== st.has.proxy || prev.steps.ingest.state !== st.steps.ingest.state)) ctx.reload(); },
  keys(e) {
    if (!root || !$('.vlay', root)) return false; const f = { s: yes, x: nope, j: join, d: split, i: start, f: end, r: replay, n: add, z: back }[e.key.toLowerCase()];
    if (f) { if (!e.repeat) f === replay ? f() : q(f); } else if (e.key === 'ArrowDown') q(() => move(1)); else if (e.key === 'ArrowUp') q(() => move(-1)); else return player.keys(e);
    return true;
  },
};
