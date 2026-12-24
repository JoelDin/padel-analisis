// ¿Quién ganó?: el final de cada punto y una tecla. El marcador se recalcula por detrás sin pisar lo que se responde.
import { html, put, icon, $, $$, clock, toast, oops, ask, liveBoard, parseScore, remember, plural, line, unsaved } from '../core.js';
import { ctx, get, post, putJ, videoOpts, waitPoints, teamName } from '../ctx.js';
import { player, Timeline, PLAY_KEYS } from '../player.js';

const SURE = 0.9;
const STATUS = { sobra: 'No cuenta: el juego ya había acabado', falso: 'Quizá no es un punto. Si lo es, di quién ganó', cierre: 'Antes se dio el juego por acabado' };
const HOW = { winner: 'winner', error: 'error', smash: 'smash', no_forzado: 'error', forzado: 'error', doble_falta: 'doble falta' };
let root, G, gi, DTL, tl, zoom, undo, busy, edits, loading, stale, timer, only, whole, auto;
const q = line();
const pt = () => G.points[gi], answered = p => !!p.answer?.winner;
const both = t => teamName(t, G.teams);
// ¿La respuesta está guardada con la clave de este punto? Si no, viene de tus etiquetas o de un punto que se movió.
const own = p => !!p.answer && !p.answer.src && p.answer.start !== undefined && Number(p.answer.start).toFixed(2) === p.key;
// por debajo de la mitad no es el modelo quien lo propone: es lo que encaja con el marcador
const conf = p => !(p.confidence >= 0.5) ? '' : ` ${Math.round(p.confidence * 100)} %`;

// la pista vista desde la cámara: quién está cerca, quién al fondo y quién saca
function mini(p) {
  const near = p.a_near ? 'A' : 'B', far = near === 'A' ? 'B' : 'A', y = p.serve_near ? 75 : 9;
  return html`<svg class="minicourt" viewBox="0 0 46 84" role="img" aria-label="Al fondo, ${both(far)}. Cerca de la cámara, ${both(near)}"><rect x="1" y="1" width="44" height="82" rx="2" fill="#17498a"/>
    <g fill="none" stroke="#fff" stroke-opacity=".55"><rect x="4" y="4" width="38" height="76"/><path d="M4 16H42M4 68H42M23 16V68"/></g><path d="M2 42H44" stroke="#fff" stroke-width="2"/>
    <g>${[[far, 29, 14], [far, 29, 32], [near, 55, 14], [near, 55, 32]].map(([t, cy, cx]) => html`<circle cx="${cx}" cy="${cy}" r="5.5" fill="${t === 'A' ? '#4f9df0' : '#ee7a35'}" stroke="#07222f"/>`)}</g><circle cx="23" cy="${y}" r="3.6" fill="#dcea3d"/></svg>`;
}
function bars() {
  if (DTL?.duration || G.points.length) { const D = DTL?.duration || G.points.at(-1).end + 10; tl.set(0, D, () => G.points.map((p, i) => tl.seg(p.start, p.end, 'p ' + (p.answer?.winner || 'none'), '', i === gi ? 0.5 : 0.1))); }
  const p = pt(); if (!p) return; const z0 = Math.max(0, p.start - 4), z1 = p.end + 4;
  zoom.set(z0, z1, () => G.points.filter(q => q.end > z0 && q.start < z1).map(q => zoom.seg(q.start, q.end, q === p ? `p me ${q.answer?.winner || ''}` : `p ${q.answer?.winner || ''}`)));
}
function show(go) {
  const p = pt(); if (!p) return finishEmpty();
  const a = p.answer || {}, near = p.a_near ? 'A' : 'B', left = G.points.filter(q => !answered(q)).length, done = G.points.length - left;
  put($('#prog', root), `${done} de ${G.points.length}`); $('#bar', root).style.width = 100 * done / G.points.length + '%';
  put($('#board', root), html`<div class="row" style="align-items:stretch">${mini(p)}<div class="grow stack tight" style="gap:5px"><div class="row between small"><b>Punto ${gi + 1}</b><span class="muted num">${clock(p.start)}, ${Math.round(p.end - p.start)} s</span></div>${liveBoard(G.teams, p.before, p.server)}</div></div>
    ${STATUS[p.status] ? html`<p class="small warn">${icon('alert')} ${STATUS[p.status]}</p>` : ''}${a.src === 'etiquetas' ? html`<p class="small muted">Respuesta tomada de tu etiquetado a mano.</p>` : ''}`);
  ['A', 'B'].forEach(t => { const b = $('#g' + t, root); put(b, html`<span><b>${both(t)}</b><span class="small">${t === near ? 'cerca de la cámara' : 'al fondo'}</span></span><kbd>${t}</kbd>`); b.setAttribute('aria-pressed', a.winner === t); });
  const prop = p.winner && !a.winner, g = $('#gok', root); g.hidden = !prop; if (prop) put(g, html`<span class="l grow ell">¿${both(p.winner)}? ${conf(p) ? html`<span class="muted">${conf(p)}</span>` : html`<span class="muted">según el marcador</span>`}</span><kbd>Intro</kbd>`);
  const names = [...G.teams.A, ...G.teams.B];
  put($('#by', root), names.map((n, i) => html`<button class="btn ${i > 1 ? 'B' : ''} ${a.by === n ? 'on' : ''}" data-by="${i}" aria-pressed="${a.by === n}"><span class="ell">${n}</span><kbd>${i + 1}</kbd></button>`));
  $$('[data-by]', root).forEach(b => b.onclick = () => q(() => set({ by: names[+b.dataset.by] }, false)));
  $$('[data-how]', root).forEach(b => { const on = HOW[a.end_type] === HOW[b.dataset.how]; b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); });
  $('#clear', root).disabled = !p.answer; $('#undo', root).disabled = !undo.length;
  list(); bars(); if (go) whole ? playAll() : playEnd();
}
function list() {
  const sure = G.points.filter(q => !answered(q) && q.winner && (q.confidence ?? 0) >= SURE), b = $('#bulk', root); b.hidden = sure.length < 2; b.textContent = `Aceptar las ${sure.length} propuestas casi seguras`;
  const o = $('#orph', root); o.hidden = !G.orphans?.length; if (G.orphans?.length) put(o, html`${plural(G.orphans.length, 'respuesta', 'respuestas')} ${G.orphans.length === 1 ? 'es de un punto que ya no existe' : 'son de puntos que ya no existen'} (${G.orphans.slice(0, 5).map((x, i) => html`${i ? ', ' : ''}<button class="link" data-o="${x.start}">${clock(x.start)}</button>`)}${G.orphans.length > 5 ? '…' : ''}). Si alguno faltaba, añádelo con <kbd>N</kbd>.`);
  $$('[data-o]', o).forEach(x => x.onclick = () => player.seek(+x.dataset.o - 1));
  let game = '';
  put($('#list', root), G.points.map((p, i) => [p, i]).filter(([p, i]) => !only || !answered(p) || i === gi).map(([p, i]) => { const a = p.answer || {}, s = parseScore(p.before), k = s && `Set ${s.sets.length + 1}, ${s.games.join('-')}`, h = k !== game ? html`<div class="small muted" style="padding:7px 14px 3px;font-weight:600">${game = k}</div>` : '';
    return html`${h}<button class="item" data-i="${i}" aria-current="${i === gi}"><span class="no">${i + 1}</span><span class="num" style="min-width:52px">${s ? s.points.join('-') : p.before}</span><span class="grow ell">${a.winner ? html`<span class="tag ${a.winner}">${both(a.winner)}</span>` : p.winner ? html`<span class="muted">¿${both(p.winner)}?</span>` : html`<span class="muted">sin responder</span>`}${a.by ? html` <span class="sub">${a.by}${a.end_type ? ', ' + (HOW[a.end_type] || a.end_type) : ''}</span>` : ''}</span>${STATUS[p.status] ? html`<span class="warn" title="${STATUS[p.status]}">${icon('alert')}</span>` : ''}</button>`; }));
  $$('[data-i]', root).forEach(b => b.onclick = () => { gi = +b.dataset.i; show(true); });
  const box = $('#list', root), el = $('[aria-current=true]', box); if (el) { const b = box.getBoundingClientRect(), r = el.getBoundingClientRect(); if (r.top < b.top + 30) box.scrollTop -= b.top + 30 - r.top; else if (r.bottom > b.bottom) box.scrollTop += r.bottom - b.bottom; }
}
const playEnd = () => { const p = pt(); if (p) player.range(Math.max(p.start - 0.5, p.end - 4.5), p.end + 1.2); };
const playAll = () => { const p = pt(); if (p) player.range(p.start - 1, p.end + 1.2); };

// Recalcula el marcador. Si mientras tanto se ha respondido algo, lo recibido ya es viejo: se tira y se vuelve a pedir.
async function recalc() {
  clearTimeout(timer); if (loading) { stale = true; return; }
  const mine = root, seen = edits; loading = true; $('#calc', root).hidden = false; let r = null;
  try { r = await get('/winners'); } catch (e) { if (root === mine && root) { toast(`El marcador no se ha podido actualizar: ${e.message}`, { kind: 'bad' }); } }
  loading = false; if (!root || root !== mine) return;
  if (stale || seen !== edits || busy) { stale = false; timer = setTimeout(recalc, 300); return; }
  $('#calc', root).hidden = true; if (r) accept(r);
}
// Pone lo recalculado sin moverse del punto en el que se está
function accept(r) {
  const k = pt()?.key, t = pt()?.start ?? 0; G = r; let i = G.points.findIndex(p => p.key === k); if (i < 0) i = G.points.findIndex(p => p.end > t); gi = Math.max(0, i); show(false); ctx.refresh();
}
const later = () => { edits++; clearTimeout(timer); timer = setTimeout(recalc, 700); };
const save = (key, body) => putJ(`/winner/${encodeURIComponent(key)}`, body);

async function set(fields, advance) {
  const p = pt(); if (!root || !p || busy) return;
  // si la respuesta no estaba guardada con esta clave, se copia entera antes de cambiarla
  const mine = own(p), base = mine || !p.answer ? {} : { winner: p.answer.winner, by: p.answer.by, end_type: p.answer.end_type }, prev = mine ? { ...p.answer } : null;
  // quién y cómo ya dicen de quién es el punto: winner de Ana, para su pareja; error de Ana, para la otra
  const full = { ...(mine ? p.answer : base), ...fields };
  // (y si se corrige el quién o el cómo, el ganador que salió de ahí se corrige con ellos)
  const says = a => { if (!a?.by || !a.end_type) return null; const t = G.teams.A.includes(a.by) ? 'A' : 'B'; return ['winner', 'smash'].includes(a.end_type) ? t : t === 'A' ? 'B' : 'A'; };
  if (!fields.winner && says(full) && (!full.winner || full.winner === says(p.answer))) fields = { ...fields, winner: says(full) };
  busy = true; if (root) root.style.cursor = 'progress';
  try { await save(p.key, { ...base, ...fields, end: p.end }); }
  catch (e) { unsaved(e); return false; }           // no se avanza: la respuesta no está guardada
  finally { busy = false; if (root) root.style.cursor = ''; }
  if (!root) return;
  undo.push({ kind: 'win', key: p.key, prev, shown: p.answer ? { ...p.answer } : null }); if (undo.length > 300) undo.shift();
  p.answer = { ...(mine ? p.answer : base), ...fields, start: +p.key, end: p.end };
  const all = G.points.every(answered);
  if (advance && all && fields.winner) { show(false); later(); player.pause(); if (!prev?.winner) { celebrate(); return false; } }      // las teclas que esperaban ya no son de ningún punto
  else if (advance) { let n = G.points.findIndex((q, i) => i > gi && !answered(q)); if (n < 0) n = G.points.findIndex(q => !answered(q)); if (auto) gi = n >= 0 ? n : Math.min(gi + 1, G.points.length - 1); }
  show(advance && auto && !all); later();
}
async function back() {
  if (busy || !undo.length) return; const u = undo.pop(); busy = true;
  try {
    if (u.kind === 'win') { await save(u.key, u.prev ? { winner: u.prev.winner ?? null, by: u.prev.by ?? null, end_type: u.prev.end_type ?? null, end: u.prev.end ?? null } : null);
      if (!root) return; const i = G.points.findIndex(p => p.key === u.key); if (i >= 0) { G.points[i].answer = u.shown; gi = i; } busy = false; show(true); later(); }
    else if (u.kind === 'many') { for (const k of u.keys) await save(k, null); if (!root) return; G.points.forEach(p => { if (u.keys.includes(p.key)) p.answer = null; }); busy = false; show(false); later(); }
    else { await putJ(`/review/${encodeURIComponent(u.key)}`, u.prev); if (!root) return; busy = false; later(); }
    toast('Deshecho', { kind: 'info' });
  } catch (e) { undo.push(u); oops(e); return false; } finally { busy = false; }
}
async function clear() {
  const p = pt(); if (!p?.answer || busy) return;
  if (p.answer.src === 'etiquetas') return toast('Esta respuesta viene de tu etiquetado a mano: cámbiala con A o B', { kind: 'info' });
  busy = true; const key = own(p) ? p.key : Number(p.answer.start).toFixed(2), prev = { ...p.answer };
  try { await save(key, null); } catch (e) { unsaved(e); return false; } finally { busy = false; }
  if (!root) return; undo.push({ kind: 'win', key: p.key, prev, shown: prev }); p.answer = null; show(false); later();
}
async function bulk() {
  const L = G.points.filter(q => !answered(q) && q.winner && (q.confidence ?? 0) >= SURE);
  if (busy || !L.length || !await ask(`¿Dar por buenas ${L.length} propuestas?`, 'Son las que la aplicación ve con más de un 90 % de seguridad. Luego puedes cambiar cualquiera, o deshacerlo todo.', 'Aceptarlas')) return;
  busy = true; const keys = [];
  try { for (const q of L) { await save(q.key, { winner: q.winner, end: q.end }); keys.push(q.key); q.answer = { winner: q.winner, start: +q.key, end: q.end }; } toast(`${L.length} propuestas aceptadas`); }
  catch (e) { oops(new Error(`Se han guardado ${keys.length} de ${L.length}. ${e.message}`)); } finally { busy = false; }
  if (keys.length) undo.push({ kind: 'many', keys }); if (!root) return; const n = G.points.findIndex(q => !answered(q)); if (n >= 0) gi = n; show(false); later();
}
async function add(t = player.t) {
  if (busy) return; busy = true; player.pause();
  try {
    const before = await get('/doubts'), r = await post('/review/add', { t }), w = await get('/winners'); if (!root) return;
    undo.push({ kind: 'add', key: r.key, prev: before.find(d => d.key === r.key)?.answer ?? null });
    G = w; gi = Math.max(0, G.points.findIndex(p => p.start >= t - 0.05)); edits++; busy = false; show(true); ctx.refresh(); get('/timeline').then(x => { DTL = x; if (root) bars(); }).catch(() => {});
    toast(r.key[0] === '+' ? 'Punto añadido: dura 10 s hasta que lo ajustes' : 'Había dos puntos juntos: los he separado', { action: 'Ajustarlo', onAction: () => ctx.go('dudosos', r.key) });
  } catch (e) { oops(e); } finally { busy = false; }
}
const move = d => { const vis = G.points.map((p, i) => i).filter(i => !only || !answered(G.points[i]) || i === gi), n = vis[vis.indexOf(gi) + d]; if (n !== undefined) { gi = n; show(true); } };
async function celebrate() { if (await ask('Has respondido todos los puntos', 'Ya se puede montar el vídeo con el marcador y ver las estadísticas completas.', 'Ir a Resultados', { no: 'Repasar' })) ctx.go('resultados'); }
function finishEmpty() { player.unmount(); put(root, html`<div class="page"><div class="card empty">${icon('info')}<h2>No hay puntos</h2><p>Puede que los tiempos de los sets dejen todo fuera. Revísalos en Partido, o añade puntos desde el vídeo completo.</p><div class="row"><a class="btn main" href="#partido">Ver los sets</a><a class="btn" href="#video">Vídeo completo</a></div></div></div>`); root = null; }

export default {
  id: 'ganador',
  shortcuts: [['A B', 'Quién ganó el punto (y pasa al siguiente)'], ['Intro', 'Aceptar la propuesta, o pasar al siguiente'], ['1 2 3 4', 'Quién lo terminó'], ['W', 'Winner (con quién, ya dice de quién es el punto)'], ['E', 'Error'], ['S', 'Smash'], ['D', 'Doble falta'], ['Z', 'Deshacer la última respuesta'], ['R', 'Ver otra vez el final'], ['T', 'Ver el punto entero'], ['N', 'Aquí empieza otro punto'], ['↑ ↓', 'Punto anterior o siguiente'], ...PLAY_KEYS],
  async enter(el, { alive }) {
    root = null; if (!ctx.status.has.points) { put(el, waitPoints('Aún no hay puntos')); return; }
    put(el, html`<div class="empty" style="height:100%;align-content:center">${icon('wait', 'spin')}<p>Calculando el marcador…</p></div>`);
    const [w, t] = await Promise.all([get('/winners'), get('/timeline').catch(() => null)]); if (!alive()) return;
    G = w; DTL = t; root = el; undo = []; edits = 0; busy = loading = stale = false; clearTimeout(timer); only = false; whole = remember.get('entero', '0') === '1'; auto = remember.get('avanzar', '1') === '1';
    gi = Math.max(0, G.points.findIndex(p => !answered(p)));
    put(el, html`<div class="vlay"><div class="vmain"><div id="slot"></div><div class="tl zoom" id="zoom"></div><div class="tl mini" id="tl"></div>
      <div class="tlrow"><span><span class="sw" style="background:var(--A)"></span>${both('A')} <span class="sw" style="background:var(--B);margin-left:12px"></span>${both('B')} <span class="sw" style="background:var(--line2);margin-left:12px"></span>Sin responder</span>
        <span class="row wrap" style="gap:4px 16px"><label class="switch"><input type="checkbox" id="whole" ${whole ? html`checked` : ''}><i></i>Ver el punto entero</label><label class="switch"><input type="checkbox" id="auto" ${auto ? html`checked` : ''}><i></i>Pasar solo al siguiente</label></span></div></div>
      <div class="vside"><div class="pad"><div class="vhead"><h1>¿Quién ganó?</h1><span id="calc" class="muted" title="Actualizando el marcador" hidden>${icon('wait', 'spin')}</span><span class="pill num" id="prog"></span></div><div class="meter live" style="height:4px"><i id="bar"></i></div>
        <div id="board" class="stack tight"></div><div class="teams"><button class="team" id="gA"></button><button class="team B" id="gB"></button></div><button class="btn sm" id="gok" title="Aceptar la propuesta" hidden></button>
        <div class="stack tight" style="gap:6px"><span class="small muted">Quién lo terminó y cómo (opcional)</span><div class="who4" id="by"></div><div class="how4">${[['winner', 'Winner', 'W'], ['error', 'Error', 'E'], ['smash', 'Smash', 'S'], ['doble_falta', 'D. falta', 'D']].map(([v, l, k]) => html`<button class="btn" data-how="${v}" ${v === 'doble_falta' ? html`title="Doble falta"` : ''}><span class="ell">${l}</span><kbd>${k}</kbd></button>`)}</div></div>
        <div class="row" style="gap:6px"><button class="btn sm icon" id="re" title="Ver otra vez (R)" aria-label="Ver otra vez">${icon('redo')}</button><button class="btn sm" id="undo" title="Deshacer (Z)">${icon('undo')}Deshacer</button><button class="btn sm ghost" id="clear">Borrar</button><button class="btn sm ghost" id="add" title="En el saque: si había dos puntos juntos los separa; si faltaba uno, lo añade (N)">${icon('plus')}Otro punto</button></div>
        <button class="btn sm" id="bulk" hidden></button><p class="small muted" id="orph" hidden></p><label class="switch small"><input type="checkbox" id="only"><i></i>Ver solo los que faltan</label></div><div class="vlist" id="list"></div></div></div>`);
    player.mount($('#slot', el), videoOpts({ fps: G.fps })); tl = new Timeline($('#tl', el), { onSeek: t => player.seek(t), label: 'Partido entero' }); zoom = new Timeline($('#zoom', el), { onSeek: t => player.seek(t), label: 'Este punto' });
    player.on(t => { tl.cursor(t); zoom.cursor(t); });
    const on = (id, f) => { $('#' + id, el).onclick = () => id === 're' ? f() : q(f); };
    on('gA', () => set({ winner: 'A' }, true)); on('gB', () => set({ winner: 'B' }, true)); on('gok', accept1); on('re', () => playEnd()); on('undo', back); on('clear', clear); on('add', add); on('bulk', bulk);
    $$('[data-how]', el).forEach(b => b.onclick = () => q(() => set({ end_type: b.dataset.how }, false)));
    $('#only', el).onchange = e => { only = e.target.checked; list(); }; $('#whole', el).onchange = e => { whole = e.target.checked; remember.set('entero', whole ? '1' : '0'); }; $('#auto', el).onchange = e => { auto = e.target.checked; remember.set('avanzar', auto ? '1' : '0'); };
    show(true);
  },
  out() { root = null; clearTimeout(timer); if (edits) ctx.refresh(); },
  onStatus(st, prev) { if (!prev) return; if (prev.has.points !== st.has.points || prev.steps.puntos.t !== st.steps.puntos.t || prev.steps.bola_puntos.t !== st.steps.bola_puntos.t && !st.running || prev.has.proxy !== st.has.proxy || prev.steps.ingest.state !== st.steps.ingest.state) ctx.reload(); },
  keys(e) {
    if (!root) return false; const k = e.key.toLowerCase(), names = [...G.teams.A, ...G.teams.B];
    const f = { a: () => set({ winner: 'A' }, true), b: () => set({ winner: 'B' }, true), enter: accept1, r: playEnd, t: playAll, n: add, z: back, w: () => set({ end_type: 'winner' }, false), e: () => set({ end_type: 'error' }, false), s: () => set({ end_type: 'smash' }, false), d: () => set({ end_type: 'doble_falta' }, false) }[k];
    if (f) { if (!e.repeat) f === playEnd || f === playAll ? f() : q(f); } else if ('1234'.includes(k) && k.length === 1) { if (!e.repeat && names[+k - 1]) q(() => set({ by: names[+k - 1] }, false)); } else if (e.key === 'ArrowDown') q(() => move(1)); else if (e.key === 'ArrowUp') q(() => move(-1)); else return player.keys(e);
    return true;
  },
};
const accept1 = () => { const p = pt(); if (p && answered(p)) return move(1); if (p?.winner) return set({ winner: p.winner }, true); };
