// Página de un partido: barra lateral, navegación entre pantallas y el sondeo del estado.
import { html, put, icon, $, $$, poll, toast, oops, askText, typing, toggleTheme, theme, shortcuts, lasts, ApiError, ROOT, WEB } from './core.js';
import { ctx, get, post, MID, step, courtLost, named, liveStep, busy } from './ctx.js';
import { player } from './player.js';
import resumen from './views/resumen.js';
import pista from './views/pista.js';
import partido from './views/partido.js';
import video from './views/video.js';
import dudosos from './views/dudosos.js';
import ganador from './views/ganador.js';
import resultados from './views/resultados.js';
import avanzado from './views/avanzado.js';

const VIEWS = { resumen, ...(!WEB && { pista }), partido, video, dudosos, ganador, resultados, avanzado };
const NAV = [['resumen', 'list', 'Resumen'], ['pista', 'court', 'Pista'], ['partido', 'users', 'Partido'], ['video', 'film', 'Vídeo completo'], ['dudosos', 'help', 'Puntos dudosos'],
  ['ganador', 'trophy', '¿Quién ganó?'], ['resultados', 'chart', 'Resultados'], null, ['avanzado', 'gear', 'Avanzado']].filter(n => !(WEB && n?.[0] === 'pista'));      // la pista se marca antes de analizar: en la web ya no hace falta
const OLD = { estado: 'resumen', analisis: 'resumen', bola: 'avanzado' };     // direcciones de la versión anterior
let now = null, turn = 0, moving = false;

// ── barra lateral ──
put($('#side'), html`<a class="home-link" href="${ROOT}/" title="Todos los partidos">${icon('back')}<span>Todos los partidos</span></a>
  <div class="ttl"><h1 id="title"></h1><button class="btn ghost icon sm" id="ren" title="Cambiar el título" aria-label="Cambiar el título">${icon('edit')}</button></div>
  <nav aria-label="Pasos del partido">${NAV.map(n => n ? html`<a href="#${n[0]}" data-t="${n[0]}">${icon(n[1])}<span>${n[2]}</span><span class="st"></span></a>` : html`<hr>`)}</nav>
  <div class="foot"><a class="run" id="run" href="#resumen" hidden></a><div class="row" style="gap:2px"><button class="btn ghost sm" id="keys" title="Atajos de teclado (tecla ?)">${icon('keys')}Atajos</button><span class="grow"></span><button class="btn ghost icon sm" id="th"></button></div></div>`);
const th = () => { put($('#th'), icon(theme() === 'dark' ? 'sun' : 'moon')); const l = theme() === 'dark' ? 'Tema claro' : 'Tema oscuro'; $('#th').title = l; $('#th').setAttribute('aria-label', l); };
$('#th').onclick = () => { toggleTheme(); th(); }; th();
$('#keys').onclick = () => help();
$('#ren').onclick = async () => { const t = await askText('Cambiar el título', 'Título del partido', ctx.status?.title || MID); if (t) try { await post('/title', { title: t }); toast('Título cambiado'); ctx.refresh(); } catch (e) { oops(e); } };

// hecho / pendiente / cuántos quedan, para cada pantalla
function badge(k) {
  const st = ctx.status; if (!st) return {};
  const done = { icon: 'check', label: 'hecho' }, pts = st.has.points;
  if (k === 'resumen') return Object.values(st.steps).some(s => s.state === 'error') ? { icon: 'alert', cls: 'bad', label: 'ha fallado algo' } : {};
  if (k === 'pista') { const s = step('pista'); return !st.has.court ? (courtLost() ? { dot: 1, label: 'pendiente' } : { wait: !st.has.background }) : /^automática/.test(s?.msg || '') ? { dot: 1, label: 'por revisar' } : done; }
  if (k === 'partido') return named() ? done : { dot: 1, label: 'pendiente' };
  if (k === 'dudosos') return !pts ? { wait: 1 } : st.doubts ? { n: st.doubts } : done;
  if (k === 'ganador') return !pts ? { wait: 1 } : st.points > st.answered ? { n: st.points - st.answered } : done;
  if (k === 'resultados') return ctx.results?.ready ? ctx.results.stale ? { dot: 1, label: 'sin actualizar' } : done : { wait: !pts };
  return {};
}
let sideKey = '';
function side() {
  const st = ctx.status, bs = NAV.filter(Boolean).map(n => [n[0], badge(n[0])]), key = JSON.stringify(bs);
  $('#title').textContent = st?.title || ''; $('#title').title = st?.title || '';
  if (key !== sideKey) { sideKey = key; bs.forEach(([k, b]) => { const a = $(`[data-t=${k}]`); a.classList.toggle('wait', !!b.wait);
    put($('.st', a), b.n ? html`<span class="badge">${b.n}<span class="sr"> por responder</span></span>` : b.dot ? html`<span class="dot" title="${b.label}"></span><span class="sr">${b.label}</span>` : b.icon ? html`${icon(b.icon, b.cls || '')}<span class="sr">${b.label}</span>` : ''); }); }
  const live = busy() && liveStep(), r = $('#run'); r.hidden = !live;
  if (live) { const s = live[1], p = s.pct;
    put(r, html`<div class="row between"><b>${st.queued ? 'En cola' : 'Analizando'}</b><span class="num">${p !== null ? Math.floor(p) + ' %' : ''}</span></div><div class="muted ell">${s.label}</div>${st.queued ? '' : html`<div class="meter live ${p === null ? 'unknown' : ''}"><i style="width:${p ?? 30}%"></i></div>`}${s.eta ? html`<div class="muted" style="margin-top:4px">Quedan unos ${lasts(s.eta)}</div>` : ''}`); }
  const pct = live && live[1].pct !== null && !st.queued ? `(${Math.floor(live[1].pct)} %) ` : '';
  document.title = `${pct}${st?.title || 'Partido de pádel'}`;
}

// ── navegación ──
async function show() {
  if (moving || failed || !ctx.status) return;      // aún no se ha leído el partido, o ya no existe
  let [k, ...rest] = location.hash.slice(1).split('/'); k = OLD[k] || k; if (!VIEWS[k]) k = 'resumen';
  const arg = rest.length ? decodeURIComponent(rest.join('/')) : null, v = VIEWS[k];
  if (now === v && !arg) return;
  if (now && now !== v && now.leave) {          // puede pedir confirmación (cambios sin guardar)
    moving = true; const ok = await now.leave().catch(e => { oops(e); return false; }); moving = false;
    if (ok === false) { history.replaceState(null, '', '#' + now.id); return; }
    if (location.hash.slice(1).split('/')[0] !== k && !(OLD[location.hash.slice(1)] === k)) return show();
  }
  const mine = ++turn, root = $('#view');
  now?.out?.(); player.unmount(); now = v; ctx.view = k; root.scrollTop = 0;
  $$('#side nav a').forEach(a => { const on = a.dataset.t === k; a.classList.toggle('on', on); on ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'); });
  $('#side nav a.on')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  put(root, ''); if (first || document.activeElement?.closest?.('#side')) root.focus({ preventScroll: true });      // si no, Intro volvería a pulsar el menú
  try { await v.enter(root, { arg, alive: () => mine === turn }); }
  catch (e) { if (mine !== turn) return; if (!(e instanceof ApiError)) console.error(e);
    put(root, html`<div class="page"><div class="card empty">${icon('alert')}<h2>No se puede abrir esta pantalla</h2><p>${e.message}</p><button class="btn main" id="again">${icon('redo')}Reintentar</button></div></div>`); $('#again').onclick = () => { now = null; show(); }; }
}
ctx.go = (k, arg) => { const h = '#' + k + (arg ? '/' + encodeURIComponent(arg) : ''); if (location.hash === h) { now = null; show(); } else location.hash = h; };
ctx.reload = () => { const v = now; now = null; v?.out?.(); show(); };
ctx.dirty = () => !!now?.dirty?.();
addEventListener('hashchange', show);
addEventListener('beforeunload', e => { if (now?.dirty?.()) e.preventDefault(); });

// ── teclado ──
function help() {
  shortcuts([...(now?.shortcuts ? [[NAV.find(n => n?.[0] === now.id)[2], now.shortcuts]] : []), ['En todas partes', [['?', 'Esta chuleta'], ['Esc', 'Cerrar una ventana']]]]);
}
addEventListener('keydown', e => {
  if (typing(e)) return;
  if (e.key === '?') { e.preventDefault(); help(); return; }
  // con un botón enfocado con el tabulador, Intro y espacio lo pulsan a él
  if ((e.key === 'Enter' || e.key === ' ') && e.target.closest?.('button, a, summary, input')) return;
  if (now?.keys?.(e)) { e.preventDefault(); e.stopPropagation(); }
}, true);
// con el ratón el botón no se queda el foco, para que el espacio siga siendo pausa
addEventListener('click', e => { if (e.detail > 0 && now?.keys) e.target.closest?.('#view button, #side a')?.blur(); });
addEventListener('change', e => { if (now?.keys && e.target.matches?.('input[type=checkbox]')) e.target.blur(); });

// ── estado ──
let resKey = null, first = true, failed = false;
ctx.loadResults = async () => { ctx.results = await get('/results'); side(); return ctx.results; };
async function tick() {
  let st;
  try { st = await get('/status'); }
  catch (e) {
    if (e.status === 404 && !failed) { failed = true; player.unmount(); $$('#side nav, #ren').forEach(x => { x.hidden = true; }); put($('#view'), html`<div class="page"><div class="card empty">${icon('alert')}<h2>Este partido no existe</h2><p>Puede que esté en la papelera.</p><a class="btn main" href="${ROOT}/">Ver todos los partidos</a></div></div>`); }
    else if (first && e.status) put($('#view'), html`<div class="page"><div class="note bad">${icon('alert')}<div class="grow"><b>No se puede leer el partido</b>${e.message}</div></div></div>`);
    throw e;
  }
  if (failed) return location.reload();          // lo han recuperado de la papelera
  const prev = ctx.status; ctx.status = st;
  // al cambiar respuestas o acabar el vídeo, los resultados pueden haberse quedado viejos
  const rk = [st.answered, st.points, st.doubts, st.steps.video.state, st.steps.video.t].join();
  if (rk !== resKey) { resKey = rk; get('/results').then(r => { ctx.results = r; side(); now?.onResults?.(r); }).catch(() => { resKey = null; }); }
  if (first) { ctx.match = await get('/match'); first = false; side(); await show(); return; }
  side();
  if (prev?.running && !st.running && !st.queued) {
    const bad = Object.values(st.steps).find(s => s.state === 'error');
    if (bad) toast(`Ha fallado «${bad.label}»`, { kind: 'bad' }); else if (st.next?.tab === 'pista' && !st.has.court) toast('Necesito que marques la pista para seguir', { kind: 'info', action: 'Ir a Pista', onAction: () => ctx.go('pista') });
    else if (!Object.values(st.steps).some(s => s.state === 'cancelado')) toast(st.steps.video.t !== prev.steps.video.t ? 'Vídeo montado' : 'Análisis terminado');
  }
  now?.onStatus?.(st, prev);
}
const P = poll(tick, () => busy() ? 2000 : 6000);
ctx.refresh = () => P.now();
