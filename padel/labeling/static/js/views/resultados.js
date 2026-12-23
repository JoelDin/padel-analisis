// Resultados: el vídeo final, sus archivos y las estadísticas (con lo respondido hasta ahora).
import { html, put, icon, $, $$, lasts, bytes, clock, day, plural, pair, oops, setsBoard, ask, abs, WEB, cap, download, exportMatch } from '../core.js';
import { ctx, get, post, run, step, busy, cancelRun, MID, BASE } from '../ctx.js';
import { player } from '../player.js';
import { momentum, duel, playersTable, games } from '../charts.js';

let root, stopChart, key, src, alive, statKey;
const KIND = { video: 'film', pdf: 'doc', txt: 'doc', otro: 'folder' };
const build = async () => {
  const st = ctx.status, miss = st.points - st.answered;
  if (miss > 0 && !await ask('¿Montar el vídeo ya?', html`<p>${miss === 1 ? 'Falta 1 respuesta' : `Faltan ${miss} respuestas`} en «¿Quién ganó?». El vídeo saldrá solo con los puntos, <b>sin marcador ni estadísticas</b>. Cuando lo respondas todo podrás rehacerlo.</p>`, 'Montar sin marcador')) return;
  run(['video'], true);
};
// en la web no se monta el vídeo: se ve lo que venga en el partido exportado
function webTop() {
  const st = ctx.status, r = ctx.results, miss = st.points - st.answered;
  put($('#notes', root), !st.has.points ? html`<div class="card empty">${icon('trophy')}<h2>Aún no hay resultados</h2><p>Este partido se exportó sin analizar.</p></div>` : miss > 0 ? '' : html`<div class="note">${icon('info')}<div class="grow"><b>¿Quieres el vídeo con marcador?</b>Exporta el partido y, en el programa del ordenador, pulsa «Importar respuestas». Allí se monta.</div></div>`);
  $('#notes', root).hidden = !$('#notes', root).children.length; files(r);
}
function files(r) {
  $('#files', root).hidden = !r.files.length;
  put($('#flist', root), r.files.map((f, i) => html`<div class="file">${icon(KIND[f.kind] || 'doc')}<div class="grow"><b>${f.name}</b><div class="small muted">${bytes(f.size)}, ${day(f.mtime, { day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' })}</div></div>${WEB ? html`<button class="btn sm" data-dl="${i}">${icon('down2')}Descargar</button>` : html`${f.kind === 'pdf' || f.kind === 'txt' ? html`<a class="btn sm" href="${abs(f.url)}" target="_blank" rel="noopener">${icon('doc')}Abrir</a>` : ''}<a class="btn sm" href="${abs(f.url)}?download=1" download>${icon('down2')}Descargar</a>`}</div>`));
  $$('[data-dl]', root).forEach(b => b.onclick = () => { const f = r.files[+b.dataset.dl]; download(f.url, f.name).catch(oops); });
  $('#dir', root).textContent = WEB ? '' : r.dir;
}
// para revisarlo en la web o en el móvil: el partido con una copia pequeña del vídeo dentro
function carry() {
  const s = step('ligero'), st = ctx.status, box = $('#carry', root); if (!s || !st.has.points) { box.hidden = true; return; }
  const live = s.state === 'en curso' || s.state === 'en cola', done = s.state === 'hecho'; box.hidden = false;
  put(box, html`<div class="row between wrap"><div class="grow"><h2>Revisarlo en la web o en el móvil</h2><p class="small muted">${live ? (s.state === 'en cola' ? 'El vídeo ligero está en la cola.' : `Creando el vídeo ligero${s.pct !== null ? `: ${Math.floor(s.pct)} %` : '…'}${s.eta ? `, quedan unos ${lasts(s.eta)}` : ''}`) : s.state === 'error' ? cap(s.msg) : 'Un solo archivo con el partido y un vídeo ligero (unos 200 MB por hora). Al volver, usa «Importar respuestas».'}</p></div>
    ${live ? html`<button class="btn sm" id="cstop">${icon('stop')}Parar</button>` : done ? html`<a class="btn" href="${BASE + '/export?video=1'}" download>${icon('down2')}Descargar con vídeo</a>` : html`<button class="btn" id="cmake" ${busy() ? html`disabled` : ''}>${icon('film')}Preparar con vídeo</button>`}</div>`);
  $('#cmake', box)?.addEventListener('click', () => run(['ligero'], s.state === 'error')); $('#cstop', box)?.addEventListener('click', cancelRun);
}
// arriba: el vídeo, o lo que falta para tenerlo
function top() {
  const st = ctx.status, r = ctx.results, s = step('video'), miss = st.points - st.answered, going = s.state === 'en curso' || s.state === 'en cola', k = JSON.stringify([s, step('ligero'), r, miss, st.has.points, busy(), st.videos_ok]);
  if (!root || !r || k === key) return; key = k;
  if (WEB) return webTop();
  const vids = r.files.filter(f => f.kind === 'video'), lost = !st.videos_ok, blocked = busy() || lost ? html`disabled` : '';
  const prog = going ? html`<div class="card stack tight"><div class="row between"><h2>${s.state === 'en cola' ? 'El vídeo está en la cola' : 'Montando el vídeo'}</h2><b class="num">${s.pct !== null ? Math.floor(s.pct) + ' %' : ''}</b></div><div class="meter live ${s.pct === null ? 'unknown' : ''}"><i style="width:${s.pct ?? 30}%"></i></div><div class="row between"><span class="muted">${s.eta ? `Quedan unos ${lasts(s.eta)}` : s.msg}</span><button class="btn sm" id="cancel">${icon('stop')}Parar</button></div></div>` : '';
  const fail = s.state === 'error' && !going ? html`<div class="note bad">${icon('alert')}<div class="grow"><b>No se ha podido montar el vídeo</b>${cap(s.msg)}</div><button class="btn" data-build ${blocked}>${icon('redo')}Reintentar</button></div>` : '';
  const old = r.ready && r.stale && !going && !fail ? html`<div class="note warn">${icon('alert')}<div class="grow"><b>El vídeo no tiene tus últimos cambios</b>Has cambiado respuestas o datos después de montarlo.</div><button class="btn main" data-build ${blocked}>${icon('redo')}Rehacer el vídeo</button></div>` : '';
  const miss1 = lost && !going ? html`<div class="note warn">${icon('alert')}<div class="grow"><b>No encuentro ${st.missing.length > 1 ? 'los vídeos originales' : 'el vídeo original'}</b>Hace falta para montar el vídeo final.</div><button class="btn" id="find">${icon('search')}Buscar</button></div>` : '';
  const none = !r.ready && !going ? html`<div class="card empty">${icon('trophy')}<h2>${!st.has.points ? 'Aún no hay resultados' : miss > 0 ? 'Todavía no está el vídeo final' : 'Todo listo para montar el vídeo'}</h2>
      <p>${!st.has.points ? 'Primero hay que analizar el partido.' : miss > 0 ? `${miss === 1 ? 'Falta 1 punto' : `Faltan ${miss} puntos`} por responder. Con todos respondidos el vídeo lleva marcador y salen las estadísticas en PDF.` : 'Se juntan los puntos en un vídeo con el marcador y se hace el PDF de estadísticas. Tarda un rato.'}</p>
      <div class="row wrap">${!st.has.points ? html`<a class="btn main big" href="#resumen">Ver el análisis</a>` : miss > 0 ? html`<a class="btn main big" href="#ganador">Seguir respondiendo${icon('next')}</a><button class="btn big" data-build ${blocked}>Montar ya sin marcador</button>` : html`<button class="btn main big" data-build ${blocked}>${icon('film')}Montar vídeo con marcador</button>`}</div></div>` : '';
  put($('#notes', root), html`${fail}${old}${miss1}${prog}${none}`); $('#notes', root).hidden = !$('#notes', root).children.length;
  $$('[data-build]', root).forEach(b => b.onclick = build); $('#cancel', root)?.addEventListener('click', cancelRun); $('#find', root)?.addEventListener('click', () => import('../relocate.js').then(m => m.relocate()));
  // el reproductor solo se toca si cambia el vídeo, para no cortar lo que se está viendo
  const main = vids.find(f => f.name === 'puntos.mp4') || vids[0], v = $('#video', root), now = main && r.ready && !(s.state === 'en curso') ? `${abs(main.url)}?v=${Math.round(main.mtime)}` : null; v.hidden = !now;
  if (now !== src) { src = now; if (now) player.mount($('.resv', v), { src: now, scrub: true }); else player.unmount(); }
  files(r); carry();
}
async function stats() {
  const st = ctx.status, box = $('#stats', root), k = [st.points, st.answered].join(); if (!st.has.points || !st.answered) { box.hidden = !st.has.points; if (st.has.points) put(box, html`<section class="card"><h2>Estadísticas</h2><p class="muted">Aparecen aquí en cuanto digas quién ganó los primeros puntos.</p></section>`); return; }
  if (k === statKey) return; statKey = k; box.hidden = false;
  if (!box.children.length || !$('#mom', box)) put(box, html`<div class="card empty">${icon('wait', 'spin')}<p>Calculando las estadísticas…</p></div>`);
  let r; try { r = await get('/stats'); } catch (e) { if (alive()) { statKey = null; put(box, html`<div class="note bad">${icon('alert')}<div class="grow"><b>No se pueden calcular las estadísticas</b>${e.message}</div><button class="btn" id="sagain">Reintentar</button></div>`); $('#sagain', box).onclick = stats; } return; }
  if (!alive()) return; const d = r.data; stopChart?.(); stopChart = null;
  if (!d) { put(box, html`<section class="card"><h2>Estadísticas</h2><p class="muted">Aparecen aquí en cuanto digas quién ganó los primeros puntos.</p></section>`); return; }
  const S = d.summary, tm = d.metrics.filter(m => m.scope === 'team'), pm = d.metrics.filter(m => m.scope === 'player'), part = r.answered < r.total, full = d.sets.filter(s => s.done || d.sets.length === 1 || !part);
  const named = d.players.some(p => pm.some(m => { const v = p[m.key]; return m.fmt === 'int' ? v : v?.d; })), see = p => ctx.go('video', String(Math.max(0, p.start - 0.8)));
  const T = (v, k2, extra = '') => html`<div class="tile"><div class="v">${v}</div><div class="k">${k2}${extra}</div></div>`, legend = html`<div class="legend"><span><i></i>${pair(r.teams.A)}</span><span><i class="B"></i>${pair(r.teams.B)}</span></div>`;
  put(box, html`<div class="stack" style="gap:18px">${part ? html`<div class="note">${icon('info')}<div class="grow"><b>Con ${r.answered} de ${r.total} puntos respondidos</b>Los números cambiarán según vayas respondiendo.</div><a class="btn" href="#ganador">Seguir</a></div>` : ''}
    <section class="card stack"><div class="row wrap between" style="gap:14px 24px"><h2>Estadísticas</h2><div style="width:min(420px,100%)">${setsBoard(r.teams, full.map(s => s.games))}</div></div>
      <div class="tiles">${T(S.points, 'puntos jugados')}${T(lasts(S.play_s), 'de juego de verdad', S.duration_s ? ` (${Math.round(100 * S.play_s / S.duration_s)} % del tiempo)` : '')}${T(html`${S.avg_s.toFixed(1).replace('.', ',')} s`, 'dura un punto de media')}${T(html`${Math.round(S.longest_s)} s`, 'el más largo ', S.longest_start !== null ? html`<button class="link small" id="longest">Verlo</button>` : '')}</div></section>
    <section class="card stack"><div class="row wrap between"><h2>Cómo fue el partido</h2>${legend}</div><p class="small muted">Puntos de ventaja de cada pareja. Hacia arriba manda ${pair(r.teams.A)}; hacia abajo, ${pair(r.teams.B)}.</p><div id="mom"></div></section>
    ${d.games?.length ? html`<section class="card stack"><div><h2>Juego a juego</h2><p class="small muted">El color dice quién lo ganó, y debajo, quién sacaba. Pulsa uno para verlo.</p></div><div id="games"></div></section>` : ''}
    <section class="card stack"><div class="row wrap between"><h2>Pareja contra pareja</h2>${legend}</div><div id="duel"></div></section>
    <section class="card stack"><div><h2>Jugador a jugador</h2>${S.unexplained ? html`<p class="small muted">En ${plural(S.unexplained, 'punto', 'puntos')} no has dicho cómo acabó: no ${S.unexplained === 1 ? 'cuenta' : 'cuentan'} en winners ni errores.</p>` : ''}</div>${named ? html`<div id="pl"></div>` : html`<p class="muted">Para verlo, di quién es quién en <a href="#partido">Partido</a> y quién terminó cada punto en <a href="#ganador">¿Quién ganó?</a></p>`}</section></div>`);
  stopChart = momentum($('#mom', box), d.momentum, r.teams, see); if (d.games?.length) games($('#games', box), d.games, r.teams, see); duel($('#duel', box), tm, d.teams); if (named) playersTable($('#pl', box), pm, d.players);
  $('#longest', box)?.addEventListener('click', () => see({ start: S.longest_start }));
}
export default {
  id: 'resultados',
  shortcuts: [['Espacio', 'Pausar o seguir'], ['← →', 'Cinco segundos atrás o adelante'], ['+ −', 'Más rápido o más lento']],
  async enter(el, h) {
    alive = h.alive; root = null; key = src = statKey = null; stopChart = null;
    const r = await get('/results'); if (!alive()) return; ctx.results = r; root = el;
    put(el, html`<div class="page"><header><div><h1>Resultados</h1></div><button class="btn" id="exp" title="Un archivo con tus respuestas, para otro ordenador o para revisarlo en la web. El vídeo no va dentro.">${icon('down2')}Exportar partido</button></header><div id="notes" class="stack"></div><section id="video" hidden><div class="resv"></div></section>
      <section class="card" id="files" hidden><div class="row between wrap"><h2>Archivos</h2>${WEB ? '' : html`<button class="btn sm" id="open">${icon('folder')}Abrir la carpeta</button>`}</div><div id="flist" style="margin-top:6px"></div><p class="small muted path" id="dir" style="margin-top:8px"></p></section><div id="stats"></div><section class="card" id="carry" hidden></section></div>`);
    $('#open', el)?.addEventListener('click', () => post('/open_folder').catch(oops)); $('#exp', el).onclick = e => exportMatch(MID, e.currentTarget);
    top(); stats();
  },
  out() { stopChart?.(); stopChart = null; root = null; },
  onStatus() { if (root) { top(); stats(); } }, onResults() { if (root) { top(); stats(); } },
  keys(e) { return src ? player.keys(e, { step: 5, big: 30 }) : false; },
};
