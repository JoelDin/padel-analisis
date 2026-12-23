// Biblioteca de partidos.
import { html, put, icon, make, $, $$, call, poll, toast, oops, dialog, ask, askText, menu, courtArt, setsBoard, day, lasts, bytes, plural, pair, seg, toggleTheme, theme, typing, ROOT, WEB, webNext, pickFile, exportMatch, PADEL_FILE } from './core.js';
import { newMatch } from './wizard.js';

const path = (m, p = '') => `/m/${seg(m.id)}${p}`, url = (m, tab) => ROOT + path(m, tab ? '#' + tab : '');
const TAB = { analisis: 'resumen' };
let list = null, seen = new Map(), sys = null, sysAt = 0;

const PILL = { 'en marcha': ['', 'wait', 'Analizando'], 'en cola': ['', 'clock', 'En cola'], error: ['bad', 'alert', 'Ha fallado'], listo: ['ok', 'check', 'Vídeo listo'] };
function pill(m) {
  if (WEB) return m.points && !m.doubts && m.answered >= m.points ? html`<span class="pill ok">${icon('check')}Todo respondido</span>` : '';
  if (!m.videos_ok) return html`<span class="pill warn">${icon('alert')}No encuentro ${m.missing.length > 1 ? 'los vídeos' : 'el vídeo'}</span>`;
  const p = PILL[m.state]; if (!p) return '';
  return html`<span class="pill ${p[0]}">${icon(p[1], m.state === 'en marcha' ? 'spin' : '')}${p[2]}</span>`;
}
// lo que se ve de progreso: el paso en marcha, lo que falta por analizar o lo que llevas respondido
function progress(m) {
  if (m.problem) return html`<p class="small bad">No se pueden leer los datos: ${m.problem}</p>`;
  if (m.state === 'en marcha' && m.step) return html`<div><div class="row between small"><span class="ell">${m.step.label}</span><b class="num">${m.step.pct !== null && m.step.pct !== undefined ? Math.floor(m.step.pct) + ' %' : ''}</b></div>
    <div class="meter live ${m.step.pct === null || m.step.pct === undefined ? 'unknown' : ''}" style="margin-top:6px"><i style="width:${m.step.pct ?? 30}%"></i></div>${m.step.eta ? html`<div class="small muted" style="margin-top:4px">Quedan unos ${lasts(m.step.eta)}</div>` : ''}</div>`;
  if (m.state === 'en cola') return html`<p class="small muted">Empezará cuando termine el que está en marcha.</p>`;
  if (m.points && m.answered < m.points) return html`<div><div class="row between small"><span>Puntos respondidos</span><b class="num">${m.answered} de ${m.points}</b></div><div class="meter" style="margin-top:6px"><i style="width:${100 * m.answered / m.points}%"></i></div></div>`;
  if (m.points) return html`<p class="small"><span class="ok">${icon('check')}</span> Los ${m.points} puntos respondidos</p>`;
  if (WEB) return html`<p class="small muted">Se exportó sin analizar.</p>`;
  return html`<div><div class="row between small"><span>Análisis</span><b class="num">${m.done} de ${m.total} pasos</b></div><div class="meter" style="margin-top:6px"><i style="width:${100 * m.done / Math.max(1, m.total)}%"></i></div></div>`;
}
const card = m => { const nx = WEB ? webNext(m) : m.next, live = !WEB && (m.state === 'en marcha' || m.state === 'en cola'); return html`<article class="mcard" data-id="${m.id}">
  <a class="pic" href="${url(m)}" tabindex="-1" aria-hidden="true">${courtArt('ph')}${m.thumb ? html`<img src="${ROOT}${path(m, '/thumb.jpg')}" alt="" loading="lazy">` : ''}${pill(m)}</a>
  <div class="in2"><div class="row" style="align-items:flex-start"><div class="grow"><h2><a href="${url(m)}">${m.title}</a></h2><p class="small muted">${[!m.title.includes('/') && day(m.date), m.duration && lasts(m.duration) + ' de vídeo'].filter(Boolean).join(' · ') || day(m.date)}</p></div>
      <button class="btn ghost icon sm" data-menu aria-label="Más opciones de ${m.title}">${icon('more')}</button></div>
    ${m.named ? setsBoard(m.teams, m.result) : html`<p class="small muted">Sin jugadores todavía</p>`}
    ${progress(m)}
    <div class="next"><a class="btn ${/^Ver l/.test(nx?.text || '') ? '' : 'main'}" href="${url(m, TAB[nx?.tab] || nx?.tab)}">${live ? 'Ver el análisis' : nx?.text || 'Abrir'}${icon('next')}</a></div></div></article>`; };

const STEP_ART = [
  html`<svg viewBox="0 0 320 120" aria-hidden="true"><g fill="#0d3358" stroke="#cfe2f7" stroke-width="2"><rect x="58" y="32" width="86" height="56" rx="5"/><rect x="117" y="32" width="86" height="56" rx="5"/><rect x="176" y="32" width="86" height="56" rx="5"/></g><path d="M208 46v28l24-14z" fill="#dcea3d"/></svg>`,
  html`<svg viewBox="0 0 320 120" aria-hidden="true"><path d="M20 60h280" stroke="#0d3358" stroke-width="26"/><g fill="#dcea3d"><rect x="34" y="47" width="34" height="26" rx="3"/><rect x="92" y="47" width="58" height="26" rx="3"/><rect x="178" y="47" width="22" height="26" rx="3"/><rect x="232" y="47" width="48" height="26" rx="3"/></g><path d="M80 30v60M164 30v60M216 30v60" stroke="#cfe2f7" stroke-width="2"/></svg>`,
  html`<svg viewBox="0 0 320 120" aria-hidden="true"><rect x="60" y="30" width="200" height="60" rx="5" fill="#07222f"/><path d="M60 60h200" stroke="#fff" stroke-opacity=".25"/><path d="M60 35a5 5 0 015-5h2v30h-7zM60 60h7v30h-2a5 5 0 01-5-5z" fill="#4f9df0"/><path d="M60 60h7v30h-2a5 5 0 01-5-5z" fill="#ee7a35"/><g fill="#fff" font-family="system-ui,sans-serif" font-size="17" font-weight="700" text-anchor="middle"><text x="184" y="51">6</text><text x="210" y="51">5</text><text x="184" y="81">3</text><text x="210" y="81">7</text></g><path d="M224 30h31a5 5 0 015 5v25h-36z" fill="#dcea3d"/><text x="242" y="51" font-family="system-ui,sans-serif" font-size="16" font-weight="700" text-anchor="middle" fill="#1b2104">40</text><text x="242" y="81" font-family="system-ui,sans-serif" font-size="16" font-weight="700" text-anchor="middle" fill="#fff">15</text><path d="M78 45h70M78 75h54" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-opacity=".7"/></svg>`,
];
const welcome = html`<h2 style="font-size:22px">Así funciona</h2><div class="intro">${[['Elige el vídeo del partido', 'Grabado desde el fondo de la pista. Puede ser un archivo o varios seguidos; el original no se toca.'],
  ['La aplicación encuentra los puntos', 'Quita los descansos y los paseos a por la bola. Tarda un buen rato, pero lo hace sola.'],
  ['Tú dices quién ganó cada uno', 'Con una tecla por punto. A cambio tienes el vídeo con marcador y las estadísticas de cada jugador.']].map(([t, x], i) => html`<div class="card">${STEP_ART[i]}<div class="tx"><h3>${t}</h3><p class="muted">${x}</p></div></div>`)}</div>
  <div><button class="btn main big" data-new>${icon('plus')}Crear el primer partido</button></div>`;
const webWelcome = html`<h2 style="font-size:22px">Así funciona</h2><div class="intro">${[['El vídeo se analiza en el ordenador', html`Con el <a href="https://github.com/JoelDin/padel-recortes" target="_blank" rel="noopener">programa para el ordenador</a>, que encuentra los puntos.`],
  ['Exportas el partido', 'Sale un archivo .padel que pesa poco. Pásalo a donde quieras seguir.'],
  ['Lo revisas aquí', 'Dices quién ganó cada punto y ves las estadísticas, también desde el móvil. Nada se sube a internet.']].map(([t, x], i) => html`<div class="card">${STEP_ART[[1, 0, 2][i]]}<div class="tx"><h3>${t}</h3><p class="muted">${x}</p></div></div>`)}</div>
  <div class="row wrap"><button class="btn main big" data-new>${icon('folder')}Abrir un partido</button><button class="btn big" data-demo>${icon('play')}Probar con un partido de ejemplo</button></div>`;
async function open() {
  const f = await pickFile(PADEL_FILE); if (!f) return;
  const b = $('#new'), i = $('#imp'); b.disabled = true; if (i) i.disabled = true;
  try {
    const r = await call('/api/import', 'POST', f); if (WEB && !r.merged) { location.href = `${ROOT}/m/${seg(r.id)}`; return; }
    await P.now(); const t = list?.find(m => m.id === r.id)?.title || r.id;
    toast(!r.merged ? `«${t}» añadido` : r.answers ? `${plural(r.answers, 'respuesta importada', 'respuestas importadas')} en «${t}»` : `«${t}» ya tenía todas esas respuestas`, { action: 'Abrirlo', onAction: () => { location.href = `${ROOT}/m/${seg(r.id)}`; } });
  } catch (e) { oops(e); }
  b.disabled = false; if (i) i.disabled = false;
}
async function demo(b) { b.disabled = true; try { location.href = `${ROOT}/m/${seg((await call('/api/demo', 'POST')).id)}`; } catch (e) { b.disabled = false; oops(e); } }
const begin = () => WEB ? open() : newMatch();

function draw(ms) {
  const main = $('#list');
  if (!ms.length) { put(main, WEB ? webWelcome : welcome); $('[data-new]', main).onclick = begin; $('[data-demo]', main)?.addEventListener('click', e => demo(e.currentTarget)); $('#count').textContent = SUB; seen.clear(); list = ms; return; }
  if (!list?.length) { put(main, html`<div class="grid"></div>`); seen.clear(); }
  const grid = $('.grid', main), ids = new Set(ms.map(m => m.id));
  $$('.mcard', grid).forEach(c => { if (!ids.has(c.dataset.id)) { seen.delete(c.dataset.id); c.remove(); } });
  ms.forEach((m, i) => {
    const s = JSON.stringify(m); let el = $$('.mcard', grid).find(c => c.dataset.id === m.id);
    if (!el || seen.get(m.id) !== s) {
      const had = el?.contains(document.activeElement) && document.activeElement.className, nw = make(card(m));
      const img = $('img', nw); if (img) img.onerror = () => img.remove();
      const old = el && $('img', el); if (old && img) img.replaceWith(old);          // sin parpadeo
      $('[data-menu]', nw).onclick = e => options(e.currentTarget, m);
      if (el) el.replaceWith(nw); el = nw; seen.set(m.id, s); if (had) $$('a,button', nw).find(x => x.className === had)?.focus();
    }
    if (grid.children[i] !== el) grid.insertBefore(el, grid.children[i] || null);
  });
  list = ms; $('#count').textContent = plural(ms.length, 'partido', 'partidos');
}
function options(anchor, m) {
  const items = [{ label: 'Cambiar el título', icon: 'edit', run: async () => { const t = await askText('Cambiar el título', 'Título del partido', m.title); if (t) act(call(path(m, '/title'), 'POST', { title: t })); } }];
  items.push({ label: 'Exportar partido', icon: 'down2', run: () => exportMatch(m.id) });
  if (m.output.video && !WEB) items.push({ label: 'Ver los resultados', icon: 'trophy', run: () => { location.href = url(m, 'resultados'); } }, { label: 'Abrir la carpeta', icon: 'folder', run: () => call(path(m, '/open_folder'), 'POST').catch(oops) });
  items.push({ label: 'Mover a la papelera', icon: 'trash', kind: 'bad', run: async () => {
    if (!await ask('¿Mover el partido a la papelera?', html`<p><b>${m.title}</b> desaparece de la lista. Los vídeos no se tocan, y lo puedes recuperar desde «Papelera» con todas tus respuestas.</p>`, 'Mover a la papelera', { kind: 'danger solid' })) return;
    try { await call(path(m, '/trash'), 'POST'); await P.now(); toast('Partido en la papelera', { action: 'Deshacer', onAction: async () => { const t = (await call('/api/trash')).find(x => x.id === m.id); if (t) act(call('/api/trash/restore', 'POST', { name: t.name })); } }); } catch (e) { oops(e); }
  } });
  menu(anchor, items);
}
const act = p => p.then(() => P.now()).catch(oops);

async function trash() {
  let items; try { items = await call('/api/trash'); } catch (e) { return oops(e); }
  await dialog({ title: 'Papelera', body: items.length ? html`<p class="muted" style="margin-bottom:8px">Los vídeos originales siguen donde estaban.</p>${items.map((t, i) => html`<div class="file"><div class="grow"><b>${t.title}</b><div class="small muted">Apartado el ${day(t.when)}</div></div><button class="btn sm" data-r="${i}">${icon('undo')}Recuperar</button></div>`)}` : html`<div class="empty">${icon('trash')}<p>La papelera está vacía.</p></div>`,
    setup(d, close) { $$('[data-r]', d).forEach(b => b.onclick = async () => { b.disabled = true; try { await call('/api/trash/restore', 'POST', { name: items[+b.dataset.r].name }); toast('Partido recuperado'); close(); P.now(); } catch (e) { b.disabled = false; oops(e); } }); } });
}
async function backup(b) {
  b.disabled = true;
  try { const r = await call('/api/backup', 'POST'); sysAt = 0; P.now();
    await dialog({ title: 'Copia de seguridad hecha', body: html`<div class="stack tight"><p>Guarda lo que has hecho a mano en ${plural(r.matches, 'partido', 'partidos')}: respuestas, calibraciones y datos. Los vídeos no van dentro.</p><p class="path"><b>${r.file}</b></p><p class="muted">Para estar tranquilo, copia ese archivo a otro disco o a la nube.</p></div>`, actions: [{ label: 'Entendido', kind: 'main' }] });
  } catch (e) { oops(e); }
  b.disabled = false;
}
async function quit() {
  const working = list?.some(m => m.state === 'en marcha');
  if (!await ask(working ? 'Hay un análisis en marcha' : '¿Cerrar la aplicación?', working ? 'Si cierras ahora se para, y el paso que está a medias tendrá que empezar otra vez.' : 'Todo está guardado. Para volver, ábrela otra vez desde el menú de aplicaciones.', working ? 'Pararlo y cerrar' : 'Cerrar', { kind: working ? 'danger solid' : 'main', no: working ? 'Seguir analizando' : 'Cancelar' })) return;
  try { await call('/api/quit', 'POST', working ? { force: true } : {}); }
  catch (e) { if (e.status) return oops(e); }
  P.stop(); put(document.body, html`<div class="empty" style="height:100vh;align-content:center">${icon('ball')}<h2>Aplicación cerrada</h2><p>Ya puedes cerrar esta ventana.</p></div>`); window.close();
}
function system(s) {
  sys = s; const used = 1 - s.disk.free / s.disk.total;
  put($('#disk'), html`${icon('disk')}<span class="meter" title="${bytes(s.disk.total - s.disk.free)} ocupados de ${bytes(s.disk.total)}"><i style="width:${100 * used}%"></i></span><span><b>${bytes(s.disk.free)}</b> libres <span class="muted wide-only">· los partidos ocupan ${bytes(s.disk.data)}</span></span>`);
  put($('#problems'), s.problems.map(p => html`<div class="note ${p.level === 'error' ? 'bad' : 'warn'}">${icon('alert')}<div class="grow">${p.text}</div></div>`));
  $('#problems').hidden = !s.problems.length;
  $('#bk').title = s.backup.last ? `Última copia: ${day(s.backup.last)}` : 'Todavía no has hecho ninguna copia';
  $('#bk-when').textContent = s.backup.last ? day(s.backup.last, { day: 'numeric', month: 'short' }) : 'ninguna';
}
async function tick() {
  try { draw(await call('/api/matches')); }
  catch (e) { if (!list) put($('#list'), html`<div class="note bad">${icon('alert')}<div class="grow"><b>No se puede leer la biblioteca</b>${e.message}</div></div>`); throw e; }
  if (!WEB && Date.now() - sysAt > 60000) { sysAt = Date.now(); call('/api/system').then(system).catch(() => { sysAt = 0; }); }
}

const SUB = WEB ? 'Revisa tus partidos desde cualquier sitio' : 'Del vídeo entero a solo los puntos, con marcador';
put($('#app'), html`<div class="home"><header class="hero">${courtArt()}<div class="in"><div class="grow"><h1>Tus partidos</h1><p id="count">${SUB}</p></div><button class="btn main big" id="new">${WEB ? html`${icon('folder')}Abrir un partido` : html`${icon('plus')}Nuevo partido`}</button></div></header>
  <main><div id="problems" class="stack tight" hidden></div><div id="list" class="stack" style="gap:20px"><div class="empty">${icon('wait', 'spin')}</div></div></main>
  <footer><div class="in">${WEB ? html`<span class="muted">Todo se guarda en este navegador, nada se sube a internet.</span>` : html`<span class="disk" id="disk"></span>`}<span class="grow"></span>
    ${WEB ? '' : html`<button class="btn ghost sm" id="imp" title="Un partido .padel que has revisado en la web o en otro ordenador">${icon('folder')}Importar respuestas</button><button class="btn ghost sm" id="bk">${icon('save')}Copia de seguridad <span class="muted">(<span id="bk-when">…</span>)</span></button>`}<button class="btn ghost sm" id="tr">${icon('trash')}Papelera</button>
    <button class="btn ghost sm" id="th"></button>${WEB ? '' : html`<button class="btn ghost sm" id="qt">${icon('power')}Cerrar la aplicación</button>`}</div></footer></div>`);
$('#new').onclick = begin; $('#tr').onclick = trash; if (!WEB) { $('#imp').onclick = open; $('#bk').onclick = e => backup(e.currentTarget); $('#qt').onclick = quit; }
const th = () => put($('#th'), html`${icon(theme() === 'dark' ? 'sun' : 'moon')}${theme() === 'dark' ? 'Tema claro' : 'Tema oscuro'}`);
$('#th').onclick = () => { toggleTheme(); th(); }; th();
addEventListener('keydown', e => { if (!typing(e) && e.key.toLowerCase() === 'n' && !e.repeat) { e.preventDefault(); begin(); } });
const P = poll(tick, () => list?.some(m => m.state === 'en marcha' || m.state === 'en cola') ? 2500 : 12000);
if (location.hash === '#nuevo') { history.replaceState(null, '', ROOT + '/'); if (!WEB) newMatch(); }
