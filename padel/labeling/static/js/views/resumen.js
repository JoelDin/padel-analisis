// Resumen: qué toca ahora (una sola cosa) y cómo va el análisis.
import { html, put, icon, $, $$, courtArt, lasts, plural, ROOT, WEB, webNext, exportMatch, cap } from '../core.js';
import { ctx, run, cancelRun, liveStep, named, step, noVideo, pickVideo, MID } from '../ctx.js';
import { relocate } from '../relocate.js';

const ICON = { hecho: ['check', 'done'], 'en curso': ['wait', 'live'], 'en cola': ['clock', 'live'], error: ['alert', 'bad'], interrumpido: ['alert', 'warn'], cancelado: ['stop', 'warn'], pendiente: ['circle', ''] };
const STATE = { 'en cola': 'En cola', interrumpido: 'Se quedó a medias', cancelado: 'Parado', error: 'Ha fallado', pendiente: '', hecho: '', 'en curso': 'En marcha' };
const WHY = {
  pista: st => st.has.court ? 'He colocado las líneas de la pista yo solo. Comprueba que caen encima de las de verdad: de ahí sale dónde está cada jugador.' : 'No he sabido encontrar las líneas de la pista. Pon al menos cuatro puntos sobre la imagen y el análisis sigue solo.',
  partido: () => 'Dime quién juega en cada pareja y, si te acuerdas, cómo quedasteis. Con el resultado el marcador se equivoca menos.',
  dudosos: st => `Hay ${plural(st.doubts, 'tramo que no tengo claro', 'tramos que no tengo claros')}: puede que no sean puntos, o que haya varios juntos. Se responde con una tecla.`,
  ganador: st => st.answered ? `Llevas ${st.answered} de ${st.points}. Se guarda cada respuesta, puedes parar cuando quieras.` : `Son ${st.points} puntos. Ves el final de cada uno y pulsas A o B. Con eso salen el marcador y las estadísticas.`,
  resultados: st => !step('video') || step('video').state !== 'hecho' ? 'Ya está todo respondido. Falta juntar los puntos en un vídeo con el marcador.' : ctx.results?.stale ? 'Has cambiado respuestas después de montar el vídeo. Rehazlo para que coincida.' : 'El vídeo con marcador y las estadísticas están listos.',
};
function webHead(st) {
  const n = webNext({ ...st, named: named() });
  if (!st.has.points) return html`<div class="z"><h2>Este partido está sin analizar</h2><p>Analízalo con el programa del ordenador, expórtalo otra vez y ábrelo aquí.</p><a class="btn main big" href="${ROOT}/">Todos los partidos</a></div>`;
  return html`<div class="z"><h2>${n.tab === 'resultados' ? 'Todo respondido' : n.text}</h2><p>${n.tab === 'resultados' ? 'Ya tienes las estadísticas completas. Para el vídeo con marcador, exporta el partido e impórtalo en el programa del ordenador.' : WHY[n.tab](st)}</p>${n.tab === 'ganador' ? html`<div class="meter live"><i style="width:${100 * st.answered / st.points}%"></i></div>` : ''}
    <div class="row wrap"><a class="btn main big" href="#${n.tab}">${{ resultados: 'Ver las estadísticas', partido: 'Rellenar los datos', dudosos: 'Empezar a revisar', ganador: st.answered ? 'Seguir' : 'Empezar' }[n.tab]}${icon('next')}</a>${n.tab === 'resultados' ? html`<button class="btn big" data-exp>${icon('down2')}Exportar partido</button>` : ''}</div></div>`;
}
function head(st) {
  if (WEB) return webHead(st);
  const live = liveStep(), bad = Object.entries(st.steps).find(([, s]) => s.state === 'error');
  if (st.queued) return html`<div class="z"><h2>En cola</h2><p>Hay otro partido analizándose${st.busy_with ? html` (<a href="${ROOT}/m/${encodeURIComponent(st.busy_with)}" style="color:#fff">verlo</a>)` : ''}. Este empezará solo cuando acabe.</p><button class="btn" data-cancel>${icon('x')}Quitar de la cola</button></div>`;
  if (st.running && live) { const s = live[1], p = s.pct;
    return html`<div class="z"><h2>${s.label}</h2><p>${s.help}</p>
      <div class="meter live ${p === null ? 'unknown' : ''}" role="progressbar" aria-valuemin="0" aria-valuemax="100" ${p !== null ? html`aria-valuenow="${Math.floor(p)}"` : ''}><i style="width:${p ?? 30}%"></i></div>
      <p class="num"><b>${p !== null ? Math.floor(p) + ' %' : ''}</b>${s.eta ? `${p !== null ? ' · ' : ''}quedan unos ${lasts(s.eta)} de este paso` : p === null ? 'En marcha…' : ''}</p>
      <div class="row wrap"><button class="btn" data-cancel>${icon('stop')}Parar</button><span style="color:#d9e8f7">Puedes seguir con otras cosas, pero deja la aplicación abierta.</span></div></div>`; }
  if (!st.videos_ok && st.next?.text === 'Buscar los vídeos') return html`<div class="z"><h2>No encuentro ${st.missing.length > 1 ? 'los vídeos' : 'el vídeo'} del partido</h2><p>${st.missing.length > 1 ? 'Se han movido o están en un disco sin conectar' : 'Se ha movido o está en un disco sin conectar'}: ${st.missing.map(p => p.split('/').pop()).join(', ')}</p><button class="btn main big" data-find>${icon('search')}Buscar ${st.missing.length > 1 ? 'los vídeos' : 'el vídeo'}</button></div>`;
  if (bad) return html`<div class="z"><h2>Ha fallado «${bad[1].label}»</h2><p>${cap(bad[1].msg) || 'No ha dado ninguna explicación.'}</p>
      <div class="row wrap"><button class="btn main big" data-retry="${bad[0]}">${icon('redo')}Reintentar</button>${!st.videos_ok ? html`<button class="btn" data-find>${icon('search')}Buscar los vídeos</button>` : ''}</div><p class="small">El detalle completo está en registro.log, dentro de la carpeta del partido.</p></div>`;
  const n = st.next || {}, stop = Object.values(st.steps).find(s => !s.optional && (s.state === 'cancelado' || s.state === 'interrumpido'));
  if (n.tab === 'analisis') return html`<div class="z"><h2>${stop ? 'El análisis se quedó a medias' : !st.has.points ? 'Todo listo para analizar' : 'Falta un paso del análisis'}</h2><p>${stop ? 'Sigue por donde iba: lo que ya estaba terminado no se repite.' : !st.has.points ? 'Buscaré la pista, a los jugadores y los puntos. En un partido de hora y media puede tardar unas horas.' : Object.values(st.steps).find(s => !s.optional && s.state !== 'hecho')?.msg?.replace(/^./, c => c.toUpperCase()) || 'Se hace solo.'}</p><button class="btn main big" data-run>${icon('play')}${n.text}</button></div>`;
  const label = n.tab === 'resultados' ? 'Resultados' : n.text;
  return html`<div class="z"><h2>${n.tab === 'resultados' && n.text === 'Ver los resultados' ? 'Partido terminado' : n.text}</h2><p>${WHY[n.tab]?.(st) || ''}</p>${n.tab === 'ganador' && st.points ? html`<div class="meter live"><i style="width:${100 * st.answered / st.points}%"></i></div>` : ''}<a class="btn main big" href="#${n.tab}">${n.tab === 'resultados' ? n.text : n.tab === 'pista' ? 'Ir a la pista' : n.tab === 'partido' ? 'Rellenar los datos' : n.tab === 'dudosos' ? 'Empezar a revisar' : n.tab === 'ganador' ? (st.answered ? 'Seguir' : 'Empezar') : label}${icon('next')}</a></div>`;
}
const row = (ic, cls, title, sub, right = '') => html`<li><span class="ic ${cls}">${icon(ic, ic === 'wait' ? 'spin' : '')}</span><span>${title}</span><span class="small muted num">${right}</span>${sub ? html`<span class="sub">${sub}</span>` : ''}</li>`;
const done = (k, m) => { const n = /^\d+/.exec(m)?.[0]; return n && k === 'puntos' ? `${n} puntos detectados` : n && k === 'identidad' ? `${n} fotos` : ''; };      // lo demás no le dice nada a nadie
function analysis(st) {
  return Object.entries(st.steps).filter(([, s]) => !s.optional || s.state !== 'pendiente').map(([k, s]) => { const [ic, c] = ICON[s.state] || ICON.pendiente;
    return row(ic, c, s.label, s.state === 'hecho' ? done(k, s.msg || '') : ['error', 'pendiente', 'interrumpido'].includes(s.state) && s.msg ? cap(s.msg.replace(/ → \/.*$/, '')) : s.help, s.state === 'en curso' && s.pct !== null ? Math.floor(s.pct) + ' %' : STATE[s.state]); });
}
function mine(st) {
  const p = st.has.points, auto = /^automática/.test(step('pista')?.msg || '');
  const T = (tab, done, title, sub, wait) => row(done ? 'check' : wait ? 'circle' : 'next', done ? 'done' : wait ? '' : 'live', wait ? title : html`<a href="#${tab}">${title}</a>`, sub);
  return [
    WEB ? '' : T('pista', st.has.court && !auto, st.next?.tab === 'pista' && !st.has.court ? 'Marcar la pista' : 'Revisar la pista', !st.has.court ? st.has.background && step('pista')?.msg && !st.running ? 'No la he encontrado solo: márcala tú' : 'Se propone sola durante el análisis' : auto ? 'Colocada automáticamente: comprueba que las líneas caen en su sitio' : '', !st.has.court && !st.has.background),
    T('partido', named(), 'Quién juega y el resultado', named() ? `${Object.values(ctx.match.teams).map(t => t.join(' y ')).join(' contra ')}` : 'Nombres, reglas y sets'),
    T('dudosos', p && !st.doubts, 'Puntos dudosos', p ? st.doubts ? `Quedan ${st.doubts}` : 'Ninguno pendiente' : 'Cuando acabe el análisis', !p),
    T('ganador', p && st.answered >= st.points, 'Quién ganó cada punto', p ? `${st.answered} de ${st.points}` : 'Cuando acabe el análisis', !p),
    WEB ? T('resultados', p && st.answered >= st.points, 'Estadísticas', p ? st.answered ? 'Con lo que llevas respondido' : 'Cuando respondas los primeros puntos' : '', !p) : T('resultados', ctx.results?.ready && !ctx.results.stale, 'Vídeo con marcador', ctx.results?.ready ? ctx.results.stale ? 'Has cambiado respuestas: conviene rehacerlo' : '' : 'Se monta en Resultados', !p),
  ];
}
let root = null, key = '';
function draw() {
  const st = ctx.status, k = JSON.stringify([st.steps, st.running, st.queued, st.next, st.missing, st.answered, st.points, st.doubts, ctx.results?.stale, ctx.results?.ready, ctx.match?.teams]);
  if (k === key) return; key = k;
  const err = !WEB && !st.running && !st.queued && Object.values(st.steps).some(s => s.state === 'error') && st.next?.text !== 'Buscar los vídeos';
  put($('#now', root), html`${err ? '' : courtArt('deco')}${head(st)}`).className = 'now' + (err ? ' err' : '');
  if (!WEB) put($('#an', root), analysis(st)); put($('#me', root), mine(st));
  const lost = !WEB && !st.videos_ok && st.next?.text !== 'Buscar los vídeos' && !err;
  put($('#lost', root), lost ? html`<div class="note warn">${icon('alert')}<div class="grow"><b>No encuentro ${st.missing.length > 1 ? 'los vídeos originales' : 'el vídeo original'}</b>Puedes seguir respondiendo, pero hace falta para montar el vídeo final. <span class="path muted">${st.missing.join(', ')}</span></div><button class="btn" data-find>${icon('search')}Buscar</button></div>` : WEB && noVideo() ? html`<div class="note">${icon('film')}<div class="grow"><b>Falta el vídeo</b>${noVideo().text}</div><button class="btn" data-pick>${icon('film')}Elegir el vídeo</button></div>` : '');
  $$('[data-pick]', root).forEach(b => b.onclick = pickVideo); $$('[data-exp]', root).forEach(b => b.onclick = () => exportMatch(MID, b));
  $$('[data-cancel]', root).forEach(b => b.onclick = cancelRun);
  $$('[data-run]', root).forEach(b => b.onclick = () => { b.disabled = true; run(null).then(ok => { if (!ok) b.disabled = false; }); });
  $$('[data-retry]', root).forEach(b => b.onclick = () => { const o = st.steps[b.dataset.retry].optional; b.disabled = true; run(o ? [b.dataset.retry] : null, o && b.dataset.retry === 'video').then(ok => { if (!ok) b.disabled = false; }); });
  $$('[data-find]', root).forEach(b => b.onclick = relocate);
}
export default {
  id: 'resumen',
  enter(el) {
    root = el; key = '';
    put(el, html`<div class="page"><section class="now" id="now"></section><div id="lost"></div><div class="cols">${WEB ? html`<section class="card stack tight"><h2>Tus respuestas</h2><p>Se guardan solas en este navegador. Si borras sus datos, se pierden.</p><p class="muted">Para llevarlas al ordenador, o tener una copia, exporta el partido. El vídeo no va dentro.</p><div><button class="btn" data-exp>${icon('down2')}Exportar partido</button></div></section>` : html`<section class="card"><h2>Lo que hace la aplicación</h2><ul class="steps" id="an"></ul></section>`}<section class="card"><h2>Lo que haces tú</h2><ul class="steps" id="me"></ul></section></div></div>`);
    draw(); return Promise.resolve();
  },
  onStatus: draw, onResults: draw,
};
