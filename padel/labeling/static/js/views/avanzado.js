// Avanzado: rehacer pasos sueltos, la bola y el etiquetado a mano.
import { html, put, icon, $, $$, ask, oops, call, seg, toast, ROOT, WEB } from '../core.js';
import { ctx, run, busy, BASE, MID } from '../ctx.js';

const REDO = {
  ingest: ['Vuelve a crear la copia ligera y a buscar los golpes.', 'Tarda unos minutos.'],
  pista: ['Busca otra vez las líneas de la pista.', 'Se pierde la calibración que tienes ahora, también si la hiciste a mano.'],
  jugadores: ['Vuelve a localizar a los jugadores en todo el vídeo.', 'Puede tardar horas.'],
  puntos: ['Vuelve a detectar los puntos.', 'Tus respuestas se conservan y se aplican a los puntos nuevos que coincidan.'],
  identidad: ['Vuelve a sacar las fotos de los jugadores.', 'Los nombres que pusiste se conservan.'],
  bola: ['Saca fotogramas para enseñar dónde está la bola.', 'Lo que ya hayas etiquetado no se pisa.'],
  bola_puntos: ['Sigue la bola en cada punto para proponer quién ganó.', 'Tarda horas y acierta poco más de la mitad: casi siempre es más rápido responder a mano.'],
};
let root = null, key = '';
function draw() {
  const st = ctx.status, b = busy(), k = JSON.stringify([st.steps, b, st.ball]); if (k === key) return; key = k;
  if (WEB) return;
  put($('#rows', root), Object.entries(st.steps).filter(([k]) => REDO[k] && k !== 'bola').map(([k, s]) => html`<div class="file"><div class="grow"><b>${s.label}</b><div class="small muted">${s.state === 'hecho' ? REDO[k][0] : s.msg || REDO[k][0]}${k === 'bola_puntos' ? ' ' + REDO[k][1] : ''}</div></div>
    <span class="small ${s.state === 'error' ? 'bad' : 'muted'}">${s.state === 'en curso' && s.pct !== null ? Math.floor(s.pct) + ' %' : s.state}</span><button class="btn sm" data-k="${k}" ${b ? html`disabled` : ''}>${s.state === 'hecho' ? 'Rehacer' : 'Hacer'}</button></div>`));
  $$('[data-k]', root).forEach(x => x.onclick = async () => { const k = x.dataset.k, s = ctx.status.steps[k], redo = s.state === 'hecho';
    if (!await ask(`¿${redo ? 'Rehacer' : 'Hacer'} «${s.label}»?`, `${REDO[k][0]} ${REDO[k][1]}`, redo ? 'Rehacer' : 'Empezar')) return;
    if (await run([k], redo)) ctx.go('resumen'); });
  put($('#ball', root), st.ball.clips ? html`<p class="muted">Llevas ${st.ball.frames} fotogramas; ${st.ball.done_clips} de ${st.ball.clips} trozos completos.</p><div><a class="btn" href="${BASE}/ball">${icon('ball')}Etiquetar la bola</a></div>` : html`<p class="muted">Antes hay que sacar unos trozos cortos del vídeo.</p><div><button class="btn" id="mk" ${b ? html`disabled` : ''}>${icon('film')}Preparar los trozos</button></div>`);
  $('#mk', root)?.addEventListener('click', () => run(['bola']));
}
export default {
  id: 'avanzado',
  enter(el) {
    root = el; key = '';
    put(el, html`<div class="page"><header><div><h1>Avanzado</h1><p>Nada de esto hace falta para tener el vídeo con marcador y las estadísticas.</p></div></header>
      ${WEB ? '' : html`<section class="card"><h2>Rehacer un paso</h2><div id="rows"></div></section>`}
      <div class="${WEB ? 'stack' : 'cols'}">${WEB ? '' : html`<section class="card stack tight"><h2>Enseñar dónde está la bola</h2><p>Sirve para que la aplicación aprenda a seguirla. Es un trabajo largo: un clic por fotograma.</p><div id="ball" class="stack tight"></div></section>`}
      <section class="card stack tight"><h2>Etiquetar el partido a mano</h2><p>Marca tú el inicio y el final de cada punto, quién saca y cómo acaba. Es la forma más precisa y también la más lenta.</p><div><a class="btn" href="${BASE}/etiquetar">${icon('edit')}Abrir el etiquetado</a></div></section></div>
      <section class="card stack tight"><h2>Este partido</h2>${WEB ? '' : html`<p class="small muted path">${ctx.status.video_out}</p>`}<div><button class="btn danger" id="tr">${icon('trash')}Mover a la papelera</button></div></section></div>`);
    $('#tr', el).onclick = async () => {
      if (!await ask('¿Mover el partido a la papelera?', 'Los vídeos no se tocan. Lo puedes recuperar desde «Papelera», en la lista de partidos.', 'Mover a la papelera', { kind: 'danger solid' })) return;
      try { await call(`/m/${seg(MID)}/trash`, 'POST'); location.href = ROOT + '/'; } catch (e) { oops(e); }
    };
    draw(); return Promise.resolve();
  },
  onStatus: draw,
};
