// El partido abierto: su estado (con un solo sondeo) y cómo moverse entre pantallas.
import { call, seg, toast, oops, ask, html, lasts, ROOT, WEB, pickFile } from './core.js';

export const MID = decodeURIComponent(location.pathname.slice(ROOT.length).split('/')[2] || '');
const PATH = `/m/${seg(MID)}`;
export const BASE = ROOT + PATH;            // para imágenes, vídeo y enlaces; las llamadas ya ponen el prefijo
export const get = p => call(PATH + p);
export const post = (p, body = {}) => call(PATH + p, 'POST', body);
export const putJ = (p, body) => call(PATH + p, 'PUT', body);

export const ctx = { status: null, match: null, results: null, go: null, refresh: () => {} };
export const step = k => ctx.status?.steps?.[k];
// la buscó y no la encontró (no es lo mismo que haberlo parado o no haber llegado a ese paso)
export const courtLost = () => step('pista')?.state === 'pendiente' && !!step('pista').msg;
export const teamName = (t, teams = ctx.match?.teams) => (teams?.[t] || [t]).join(' y ');
export const named = () => !!ctx.match && !Object.values(ctx.match.teams).flat().some(n => /^[AB][12]$/.test(n));

export async function run(steps, redo = false) {
  try { await post('/run', { steps, redo }); toast(steps?.[0] === 'video' ? 'Montando el vídeo' : 'Análisis en marcha'); await ctx.refresh(); return true; }
  catch (e) { oops(e); return false; }
}
export async function cancelRun() {
  const queued = ctx.status?.queued;
  if (!queued && !await ask('¿Parar el análisis?', 'Lo que ya está terminado se conserva. El paso que está a medias tendrá que empezar otra vez.', 'Parar', { kind: 'danger solid', no: 'Seguir analizando' })) return;
  try { await post('/cancel'); toast(queued ? 'Quitado de la cola' : 'Análisis parado', { kind: 'info' }); } catch (e) { if (e.status !== 409) oops(e); }
  ctx.refresh();
}
export const busy = () => !!(ctx.status?.running || ctx.status?.queued);
export const liveStep = () => { const s = ctx.status?.steps || {}; return Object.entries(s).find(([, v]) => v.state === 'en curso') || Object.entries(s).find(([, v]) => v.state === 'en cola') || null; };
export const etaText = s => s?.eta ? `quedan unos ${lasts(s.eta)}` : '';

// En la web el vídeo no se sube a ningún sitio: se elige en este ordenador y la página que nos contiene lo abre.
let gotVideo = false;
export async function pickVideo() { const file = await pickFile('video/*'); if (file) { window.parent.postMessage({ padel: 'video', id: MID, file }, location.origin); toast('Abriendo el vídeo…', { kind: 'info' }); } }
if (WEB) addEventListener('message', e => {
  if (e.origin !== location.origin || (e.data?.id && e.data.id !== MID)) return;
  if (e.data?.padel === 'video-ok') { gotVideo = true; ctx.refresh(); if (!ctx.dirty?.()) ctx.reload?.(); }
  else if (e.data?.padel === 'video-error') oops(new Error(e.data.detail || 'No se ha podido abrir ese vídeo'));
});
const PICK = { label: 'Elegir el vídeo', icon: 'film', run: pickVideo };

// Por qué no se puede ver el vídeo todavía (o null si se puede)
export function noVideo() {
  if (WEB) return ctx.status?.has?.proxy || gotVideo ? null : { title: 'Elige el vídeo de este partido', text: 'El que está en el ordenador donde lo analizaste, o una copia. No se sube a ningún sitio: se abre aquí mismo.', action: PICK };
  const s = step('ingest');
  if (ctx.status?.has?.proxy && s?.state !== 'en curso') return null;
  if (s?.state === 'en curso' || s?.state === 'en cola') return { title: 'Preparando el vídeo', text: 'Se está creando la copia ligera que se ve aquí. En cuanto acabe este paso aparecerá sola.' };
  if (!ctx.status?.videos_ok) return { title: 'Falta la copia ligera del vídeo', text: 'Para crearla hace falta el vídeo original, y ahora mismo no se encuentra. Conecta el disco donde está o búscalo.', action: { label: 'Buscar los vídeos', icon: 'search', run: () => import('./relocate.js').then(m => m.relocate()) } };
  return { title: 'Falta la copia ligera del vídeo', text: 'Es la que se ve en la aplicación. Se crea a partir del original, que no se toca. Suele tardar unos minutos.', action: { label: 'Crear la copia', icon: 'film', run: () => run(['ingest']) } };
}
export const videoOpts = (more = {}) => { const m = noVideo(); return m ? { ...more, missing: m } : { ...more, src: BASE + '/video', ...(WEB && { retry: PICK }) }; };

// Lo que falta para que haya puntos que revisar
export const waitPoints = what => html`<div class="page"><div class="card empty"><h2>${what}</h2><p>${WEB ? 'Este partido se exportó sin analizar. Analízalo con el programa del ordenador y expórtalo otra vez.' : busy() ? 'El análisis está en marcha. Cuando acabe de detectar los puntos podrás empezar aquí.' : 'Antes hay que analizar el vídeo para encontrar los puntos.'}</p>${WEB ? html`<a class="btn main" href="${ROOT}/">Todos los partidos</a>` : html`<a class="btn main" href="#resumen">Ver el análisis</a>`}</div></div>`;
