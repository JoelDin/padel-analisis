// La página principal: arranca Python en un worker y muestra dentro la misma interfaz que el programa del ordenador.
const $ = id => document.getElementById(id);
const say = (msg, pct) => { $('msg').textContent = msg; if (pct) document.querySelector('#bar i').style.width = pct + '%'; };
function fail(msg) { $('boot').classList.add('bad'); $('hint').hidden = true; $('retry').hidden = false; say(msg); }
$('retry').onclick = () => location.reload();

// ── vídeos: en el almacén privado del navegador (los importados) o en el fichero que se ha elegido (solo esta vez) ──
const videos = new Map();
const store = async () => (await navigator.storage.getDirectory()).getDirectoryHandle('videos', { create: true });
async function loadVideos() {
  try { for await (const [name, h] of (await store()).entries()) { const f = await h.getFile(); if (f.size) videos.set(decodeURIComponent(name), f); } }      // vacío: no cupo al guardarlo
  catch { /* sin almacén: solo en memoria */ }
}
async function keepVideo(id, blob) {
  videos.set(id, blob);
  try {
    const { quota = 0, usage = 0 } = await navigator.storage.estimate();
    if (blob.size > (quota - usage) * 0.9) return;
    navigator.storage.persist?.();
    const h = await (await store()).getFileHandle(encodeURIComponent(id), { create: true }), w = await h.createWritable();
    await blob.stream().pipeTo(w);
    videos.set(id, await h.getFile());
  } catch (e) { console.warn('el vídeo se queda solo para esta vez', e); }
}

// ── Python ──
let worker, seq = 0; const waiting = new Map();
const py = msg => new Promise((ok, bad) => { const n = ++seq; waiting.set(n, [ok, bad]); worker.postMessage({ n, ...msg }); });
function startPython() {
  worker = new Worker('worker.js', { type: 'module' });
  return new Promise((ok, bad) => {
    worker.onerror = e => bad(new Error(e.message || 'no se ha podido descargar Python'));
    worker.onmessage = e => {
      const m = e.data;
      if (m.progress) say(m.progress, m.pct); else if (m.ready) ok(); else if (m.fatal) bad(new Error(m.fatal));
      else { const w = waiting.get(m.n); waiting.delete(m.n); m.error ? w?.[1](new Error(m.error)) : w?.[0](m); }
    };
  });
}
async function http({ method, path, query = '', type = '', body = null }) {
  return py({ kind: 'http', method, path, query, type, body: body ? new Uint8Array(await body.arrayBuffer()) : null });
}

// ── importar: el .padel es un zip con `datos.zip` y `video.mp4` sin comprimir; se leen a trozos, sin cargar el vídeo ──
async function entries(file) {
  const tail = new DataView(await file.slice(-Math.min(file.size, 66000)).arrayBuffer());
  let e = tail.byteLength - 22; while (e >= 0 && tail.getUint32(e, true) !== 0x06054b50) e--;
  if (e < 0) return {};
  const n = tail.getUint16(e + 10, true), size = tail.getUint32(e + 12, true), at = tail.getUint32(e + 16, true);
  const cd = new DataView(await file.slice(at, at + size).arrayBuffer()), out = {};
  for (let i = 0, p = 0; i < n && p + 46 <= cd.byteLength && cd.getUint32(p, true) === 0x02014b50; i++) {
    const method = cd.getUint16(p + 10, true), len = cd.getUint32(p + 20, true), nl = cd.getUint16(p + 28, true), xl = cd.getUint16(p + 30, true), cl = cd.getUint16(p + 32, true), off = cd.getUint32(p + 42, true);
    const name = new TextDecoder().decode(new Uint8Array(cd.buffer, p + 46, nl));
    if (method === 0) { const lh = new DataView(await file.slice(off, off + 30).arrayBuffer()); const s = off + 30 + lh.getUint16(26, true) + lh.getUint16(28, true); out[name] = file.slice(s, s + len); }
    p += 46 + nl + xl + cl;
  }
  return out;
}
async function importMatch(file) {
  const z = await entries(file), r = await http({ method: 'POST', path: '/api/import', body: z['datos.zip'] || file });
  if (r.status === 200 && z['video.mp4']) {
    const { id } = JSON.parse(new TextDecoder().decode(r.body));
    await keepVideo(id, z['video.mp4'].slice(0, z['video.mp4'].size, 'video/mp4')); await py({ kind: 'videos', ids: [...videos.keys()] });
  }
  return r;
}
async function demo() {
  const has = await http({ method: 'GET', path: '/api/matches/ejemplo' });
  if (has.status === 200) return { ...has, body: new TextEncoder().encode('{"id":"ejemplo"}') };
  const r = await fetch('ejemplo.padel'); if (!r.ok) throw new Error('no se ha podido descargar el ejemplo');
  return importMatch(await r.blob());
}

let decide; const owner = new Promise(ok => { decide = ok; });       // ¿es esta la pestaña que tiene Python?
navigator.serviceWorker?.addEventListener('message', async e => {
  const m = e.data, port = e.ports[0]; if (!port) return;
  if (!await owner) return port.postMessage({ skip: true, error: 'está abierta en otra pestaña' });
  try {
    if (m.kind === 'video') return port.postMessage({ blob: videos.get(m.id) || null });
    const r = m.method === 'POST' && m.path === '/api/import' ? await importMatch(m.body) : m.method === 'POST' && m.path === '/api/demo' ? await demo() : await http(m);
    port.postMessage({ status: r.status, headers: r.headers, body: r.body });
  } catch (err) { port.postMessage({ error: err.message }); }
});
addEventListener('message', async e => {        // la interfaz pide usar un vídeo de este ordenador
  if (e.origin !== location.origin || e.data?.padel !== 'video' || !(e.data.file instanceof Blob)) return;
  videos.set(e.data.id, e.data.file); await py({ kind: 'videos', ids: [...videos.keys()] });
  e.source.postMessage({ padel: 'video-ok', id: e.data.id }, location.origin);
});

async function boot() {
  if (!('serviceWorker' in navigator) || !window.WebAssembly) return fail('Este navegador no puede abrir la aplicación. Prueba con Chrome, Edge, Firefox o Safari actualizados (y sin modo privado).');
  // una sola pestaña a la vez: dos escribirían los mismos datos y se perderían respuestas
  if (navigator.locks && !await new Promise(ok => navigator.locks.request('padel', { ifAvailable: true }, l => { ok(!!l); return l && new Promise(() => {}); })))
    { decide(false); return fail('Ya la tienes abierta en otra pestaña. Ciérrala y reintenta.'); }
  decide(true);
  try {
    await navigator.serviceWorker.register('sw.js');
    await navigator.serviceWorker.ready;
    if (!navigator.serviceWorker.controller) await new Promise(ok => { navigator.serviceWorker.addEventListener('controllerchange', ok, { once: true }); setTimeout(ok, 3000); });
    await Promise.all([startPython(), loadVideos()]);
    await py({ kind: 'videos', ids: [...videos.keys()] });
  } catch (e) { console.error(e); return fail('No se ha podido arrancar: ' + e.message + '. Comprueba la conexión y reintenta.'); }
  const f = document.createElement('iframe'), h = location.hash.slice(1);
  f.title = 'Padel Recortes'; f.allow = 'fullscreen; autoplay'; f.src = h.startsWith('app/') ? h : 'app/';
  // la dirección sigue a la pantalla que se ve: al recargar se vuelve a ella, no a la lista de partidos
  const keep = () => { try { const base = new URL('./', location.href).href, at = f.contentWindow.location.href; if (at.startsWith(base + 'app/')) history.replaceState(null, '', at === base + 'app/' ? base : base + '#' + at.slice(base.length)); } catch { /* */ } };
  f.onload = () => { $('boot').hidden = true; keep(); try { document.title = f.contentDocument.title; f.contentWindow.addEventListener('hashchange', keep); f.contentWindow.focus(); } catch { /* */ } };
  document.body.append(f);
}
boot();
