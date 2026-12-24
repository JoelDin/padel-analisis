// Hace de servidor de la aplicación: lo que se pide bajo app/ (salvo app/static/, que son ficheros) se lo pasa a la
// página principal, donde corre Python. Los vídeos se sirven a trozos directamente del fichero, sin cargarlos.
const SCOPE = new URL('./', self.location).pathname, APP = SCOPE + 'app/';

// Para abrirla sin conexión: una copia de todos los ficheros de esta versión. Con red manda siempre la red. Python no
// va aquí: lo guarda el navegador, que no lo vuelve a pedir.
const CACHE = 'padel-recortes-@WEB@', FILES = [/*@FILES@*/];
self.addEventListener('install', e => { self.skipWaiting(); e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES.map(f => new Request(f, { cache: 'reload' })))).catch(() => {})); });
self.addEventListener('activate', e => e.waitUntil(Promise.all([self.clients.claim(), caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('padel-recortes-') && k !== CACHE).map(k => caches.delete(k))))])));
async function file(req) {
  try { return await fetch(req); }
  catch (e) { const r = await (await caches.open(CACHE)).match(req.mode === 'navigate' ? './' : req); if (r) return r; throw e; }
}

const text = (status, detail) => new Response(JSON.stringify({ detail }), { status, headers: { 'content-type': 'application/json' } });

async function shells() {
  const all = await self.clients.matchAll({ includeUncontrolled: true, type: 'window' });
  return all.filter(c => { const p = new URL(c.url).pathname; return p.startsWith(SCOPE) && !p.startsWith(APP); });
}
// Puede haber más de una pestaña abierta, pero solo una tiene Python: las demás contestan `skip`.
function ask(clients, msg) {
  return new Promise((ok, bad) => {
    const t = setTimeout(() => bad(new Error('sin respuesta')), 180000); let left = clients.length;
    for (const c of clients) {
      const ch = new MessageChannel();
      ch.port1.onmessage = e => { if (e.data.skip && --left) return; clearTimeout(t); e.data.error ? bad(new Error(e.data.error)) : ok(e.data); };
      c.postMessage(msg, [ch.port2]);
    }
  });
}
function range(blob, header) {
  const base = { 'accept-ranges': 'bytes', 'content-type': blob.type || 'video/mp4', 'cache-control': 'no-store' };
  const m = /^bytes=(\d*)-(\d*)$/.exec(header || '');
  if (!m || (!m[1] && !m[2])) return new Response(blob, { headers: { ...base, 'content-length': blob.size } });
  let a = m[1] ? +m[1] : Math.max(0, blob.size - +m[2]), b = m[1] && m[2] ? Math.min(+m[2], blob.size - 1) : blob.size - 1;
  if (a >= blob.size || b < a) return new Response(null, { status: 416, headers: { 'content-range': `bytes */${blob.size}` } });
  b = Math.min(b, a + 4 * 1024 * 1024 - 1);
  return new Response(blob.slice(a, b + 1), { status: 206, headers: { ...base, 'content-length': b - a + 1, 'content-range': `bytes ${a}-${b}/${blob.size}` } });
}
async function handle(req) {
  const url = new URL(req.url), clients = await shells();
  if (!clients.length) return req.mode === 'navigate' ? Response.redirect(SCOPE + '#' + url.pathname.slice(SCOPE.length) + url.hash) : text(503, 'La aplicación se ha cerrado: recarga la página.');
  const path = '/' + url.pathname.slice(APP.length), v = /^\/m\/([^/]+)\/video$/.exec(path);
  try {
    if (v) {
      const r = await ask(clients, { kind: 'video', id: decodeURIComponent(v[1]) });
      return r.blob ? range(r.blob, req.headers.get('range')) : text(404, 'Falta el vídeo de este partido: elígelo con «Elegir el vídeo».');
    }
    const body = ['GET', 'HEAD'].includes(req.method) ? null : await req.blob();
    const r = await ask(clients, { kind: 'http', method: req.method, path, query: url.search.slice(1), type: req.headers.get('content-type') || '', body });
    return new Response(r.body, { status: r.status, headers: r.headers });
  } catch (e) { return text(500, 'La aplicación no ha respondido: ' + e.message); }
}
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (u.origin !== location.origin || !u.pathname.startsWith(SCOPE)) return;
  if (u.pathname.startsWith(APP) && !u.pathname.startsWith(APP + 'static/')) e.respondWith(handle(e.request));
  else if (e.request.method === 'GET') e.respondWith(file(e.request));
});
