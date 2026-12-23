// Python (Pyodide) con el mismo código que el programa: atiende cada petición como si fuera el servidor local.
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v@PYODIDE@/full/pyodide.mjs';

const ROOT = new URL('app', self.location).pathname;
let py, handle;
const sync = load => new Promise((ok, bad) => py.FS.syncfs(load, e => e ? bad(e) : ok()));
const progress = (progress, pct) => postMessage({ progress, pct });

const started = (async () => {
  progress('Descargando Python…', 10);
  py = await loadPyodide();
  progress('Descargando las herramientas de cálculo…', 35);
  await py.loadPackage(['numpy', 'pandas', 'pyarrow', 'pydantic', 'fastapi'], { messageCallback: () => {} });
  progress('Cargando la aplicación…', 80);
  py.unpackArchive(await (await fetch('padel.zip?v=@BUILD@')).arrayBuffer(), 'zip', { extractDir: '/padel' });
  py.FS.mkdirTree('/data'); py.FS.mount(py.FS.filesystems.IDBFS, {}, '/data');
  await sync(true);
  py.globals.set('ROOT', ROOT);
  handle = await py.runPythonAsync(await (await fetch('server.py?v=@BUILD@')).text());
  progress('Listo', 100); postMessage({ ready: true });
})().catch(e => postMessage({ fatal: String(e.message || e).trim().split('\n').pop() }));

let queue = Promise.resolve(), report = false;
async function work(m) {
  await started;
  if (m.kind === 'videos') { await py.globals.get('mark_videos')(m.ids); return { n: m.n }; }
  if (/\/informe\.pdf$/.test(m.path) && !report) {       // los gráficos del PDF pesan: solo si se piden
    await py.loadPackage(['matplotlib', 'pillow'], { messageCallback: () => {} });
    py.unpackArchive(await (await fetch('extra.zip?v=@BUILD@')).arrayBuffer(), 'zip', { extractDir: '/extra' }); report = true;
  }
  const [status, headers, body] = await handle(m.method, m.path, m.query, m.type, m.body ?? undefined);
  if (m.method !== 'GET') await sync(false);
  return { n: m.n, status, headers, body };
}
onmessage = e => { queue = queue.then(() => work(e.data)).then(r => postMessage(r), err => postMessage({ n: e.data.n, error: String(err.message || err).trim().split('\n').pop() })); };
