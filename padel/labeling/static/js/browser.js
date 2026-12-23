// Explorador de carpetas y discos: para elegir los vídeos de un partido o la carpeta donde buscarlos.
import { html, put, icon, $, $$, call, clock, bytes, day, plural, toast, ROOT } from './core.js';

const q = encodeURIComponent;
const infos = new Map();            // ruta → {duration, …}, para no preguntar dos veces lo mismo
let chain = Promise.resolve();      // de uno en uno: el disco externo no da para más
export function videoInfo(path) {
  if (!infos.has(path)) infos.set(path, chain = chain.catch(() => {}).then(() => call('/api/video_info?path=' + q(path)).catch(() => null)));
  return infos.get(path);
}

// pick: 'videos' (varios) o 'folder'. onChange(seleccionados | carpeta actual). openMatch(id): al pulsar uno ya usado.
export function browser(el, { pick = 'videos', onChange, openMatch }) {
  let cur = null, sel = new Map(), token = 0;
  put(el, html`<div class="browser"><div class="places"></div><div class="files"><div class="crumbs"></div><div class="flist" tabindex="-1"></div></div></div>`);
  const list = $('.flist', el);
  const order = () => [...sel.values()].sort((a, b) => a.name.localeCompare(b.name, 'es', { numeric: true }));

  async function open(path) {
    const mine = ++token; list.setAttribute('aria-busy', 'true');
    const slow = setTimeout(() => put(list, html`<div class="empty">${icon('wait', 'spin')}<p>Abriendo la carpeta…</p></div>`), 350);
    let r;
    try { r = await call('/api/browse' + (path ? '?path=' + q(path) : '')); }
    catch (e) {
      clearTimeout(slow); if (mine !== token) return;
      if (!cur) { put(list, html`<div class="note bad">${icon('alert')}<div class="grow"><b>No se puede abrir la carpeta</b>${e.message}</div></div>`); if (path) open(); } else { toast(e.message, { kind: 'bad' }); draw(); }
      return;
    }
    clearTimeout(slow); if (mine !== token) return;
    cur = r; draw(); list.scrollTop = 0; if (pick === 'folder') onChange?.(cur);
  }
  function draw() {
    list.removeAttribute('aria-busy');
    // el sitio más concreto que contiene la carpeta actual
    const here = [...cur.places].filter(p => cur.path === p.path || cur.path.startsWith(p.path.replace(/\/$/, '') + '/')).sort((a, b) => b.path.length - a.path.length)[0];
    put($('.places', el), cur.places.map((p, i) => html`<button type="button" data-i="${i}" class="${p === here ? 'on' : ''}" title="${p.path}">${icon(p.icon)}<span class="ell">${p.name}</span></button>`));
    $$('.places button', el).forEach(b => b.onclick = () => open(cur.places[+b.dataset.i].path));
    const base = here?.path.replace(/\/$/, '') || '', rest = cur.path.slice(base.length).split('/').filter(Boolean);
    const crumbs = [[here?.name || 'Equipo', here?.path || '/'], ...rest.map((n, i) => [n, base + '/' + rest.slice(0, i + 1).join('/')])];
    put($('.crumbs', el), html`${cur.parent ? html`<button type="button" class="btn ghost icon sm" data-up title="Subir una carpeta" aria-label="Subir una carpeta">${icon('up')}</button>` : ''}${crumbs.map(([n, p], i) =>
      html`${i ? html`<span class="muted">/</span>` : ''}<button type="button" class="ell" data-p="${p}">${n}</button>`)}`);
    $('[data-up]', el)?.addEventListener('click', () => open(cur.parent));
    $$('.crumbs [data-p]', el).forEach(b => b.onclick = () => open(b.dataset.p));
    const vids = cur.videos;
    put(list, html`${cur.dirs.length ? html`<div class="dirs">${cur.dirs.map((d, i) => html`<button type="button" data-d="${i}" title="${d.name}">${icon('folder')}<span class="grow"><span class="ell" style="display:block">${d.name}</span>${d.videos ? html`<span class="small muted">${plural(d.videos, 'vídeo', 'vídeos')}</span>` : ''}</span></button>`)}</div>` : ''}
      ${pick === 'videos' && vids.length ? html`<div class="row between" style="margin-bottom:8px"><span class="muted small">${plural(vids.length, 'vídeo', 'vídeos')} en esta carpeta</span>${vids.filter(v => !v.used_by).length > 1 ? html`<button type="button" class="btn sm" data-all>Elegir todos</button>` : ''}</div>
        <div class="vids">${vids.map((v, i) => html`<button type="button" class="vid ${v.used_by ? 'used' : ''}" data-v="${i}" title="${v.name}"><span class="th">${icon('film')}<img loading="lazy" alt="" src="${ROOT}/api/video_thumb?path=${q(v.path)}"><span class="d" hidden></span></span>
          <span class="nm"><span class="ell" style="display:block">${v.name}</span><span class="muted">${v.used_by ? 'Ya tienes este partido' : html`${day(v.mtime, { day: 'numeric', month: 'short' })} · ${bytes(v.size)}`}</span></span></button>`)}</div>` : ''}
      ${pick === 'folder' && vids.length ? html`<p class="muted">${plural(vids.length, 'vídeo', 'vídeos')} en esta carpeta: ${vids.slice(0, 6).map(v => v.name).join(', ')}${vids.length > 6 ? '…' : ''}</p>` : ''}
      ${!cur.dirs.length && !vids.length ? html`<div class="empty">${icon('folder')}<p>Aquí no hay carpetas ni vídeos.</p></div>` : pick === 'videos' && !vids.length ? html`<p class="muted">En esta carpeta no hay vídeos. Entra en la que los tenga.</p>` : ''}`);
    $$('[data-d]', list).forEach(b => b.onclick = () => open(cur.dirs[+b.dataset.d].path));
    $$('.vid img', list).forEach(i => i.onerror = () => i.remove());
    $$('[data-v]', list).forEach(b => b.onclick = () => { const v = vids[+b.dataset.v]; if (v.used_by) return openMatch?.(v.used_by, v); sel.has(v.path) ? sel.delete(v.path) : sel.set(v.path, v); marks(); onChange?.(order()); });
    $('[data-all]', list)?.addEventListener('click', () => { const free = vids.filter(v => !v.used_by), all = free.every(v => sel.has(v.path)); free.forEach(v => all ? sel.delete(v.path) : sel.set(v.path, v)); marks(); onChange?.(order()); });
    marks();
    if (pick === 'videos') { const mine = token; (async () => { for (const [i, v] of vids.entries()) { if (mine !== token || !el.isConnected) return; const inf = await videoInfo(v.path); const d = $(`[data-v="${i}"] .d`, list); if (inf && d && mine === token) { d.textContent = clock(inf.duration); d.hidden = false; } } })(); }
  }
  // número de orden de cada vídeo elegido
  function marks() {
    if (pick !== 'videos' || !cur) return;
    const o = order();
    $$('[data-v]', list).forEach(b => { const v = cur.videos[+b.dataset.v], n = o.findIndex(x => x.path === v.path); b.setAttribute('aria-pressed', n >= 0); $('.k', b)?.remove();
      if (n >= 0) $('.th', b).append(Object.assign(document.createElement('span'), { className: 'k', textContent: o.length > 1 ? n + 1 : '✓' })); });
    const a = $('[data-all]', list); if (a) a.textContent = cur.videos.filter(v => !v.used_by).every(v => sel.has(v.path)) ? 'Quitar todos' : 'Elegir todos';
  }
  open();
  return { get selected() { return order(); }, get folder() { return cur; }, open, clear() { sel.clear(); marks(); onChange?.([]); }, drop(p) { sel.delete(p); marks(); onChange?.(order()); } };
}
