// Lo común a todas las pantallas: textos seguros, llamadas al servidor, avisos, diálogos e iconos.

// ── dónde está puesta la aplicación ──
// ROOT: prefijo de todas las direcciones ('' en el ordenador; '/padel-recortes/app' en la web). WEB: el servidor corre
// dentro del navegador, así que no hay discos que mirar ni análisis que lanzar.
export const ROOT = (document.documentElement.dataset.root || '').replace(/\/+$/, '');
export const WEB = document.documentElement.dataset.mode === 'web';
// Direcciones que manda el servidor (`file.url`): se les pone el prefijo si no lo traen
export const abs = u => ROOT && u.startsWith('/') && !u.startsWith(ROOT + '/') ? ROOT + u : u;

// ── HTML seguro ──
// html`<b>${x}</b>` escapa siempre x, salvo que x venga de otro html`…` (o sea una lista de ellos).
class Safe { constructor(s) { this.s = s; } toString() { return this.s; } }
const ENT = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export const esc = v => String(v).replace(/[&<>"']/g, c => ENT[c]);
const val = v => v === null || v === undefined || v === false || v === true ? '' : v instanceof Safe ? v.s : Array.isArray(v) ? v.map(val).join('') : esc(v);
// Un sí/no como valor entero de un atributo (aria-pressed="${x}") sale «true» o «false»; suelto, no sale nada.
export const html = (parts, ...vs) => new Safe(parts.reduce((a, p, i) => { const v = vs[i - 1]; return a + (typeof v === 'boolean' && a.endsWith('="') ? v : val(v)) + p; }));
export const put = (el, h) => { el.innerHTML = val(h); return el; };
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export function make(h) { const t = document.createElement('template'); t.innerHTML = val(h).trim(); return t.content.firstElementChild; }

// ── iconos (trazo, 24×24) ──
const PATHS = {
  home: 'M3 11l9-7 9 7M5 10v10h14V10M10 20v-6h4v6', plus: 'M12 5v14M5 12h14', minus: 'M5 12h14', check: 'M4 12.5l5 5L20 6.5', x: 'M6 6l12 12M18 6L6 18',
  back: 'M19 12H5M11 6l-6 6 6 6', next: 'M5 12h14M13 6l6 6-6 6', right: 'M9 5l7 7-7 7', down: 'M5 9l7 7 7-7', up: 'M12 20V5M6 11l6-6 6 6',
  play: 'M7 4.5v15l12.5-7.5z', pause: 'M8 5v14M16 5v14', rew: 'M11 6l-7 6 7 6zM20 6l-7 6 7 6z', ffw: 'M13 6l7 6-7 6zM4 6l7 6-7 6z',
  prevp: 'M19 5v14l-11-7zM5 5v14', nextp: 'M5 5v14l11-7zM19 5v14', loud: 'M4 9v6h4l5 4V5L8 9zM16.5 9a4 4 0 010 6M19 6.5a8 8 0 010 11', mute: 'M4 9v6h4l5 4V5L8 9zM17 9.5l5 5M22 9.5l-5 5',
  full: 'M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5', flag: 'M5 21V4h13l-3 4.5 3 4.5H5', stop: 'M6 6h12v12H6z',
  court: 'M4 3h16v18H4zM4 12h16M4 7.5h16M4 16.5h16M12 7.5v9', users: 'M9 11a3.5 3.5 0 100-7 3.5 3.5 0 000 7zM2.5 20c0-3.6 2.9-6 6.5-6s6.5 2.4 6.5 6M16 4.5a3.5 3.5 0 010 6.5M18 14.5c2.2.8 3.5 2.8 3.5 5.5',
  film: 'M3 5h18v14H3zM7.5 5v14M16.5 5v14M3 9.7h4.5M3 14.3h4.5M16.5 9.7H21M16.5 14.3H21', help: 'M12 21a9 9 0 100-18 9 9 0 000 18zM9.3 9.3a2.8 2.8 0 115 1.8c-.9 1-2.3 1.4-2.3 3M12 17.2v.1',
  trophy: 'M7 4h10v6a5 5 0 01-10 0zM7 6H4c0 3.5 1 5 3.2 5M17 6h3c0 3.5-1 5-3.2 5M12 15v3M8 21h8M9.5 18h5', chart: 'M4 20h16M7 20v-7M12 20V6M17 20v-10',
  list: 'M8 6h12M8 12h12M8 18h12M4 6h.01M4 12h.01M4 18h.01', gear: 'M4 7h9M17 7h3M4 17h3M11 17h9M15 9.5a2.5 2.5 0 100-5 2.5 2.5 0 000 5zM9 19.5a2.5 2.5 0 100-5 2.5 2.5 0 000 5z',
  ball: 'M12 21a9 9 0 100-18 9 9 0 000 18zM5.5 5.8c3.2 3.2 3.2 9.2 0 12.4M18.5 5.8c-3.2 3.2-3.2 9.2 0 12.4', trash: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5',
  edit: 'M4 20l1-4L16.5 4.5l3 3L8 19zM14 7l3 3', folder: 'M3 6h6l2 2.5h10V19H3z', disk: 'M3 13h18v6H3zM3 13l3-8h12l3 8M17 16h.01', down2: 'M12 4v11M7 10.5l5 5 5-5M4 20h16',
  undo: 'M9 14L4 9l5-5M4 9h10a6 6 0 010 12h-3', redo: 'M20 5v5h-5M20 10a8.2 8.2 0 10.2 4.5', alert: 'M12 3.5L22 20H2zM12 10v4.5M12 17.3v.1', info: 'M12 21a9 9 0 100-18 9 9 0 000 18zM12 11v5.5M12 7.6v.1',
  clock: 'M12 21a9 9 0 100-18 9 9 0 000 18zM12 7v5.5l3.5 2', wait: 'M12 3a9 9 0 109 9', sun: 'M12 16a4 4 0 100-8 4 4 0 000 8zM12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M5 5l1.7 1.7M17.3 17.3L19 19M5 19l1.7-1.7M17.3 6.7L19 5',
  moon: 'M20 14.5A8.5 8.5 0 119.5 4a7 7 0 0010.5 10.5z', keys: 'M3 6h18v12H3zM7 10h.01M11 10h.01M15 10h.01M8 14h8', more: 'M5 12h.01M12 12h.01M19 12h.01', cut: 'M12 3v18M8 8l-4 4 4 4M16 8l4 4-4 4',
  save: 'M12 3a9 9 0 109 9M8.5 11.5l3 3L21 5', power: 'M12 3v9M6.5 6.8a8 8 0 1011 0', swap: 'M4 8h15M15 4l4 4-4 4M20 16H5M9 12l-4 4 4 4', search: 'M11 18a7 7 0 100-14 7 7 0 000 14zM16 16l5 5', circle: 'M12 21a9 9 0 100-18 9 9 0 000 18z',
  doc: 'M6 3h8l4 4v14H6zM14 3v4h4M9 12h6M9 16h6',
};
export const icon = (n, cls = '') => new Safe(`<svg class="ico ${cls}" viewBox="0 0 24 24" aria-hidden="true"><path d="${PATHS[n] || PATHS.circle}"/></svg>`);

// líneas de una pista en perspectiva: el adorno de las cabeceras y el hueco cuando no hay foto
export const courtArt = (cls = '') => new Safe(`<svg class="${cls}" viewBox="0 0 640 220" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
  <path d="M225 40H415L600 232H40z" fill="#1f6bbd"/><g fill="none" stroke="#fff" stroke-opacity=".6" stroke-width="2.5"><path d="M225 40H415L600 232H40zM211 55H429M128 142H512M320 55V142"/></g>
  <path d="M176 91H464" stroke="#fff" stroke-width="4" stroke-opacity=".85"/><path d="M176 91V73H464V91" fill="#0a1f33" fill-opacity=".45" stroke="#cfe2f7" stroke-opacity=".7" stroke-width="1.5"/>
  <circle cx="416" cy="116" r="7" fill="#dcea3d"/></svg>`);

// ── textos ──
export const clock = s => { s = Math.max(0, Math.round(s || 0)); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = String(s % 60).padStart(2, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${x}` : `${m}:${x}`; };
export const clock1 = s => { const t = Math.round(Math.max(0, s || 0) * 10); return clock(Math.floor(t / 10)) + ',' + t % 10; };
export const lasts = s => { if (s === null || s === undefined) return ''; const m = Math.round(s / 60);
  return s < 50 ? `${Math.round(s)} s` : m < 60 ? `${m} min` : `${Math.floor(m / 60)} h${m % 60 ? ` ${m % 60} min` : ''}`; };
export const bytes = b => b >= 1e9 ? `${(b / 1e9).toFixed(1).replace('.', ',')} GB` : b >= 1e6 ? `${Math.round(b / 1e6)} MB` : `${Math.max(1, Math.round(b / 1e3))} kB`;
export const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
export function day(iso, opts = { day: 'numeric', month: 'long', year: 'numeric' }) {
  if (!iso) return ''; const d = new Date(/^\d{4}-\d\d-\d\d$/.test(iso) ? iso + 'T12:00' : typeof iso === 'number' ? iso * 1000 : iso);
  return isNaN(d) ? '' : d.toLocaleDateString('es-ES', opts);
}
export const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
export const pair = names => (names || []).join(' y ');
// segundos → "mm:ss" / "h:mm:ss" y al revés; lanza si no se entiende
export function parseClock(v) {
  v = v.trim(); if (!v) return null;
  const p = v.replace(',', '.').split(':').map(x => x.trim() === '' ? NaN : Number(x));
  if (p.some(x => isNaN(x) || x < 0) || p.length > 3) throw new Error(`«${v}» no es un tiempo: usa mm:ss o h:mm:ss`);
  return p.reduce((a, x) => a * 60 + x, 0);
}

// ── servidor ──
const GONE = WEB ? 'La página no responde. Recárgala: lo que has respondido está guardado.' : 'La aplicación no responde. Si la has cerrado, vuelve a abrirla.';
export class ApiError extends Error { constructor(msg, status, data) { super(cap(msg)); this.status = status; this.data = data; } }
// `path` va sin prefijo: call('/api/matches'). Un archivo (Blob) se manda tal cual; lo demás, como JSON.
export async function call(path, method = 'GET', body) {
  let r;
  try {
    r = await fetch(abs(path), { method, cache: 'no-store', ...(body === undefined ? {} : body instanceof Blob ? { headers: { 'content-type': 'application/octet-stream' }, body } : { headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }) });
  } catch { throw new ApiError(GONE, 0); }
  const text = await r.text(); let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { /* no era JSON */ }
  if (!r.ok) {
    const d = data?.detail;
    throw new ApiError(typeof d === 'string' ? d : Array.isArray(d) ? d.map(x => x.msg || String(x)).join('; ') : r.status >= 500 ? 'Ha fallado algo dentro de la aplicación. Inténtalo otra vez.' : `No se ha podido (error ${r.status})`, r.status, data);
  }
  return data;
}
export const seg = encodeURIComponent;

// ── archivos ──
// Pide un archivo con el selector del sistema. null si se cancela.
export const pickFile = accept => new Promise(done => {
  const i = make(html`<input type="file" accept="${accept}" hidden>`); document.body.append(i);
  const end = f => { i.remove(); done(f); };
  i.onchange = () => end(i.files[0] || null); i.oncancel = () => end(null); i.click();
});
// Descarga pasando por fetch: así un fallo se explica, y en la web lo sirve el propio navegador.
export async function download(path, name) {
  let r; try { r = await fetch(abs(path), { cache: 'no-store' }); } catch { throw new ApiError(GONE, 0); }
  if (!r.ok) throw new ApiError((await r.json().catch(() => ({}))).detail || `No se ha podido descargar (error ${r.status})`, r.status);
  const cd = r.headers.get('content-disposition') || '', u8 = /filename\*=utf-8''([^;]+)/i.exec(cd), q = /filename="?([^";]+)"?/i.exec(cd);
  const a = document.createElement('a'), u = URL.createObjectURL(await r.blob());
  a.href = u; a.download = u8 ? decodeURIComponent(u8[1]) : q ? q[1] : name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 60000);
}
export const exportMatch = async (id, b) => {
  if (b) b.disabled = true;
  try { await download(`/m/${seg(id)}/export`, id + '.padel'); toast(WEB ? 'Partido descargado. En el ordenador, ábrelo con «Importar respuestas»' : 'Partido exportado, con tus respuestas y sin el vídeo'); } catch (e) { oops(e); }
  if (b) b.disabled = false;
};
export const PADEL_FILE = '.padel,application/zip,application/octet-stream';
// En la web no hay análisis que lanzar: lo siguiente es lo primero que quede por responder
export const webNext = m => !m.points ? { tab: 'resumen', text: 'Abrir' } : m.doubts ? { tab: 'dudosos', text: 'Revisar los puntos dudosos' } : m.named === false ? { tab: 'partido', text: 'Poner los jugadores' }
  : m.answered < m.points ? { tab: 'ganador', text: m.answered ? 'Seguir diciendo quién ganó' : 'Decir quién ganó' } : { tab: 'resultados', text: 'Ver las estadísticas' };

// Las respuestas van en fila: pulsar dos teclas seguidas no pierde la segunda. Si una falla (devuelve false), las que
// esperaban detrás se tiran, porque irían a parar a otro punto.
export function line() {
  let last = Promise.resolve(), gen = 0;
  return fn => { const g = gen; return last = last.then(() => g === gen ? fn() : null).then(r => { if (r === false) gen++; }, e => { gen++; oops(e); }); };
}

// Un solo sondeo que nunca se solapa: espera a que acabe uno para programar el siguiente, y con la pestaña oculta se para.
export function poll(fn, every) {
  let timer = null, busy = false, again = false, dead = false;
  const go = async () => {
    clearTimeout(timer);
    if (dead) return;
    if (busy) { again = true; return; }
    busy = true;
    try { await fn(); offline(false); } catch (e) { if (e.status === 0) offline(true); else if (!(e instanceof ApiError)) console.error(e); }
    busy = false;
    if (again) { again = false; return go(); }
    if (!document.hidden && !dead) timer = setTimeout(go, every());
  };
  const vis = () => { if (document.hidden) clearTimeout(timer); else go(); };
  document.addEventListener('visibilitychange', vis);
  go();
  return { now: go, stop() { dead = true; clearTimeout(timer); document.removeEventListener('visibilitychange', vis); } };
}
let off = null;
export function offline(on) {
  if (on && !off) { off = make(html`<div id="offline" role="alert">${WEB ? GONE : 'La aplicación no responde. Si la has cerrado, vuelve a abrirla: esta página se conectará sola.'}</div>`); document.body.append(off); }
  if (!on && off) { off.remove(); off = null; }
}

// ── avisos ──
export function toast(text, { kind = 'ok', action, onAction, ms } = {}) {
  let box = $('#toasts');
  if (!box) { box = make(html`<div id="toasts" aria-live="polite"></div>`); document.body.append(box); }
  const host = $$('dialog[open]').at(-1) || document.body; if (box.parentElement !== host) host.append(box);   // por encima del diálogo abierto
  const t = make(html`<div class="toast ${kind}" ${kind === 'bad' ? html`role="alert"` : ''}>${icon(kind === 'bad' ? 'alert' : kind === 'ok' ? 'check' : 'info')}<span class="grow">${text}</span>
    ${action ? html`<button class="link" data-a>${action}</button>` : ''}${kind === 'bad' ? html`<button class="btn ghost icon sm" data-x aria-label="Cerrar">${icon('x')}</button>` : ''}</div>`);
  const kill = () => t.remove();
  $('[data-a]', t)?.addEventListener('click', () => { kill(); onAction?.(); });
  $('[data-x]', t)?.addEventListener('click', kill);
  box.append(t); while (box.children.length > 3) box.firstElementChild.remove();
  setTimeout(kill, ms || (kind === 'bad' ? 9000 : action ? 6500 : 3200));
}
export const oops = e => { if (!(e instanceof ApiError)) console.error(e); toast(e.message || String(e), { kind: 'bad' }); };

// al fallar un guardado, que quede claro que la respuesta NO está puesta
export const unsaved = e => { if (!(e instanceof ApiError)) console.error(e); toast(`No se ha guardado: ${e.message}`, { kind: 'bad' }); };

// ── diálogos propios ──
// Devuelve el `value` del botón pulsado, o null si se cierra. `setup(dlg, close)` engancha el contenido.
export function dialog({ title, body, actions = [], cls = '', setup, dismiss = true }) {
  return new Promise(done => {
    const d = make(html`<dialog class="${cls}" aria-labelledby="dlg-t"><header><h2 id="dlg-t">${title}</h2>${dismiss ? html`<button class="btn ghost icon" data-close aria-label="Cerrar">${icon('x')}</button>` : ''}</header>
      <div class="body">${body}</div>${actions.length ? html`<footer>${actions.map((a, i) => html`<button class="btn ${a.kind || ''}" data-i="${i}">${a.icon ? icon(a.icon) : ''}${a.label}</button>`)}</footer>` : ''}</dialog>`);
    let out = null;
    const close = v => { out = v ?? null; d.close(); };
    $('[data-close]', d)?.addEventListener('click', () => close(null));
    $$('footer [data-i]', d).forEach(b => b.addEventListener('click', () => close(actions[+b.dataset.i].value ?? null)));
    d.addEventListener('cancel', e => { if (!dismiss || e.target !== d) e.preventDefault(); });
    d.addEventListener('close', () => { const t = $('#toasts', d); if (t) document.body.append(t); d.remove(); done(out); });
    document.body.append(d); d.showModal();
    if (setup) setup(d, close); else ($('footer .main', d) || $('footer button', d))?.focus();      // Intro acepta; en lo peligroso, cancela
  });
}
export const ask = (title, body, yes = 'Aceptar', { kind = 'main', no = 'Cancelar' } = {}) =>
  dialog({ title, body: body instanceof Safe ? body : html`<p>${body}</p>`, actions: [{ label: no, value: false }, { label: yes, value: true, kind }] }).then(Boolean);
export const askText = (title, label, value, yes = 'Guardar') => dialog({
  title, body: html`<form><label class="field"><span>${label}</span><input type="text" value="${value}" maxlength="120"></label></form>`,
  actions: [{ label: 'Cancelar' }],
  setup(d, close) {
    const i = $('input', d), ok = make(html`<button class="btn main">${yes}</button>`), go = e => { e?.preventDefault(); if (i.value.trim()) close(i.value.trim()); else i.focus(); };
    $('footer', d).append(ok); ok.onclick = go; $('form', d).onsubmit = go; i.focus(); i.select();
  },
});
export function menu(anchor, items) {
  $('.menu')?.remove();
  const m = make(html`<div class="menu" role="menu">${items.map((it, i) => html`<button role="menuitem" data-i="${i}" class="${it.kind || ''}">${icon(it.icon)}${it.label}</button>`)}</div>`);
  document.body.append(m);
  const r = anchor.getBoundingClientRect();
  m.style.left = Math.max(8, Math.min(innerWidth - m.offsetWidth - 8, r.right - m.offsetWidth)) + 'px';
  m.style.top = (r.bottom + m.offsetHeight + 8 > innerHeight ? r.top - m.offsetHeight - 4 : r.bottom + 4) + 'px';
  const bs = $$('button', m); bs[0].focus();
  const kill = () => { m.remove(); removeEventListener('pointerdown', away, true); removeEventListener('keydown', key, true); removeEventListener('scroll', kill, true); };
  const away = e => { if (!m.contains(e.target)) kill(); };
  const key = e => { const i = bs.indexOf(document.activeElement);
    if (e.key === 'Escape') { kill(); anchor.focus(); } else if (e.key === 'ArrowDown') bs[(i + 1) % bs.length].focus(); else if (e.key === 'ArrowUp') bs[(i + bs.length - 1) % bs.length].focus(); else return;
    e.preventDefault(); e.stopPropagation(); };
  bs.forEach((b, i) => b.onclick = () => { kill(); items[i].run(); });
  addEventListener('pointerdown', away, true); addEventListener('keydown', key, true); addEventListener('scroll', kill, true);
}

export function shortcuts(groups) {
  return dialog({ title: 'Atajos de teclado', cls: 'wide', body: html`<div class="stack">${groups.map(([t, rows]) => html`<div><h3 style="margin:6px 0 10px">${t}</h3><dl class="keys">${rows.map(([k, d]) =>
    html`<dt>${k.split(' ').map(x => html`<kbd>${x}</kbd> `)}</dt><dd>${d}</dd>`)}</dl></div>`)}</div>` });
}

// ── tema ──
export const theme = () => document.documentElement.dataset.theme || 'dark';
export function toggleTheme() {
  const t = theme() === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = t;
  try { localStorage.setItem('padel-tema', t); } catch { /* sin almacenamiento */ }
  dispatchEvent(new Event('tema'));
  return t;
}
export const remember = { get(k, d) { try { return localStorage.getItem('padel-' + k) ?? d; } catch { return d; } }, set(k, v) { try { localStorage.setItem('padel-' + k, v); } catch { /* da igual */ } } };

// ¿Se está escribiendo o hay un diálogo abierto? Entonces los atajos no hacen nada.
export const typing = e => e.ctrlKey || e.altKey || e.metaKey || !!$('dialog[open]') || !!$('.menu') ||
  (e.target instanceof Element && !!e.target.closest('input:not([type=checkbox]):not([type=range]):not([type=radio]), select, textarea, [contenteditable]'));

// ── marcador ──
// quién ganó un set ya acabado (6-3, 7-6, 10-8…); a medias, nadie todavía
const won = ([a, b]) => Math.max(a, b) < 6 || (Math.abs(a - b) < 2 && Math.max(a, b) !== 7) ? null : a > b ? 'A' : 'B';
export function setsBoard(teams, result) {
  return html`<div class="score">${['A', 'B'].map((t, i) => html`<div class="t ${t}"><span class="n" title="${pair(teams?.[t])}">${pair(teams?.[t])}</span>${(result || []).map(s =>
    html`<span class="s ${won(s) === t ? 'w' : ''}">${s[i]}</span>`)}</div>`)}</div>`;
}
// "[7-6 3-6] 2-1 30-15" → {sets, games, points}
export function parseScore(str) {
  const m = /^(?:\[(.*)\] )?(\d+)-(\d+) (.+)$/.exec(str || ''); if (!m) return null;
  const pts = m[4].replace(/^TB\s*/i, '').split('-');
  return { sets: (m[1] || '').split(' ').filter(Boolean).map(s => s.split('-').map(Number)), games: [+m[2], +m[3]], points: pts.length === 2 ? pts : ['', ''] };
}
export function liveBoard(teams, str, server) {
  const s = parseScore(str); if (!s) return html`<b>${str}</b>`;
  return html`<div class="score">${['A', 'B'].map((t, i) => html`<div class="t ${t}"><span class="n">${pair(teams[t])}</span>${server === t ? html`<span class="srv" title="Saca"></span>` : ''}${s.sets.map(x =>
    html`<span class="s ${won(x) === t ? 'w' : ''}">${x[i]}</span>`)}<span class="s g">${s.games[i]}</span><span class="s p">${s.points[i]}</span></div>`)}</div>`;
}
