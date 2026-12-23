// El único reproductor de la aplicación (la copia ligera de un partido pesa varios GB: nunca hay dos cargadas) y
// la barra de tiempo que comparten las pantallas de vídeo.
import { html, put, icon, make, $, clock, remember } from './core.js';

const RATES = [0.5, 1, 1.5, 2, 3, 4, 8];
const video = document.createElement('video');
video.playsInline = true; video.preload = 'metadata';
let root = null, subs = [], stop = null, raf = 0, opts = {}, url = '', rate = Math.min(8, Math.max(0.5, +remember.get('velocidad', 1) || 1));

const emit = () => {
  const t = video.currentTime;
  if (stop !== null && t >= stop) { stop = null; video.pause(); opts.onStop?.(); }
  if (root) {
    $('.time', root).textContent = clock(t) + (video.duration ? ' / ' + clock(video.duration) : '');
    const r = $('.scrub', root); if (r && video.duration && !r.matches(':active')) r.value = t / video.duration * 1000;
  }
  subs.forEach(f => f(t));
};
const loop = () => { emit(); raf = video.paused ? 0 : requestAnimationFrame(loop); };
const play = () => video.play().catch(e => { if (e.name !== 'AbortError' && e.name !== 'NotAllowedError') console.warn(e); });
const ui = () => {
  if (!root) return;
  $('.bigplay', root).hidden = !video.paused || !!$('.msg', root);
  put($('[data-p=play]', root), icon(video.paused ? 'play' : 'pause')); $('[data-p=play]', root).setAttribute('aria-label', video.paused ? 'Reproducir' : 'Pausar');
  put($('[data-p=mute]', root), icon(video.muted ? 'mute' : 'loud')); $('[data-p=mute]', root).setAttribute('aria-label', video.muted ? 'Activar el sonido' : 'Quitar el sonido');
};
video.addEventListener('play', () => { if (!raf) raf = requestAnimationFrame(loop); ui(); });
video.addEventListener('pause', ui);
video.addEventListener('volumechange', ui);
['timeupdate', 'seeked', 'loadedmetadata', 'durationchange'].forEach(e => video.addEventListener(e, emit));
video.addEventListener('loadedmetadata', () => { video.playbackRate = rate; });
['waiting', 'seeking'].forEach(e => video.addEventListener(e, () => { clearTimeout(ui.w); ui.w = setTimeout(() => { const w = root && $('.wait', root); if (w && video.readyState < 3 && !video.error) w.hidden = false; }, 250); }));
['canplay', 'seeked', 'playing', 'error', 'emptied'].forEach(e => video.addEventListener(e, () => { clearTimeout(ui.w); const w = root && $('.wait', root); if (w) w.hidden = true; }));
video.addEventListener('error', async () => {
  if (!url || !root) return;
  let why = 'El navegador no puede reproducir este vídeo. Puede que la copia se quedara a medias.';
  const mine = url;
  try { const r = await fetch(url, { headers: { Range: 'bytes=0-0' } }); if (!r.ok) why = (await r.json().catch(() => ({}))).detail || 'No se encuentra el archivo del vídeo.', why = why[0].toUpperCase() + why.slice(1); r.body?.cancel?.().catch(() => {}); }
  catch { why = 'La aplicación no responde. Si la has cerrado, vuelve a abrirla.'; }
  if (mine === url) player.message('No se puede ver el vídeo', why, opts.retry || { label: 'Reintentar', icon: 'redo', run: () => player.reload() });
});
// el reproductor no debe quedarse el foco: si no, el espacio y las flechas harían su acción y además la nuestra
video.addEventListener('focus', () => video.blur());

export const player = {
  video,
  get t() { return video.currentTime; },
  get paused() { return video.paused; },
  // Coloca el reproductor en `slot`. missing: {title, text, action} si no hay vídeo que enseñar; extra: botones propios.
  mount(slot, { src, missing, extra, scrub = false, fps, onStop, retry } = {}) {
    this.unmount();
    opts = { fps, onStop, retry };
    root = make(html`<div class="player"><div class="stage"><div class="bigplay">${icon('play')}</div><div class="wait" hidden>${icon('wait', 'spin')}</div></div>
      <div class="pbar"><button class="btn icon sm" data-p="play"></button>
        <button class="btn icon sm" data-p="rew" title="5 segundos atrás" aria-label="5 segundos atrás">${icon('rew')}</button><button class="btn icon sm" data-p="ffw" title="5 segundos adelante" aria-label="5 segundos adelante">${icon('ffw')}</button>
        <span class="time">0:00</span>${scrub ? html`<input class="scrub" type="range" min="0" max="1000" step="0.1" value="0" aria-label="Posición">` : html`<span class="grow"></span>`}<span class="x"></span>
        <select data-p="rate" aria-label="Velocidad" title="Velocidad ( + y − )">${RATES.map(r => html`<option value="${r}">×${String(r).replace('.', ',')}</option>`)}</select>
        <button class="btn icon sm" data-p="mute"></button><button class="btn icon sm" data-p="full" title="Pantalla completa" aria-label="Pantalla completa">${icon('full')}</button></div></div>`);
    slot.replaceChildren(root);
    if (extra) $('.x', root).append(extra);
    $('.stage', root).prepend(video);
    $('.stage', root).onclick = e => { if (!e.target.closest('.msg')) this.toggle(); };
    const on = (k, f) => { $(`[data-p=${k}]`, root).onclick = f; };
    on('play', () => this.toggle()); on('rew', () => this.jump(-5)); on('ffw', () => this.jump(5));
    on('mute', () => { video.muted = !video.muted; });
    on('full', () => document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen().catch(() => {}));
    $('[data-p=rate]', root).value = rate; $('[data-p=rate]', root).onchange = e => { this.rate(+e.target.value); e.target.blur(); };
    if (scrub) $('.scrub', root).oninput = e => { if (video.duration) this.seek(e.target.value / 1000 * video.duration); };
    if (missing) { this.free(); this.message(missing.title, missing.text, missing.action); }
    else if (src !== url || video.error) { url = src; video.src = src; }
    ui(); emit();
  },
  message(title, text, action) {
    if (!root) return;
    $('.msg', root)?.remove();
    const m = make(html`<div class="msg">${icon('film')}<h2>${title}</h2><p>${text}</p>${action ? html`<button class="btn main">${action.icon ? icon(action.icon) : ''}${action.label}</button>` : ''}</div>`);
    if (action) $('button', m).onclick = action.run;
    $('.stage', root).append(m); ui();
  },
  reload() { const t = video.currentTime; root && $('.msg', root)?.remove(); video.src = url; video.currentTime = t; ui(); },
  // Suelta la memoria del vídeo.
  free() { video.pause(); url = ''; video.removeAttribute('src'); video.load(); },
  unmount() { stop = null; video.pause(); subs = []; if (document.fullscreenElement) document.exitFullscreen().catch(() => {}); root?.remove(); root = null; opts = {}; },
  on(f) { subs.push(f); },
  toggle() { stop = null; if (!url) return; video.paused ? play() : video.pause(); },
  pause() { video.pause(); },
  seek(t) { stop = null; if (url) { video.currentTime = Math.max(0, Math.min(t, video.duration ? video.duration - 0.05 : Infinity)); emit(); } },
  jump(d) { this.seek(video.currentTime + d); },
  frame(dir) { video.pause(); this.jump(dir / (opts.fps || 30)); },
  // de a a b y se para solo
  range(a, b) { if (!url) return; video.currentTime = Math.max(0, a); stop = b; play(); },
  free_run() { stop = null; },
  rate(r) {
    rate = r; video.playbackRate = r; remember.set('velocidad', r);
    const s = root && $('[data-p=rate]', root); if (s) s.value = r;
  },
  faster(d) { const i = RATES.indexOf(rate), n = RATES[Math.max(0, Math.min(RATES.length - 1, (i < 0 ? 1 : i) + d))]; this.rate(n); return n; },
  get speed() { return rate; },
  // Teclas comunes a todas las pantallas de vídeo. step: segundos de las flechas; con Mayús, fotograma a fotograma o `big` s.
  keys(e, { step = 1, big = null } = {}) {
    if (e.key === ' ' || e.key === 'k') { if (!e.repeat) this.toggle(); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      const d = e.key === 'ArrowRight' ? 1 : -1;
      if (e.shiftKey && !big) this.frame(d); else this.jump(d * (e.shiftKey ? big : step));
    } else if (e.key === '+') this.faster(1); else if (e.key === '-') this.faster(-1);
    else return false;
    return true;
  },
};

// Barra de tiempo entre t0 y t1. Lo que se dibuja (`body`, una función) se hace con las ayudas seg y mark.
export class Timeline {
  constructor(el, { onSeek, label = 'Línea de tiempo' } = {}) {
    this.el = el; this.t0 = 0; this.t1 = 1; this.onSeek = onSeek;
    put(el, html`<div class="in-tl"></div><div class="cur" hidden></div>`);
    el.setAttribute('role', 'slider'); el.setAttribute('aria-label', label); el.setAttribute('aria-valuemin', 0);
    const at = e => { const r = el.getBoundingClientRect(); return this.t0 + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (this.t1 - this.t0); };
    this.at = at;
    let down = false;
    el.addEventListener('pointerdown', e => { if (e.button || e.target.closest('.grip')) return; down = true; el.setPointerCapture(e.pointerId); this.onSeek?.(at(e)); });
    el.addEventListener('pointermove', e => { if (down) this.onSeek?.(at(e)); if (!this.grip) this.tip(at(e)); });
    ['pointerup', 'pointercancel'].forEach(n => el.addEventListener(n, () => { down = false; }));
    el.addEventListener('pointerleave', () => { if (!this.grip) this.tip(null); });
  }
  pc(t) { return 100 * (t - this.t0) / (this.t1 - this.t0); }
  set(t0, t1, body) { this.t0 = t0; this.t1 = Math.max(t1, t0 + 0.1); put($('.in-tl', this.el), body()); this.el.setAttribute('aria-valuemax', Math.round(this.t1)); this.cursor(this.last ?? 0); }
  seg(a, b, cls = '', extra = '', min = 0) { const x = Math.max(0, this.pc(a)), w = Math.min(100, this.pc(b)) - x; return html`<div class="${cls}" style="left:${x.toFixed(3)}%;width:${Math.max(w, min).toFixed(3)}%">${extra}</div>`; }
  mark(t, cls) { return html`<div class="${cls}" style="left:${this.pc(t).toFixed(3)}%"></div>`; }
  cursor(t) { this.last = t; const c = $('.cur', this.el); c.hidden = t < this.t0 || t > this.t1; c.style.left = this.pc(t) + '%'; this.el.setAttribute('aria-valuenow', Math.round(t)); this.el.setAttribute('aria-valuetext', clock(t)); }
  tip(t, text) {
    let el = $('.tip', this.el);
    if (t === null) { el?.remove(); return; }
    if (!el) { el = make(html`<div class="tip"></div>`); this.el.append(el); }
    el.textContent = text || clock(t); el.style.left = Math.min(97, Math.max(3, this.pc(t))) + '%';
  }
  // Un tirador arrastrable en t. limits(): [mín, máx]; move(t) mientras se arrastra; done(t) al soltar.
  addGrip(t, cls, label, limits, move, done) {
    const g = make(html`<div class="grip ${cls}" style="left:${this.pc(t).toFixed(3)}%" title="${label}"></div>`);
    let v = t;
    g.addEventListener('pointerdown', e => { e.preventDefault(); e.stopPropagation(); this.grip = g; g.classList.add('dragging'); g.setPointerCapture(e.pointerId); });
    g.addEventListener('pointermove', e => { if (this.grip !== g) return; const [a, b] = limits(); v = Math.round(Math.min(b, Math.max(a, this.at(e))) * 100) / 100; g.style.left = this.pc(v) + '%'; this.tip(v, clock(v)); move(v); });
    const end = ok => { if (this.grip !== g) return; this.grip = null; g.classList.remove('dragging'); this.tip(null); if (ok && Math.abs(v - t) > 0.02) done(v); else g.style.left = this.pc(t) + '%'; };
    g.addEventListener('pointerup', () => end(true)); g.addEventListener('pointercancel', () => end(false));
    this.el.append(g); return g;
  }
  clearGrips() { this.el.querySelectorAll('.grip').forEach(g => g.remove()); this.grip = null; }
}

export const PLAY_KEYS = [['Espacio', 'Pausar o seguir'], ['← →', 'Un segundo atrás o adelante'], ['Mayús ← →', 'Fotograma a fotograma'], ['+ −', 'Más rápido o más lento']];
