// Partido: quién juega, reglas, resultado y quién es quién. Se guarda solo.
import { html, put, icon, $, $$, clock, parseClock, oops, toast, ask, ApiError, WEB } from '../core.js';
import { ctx, get, putJ, BASE, busy } from '../ctx.js';
import { SIDES } from '../wizard.js';

const HELP = {
  per_set: 'Solo cambiáis de lado al acabar cada set.', never: 'No cambiáis nunca de lado.',
  odd_games: 'Cambiáis tras los juegos 1, 3, 5… Al acabar un set, solo si tuvo un número impar de juegos (6-3, 7-6).',
  odd_games_and_set: 'Cambiáis tras los juegos 1, 3, 5… y además siempre al acabar el set.',
};
let root, f, timer, sending, again, state, WHO, bad;
const DEF = { A: ['A1', 'A2'], B: ['B1', 'B2'] };
const nm = (t, i) => f.teams[t][i].trim() || DEF[t][i];
const show = (t, i) => f.teams[t][i].trim() || `Jugador ${t === 'A' ? i + 1 : i + 3}`;

// el formulario guarda quién es por posición (0/1), así un cambio de nombre no descoloca nada
function load(m) {
  const pos = (t, n) => { const i = m.teams[t].indexOf(n); return i < 0 ? '' : i; }, n = Math.max(3, m.known_result?.length || 0, m.set_times?.length || 0);
  f = { teams: { A: m.teams.A.map((x, i) => x === DEF.A[i] ? '' : x), B: m.teams.B.map((x, i) => x === DEF.B[i] ? '' : x) }, first: m.first_server_team || '', side: m.rules.side_change, gold: m.rules.golden_point,
    sets: Array.from({ length: n }, (_, i) => ({ g: m.known_result?.[i] ? m.known_result[i].map(String) : ['', ''], d: { A: pos('A', m.drive_by_set?.[i]?.A), B: pos('B', m.drive_by_set?.[i]?.B) }, s: { A: pos('A', m.first_servers_by_set?.[i]?.A), B: pos('B', m.first_servers_by_set?.[i]?.B) },
      t: [0, 1].map(k => { const v = m.set_times?.[i]?.[k]; return v === null || v === undefined ? '' : clock(v); }), raw: [0, 1].map(k => m.set_times?.[i]?.[k] ?? null) })) };
}
function body() {
  const names = ['A', 'B'].flatMap(t => [nm(t, 0), nm(t, 1)]).map(s => s.toLowerCase());
  if (new Set(names).size < 4) throw new Error('Hay dos jugadores con el mismo nombre: añade una inicial para distinguirlos');
  const used = f.sets.map(s => s.g[0] !== '' || s.g[1] !== ''), last = used.lastIndexOf(true), res = [];
  for (let i = 0; i <= last; i++) { const g = f.sets[i].g; if (g.some(x => !/^\d{1,2}$/.test(x))) throw new Error(`Al resultado del set ${i + 1} le falta un número`); res.push(g.map(Number)); }
  // si no se ha tocado, se manda el valor exacto que había (en pantalla va redondeado al segundo)
  const times = f.sets.map((s, i) => s.t.map((x, k) => { const old = s.raw[k]; if (old !== null && clock(old) === x.trim()) return old; try { return parseClock(x); } catch (e) { throw new Error(`Set ${i + 1}: ${e.message}`); } }));
  while (times.length && times.at(-1).every(x => x === null)) times.pop();
  const by = k => { const o = f.sets.map(s => Object.fromEntries(['A', 'B'].filter(t => s[k][t] !== '').map(t => [t, nm(t, +s[k][t])]))); while (o.length && !Object.keys(o.at(-1)).length) o.pop(); return o; };
  return { teams: { A: [nm('A', 0), nm('A', 1)], B: [nm('B', 0), nm('B', 1)] }, rules: { side_change: f.side, golden_point: f.gold }, known_result: res.length ? res : null, first_server_team: f.first, drive_by_set: by('d'), first_servers_by_set: by('s'), set_times: times };
}
function mark(s, text) { state = s; const el = $('#saved', root); if (el) put(el, s === 'ok' ? html`${icon('check')}Guardado` : s === 'wait' ? html`${icon('edit')}Escribiendo…` : s === 'send' ? html`${icon('wait', 'spin')}Guardando…` : s === 'bad' ? html`${icon('alert')}${text}` : html`${icon('save')}Se guarda solo`).className = 'saved ' + (s === 'ok' ? 'ok' : s === 'bad' ? 'bad' : ''); }
const touch = (ms = 700) => { clearTimeout(timer); timer = setTimeout(save, ms); mark('wait'); };
async function save() {
  clearTimeout(timer); timer = null;
  let b; try { b = body(); bad = null; } catch (e) { bad = e.message; mark('bad', e.message); return false; }
  if (sending) { again = true; await sending; again = false; return save(); }      // de uno en uno, y el último manda
  mark('send');
  sending = (async () => {
    try { ctx.match = await putJ('/match', b); f.sets.forEach((s, i) => { s.raw = [0, 1].map(k => ctx.match.set_times?.[i]?.[k] ?? null); }); return true; }
    catch (e) { bad = e.message; mark('bad', `No se ha guardado: ${e.message}`); if (!(e instanceof ApiError)) console.error(e); return false; }
  })();
  const ok = await sending; sending = null;
  if (ok) { if (!timer && !again) mark('ok'); ctx.refresh(); }
  return ok;
}
function warn() {
  const odd = f.sets.map((s, i) => { if (s.g.some(x => x === '')) return null; const [a, b] = s.g.map(Number), hi = Math.max(a, b), lo = Math.min(a, b); return (hi === 6 && lo <= 4) || (hi === 7 && (lo === 5 || lo === 6)) ? null : i + 1; }).filter(Boolean);
  const el = $('#odd', root); el.hidden = !odd.length; el.textContent = odd.length ? `El set ${odd.join(' y ')} no acaba como un set normal. Si el partido se cortó ahí, déjalo así.` : '';
}
function names() {            // los nombres salen en varios sitios: se actualizan sin repintar lo que se está escribiendo
  $$('[data-nm]', root).forEach(o => { const [t, i] = o.dataset.nm; o.textContent = show(t, +i); });
  $$('[data-tm]', root).forEach(o => { o.textContent = `${show(o.dataset.tm, 0)} y ${show(o.dataset.tm, 1)}`; });
}
const opt = (t, v) => html`<option value="">—</option>${[0, 1].map(i => html`<option value="${i}" data-nm="${t}${i}" ${v === i ? html`selected` : ''}>${show(t, i)}</option>`)}`;
function sets() {
  put($('#sets', root), html`<thead><tr><th></th><th><span data-tm="A"></span></th><th><span data-tm="B"></span></th><th>Empieza</th><th>Acaba</th></tr></thead><tbody>${f.sets.map((s, i) => html`<tr data-i="${i}"><td><b>Set ${i + 1}</b></td>
    ${[0, 1].map(k => html`<td><input class="g" type="text" inputmode="numeric" maxlength="2" data-g="${k}" value="${s.g[k]}" aria-label="Set ${i + 1}, juegos de la pareja ${'AB'[k]}"></td>`)}
    ${[0, 1].map(k => html`<td><input class="tm" type="text" maxlength="8" placeholder="mm:ss" data-tt="${k}" value="${s.t[k]}" aria-label="Set ${i + 1}, ${k ? 'acaba' : 'empieza'}"></td>`)}</tr>`)}</tbody>`);
  put($('#more', root), html`<thead><tr><th></th><th>Derecha en A</th><th>Derecha en B</th><th>Saca antes en A</th><th>Saca antes en B</th></tr></thead><tbody>${f.sets.map((s, i) => html`<tr data-i="${i}"><td>Set ${i + 1}</td>${['d', 's'].map(k => ['A', 'B'].map(t => html`<td><select data-k="${k}${t}" aria-label="Set ${i + 1}">${opt(t, s[k][t])}</select></td>`))}</tr>`)}</tbody>`);
}
// ── quién es quién ──
async function who(alive) {
  const box = $('#who', root), msg = t => put(box, html`<p class="muted">${t}</p>`);
  if (!ctx.status.has.points || !ctx.status.has.players) return msg(WEB ? 'Este partido se exportó sin las fotos de los jugadores.' : busy() ? 'Aparecerá cuando acabe el análisis.' : 'Hace falta analizar el vídeo para sacar las fotos.');
  msg(html`${icon('wait', 'spin')} Buscando las fotos…`);
  let r; try { r = await get('/identity'); } catch (e) { if (alive()) msg(`Todavía no se puede: ${e.message}`); return; }
  if (alive()) { WHO = r; faces(); }
}
function faces() {
  const S = WHO.identity?.sets || {}, order = Object.keys(S).sort((a, b) => a - b), box = $('#who', root);
  const first = t => order.map(s => S[s][t]).find(Boolean);
  if (!order.length) return put(box, html`<p class="muted">Todavía no hay fotos de los jugadores: se sacan en el último paso del análisis.</p>`);
  // qué nombre (0/1) lleva cada grupo; el segundo es siempre el otro
  const cur = {}; ['A', 'B'].forEach(t => { const g = first(t), i = g?.first ? WHO.teams[t].indexOf(g.first) : -1; cur[t] = i < 0 ? null : [i, 1 - i]; });
  put(box, html`<div class="people">${['A', 'B'].map(t => { const g = first(t); return g ? g.groups.map((ids, k) => html`<div class="person ${t}"><div class="row wrap between"><span class="muted small">Pareja ${t}: ¿quién es?</span><div class="seg-ctl">${[0, 1].map(i => html`<button type="button" data-w="${t}${k}${i}" aria-pressed="${cur[t]?.[k] === i}" data-nm="${t}${i}">${show(t, i)}</button>`)}</div></div>
    <div class="ph">${ids.map(n => html`<img src="${BASE}/identity/thumb/${n}" alt="" loading="lazy">`)}</div></div>`) : ''; })}</div>
    <p class="small muted" style="margin-top:12px" id="known">${WHO.identity.named ? html`Reconocidos por la ropa. Juegan de derecha: ${order.map((s, j) => `${j ? '; ' : ''}en el set ${+s + 1}, ${['A', 'B'].map(t => S[s][t]?.drive || '?').join(' y ')}`)}.` : ''}</p>`);
  $$('[data-w]', box).forEach(b => b.onclick = async () => {
    const [t, k, i] = b.dataset.w; cur[t] = +k === 0 ? [+i, 1 - i] : [1 - i, +i];
    $$(`[data-w^=${t}]`, box).forEach(x => x.setAttribute('aria-pressed', cur[t][+x.dataset.w[1]] === +x.dataset.w[2]));
    const out = Object.fromEntries(['A', 'B'].filter(t => cur[t]).map(t => [t, cur[t].map(i => nm(t, i))]));
    if ((timer || state === 'bad') && !await save()) { toast('Antes corrige los datos de arriba', { kind: 'bad' }); return; }     // los nombres tienen que estar guardados antes
    const left = ['A', 'B'].find(t => first(t) && !cur[t]);
    $('#known', box).textContent = 'Guardando…';
    try { const r = await putJ('/identity', out); if (!box.isConnected) return; WHO = r; faces(); toast(left ? `Guardado. Falta la pareja ${left}` : 'Guardado quién es quién'); } catch (e) { oops(e); if (box.isConnected) $('#known', box).textContent = 'No se ha guardado'; }
  });
}
export default {
  id: 'partido',
  async enter(el, { alive }) {
    const m = await get('/match'); if (!alive()) return; ctx.match = m; root = el; load(m); timer = sending = null; again = false; bad = null; WHO = null;
    const P = (t, n) => html`<div class="pair ${t}"><h3>Pareja ${t}</h3>${[0, 1].map(i => html`<label class="field"><span>Jugador ${n + i}</span><input type="text" maxlength="40" autocomplete="off" data-p="${t}${i}" value="${f.teams[t][i]}" placeholder="Nombre"></label>`)}</div>`;
    put(el, html`<div class="page"><header><div><h1>Partido</h1><p>Cuanto más rellenes, menos se equivoca el marcador. Lo que no sepas, en blanco.</p></div><span class="saved" id="saved" role="status"></span></header>
      <section class="card stack"><h2>Quién juega</h2><div class="cols">${P('A', 1)}${P('B', 3)}</div></section>
      <section class="card stack"><h2>Resultado</h2><div class="scrollx"><table class="setgrid" id="sets" style="width:auto"></table></div><p class="small warn" id="odd" hidden></p>
        <p class="small muted">Empieza y acaba: minuto del vídeo del primer saque y del último punto del set. Lo de fuera, calentamiento y descansos, no cuenta. Es más cómodo marcarlo en <a href="#video">Vídeo completo</a>.</p></section>
      <section class="card stack"><h2>Reglas</h2><div class="row wrap" style="gap:18px 40px;align-items:flex-start">
        <div class="field"><span>Quién saca primero</span><div class="seg-ctl">${[['A', html`<span data-tm="A"></span>`], ['B', html`<span data-tm="B"></span>`], ['', 'No lo sé']].map(([v, l]) => html`<button type="button" data-f="${v}" aria-pressed="${f.first === v}">${l}</button>`)}</div></div>
        <div class="field"><span>Con 40-40 se juega</span><div class="seg-ctl">${[[1, 'Punto de oro'], [0, 'Ventajas']].map(([v, l]) => html`<button type="button" data-gp="${v}" aria-pressed="${f.gold === !!v}">${l}</button>`)}</div></div>
        <label class="field"><span>Cambio de lado</span><select id="side">${SIDES.map(([v, l]) => html`<option value="${v}" ${v === f.side ? html`selected` : ''}>${l}</option>`)}</select></label></div><p class="small muted" id="sh">${HELP[f.side]}</p></section>
      <section class="card stack"><div><h2>Quién es quién</h2><p class="muted">Dilo una vez y la aplicación reconoce a cada uno por la ropa en todos los sets: así sabe quién saca y quién juega de derecha.</p></div><div id="who"></div></section>
      <section class="card"><details><summary>Corregir quién juega de derecha y quién saca antes en cada set</summary><p class="small muted" style="margin-bottom:8px">Solo si lo de arriba se equivoca. Lo que pongas aquí manda.</p><div class="scrollx"><table class="setgrid" id="more"></table></div></details></section></div>`);
    sets(); names(); warn(); mark(''); who(alive);
    el.oninput = e => { const d = e.target.dataset, i = +e.target.closest('tr')?.dataset.i;
      if (d.p) { f.teams[d.p[0]][+d.p[1]] = e.target.value; names(); touch(1200); }
      else if (d.g !== undefined) { f.sets[i].g[+d.g] = e.target.value.trim(); warn(); touch(1200);
        if (/^\d$/.test(e.target.value)) { const all = $$('#sets .g', el), nx = all[all.indexOf(e.target) + 1]; nx?.focus(); nx?.select(); } }
      else if (d.tt !== undefined) { f.sets[i].t[+d.tt] = e.target.value; touch(1500); }
      else if (d.k) { f.sets[i][d.k[0]][d.k[1]] = e.target.value === '' ? '' : +e.target.value; touch(200); }
      else if (e.target.id === 'side') { f.side = e.target.value; $('#sh', el).textContent = HELP[f.side]; touch(200); } };
    $$('[data-f]', el).forEach(b => b.onclick = () => { f.first = b.dataset.f; $$('[data-f]', el).forEach(x => x.setAttribute('aria-pressed', x === b)); touch(200); });
    $$('[data-gp]', el).forEach(b => b.onclick = () => { f.gold = b.dataset.gp === '1'; $$('[data-gp]', el).forEach(x => x.setAttribute('aria-pressed', x === b)); touch(200); });
  },
  dirty: () => !!timer || !!sending || !!bad,
  async leave() {
    const ok = timer || bad ? await save() : sending ? await sending : true; if (ok) return true;
    if (await ask('Los últimos cambios no se han guardado', bad || 'Algo ha fallado.', 'Salir sin guardar', { kind: 'danger', no: 'Volver a corregirlo' })) { bad = null; return true; } return false;
  },
  out() { clearTimeout(timer); timer = null; bad = null; if (root) root.oninput = null; },
  onStatus(st, prev) { if (st.has.points && !WHO && prev?.running && !st.running) who(() => !!root?.querySelector('#who')); },
};
