// «Nuevo partido»: elegir los vídeos, decir quién juega y empezar.
import { html, put, icon, $, $$, call, dialog, lasts, bytes, plural, oops, toast, seg, pair, remember, ApiError, ROOT } from './core.js';
import { browser, videoInfo } from './browser.js';

const cap = s => s.trim().replace(/^\p{Ll}/u, c => c.toUpperCase());
// "05_03_2026 (Ana-Bruno vs Carla-Dani 6-4 3-6 6-2)" → parejas y resultado, si la carpeta se llama así
export function guess(folder) {
  const m = /([^()]+?)\s+(?:vs?\.?|contra)\s+([^()]+)/i.exec(folder || ''); if (!m) return null;
  const sets = [...m[2].matchAll(/\b(\d)-(\d)\b/g)].map(x => [+x[1], +x[2]]);
  const two = s => s.replace(/\b\d-\d\b/g, '').replace(/[,;:]/g, ' ').trim().split(/\s*-\s*|\s+y\s+|\s*&\s*/i).map(cap).filter(Boolean);
  const A = two(m[1].replace(/^[\d_.\-/ ]+/, '')), B = two(m[2]);
  return A.length === 2 && B.length === 2 ? { teams: { A, B }, result: sets.length ? sets : null } : null;
}

export async function newMatch(folder) {
  let sel = [], infos = [], step = 1, br = null, from = null;
  const data = { title: '', A: ['', ''], B: ['', ''], golden: remember.get('oro', '0') === '1', sets: [['', ''], ['', ''], ['', '']], side: remember.get('lado', 'per_set') };
  const open = id => { location.href = `${ROOT}/m/${seg(id)}`; };
  await dialog({
    title: 'Nuevo partido', cls: 'full', body: html`<div data-one style="height:100%"></div><div data-two hidden></div>`,
    actions: [{ label: 'x' }],
    setup(d, close) {
      const foot = $('footer', d), one = $('[data-one]', d), two = $('[data-two]', d);
      const total = () => infos.length === sel.length && infos.every(Boolean) ? infos.reduce((a, i) => a + i.duration, 0) : null;
      async function changed(list) {
        sel = list; infos = []; drawFoot();
        const mine = sel, r = await Promise.all(sel.map(v => videoInfo(v.path)));
        if (mine === sel) { infos = r; drawFoot(); }
      }
      async function already(id, v) {
        const t = await call('/api/matches/' + seg(id)).catch(() => null);
        const go = await dialog({ title: 'Ya tienes este partido', body: html`<p>${v ? html`«${v.name}» ya está en ` : 'Esos vídeos ya están en '}<b>${t?.title || id}</b>${t?.named ? ` (${pair(t.teams.A)} contra ${pair(t.teams.B)})` : ''}.</p>`,
          actions: [{ label: 'Elegir otros vídeos' }, { label: 'Abrir el partido', value: true, kind: 'main' }] });
        if (go) open(id);
      }
      function drawFoot(busy) {
        if (step === 1) {
          const t = total(), bad = sel.filter((v, i) => infos[i] === null), odd = infos.length > 1 && infos.every(Boolean) && new Set(infos.map(i => `${i.width}x${i.height}@${Math.round(i.fps)}`)).size > 1;
          put(foot, html`<div class="grow">${!sel.length ? html`<span class="muted">Elige el vídeo del partido. Si la cámara lo partió en varios archivos, elígelos todos.</span>` : html`<b>${plural(sel.length, 'vídeo elegido', 'vídeos elegidos')}</b><span class="muted">${t ? ` · ${lasts(t)} en total` : ''} · ${bytes(sel.reduce((a, v) => a + v.size, 0))}</span>
            ${sel.length > 1 ? html`<div class="small ${odd ? 'warn' : 'muted'}">${odd ? 'No tienen la misma calidad: seguramente no son del mismo partido.' : 'Se juntarán seguidos, en el orden de los números.'}</div>` : ''}${bad.length ? html`<div class="small warn">No se puede leer ${bad.map(v => v.name).join(', ')}: puede que no se copiara entero.</div>` : ''}`}</div>
            ${sel.length ? html`<button class="btn ghost" data-none>Quitar la selección</button>` : ''}<button class="btn main big" data-next ${sel.length && !bad.length ? '' : html`disabled`}>Siguiente${icon('next')}</button>`);
          $('[data-none]', foot)?.addEventListener('click', () => br.clear());
          $('[data-next]', foot).onclick = () => { step = 2; if (from !== br.folder?.path) { from = br.folder?.path; const g = guess(br.folder?.name); if (g && !data.A[0]) { data.A = g.teams.A; data.B = g.teams.B; if (g.result) data.sets = [0, 1, 2].map(i => g.result[i] || ['', '']); data.guessed = true; } } draw(); };
        } else {
          put(foot, html`<button class="btn" data-back ${busy ? html`disabled` : ''}>${icon('back')}Atrás</button><span class="grow muted">El vídeo original no se toca.</span><button class="btn main big" data-go ${busy ? html`disabled` : ''}>${busy ? html`${icon('wait', 'spin')}Creando…` : html`${icon('play')}Empezar el análisis`}</button>`);
          $('[data-back]', foot).onclick = () => { read(); step = 1; draw(); };
          $('[data-go]', foot).onclick = go;
        }
      }
      function draw() {
        one.hidden = step !== 1; two.hidden = step !== 2; $('#dlg-t', d).textContent = step === 1 ? 'Nuevo partido: elige los vídeos' : 'Nuevo partido: quién juega';
        if (step === 2) {
          const T = (t, n) => html`<div class="pair ${t}"><h3>Pareja ${t}</h3>${[0, 1].map(i => html`<label class="field"><span>Jugador ${n + i}</span><input type="text" maxlength="40" autocomplete="off" data-n="${t}${i}" value="${data[t][i]}"></label>`)}</div>`;
          put(two, html`<div class="stack" style="gap:20px;max-width:840px;margin:0 auto;padding:6px 0">
            <p class="muted">${data.guessed ? 'He sacado los nombres de la carpeta: revísalos. ' : ''}Todo esto es opcional y lo puedes cambiar luego.</p>
            <div class="cols">${T('A', 1)}${T('B', 3)}</div>
            <div class="cols"><div class="field"><span>Resultado, si lo sabes (ayuda a llevar bien el marcador)</span><table class="setgrid" style="width:auto"><tbody>${['A', 'B'].map((t, k) => html`<tr><td class="muted small">Pareja ${t}</td>${[0, 1, 2].map(i => html`<td><input class="g" type="text" inputmode="numeric" maxlength="2" data-s="${i}${k}" value="${data.sets[i][k]}" aria-label="Set ${i + 1}, juegos de la pareja ${t}"></td>`)}</tr>`)}</tbody></table></div>
              <div class="stack"><div class="field"><span>Con 40-40 se juega</span><div class="seg-ctl" style="align-self:flex-start"><button type="button" data-g="1" aria-pressed="${data.golden === true}">Punto de oro</button><button type="button" data-g="0" aria-pressed="${data.golden === false}">Ventajas</button></div></div>
              <label class="field"><span>Cambio de lado</span><select data-side>${SIDES.map(([v, t]) => html`<option value="${v}" ${v === data.side ? html`selected` : ''}>${t}</option>`)}</select></label></div></div>
            <label class="field"><span>Título (si lo dejas vacío, la fecha)</span><input type="text" maxlength="80" data-title value="${data.title}" placeholder="Final del torneo del club"></label>
            <div class="note">${icon('clock')}<div class="grow">El análisis puede tardar horas. Mientras, puedes usar el ordenador para otras cosas; solo deja la aplicación abierta.</div></div></div>`);
          $$('[data-g]', two).forEach(b => b.onclick = () => { data.golden = b.dataset.g === '1'; $$('[data-g]', two).forEach(x => x.setAttribute('aria-pressed', x === b)); });
          $('[data-n]', two).focus();
        }
        drawFoot();
      }
      function read() {
        $$('[data-n]', two).forEach(i => { data[i.dataset.n[0]][+i.dataset.n[1]] = i.value.trim(); });
        $$('[data-s]', two).forEach(i => { data.sets[+i.dataset.s[0]][+i.dataset.s[1]] = i.value.trim(); });
        data.title = $('[data-title]', two).value.trim(); data.side = $('[data-side]', two).value;
      }
      async function go() {
        read();
        const names = [...data.A, ...data.B], given = names.filter(Boolean).length;
        if (given && given < 4) { toast('Escribe los cuatro nombres, o déjalos todos en blanco', { kind: 'bad' }); $$('[data-n]', two).find(i => !i.value.trim()).focus(); return; }
        const sets = data.sets.filter(([a, b]) => a !== '' || b !== '');
        if (sets.some(s => s.some(x => !/^\d{1,2}$/.test(x))) || data.sets.findIndex(s => s[0] === '' && s[1] === '') < sets.length && sets.length && data.sets.slice(0, sets.length).some(s => s[0] === '')) { toast('Al resultado le falta algún número', { kind: 'bad' }); return; }
        drawFoot(true);
        const body = { videos: sel.map(v => v.path), start: false, side_change: data.side, ...(data.title && { title: data.title }), ...(given && { teams: { A: data.A, B: data.B } }), golden_point: data.golden };
        remember.set('oro', data.golden ? '1' : '0'); remember.set('lado', data.side);        // para el próximo partido
        let id;
        try { id = (await call('/api/matches', 'POST', body)).id; }
        catch (e) { drawFoot(); if (e instanceof ApiError && e.status === 409 && e.data?.id) return already(e.data.id); return oops(e); }
        try {
          if (sets.length) { const m = await call(`/m/${seg(id)}/match`); await call(`/m/${seg(id)}/match`, 'PUT', { ...m, known_result: sets.map(s => s.map(Number)) }); }
          await call(`/m/${seg(id)}/run`, 'POST', { steps: null, redo: false });
        } catch (e) { oops(e); await new Promise(r => setTimeout(r, 1800)); }      // el partido ya existe: se abre igual y desde ahí se lanza
        close(); open(id);
      }
      br = browser(one, { onChange: changed, openMatch: already });
      if (folder) br.open(folder);
      draw();
    },
  });
}
export const SIDES = [['per_set', 'Solo al acabar cada set'], ['odd_games', 'En los juegos impares'], ['odd_games_and_set', 'En los impares y siempre al acabar el set'], ['never', 'Nunca']];
