// Gráficos propios en SVG y HTML para las estadísticas. Azul: pareja A; naranja: pareja B, siempre.
import { html, put, make, $, $$, clock, pair, icon } from './core.js';

// valores según `fmt`: int → número; pct y frac → {n, d, pct}
export const size = (v, fmt) => v === null || v === undefined ? null : fmt === 'int' ? v : v.pct;
export const text = (v, fmt) => v === null || v === undefined ? '–' : fmt === 'int' ? String(v) : fmt === 'frac' ? (v.d ? `${v.n}/${v.d}` : '–') : v.pct === null ? '–' : `${Math.round(v.pct)} %`;
export const long = (v, fmt) => fmt === 'pct' && v?.d ? `${Math.round(v.pct)} % (${v.n}/${v.d})` : text(v, fmt);

const nice = m => { for (const s of [2, 5, 10, 20, 25, 50, 100]) if (m / s <= 3) return s; return 200; };

// Ventaja en puntos de una pareja sobre la otra a lo largo del partido. onPick(punto) al hacer clic.
export function momentum(el, M, teams, onPick) {
  if (M.length < 2) { put(el, html`<p class="muted">Hacen falta más puntos respondidos para dibujar la evolución.</p>`); return () => {}; }
  let W = 0, i0 = -1;
  const H = 250, L = 34, R = 14, T = 26, B = 26, n = M.length, hi = Math.max(1, ...M.map(m => m.diff)), lo = Math.min(-1, ...M.map(m => m.diff)), st = nice(Math.max(hi, -lo));
  const x = i => L + (W - L - R) * i / n, y = v => T + (H - T - B) * (hi + 0.5 - v) / (hi - lo + 1);
  put(el, html`<div class="chart" tabindex="0" role="group" aria-label="Ventaja en puntos durante el partido. Flechas para recorrer los puntos, Intro para ver uno."></div>`);
  const box = el.firstElementChild;
  function draw() {
    W = box.clientWidth; if (!W) return;
    // escalones: cada punto mueve la línea uno hacia quien lo gana
    const pts = [[0, 0], ...M.map(m => [m.i, m.diff])], line = pts.map(([i, d], k) => k ? `V${y(d).toFixed(1)}H${x(i).toFixed(1)}` : `M${x(0)} ${y(0)}`).join('');
    const area = `${line}V${y(0)}H${x(0)}Z`, ticks = []; for (let v = Math.ceil(lo / st) * st; v <= hi; v += st) ticks.push(v);
    const sets = [...new Set(M.map(m => m.set))].map(s => ({ s, a: M.findIndex(m => m.set === s), b: M.findLastIndex(m => m.set === s) + 1 }));
    put(box, html`<svg height="${H}" viewBox="0 0 ${W} ${H}" aria-hidden="true"><defs><clipPath id="ca"><rect x="0" y="0" width="${W}" height="${y(0)}"/></clipPath><clipPath id="cb"><rect x="0" y="${y(0)}" width="${W}" height="${H}"/></clipPath></defs>
      ${ticks.map(v => html`<path d="M${L} ${y(v)}H${W - R}" stroke="var(${v ? '--line' : '--line2'})"/><text x="${L - 7}" y="${y(v) + 4}" text-anchor="end">${Math.abs(v)}</text>`)}
      ${sets.map((s, k) => html`${k ? html`<path d="M${x(s.a)} ${T - 8}V${H - B}" stroke="var(--line2)"/>` : ''}<text x="${x(s.a) + 5}" y="${T - 10}">Set ${s.s}</text>`)}
      <path d="${area}" fill="var(--A)" fill-opacity=".2" clip-path="url(#ca)"/><path d="${area}" fill="var(--B)" fill-opacity=".2" clip-path="url(#cb)"/>
      <path d="${line}" fill="none" stroke="var(--A)" stroke-width="2" stroke-linejoin="round" clip-path="url(#ca)"/><path d="${line}" fill="none" stroke="var(--B)" stroke-width="2" stroke-linejoin="round" clip-path="url(#cb)"/>
      <text x="${W - R}" y="${H - 6}" text-anchor="end">${n} puntos</text><g class="h" hidden style="display:none"><path stroke="var(--fg)" stroke-opacity=".6"/><circle r="5" stroke="var(--surface)" stroke-width="2"/></g></svg>`);
    if (i0 >= 0) hover(i0);
  }
  function hover(i) {
    i0 = Math.max(0, Math.min(n - 1, i)); const m = M[i0], g = $('.h', box), X = x(m.i - 0.5), Y = y(m.diff); g.style.display = '';
    $('path', g).setAttribute('d', `M${X} ${T - 8}V${H - B}`); const c = $('circle', g); c.setAttribute('cx', X); c.setAttribute('cy', Y); c.setAttribute('fill', `var(--${m.diff > 0 ? 'A' : m.diff < 0 ? 'B' : 'fg'})`);
    let t = $('.tip', box); if (!t) { t = make(html`<div class="tip"></div>`); box.append(t); }
    put(t, html`<b>${m.score}</b><br>Punto ${m.i}, para ${pair(teams[m.winner])}<br>${m.diff ? `${pair(teams[m.diff > 0 ? 'A' : 'B'])}: ${Math.abs(m.diff)} más` : 'Igualados a puntos'}<br><span class="muted">Clic para verlo (${clock(m.start)})</span>`);
    const w = t.offsetWidth / 2; t.style.left = Math.max(w, Math.min(W - w, X)) + 'px'; const above = Y - t.offsetHeight - 12 >= -20; t.style.top = (above ? Y - 12 : Y + t.offsetHeight + 14) + 'px';
  }
  const out = () => { i0 = -1; const g = $('.h', box); if (g) g.style.display = 'none'; $('.tip', box)?.remove(); };
  const at = e => Math.floor((e.clientX - box.getBoundingClientRect().left - L) / (W - L - R) * n);
  box.style.cursor = 'pointer';
  box.onpointermove = e => hover(at(e)); box.onpointerleave = out; box.onblur = out; box.onclick = e => onPick(M[Math.max(0, Math.min(n - 1, at(e)))]);
  box.onkeydown = e => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); hover(i0 + (e.key === 'ArrowRight' ? 1 : -1)); } else if (e.key === 'Enter' && i0 >= 0) onPick(M[i0]); };
  const ro = new ResizeObserver(() => { if (box.clientWidth !== W) draw(); }); ro.observe(box); draw();
  return () => ro.disconnect();
}

// Juego a juego: una casilla por juego, con quién lo ganó y quién sacaba
export function games(el, G, teams, onPick) {
  const sets = [...new Set(G.map(g => g.set))];
  put(el, html`<div class="stack">${sets.map(s => html`<div><p class="small muted" style="margin-bottom:6px">Set ${s}</p><div class="gstrip">${G.map((g, i) => [g, i]).filter(([g]) => g.set === s).map(([g, i]) =>
    html`<button type="button" class="gm ${g.winner || ''}" data-i="${i}" title="${g.tiebreak ? 'Tie-break' : 'Juego'}${g.winner ? ` para ${pair(teams[g.winner])}` : ' sin terminar'}. ${g.server ? `Saca ${g.server}` : `Saca ${pair(teams[g.server_team])}`}. ${g.points.length} puntos"><b class="num">${(g.result || '').replace(/^set /, '') || g.before.join('-')}</b><span class="dots">${[...g.points].map(p => html`<i class="${p}"></i>`)}</span><span class="small">${g.tiebreak ? 'Tie-break' : g.server || `Pareja ${g.server_team}`}</span></button>`)}</div></div>`)}</div>`);
  $$('[data-i]', el).forEach(b => b.onclick = () => onPick(G[+b.dataset.i]));
}

const label = m => m.help ? html`<span class="hint" title="${m.help}">${m.label}</span>` : m.label;
// Barras enfrentadas: la pareja A crece hacia la izquierda y la B hacia la derecha
export function duel(el, metrics, teams) {
  put(el, html`<div class="duel">${metrics.map(m => { const a = teams.A[m.key], b = teams.B[m.key], x = size(a, m.fmt) ?? 0, y = size(b, m.fmt) ?? 0, top = m.fmt === 'int' ? Math.max(x, y, 1) : 100;
    const side = (v, w, c) => html`<div class="b ${c} ${w > (c === 'a' ? y : x) ? 'best' : ''}"><span title="${long(v, m.fmt)}">${text(v, m.fmt)}</span><div class="bar"><i style="width:${Math.max(0, 100 * w / top)}%;${w <= 0 ? 'visibility:hidden' : ''}"></i></div></div>`;
    return html`${side(a, x, 'a')}<div class="m">${label(m)}</div>${side(b, y, 'bb')}`; })}</div>`);
}
// Tabla por jugador, con una barra pequeña para comparar de un vistazo
export function playersTable(el, metrics, players) {
  put(el, html`<div class="scrollx"><table class="st"><thead><tr><th></th>${players.map(p => html`<th><span class="tag ${p.team}">${p.name}</span></th>`)}</tr></thead><tbody>${metrics.map(m => {
    const vs = players.map(p => size(p[m.key], m.fmt)), hi = m.fmt === 'int' ? Math.max(1, ...vs.map(v => Math.abs(v ?? 0))) : 100, neg = vs.some(v => v < 0), low = /error|dobles faltas/i.test(m.label), best = low ? Math.min(...vs.map(v => v ?? Infinity)) : Math.max(...vs.map(v => v ?? -Infinity));
    return html`<tr><td>${label(m)}</td>${players.map((p, i) => html`<td class="v ${vs[i] === best && vs.filter(v => v === best).length === 1 ? 'best' : ''}"><b>${text(p[m.key], m.fmt)}</b>${m.fmt === 'pct' && p[m.key]?.d ? html` <span class="muted small">${p[m.key].n}/${p[m.key].d}</span>` : ''}${neg ? '' : html`<div class="hb ${p.team}" style="width:${100 * (vs[i] ?? 0) / hi}%"></div>`}</td>`)}</tr>`; })}</tbody></table></div>`);
}
