// «No encuentro los vídeos»: los busca en los discos conectados o en la carpeta que se diga.
import { html, put, icon, $, dialog, toast, oops, plural } from './core.js';
import { browser } from './browser.js';
import { get, post, ctx } from './ctx.js';

const name = p => p.split('/').pop();
export async function relocate() {
  await dialog({
    title: 'Buscar los vídeos del partido', cls: 'wide',
    body: html`<div class="empty">${icon('wait', 'spin')}<p>Buscando en los discos conectados…</p></div>`,
    async setup(d, close) {
      const body = $('.body', d);
      const search = async () => {
        put(body, html`<div class="empty">${icon('wait', 'spin')}<p>Buscando en los discos conectados…</p></div>`);
        let r; try { r = await get('/relocate'); } catch (e) { put(body, html`<div class="note bad">${icon('alert')}<div class="grow">${e.message}</div></div>`); return; }
        if (!d.open) return;
        const by = new Map(r.found.map(f => [f.old, f.new])), lost = r.videos.filter(v => !v.ok), got = lost.filter(v => by.get(v.path));
        put(body, html`<div class="stack"><p>${!lost.length ? 'Todos los vídeos están en su sitio.' : got.length === lost.length ? 'Encontrados. Comprueba que son estos:' : got.length ? `He encontrado ${got.length} de ${lost.length}.` : `No ${lost.length === 1 ? 'aparece' : 'aparecen'} en los discos conectados. Conecta el disco donde ${lost.length === 1 ? 'esté' : 'estén'} y vuelve a buscar, o dime en qué carpeta mirar.`}</p>
          <div>${r.videos.map(v => { const n = by.get(v.path); return html`<div class="file">${icon(v.ok || n ? 'check' : 'x', v.ok || n ? 'ok' : 'bad')}<div class="grow"><div>${name(v.path)}</div><div class="small muted path">${v.ok ? 'En su sitio' : n ? `Ahora en ${n}` : `Estaba en ${v.path}`}</div></div></div>`; })}</div>
          <div class="row wrap">${got.length ? html`<button class="btn main" data-use>${icon('check')}Usar ${got.length === 1 ? 'este vídeo' : 'estos vídeos'}</button>` : ''}${lost.length ? html`<button class="btn" data-again>${icon('redo')}Volver a buscar</button><button class="btn" data-pick>${icon('folder')}Elegir la carpeta</button>` : ''}</div></div>`);
        $('[data-use]', d)?.addEventListener('click', () => apply({}));
        $('[data-again]', d)?.addEventListener('click', search);
        $('[data-pick]', d)?.addEventListener('click', choose);
      };
      const apply = async b => {
        try { const r = await post('/relocate', b); ctx.refresh();
          if (r.ok) { toast('Vídeos encontrados'); close(true); return true; }
          toast(`Ahí ${r.missing.length === 1 ? 'falta' : 'faltan'} ${plural(r.missing.length, 'vídeo', 'vídeos')}: ${r.missing.map(name).join(', ')}`, { kind: 'bad' });
        } catch (e) { oops(e); }
        return false;
      };
      const choose = () => {
        d.classList.add('full'); put(body, html`<div style="height:100%;display:flex;flex-direction:column;gap:12px"><div data-b style="flex:1;min-height:0"></div><div class="row"><span class="grow muted">Entra en la carpeta que tiene los vídeos.</span><button class="btn" data-back>Atrás</button><button class="btn main" data-ok>Buscar en esta carpeta</button></div></div>`);
        const b = browser($('[data-b]', body), { pick: 'folder' });
        $('[data-back]', body).onclick = () => { d.classList.remove('full'); search(); };
        $('[data-ok]', body).onclick = async e => { e.target.disabled = true; await apply({ folder: b.folder?.path }); if (e.target.isConnected) e.target.disabled = false; };
      };
      search();
    },
  });
}
