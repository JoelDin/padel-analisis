// Antes de pintar nada: el tema guardado (oscuro si no se ha elegido) para que la página no parpadee.
try { document.documentElement.dataset.theme = localStorage.getItem('padel-tema') === 'light' ? 'light' : 'dark'; } catch { /* sin almacenamiento */ }
