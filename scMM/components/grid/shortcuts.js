(() => {
  if (window.scmmHistoryKeys) return;
  window.scmmHistoryKeys = true;
  function trigger(event) {
    const key = event.key.toLowerCase();
    if (!(event.ctrlKey || event.metaKey) || event.altKey || !['z', 'y'].includes(key)) return;
    if (event.target.closest?.('input:not([type=checkbox]):not([type=radio]),textarea,[contenteditable=true]')) return;
    const modal = document.querySelector('[role=dialog]');
    const direction = key === 'y' || event.shiftKey ? 'redo' : 'undo';
    const prefix = modal ? 'prm' : 'scmm';
    const button = (modal || document).querySelector('.st-key-' + prefix + '_' + direction + ' button');
    if (!button) return;
    event.preventDefault();
    event.stopPropagation();
    if (!event.repeat && !button.disabled) button.click();
  }
  document.addEventListener('keydown', trigger, true);
  window.addEventListener('scmm-grid-history', e => trigger(e.detail));
})();
