/* Rectangular selection and text clipboard for the local data grids. */
window.ScmmGrid = (() => {
  const cellSelector = '[data-grid-row][data-grid-col]';
  const controls = 'button,select,input,textarea,[contenteditable=true]';

  function tsv(rows) {
    return rows.map(row => row.map(value => {
      const text = value == null ? '' : String(value);
      return /[\t\r\n"]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
    }).join('\t')).join('\r\n');
  }

  function parse(text) {
    const rows = [[]];
    let value = '', quoted = false;
    for (let i = 0; i < text.length; i++) {
      const char = text[i];
      if (char === '"' && quoted && text[i + 1] === '"') { value += '"'; i++; }
      else if (char === '"' && (quoted || !value)) quoted = !quoted;
      else if (!quoted && ['\t', '\r', '\n'].includes(char)) {
        rows.at(-1).push(value); value = '';
        if (char !== '\t') {
          if (char === '\r' && text[i + 1] === '\n') i++;
          if (i < text.length - 1) rows.push([]);
          else return rows;
        }
      } else value += char;
    }
    rows.at(-1).push(value);
    return rows;
  }

  function legacyCopy(viewport, text) {
    const input = document.createElement('textarea');
    input.value = text;
    input.style.cssText = 'position:fixed;left:-10000px;top:0';
    document.body.appendChild(input);
    input.select();
    const copied = document.execCommand?.('copy');
    input.remove();
    viewport.focus({preventScroll: true});
    return copied;
  }

  function attach(viewport, options) {
    let anchor, active, dragging = false, drawMoved = false, suppressClick = false;
    let requested, filling, scrollTimer, serial = 0;
    const handle = options.update && document.createElement('span');
    if (handle) handle.className = 'grid-fill';
    viewport.tabIndex = 0;
    document.addEventListener('keydown', event => {
      if (event.target.closest('input[type=text],textarea,[contenteditable=true]')) return;
      if ((event.ctrlKey || event.metaKey) && ['z', 'y'].includes(event.key.toLowerCase())) {
        parent.dispatchEvent(new CustomEvent('scmm-grid-history', {detail: event}));
      }
    });

    function point(element) {
      const cell = element?.closest(cellSelector);
      return cell ? {row: Number(cell.dataset.gridRow), col: Number(cell.dataset.gridCol)} : null;
    }

    function range() {
      if (!anchor || !active) return null;
      return {top: Math.min(anchor.row, active.row), bottom: Math.max(anchor.row, active.row),
              left: Math.min(anchor.col, active.col), right: Math.max(anchor.col, active.col)};
    }

    function paint() {
      const area = range();
      if (handle) handle.remove();
      for (const cell of viewport.querySelectorAll(cellSelector)) {
        const {row, col} = point(cell);
        cell.classList.toggle('grid-selected', !!area && row >= area.top && row <= area.bottom &&
                              col >= area.left && col <= area.right);
        if (handle && area?.top > 0 && row === area.bottom && col === area.right &&
            cell.classList.contains('editable') && !cell.querySelector(controls)) cell.appendChild(handle);
      }
    }

    function choose(next, extend = false) {
      if (!extend || !anchor) anchor = next;
      active = next;
      paint();
    }

    function copyArea(area) {
      function write(text) {
        if (!legacyCopy(viewport, text)) navigator.clipboard?.writeText(text).catch(() => {});
      }
      // Check coverage before iterating every cell in a large virtual selection.
      const rows = [];
      if (!options.loaded || options.loaded(area)) {
        for (let row = area.top; row <= area.bottom; row++) {
          const line = [];
          for (let col = area.left; col <= area.right; col++) line.push(options.read(row, col));
          rows.push(line);
        }
        write(tsv(rows));
      } else if (options.request) {
        if (requested) requested.resolve('');
        const id = `${Date.now()}-${++serial}`;
        const text = new Promise(resolve => { requested = {id, resolve}; });
        if (navigator.clipboard?.write && typeof ClipboardItem !== 'undefined') {
          navigator.clipboard.write([new ClipboardItem({'text/plain': text.then(value => new Blob([value], {type:'text/plain'}))})])
            .catch(() => text.then(write));
        } else text.then(write);
        options.request(area, id);
      }
    }

    viewport.addEventListener('pointerdown', event => {
      if (event.button !== 0 || event.target.closest(controls)) return;
      const next = point(event.target);
      if (!next) return;
      event.preventDefault();
      viewport.focus({preventScroll: true});
      filling = event.target === handle ? range() : null;
      if (!filling) choose(next, event.shiftKey);
      drawMoved = event.shiftKey || !!filling;
      dragging = true;
    });
    function extendTo(target) {
      const next = point(target);
      if (next && filling) {
        anchor = {row: filling.top, col: filling.left};
        next.col = filling.right;
        next.row = Math.max(filling.bottom, next.row);
      }
      if (next && (next.row !== active.row || next.col !== active.col)) {
        drawMoved = true;
        choose(next, true);
      }
    }
    document.addEventListener('pointermove', event => {
      if (!dragging) return;
      clearInterval(scrollTimer);
      if (!event.buttons) { extendTo(event.target); return; }
      const box = viewport.getBoundingClientRect();
      const [top, left] = options.frozen?.() ?? [0, 0];
      const x = event.clientX - box.left, y = event.clientY - box.top;
      const dx = filling ? 0 : x > viewport.clientWidth - 10 ? 60 : x < left + 6 ? -60 : 0;
      const dy = y > viewport.clientHeight - 10 ? 28 : y < top + 6 ? -28 : 0;
      extendTo(document.elementFromPoint(event.clientX, event.clientY));
      if (!drawMoved) return;
      viewport.setPointerCapture(event.pointerId);
      if (!dx && !dy) return;
      const px = box.left + Math.max(left + 3, Math.min(viewport.clientWidth - 4, x));
      const py = box.top + Math.max(top + 3, Math.min(viewport.clientHeight - 4, y));
      scrollTimer = setInterval(() => {
        viewport.scrollBy(dx, dy);
        requestAnimationFrame(() => { if (dragging) extendTo(document.elementFromPoint(px, py)); });
      }, 70);
    });
    const endDrag = event => {
      if (!dragging) return;
      clearInterval(scrollTimer);
      dragging = false;
      if (filling && event.type === 'pointerup' && active.row > filling.bottom) {
        const updates = [], height = filling.bottom - filling.top + 1;
        for (let row = filling.bottom + 1; row <= active.row; row++) {
          for (let col = filling.left; col <= filling.right; col++) {
            updates.push({row, col, value: options.read(filling.top + (row - filling.top) % height, col)});
          }
        }
        options.update(updates);
      }
      filling = null;
      suppressClick = drawMoved;
      setTimeout(() => { suppressClick = false; }, 0);
    };
    document.addEventListener('pointerup', endDrag);
    document.addEventListener('pointercancel', endDrag);
    window.addEventListener('blur', endDrag);
    viewport.addEventListener('click', event => {
      if (suppressClick) { event.stopImmediatePropagation(); event.preventDefault(); }
    }, true);

    viewport.addEventListener('keydown', event => {
      if (!active || event.target.closest(controls)) return;
      const command = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();
      const area = range();
      if (command && key === 'c') {
        event.preventDefault();
        copyArea(area);
      } else if (command && options.update && (key === 'd' || key === 'r')) {
        event.preventDefault();
        const updates = [];
        for (let row = area.top; row <= area.bottom; row++) {
          for (let col = area.left; col <= area.right; col++) {
            if (key === 'd' ? row === area.top : col === area.left) continue;
            updates.push({row, col, value: options.read(key === 'd' ? area.top : row, key === 'r' ? area.left : col)});
          }
        }
        options.update(updates);
      } else if (options.edit && ['enter', 'f2'].includes(key) && event.target === viewport) {
        event.preventDefault();
        options.edit(active.row, active.col);
      } else if (key === 'escape') {
        anchor = active = null;
        paint();
      } else if (key.startsWith('arrow')) {
        const [nrows, ncols] = options.shape();
        const row = active.row + (key === 'arrowdown' ? 1 : key === 'arrowup' ? -1 : 0);
        const col = active.col + (key === 'arrowright' ? 1 : key === 'arrowleft' ? -1 : 0);
        const next = {row: Math.min(nrows - 1, Math.max(0, row)), col: Math.min(ncols - 1, Math.max(0, col))};
        event.preventDefault();
        choose(next, event.shiftKey);
        if (options.reveal) options.reveal(next);
        else viewport.querySelector(`[data-grid-row="${next.row}"][data-grid-col="${next.col}"]`)
          ?.scrollIntoView({block: 'nearest', inline: 'nearest'});
      }
    });
    viewport.addEventListener('paste', event => {
      if (!active || !options.update || event.target.closest(controls)) return;
      const text = event.clipboardData?.getData('text/plain');
      if (text == null) return;
      event.preventDefault();
      const area = range(), source = parse(text);
      const cells = [];
      const single = source.length === 1 && source[0].length === 1;
      const rows = single ? area.bottom - area.top + 1 : source.length;
      for (let r = 0; r < rows; r++) {
        const cols = single ? area.right - area.left + 1 : source[r].length;
        for (let c = 0; c < cols; c++) {
          cells.push({row: area.top + r, col: area.left + c, value: single ? source[0][0] : source[r][c]});
        }
      }
      options.update(cells);
    });

    return {paint, reset() { anchor = active = null; paint(); }, receive(payload) {
      if (payload && requested?.id === payload.id) { requested.resolve(payload.text); requested = null; }
    }};
  }

  function mark(element, row, col) {
    element.dataset.gridRow = row;
    element.dataset.gridCol = col;
    return element;
  }

  return {attach, mark, tsv, parse};
})();
