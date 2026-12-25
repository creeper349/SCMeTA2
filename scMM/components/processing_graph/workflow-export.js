/* ELKjs supplies layered placement and orthogonal routes for the exported drawing. */
(() => {
  const headingHeight = 34, rowHeight = 23;
  const portId = (id, name) => `port:${id}:${name}`;

  async function arrange(engine, nodes, connections, measure, direction = 'RIGHT') {
    const vertical = direction === 'DOWN';
    const cards = new Map();
    const children = nodes.map(({id, label, inputs, output}) => {
      const rows = inputs.map(([name, text]) => ({name, text, side: vertical ? 'NORTH' : 'WEST'}));
      if (output) rows.push({name: 'out', text: output, side: vertical ? 'SOUTH' : 'EAST'});
      const inputWidth = Math.max(0, ...inputs.map(([, text]) => measure(text, false) + 20));
      const width = Math.ceil(Math.max(vertical ? 208 : 146, measure(label, true) + 32,
        vertical ? inputWidth * inputs.length : 0, ...rows.map(row => measure(row.text, false) + 32)));
      const headingY = vertical && inputs.length ? rowHeight : 0;
      const height = vertical ? headingY + headingHeight + (output ? rowHeight : 0)
        : headingHeight + rows.length * rowHeight + 9;
      cards.set(id, {label, rows, headingY});
      return {id, width, height, layoutOptions: {'elk.portConstraints': 'FIXED_POS'},
        ports: rows.map(({name, side}, i) => {
          const position = vertical
            ? {x: side === 'NORTH' ? width * (i + .5) / inputs.length : width / 2, y: side === 'NORTH' ? 0 : height}
            : {x: side === 'WEST' ? 0 : width, y: headingHeight + 12 + i * rowHeight};
          return {id: portId(id, name), width: 0, height: 0, ...position,
            layoutOptions: {'elk.port.side': side}};
        })};
    });
    const edges = connections.map(({source, target, port}, i) => ({
      id: `wire:${i}`, sources: [portId(source, 'out')], targets: [portId(target, port)],
    }));
    const geometry = await engine.layout({id: ':workflow', children, edges, layoutOptions: {
      'elk.algorithm': 'layered', 'elk.direction': direction, 'elk.edgeRouting': 'ORTHOGONAL',
      'elk.padding': '[top=22,left=22,bottom=22,right=22]',
      'elk.spacing.nodeNode': '32', 'elk.spacing.componentComponent': '36',
      'elk.layered.spacing.nodeNodeBetweenLayers': vertical ? '32' : '52',
      'elk.layered.spacing.edgeNodeBetweenLayers': vertical ? '12' : '17',
      'elk.layered.spacing.edgeEdgeBetweenLayers': '11',
    }});
    return {geometry, cards, vertical};
  }

  function draw(svg, {geometry, cards, vertical}, title, font) {
    const width = Math.ceil(geometry.width), height = Math.ceil(geometry.height);
    const style = {text: '#172337', card: '#ffffff', header: '#eaf2fa', border: '#aebed0',
      wire: '#4b6884', port: '#365e87'};
    svg.attr('xmlns', 'http://www.w3.org/2000/svg').attr('font-family', font).attr('fill', style.text)
      .attr('viewBox', `0 0 ${width} ${height}`).attr('width', width).attr('height', height);
    svg.append('title').text(title);
    svg.append('rect').attr('width', width).attr('height', height).attr('fill', style.card);
    const arrow = svg.append('defs').append('marker').attr('id', 'workflow-arrow')
      .attr('viewBox', '0 0 8 8').attr('refX', 11).attr('refY', 4)
      .attr('markerUnits', 'userSpaceOnUse').attr('markerWidth', 8).attr('markerHeight', 8).attr('orient', 'auto');
    arrow.append('path').attr('d', 'M0 0 L8 4 L0 8 Z').attr('fill', style.wire);
    const routes = svg.append('g').attr('fill', 'none').attr('stroke', style.wire).attr('stroke-width', 1.5)
      .attr('stroke-linejoin', 'round').attr('stroke-linecap', 'round');
    const active = new Set(geometry.edges.flatMap(edge => [...edge.sources, ...edge.targets]));
    for (const edge of geometry.edges) {
      for (const section of edge.sections) {
        const points = [section.startPoint, ...(section.bendPoints || []), section.endPoint];
        routes.append('path').attr('d', points.map(({x, y}, i) => `${i ? 'L' : 'M'}${x} ${y}`).join(' '))
          .attr('data-source', edge.sources[0]).attr('data-target', edge.targets[0])
          .attr('marker-end', section.outgoingSections?.length ? null : 'url(#workflow-arrow)');
      }
    }
    for (const node of geometry.children) {
      const {label, rows, headingY} = cards.get(node.id);
      const card = svg.append('g').attr('data-node', node.id).attr('transform', `translate(${node.x} ${node.y})`);
      card.append('rect').attr('width', node.width).attr('height', node.height).attr('rx', 7)
        .attr('fill', style.card).attr('stroke', style.border);
      card.append('rect').attr('x', 1).attr('y', headingY + 1).attr('width', node.width - 2).attr('height', headingHeight - 1)
        .attr('rx', 6).attr('fill', style.header);
      card.append('text').attr('x', vertical ? node.width / 2 : 12).attr('y', headingY + 22)
        .attr('text-anchor', vertical ? 'middle' : 'start').attr('font-size', 13).attr('font-weight', 650).text(label);
      const ports = new Map(node.ports.map(port => [port.id, port]));
      for (const {name, text, side} of rows) {
        const {id, x, y} = ports.get(portId(node.id, name));
        const input = side === 'WEST';
        card.append('circle').attr('data-port', id).attr('cx', x).attr('cy', y).attr('r', 3.6).attr('stroke', style.port)
          .attr('fill', active.has(id) ? style.port : style.card);
        const caption = card.append('text').attr('font-size', 11).text(text);
        if (vertical) {
          caption.attr('x', x).attr('y', side === 'NORTH' ? 17 : node.height - 9).attr('text-anchor', 'middle');
        } else {
          caption.attr('x', input ? 11 : node.width - 11).attr('y', y + 4).attr('text-anchor', input ? 'start' : 'end');
        }
      }
    }
    return svg;
  }

  const workflowExport = {arrange, draw};
  if (typeof module === 'undefined') window.SCMMWorkflowExport = workflowExport;
  else module.exports = workflowExport;
})();
