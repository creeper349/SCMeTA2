// Run with Node.js: node tests/workflow_export_frontend.mjs
import assert from 'node:assert/strict';
import ELK from '../scMM/components/processing_graph/elk-0.12.2.bundled.js';
import workflowExport from '../scMM/components/processing_graph/workflow-export.js';

const engine = new ELK();
const measure = (text, heading) => text.length * (heading ? 12 : 10);
const card = (id, inputs, output = 'Output', label = id) => ({
  id, label, inputs: inputs.map(name => [name, name]), output, x: 0, y: 0,
});
const wire = (source, target, port = 'input') => ({source, target, port});
const nodes = [card('source', []), card('upper', ['input']), card('middle', ['input']),
  card('lower', ['input']), card('merge', ['A', 'B', 'C'], 'Output', '合并参考离子与候选质谱特征列表'),
  card('result', ['input'], null), card('unconnected', [])];
const wires = [wire('source', 'lower'), wire('source', 'middle'), wire('source', 'upper'),
  wire('lower', 'merge', 'C'), wire('middle', 'merge', 'B'), wire('upper', 'merge', 'A'), wire('merge', 'result')];
const {geometry} = await workflowExport.arrange(engine, nodes, wires, measure);
assert.equal(geometry.children.length, nodes.length);
assert.equal(geometry.edges.length, wires.length);
const byId = new Map(geometry.children.map(node => [node.id, node]));
assert(byId.get('merge').width > byId.get('source').width);
assert.deepEqual(byId.get('merge').ports.slice(0, 3).map(port => port.id), ['port:merge:A', 'port:merge:B', 'port:merge:C']);
const inside = (value, left, right) => left + 1e-6 < value && value < right - 1e-6;
const overlaps = (a, b, low, high) => Math.min(high, Math.max(a, b)) - Math.max(low, Math.min(a, b)) > 1e-6;
for (const [i, first] of geometry.children.entries()) {
  assert(first.x >= 0 && first.y >= 0 && first.x + first.width <= geometry.width && first.y + first.height <= geometry.height);
  for (const second of geometry.children.slice(i + 1)) {
    assert(!(overlaps(first.x, first.x + first.width, second.x, second.x + second.width) &&
             overlaps(first.y, first.y + first.height, second.y, second.y + second.height)), 'no overlapping nodes');
  }
}
const segments = [];
for (const [i, edge] of geometry.edges.entries()) {
  const {source, target, port} = wires[i];
  const position = (id, name) => {
    const node = byId.get(id), anchor = node.ports.find(item => item.id === `port:${id}:${name}`);
    return {x: node.x + anchor.x, y: node.y + anchor.y};
  };
  assert.equal(edge.sections.length, 1);
  const section = edge.sections[0];
  assert.deepEqual(section.startPoint, position(source, 'out'));
  assert.deepEqual(section.endPoint, position(target, port));
  const points = [section.startPoint, ...(section.bendPoints || []), section.endPoint];
  for (const [j, a] of points.slice(0, -1).entries()) {
    const b = points[j + 1];
    assert(a.x === b.x || a.y === b.y, 'orthogonal edges');
    for (const node of geometry.children) {
      assert(!(a.x === b.x
        ? inside(a.x, node.x, node.x + node.width) && overlaps(a.y, b.y, node.y, node.y + node.height)
        : inside(a.y, node.y, node.y + node.height) && overlaps(a.x, b.x, node.x, node.x + node.width)),
      'edges must route outside the nodes');
    }
    segments.push([a, b]);
  }
}
for (const [a, b] of segments.filter(([a, b]) => a.x === b.x)) {
  for (const [c, d] of segments.filter(([a, b]) => a.y === b.y)) {
    assert(!(inside(c.y, Math.min(a.y, b.y), Math.max(a.y, b.y)) &&
             inside(a.x, Math.min(c.x, d.x), Math.max(c.x, d.x))), 'crossing-free branch example');
  }
}
const moved = nodes.map((node, i) => ({...node, x: i * 7, y: 400 - i * 70}));
const rearranged = (await workflowExport.arrange(engine, moved, wires, measure)).geometry;
const positions = layout => layout.children.map(({id, x, y}) => [id, x, y]);
assert.deepEqual(positions(rearranged), positions(geometry));
const isolated = (await workflowExport.arrange(engine, [card('only', [], null)], [], measure)).geometry;
assert(isolated.width > 0 && isolated.height > 0);
const vertical = (await workflowExport.arrange(engine, nodes, wires, measure, 'DOWN')).geometry;
const anchors = new Map();
for (const node of vertical.children) {
  for (const port of node.ports) {
    assert(port.y === (port.id.endsWith(':out') ? node.height : 0));
    anchors.set(port.id, {x: node.x + port.x, y: node.y + port.y});
  }
}
assert.equal(vertical.edges.length, wires.length);
for (const [i, edge] of vertical.edges.entries()) {
  const {source, target, port} = wires[i];
  assert.deepEqual(edge.sections[0].startPoint, anchors.get(`port:${source}:out`));
  assert.deepEqual(edge.sections.at(-1).endPoint, anchors.get(`port:${target}:${port}`));
}
console.log('Workflow SVG layout verified: port endpoints, orthogonal routes, node clearance and independent editor coordinates.');
