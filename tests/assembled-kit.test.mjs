import assert from 'node:assert/strict';
import test from 'node:test';
import { buildAssembledKitParts } from '../web/assembled-kit.js';
import { resolvePrintDesign } from '../web/export-design.js';
import { getPattern } from '../web/geometry.js';
import { cross, dot, norm, scale, sub, unit } from '../web/geometry/polygons.js';
import { buildKitParts } from '../web/kits.js';

function request(method, target, patterns) {
  const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  return { format: 'kit', method, target, patterns, selections, edgeMm: 60 };
}

async function readFaces(stl) {
  const view = new DataView(await stl.arrayBuffer());
  return Array.from({ length: view.getUint32(80, true) }, (_, i) =>
    Array.from({ length: 3 }, (_, j) => [0, 1, 2].map((d) =>
      view.getFloat32(96 + 50 * i + 12 * j + 4 * d, true))));
}

for (const method of ['tape', 'magnet', 'snap']) {
  test(method + ' assembly rigidly repositions all printed facets for a mirrored overlay', async () => {
    const design = resolvePrintDesign(request(method, 'P1m', ['O0', 'P1m']));
    const { parts } = await buildKitParts(method, design.net, design.options);
    const folded = await buildAssembledKitParts(method, design);
    const name = Object.keys(parts)[0];
    const flat = await readFaces(parts[name]), assembled = await readFaces(folded[name]);
    assert.equal(flat.length, assembled.length);
    assert.ok(assembled.some((face) => face.some((p) => Math.abs(p[2]) > 15)));
    for (const [index, face] of assembled.entries()) {
      for (let j = 0; j < 3; j++) {
        const k = (j + 1) % 3;
        const original = norm(sub(flat[index][k], flat[index][j]));
        assert.ok(Math.abs(norm(sub(face[k], face[j])) - original) < 3e-5);
      }
    }
  });
}

test('both eyes of each installed TPU link sit on the studs of the selected closure', async () => {
  // Only the seven perimeter pairs used by this mirror target should have
  // straps. Other studs from the overlay still belong to the printed panels.
  const design = resolvePrintDesign(request('snap', 'T1m', ['T1m', 'C0']));
  const { parts, details } = await buildKitParts('snap', design.net, design.options);
  const folded = await buildAssembledKitParts('snap', design);
  const flatPanels = await readFaces(parts['panels-rigid.stl']);
  const panels = await readFaces(folded['panels-rigid.stl']);
  const links = await readFaces(folded['links-TPU.stl']);
  const topVertices = new Map();
  for (const [i, face] of flatPanels.entries()) {
    if (!face.every((p) => Math.abs(p[2] - 3.2) < 1e-5)) continue;
    const posed = panels[i];
    const outward = unit(cross(sub(posed[1], posed[0]), sub(posed[2], posed[0])));
    for (const [j, p] of face.entries()) {
      const key = p.join(',');
      const v = topVertices.get(key) ?? { count: 0, point: posed[j], outward };
      v.count++;
      topVertices.set(key, v);
    }
  }
  const studs = [...topVertices.values()].filter((v) => v.count === 24);
  const used = new Set();
  const vertices = [...new Map(links.flat().map((p) => [p.join(','), p])).values()];
  for (const stud of studs) {
    const base = sub(stud.point, scale(stud.outward, 3.2 - 1.4));
    const rim = vertices.filter((v) =>
      Math.abs(norm(sub(v, base)) - 1.65) < 1e-4 && Math.abs(dot(sub(v, base), stud.outward)) < 1e-4);
    if (rim.length === 24) used.add(stud);
  }
  assert.equal(used.size, 2 * (details.hingeLinks + details.seamLinks));
  assert.ok(studs.length > used.size, 'unused fittings for the other closure');
});
