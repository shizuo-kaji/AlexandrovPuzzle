import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern } from '../web/geometry.js';
import { exportDesign } from '../web/export-design.js';
import { unpack } from './archive-helpers.mjs';
import { inspectSTL } from './mesh-helpers.mjs';

const target = 'O1',
  patterns = [target, 'Q0'];
const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
const design = { target, patterns, selections, edgeMm: 60, paper: 'A4', lang: 'ja' };
const decoder = new TextDecoder();

async function readModel(request) {
  const { filename, blob } = await exportDesign({ ...design, ...request, fileType: '3mf' });
  assert.ok(filename.endsWith('.3mf'));
  assert.equal(blob.type, 'model/3mf');
  const files = await unpack(blob);
  assert.match(
    decoder.decode(files['[Content_Types].xml']),
    /application\/vnd\.ms-package\.3dmanufacturing-3dmodel\+xml/,
  );
  const rels = decoder.decode(files['_rels/.rels']);
  assert.match(rels, /Type="http:\/\/schemas.microsoft.com\/3dmanufacturing\/2013\/01\/3dmodel"/);
  const path = /Target="\/([^"]+)"/.exec(rels)[1];
  const model = decoder.decode(files[path]);
  assert.match(model, /<model\b[^>]*unit="millimeter"/);
  assert.match(model, /xmlns="http:\/\/schemas.microsoft.com\/3dmanufacturing\/core\/2015\/02"/);
  const objects = [...model.matchAll(/<object id="(\d+)" type="model" name="([^"]+)">([\s\S]*?)<\/object>/g)];
  const items = [...model.matchAll(/<item objectid="(\d+)"(?: transform="([^"]+)")?\/>/g)];
  assert.deepEqual(
    items.map((m) => m[1]),
    objects.map((m) => m[1]),
  );
  return objects.map(([, , name, mesh], i) => ({
    name,
    vertices: [...mesh.matchAll(/<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"\/>/g)].map((m) =>
      m.slice(1).map(Number),
    ),
    triangles: [...mesh.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"\/>/g)].map((m) =>
      m.slice(1).map(Number),
    ),
    transform: items[i][2]?.split(' ').map(Number),
  }));
}

// Recover the rigid rotation from a pair of actual vertices. Check every
// facet against the source STL in winding order, including the common
// translation and the gap between independently printable material groups.
function compareParts(meshes, files) {
  const groups = meshes.map((mesh) => {
    assert.ok(!mesh.transform);
    const bytes = files[mesh.name + '.stl'];
    const stl = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    assert.equal(mesh.triangles.length, stl.getUint32(80, true));
    assert.equal(new Set(mesh.vertices.map((p) => p.join(','))).size, mesh.vertices.length);
    const source = mesh.triangles.flatMap((_, i) =>
      [0, 1, 2].map((j) => [0, 4, 8].map((k) => stl.getFloat32(96 + i * 50 + j * 12 + k, true))),
    );
    return { source, placed: mesh.triangles.flat().map((index) => mesh.vertices[index]) };
  });
  const { source, placed } = groups[0];
  const [x, y] = source[0], [u, v] = placed[0];
  const second = source.findIndex((p) => Math.hypot(p[0] - x, p[1] - y) > 1);
  const ax = source[second][0] - x, ay = source[second][1] - y;
  const bx = placed[second][0] - u, by = placed[second][1] - v;
  const len2 = ax * ax + ay * ay;
  const cos = (ax * bx + ay * by) / len2, sin = (ax * by - ay * bx) / len2;
  assert.ok(Math.abs(Math.hypot(cos, sin) - 1) < 1e-9);
  const tx = u - (cos * x - sin * y), ty = v - (sin * x + cos * y);
  let nextX = 0, minU = Infinity, minV = Infinity;
  for (const [i, group] of groups.entries()) {
    const xs = group.source.map((p) => p[0]);
    const offset = i === 0 ? 0 : nextX - Math.min(...xs);
    nextX = Math.max(...xs) + offset + 5;
    for (const [j, [x, y, z]] of group.source.entries()) {
      const [u, v, w] = group.placed[j];
      assert.ok(Math.abs(u - ((x + offset) * cos - y * sin + tx)) < 1e-8);
      assert.ok(Math.abs(v - ((x + offset) * sin + y * cos + ty)) < 1e-8);
      assert.ok(w === z);
      minU = Math.min(minU, u);
      minV = Math.min(minV, v);
    }
  }
  assert.equal(minU, 0);
  assert.equal(minV, 0);
}

test('solid 3MF retains the millimeter dimensions and overlay grooves of the selected target', async () => {
  const request = { ...design, format: 'solid' };
  const { blob } = await exportDesign(request);
  const objects = await readModel(request);
  assert.deepEqual(
    objects.map((o) => o.name),
    [target + '-solid'],
  );
  compareParts(objects, { [target + '-solid.stl']: new Uint8Array(await blob.arrayBuffer()) });
  await assert.rejects(readModel({ ...request, selections: { ...selections, [target]: [] } }), /Incomplete/);
});

for (const method of ['tape', 'magnet', 'snap', 'hinge']) {
  test(method + ' 3MF contains the production parts or just the selected fit sample', async () => {
    const request = { ...design, format: 'kit', method };
    const { blob } = await exportDesign(request);
    const files = await unpack(blob);
    for (const couponOnly of method === 'tape' ? [false] : [false, true]) {
      const objects = await readModel({ ...request, couponOnly });
      const expected = Object.keys(files).filter(
        (f) => f.endsWith('.stl') && f.startsWith('sample-') === couponOnly,
      );
      assert.deepEqual(
        objects.map((o) => o.name + '.stl'),
        expected,
      );
      assert.equal(objects.length, method === 'snap' ? 2 : 1);
      compareParts(objects, files);
      if (method === 'snap') assert.match(objects[1].name, /TPU/);
    }
  });
}

test('fit samples still export when the selected net is too small for its fittings', async () => {
  const id = 'T0';
  for (const method of ['magnet', 'snap']) {
    const request = {
      format: 'kit',
      method,
      edgeMm: 20,
      target: id,
      patterns: [id],
      selections: { [id]: getPattern(id).creases.map((c) => c.id) },
    };
    await assert.rejects(readModel(request), RangeError);
    const sample = await readModel({ ...request, couponOnly: true });
    assert.ok(sample.every((object) => object.name.startsWith('sample-')));
  }
});

test('the five-form hinge opens already rotated to fit a 256 mm square bed', async () => {
  const ids = ['C0', 'T0', 'Q0', 'P0', 'O0'];
  const [sheet] = await readModel({
    target: ids[0], patterns: ids, edgeMm: 72.1, format: 'kit', method: 'hinge',
    selections: Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)])),
  });
  assert.ok(!sheet.transform);
  for (const [i, expected] of [239.596173, 239.596173, 7.65].entries()) {
    const coords = sheet.vertices.map((p) => p[i]);
    assert.equal(Math.min(...coords), 0);
    assert.ok(Math.abs(Math.max(...coords) - expected) < 1e-5);
  }
});

for (const [ids, method, stlName, panelCount] of [
  [['C0', 'T0', 'Q0', 'P1', 'O1'], 'tape', 'panels.stl', 37],
  [['C0', 'Q0', 'P1', 'O1'], 'hinge', 'panels-hinged.stl', 22],
]) {
  test(ids.join('+') + ' exports every panel and target guide in the ' + method + ' kit', async () => {
    const selected = Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
    const request = { ...design, target: ids[0], patterns: ids, selections: selected, method, format: 'kit' };
    const files = await unpack((await exportDesign(request)).blob);
    const stl = files[stlName];
    const mesh = await inspectSTL(new Blob([stl], { type: 'model/stl' }), { spherical: method === 'tape' });
    assert.equal(mesh.components, panelCount);
    assert.match(decoder.decode(files['template.pdf']), new RegExp('/Count ' + (ids.length + 1) + '\\b'));
    const objects = await readModel(request);
    assert.equal(objects.length, 1);
    compareParts(objects, files);
  });
}
