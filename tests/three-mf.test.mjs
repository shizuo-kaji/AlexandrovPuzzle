import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern } from '../web/geometry.js';
import { exportDesign } from '../web/export-design.js';
import { unpack } from './archive-helpers.mjs';
import { inspectSTL } from './mesh-helpers.mjs';
import { isPanelName, parsePanelName } from '../web/panel-names.js';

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
      const objects = joinPanels(await readModel({ ...request, couponOnly }), files);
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

function checkPinMap(map, count) {
  const lengths = [...map.matchAll(/>#\d+\s+\/\s+(\d+\.\d+)<\/text>/g)].map((m) => Number(m[1]));
  const lines = [...map.matchAll(/<line x1="([^"]+)" y1="([^"]+)" x2="([^"]+)" y2="([^"]+)"/g)];
  assert.ok(lengths.length >= count);
  assert.equal(lines.length, lengths.length * 2, 'Every loose pin maps to one installed pin');
  for (const [i, line] of lines.entries()) {
    const [x1, y1, x2, y2] = line.slice(1).map(Number);
    assert.ok(Math.abs(Math.hypot(x2 - x1, y2 - y1) - lengths[Math.floor(i / 2)]) <= 0.051);
  }
}

// The panels of a kit are objects of their own, named alike in every kit
// (one code, numbers 1 to n); the ZIP has them as one STL. Join them up,
// in order, under that STL's name.
function joinPanels(meshes, files) {
  const panels = meshes.filter((m) => isPanelName(m.name));
  if (!panels.length) return meshes;
  const named = panels.map((m) => parsePanelName(m.name));
  assert.equal(new Set(named.map((n) => n.code)).size, 1, 'One code per kit');
  assert.deepEqual(named.map((n) => n.number).sort((a, b) => a - b), panels.map((_, i) => i + 1));
  const stlName = Object.keys(files).find((f) => /^panels.*\.stl$/.test(f)).replace(/\.stl$/, '');
  const combined = { name: stlName, vertices: [], triangles: [] };
  for (const mesh of panels) {
    assert.ok(!mesh.transform);
    const offset = combined.vertices.length;
    combined.vertices.push(...mesh.vertices);
    for (const face of mesh.triangles) combined.triangles.push(face.map((j) => offset + j));
  }
  return [combined, ...meshes.filter((m) => !isPanelName(m.name))];
}

function checkIndividualPanels(meshes, shells, files, stlName) {
  const combined = { name: stlName, vertices: [], triangles: [] };
  for (const [i, mesh] of meshes.slice(0, shells.length).entries()) {
    assert.ok(!mesh.transform);
    // Kit panels carry the net's names; the pieces of a fit sample, which
    // is no net, keep panel-1, panel-2, ….
    assert.ok(isPanelName(mesh.name) || mesh.name === 'panel-' + (i + 1), mesh.name);
    assert.equal(mesh.triangles.length, shells[i].faces.length, 'One intact shell per selectable object');
    const offset = combined.vertices.length;
    combined.vertices.push(...mesh.vertices);
    for (const face of mesh.triangles) combined.triangles.push(face.map((j) => offset + j));
  }
  compareParts([combined, ...meshes.slice(shells.length)], files);
}

for (const style of ['cone', 'filament']) {
  test(style + ' hinge kit and sample export the matching parts and assembly maps', async () => {
    const cube = getPattern('C0');
    const request = {
      target: cube.id, patterns: [cube.id], selections: { C0: cube.creases.map((c) => c.id) },
      edgeMm: 30, format: 'kit', method: 'hinge', hingeSettings: { style },
    };
    const files = await unpack((await exportDesign(request)).blob);
    for (const couponOnly of [false, true]) {
      const names = [couponOnly ? 'sample-hinge' : 'panels-hinged'];
      if (style === 'filament') names.push(couponOnly ? 'sample-pins' : 'pins');
      else assert.equal(files[couponOnly ? 'sample-pins.stl' : 'pins.stl'], undefined);
      const parts = await readModel({ ...request, couponOnly });
      const meshes = style === 'filament' ? joinPanels(parts, files) : parts;
      const mapName = couponOnly ? 'sample-hinge-placement.svg' : 'hinge-placement.svg';
      const map = decoder.decode(files[mapName]);
      if (style === 'filament') {
        assert.deepEqual(meshes.map((m) => m.name).sort(), [...names].sort());
        compareParts(meshes, files);
        checkPinMap(map, couponOnly ? 2 : 5);
      }
      else {
        const panelCount = couponOnly ? 3 : 6;
        // Each panel twice, as printed and as assembled, by number or name.
        const labels = [...map.matchAll(/<text\b[^>]*>([A-Z]{3}\d+|\d+)<\/text>/g)].map((m) => m[1]).slice(0, 2 * panelCount);
        const expected = couponOnly ? Array.from({ length: panelCount }, (_, i) => String(i + 1)) : meshes.map((m) => m.name);
        assert.deepEqual(labels, expected.flatMap((label) => [label, label]));
        const markedSeams = [...map.matchAll(/>C0 · ([A-G])\s/g)].map((m) => m[1]);
        assert.equal(new Set(markedSeams).size, couponOnly ? 0 : 2, 'Mark the two integrated catches on the complete cube');
        if (couponOnly) assert.match(map, />△ · A\s+panel 1 at L1 ＋ panel 3 at L2</);
        const blob = new Blob([files[names[0] + '.stl']], { type: 'model/stl' });
        const { shells } = await inspectSTL(blob, { spherical: couponOnly });
        assert.equal(shells.length, panelCount, 'All joint parts are integral to their panels');
        assert.deepEqual(Object.keys(files).filter((name) => name.endsWith('.stl')).sort(),
          ['panels-hinged.stl', 'sample-hinge.stl'], 'The panel bodies include all perimeter fittings');
        assert.equal(meshes.length, panelCount, 'One printable object per panel');
        checkIndividualPanels(meshes, shells, files, names[0]);
      }
      if (couponOnly) {
        const sample = await unpack((await exportDesign({ ...request, couponOnly })).blob);
        assert.ok(!Object.keys(sample).some((name) => name.startsWith('seam-clip-')));
        for (const name of names) assert.deepEqual(sample[name + '.stl'], files[name + '.stl']);
        assert.deepEqual(sample[mapName], files[mapName]);
        if (style === 'cone') {
          const direct = await exportDesign({ ...request, couponOnly, fileType: '3mf' });
          assert.match(direct.filename, /sample-hinge-snap-cone-single-latch\.3mf$/);
          const bytes = new Uint8Array(await direct.blob.arrayBuffer());
          assert.deepEqual(sample['sample-hinge.3mf'], bytes);
          assert.deepEqual(files['sample-hinge.3mf'], bytes);
          assert.match(decoder.decode(sample['BUILD-ja.txt']), /直角二等辺三角形[^\n]*切り欠き[^\n]*くぼみ/);
          assert.match(decoder.decode(sample['BUILD-en.txt']), /right triangle[^\n]*notch[^\n]*recess/);
        }
      }
    }
    const uncut = { ...request, selections: { C0: [] } };
    const [single, ...others] = (await readModel(uncut)).map((m) => m.name);
    assert.match(single, /^[A-Z]{3}1$/, 'An uncut sheet is one named panel');
    assert.deepEqual(others, style === 'cone' ? [] : ['pins'].filter((name) => others.includes(name)));
    const uncutFiles = await unpack((await exportDesign(uncut)).blob);
    assert.ok(!uncutFiles['pins.stl']);
    assert.equal(Boolean(uncutFiles['sample-pins.stl']), style === 'filament');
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
    const objects = joinPanels(await readModel(request), files);
    assert.equal(objects.length, 1);
    compareParts(objects, files);
  });
}
