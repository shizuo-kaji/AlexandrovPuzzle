import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern } from '../web/geometry.js';
import { exportDesign } from '../web/export-design.js';
import { buildPrintPreviewMesh, createPrintPreview } from '../web/print-preview.js';
import { createPrintRenderer } from '../web/print-renderer.js';
import { unpack } from './archive-helpers.mjs';

const patterns = ['O1', 'Q0'];
const options = { target: 'O1', patterns, edgeMm: 60, fileType: '3mf',
  selections: Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)])) };

for (const spec of [
  { format: 'solid' }, { format: 'kit', method: 'tape' },
  ...['hinge', 'magnet', 'snap'].flatMap((method) => [false, true].map((couponOnly) => ({
    format: 'kit', method, couponOnly,
  }))),
  ...['cone', 'filament'].flatMap((style) => [false, true].map((couponOnly) => ({
    format: 'kit', method: 'hinge', hingeSettings: { style }, couponOnly,
  }))),
]) {
  test('print preview has the placed vertices and faces of its 3MF: ' +
    [spec.hingeSettings?.style || spec.method || 'solid', spec.couponOnly ? 'sample' : 'model'].join(' '), async () => {
    const request = { ...options, ...spec };
    if (spec.method === 'hinge') request.hingeSettings ??= { radialClearance: 0.35, axialGap: 0.40 };
    const mesh = await buildPrintPreviewMesh(request);
    if (request.hingeSettings) {
      const standard = await buildPrintPreviewMesh({ ...request, hingeSettings: undefined });
      assert.notDeepEqual(mesh.groups[0].positions, standard.groups[0].positions);
    }
    const files = await unpack((await exportDesign(request)).blob);
    const xml = new TextDecoder().decode(files['3D/3dmodel.model']);
    const parts = [...xml.matchAll(/<object\b[^>]* name="([^"]+)">(.*?)<\/object>/gs)];
    assert.equal(parts.length, mesh.groups.length);
    const extents = [0, 0, 0];
    for (const [index, [, name, content]] of parts.entries()) {
      const g = mesh.groups[index];
      assert.equal(g.name, name);
      const vertices = [...content.matchAll(/<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"\/>/g)];
      assert.equal(vertices.length * 3, g.positions.length);
      vertices.forEach((match, i) => match.slice(1).forEach((value, axis) => {
        const coord = Number(value);
        assert.equal(g.positions[3 * i + axis], Math.fround(coord));
        extents[axis] = Math.max(extents[axis], coord);
      }));
      const facets = [...content.matchAll(/<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"\/>/g)];
      assert.deepEqual([...g.triangles], facets.flatMap((m) => m.slice(1).map(Number)));
      assert.equal(g.normals.length, g.triangles.length);
    }
    assert.deepEqual(mesh.dimensions, extents);
  });
}

test('snap-cone bed and assembled previews keep the locks on their panels for both closures', async () => {
  const request = { ...options, edgeMm: 34, method: 'hinge', format: 'kit', hingeSettings: { style: 'cone' } };
  const bed = await buildPrintPreviewMesh(request);
  assert.equal(bed.groups.length, 16);
  // Panels named alike in every kit: one code, numbers 1 to 16.
  const named = bed.groups.map((g) => g.name.match(/^([A-Z]{3})(\d+)$/));
  assert.ok(named.every(Boolean));
  assert.equal(new Set(named.map((m) => m[1])).size, 1);
  assert.deepEqual(named.map((m) => Number(m[2])).sort((a, b) => a - b), bed.groups.map((_, i) => i + 1));
  const facetIndices = bed.groups.reduce((sum, g) => sum + g.triangles.length, 0);
  for (const target of patterns) {
    const folded = await buildPrintPreviewMesh({ ...request, target, assembled: true });
    assert.deepEqual(folded.groups.map((g) => g.name), ['panels-hinged']);
    assert.equal(folded.groups[0].triangles.length, facetIndices, 'Including fittings unused by this target');
  }
});

test('assembled hinged CTQ keeps every printed facet and folds about the raised pin plane', async () => {
  const ids = ['C0', 'T0m', 'Q0m'];
  const edgeMm = 90;
  const request = { format: 'kit', method: 'hinge', target: 'C0', patterns: ids, edgeMm,
    selections: Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)])),
    hingeSettings: { radialClearance: 0.35, axialGap: 0.55 } };
  const bed = await buildPrintPreviewMesh(request);
  const flat = bed.groups[0];
  const distance = (coords, a, b) => Math.hypot(...[0, 1, 2].map((axis) => coords[3 * a + axis] - coords[3 * b + axis]));
  for (const target of ids) {
    const folded = await buildPrintPreviewMesh({ ...request, target, assembled: true });
    assert.equal(folded.assembled, true);
    const group = folded.groups[0];
    assert.deepEqual(group.triangles, flat.triangles);
    for (let i = 0; i < group.triangles.length; i++) {
      const a = group.triangles[i], b = group.triangles[i % 3 === 2 ? i - 2 : i + 1];
      assert.ok(Math.abs(distance(group.positions, a, b) - distance(flat.positions, a, b)) < 0.0001);
    }
    if (target === 'C0') {
      for (const side of folded.dimensions) assert.ok(Math.abs(side - (edgeMm + 2 * 4.8)) < 0.0001);
    } else if (target === 'Q0m') {
      assert.ok(Math.abs(folded.dimensions[2] - 2 * 4.8) < 0.0001);
    } else {
      assert.ok(folded.dimensions[2] > edgeMm);
    }
  }
  await assert.rejects(buildPrintPreviewMesh({ ...request, assembled: true, couponOnly: true }), /full sheet/);
  await assert.rejects(buildPrintPreviewMesh({ ...request, assembled: true,
    selections: { ...request.selections, C0: ['F1'] } }), /complete target/);
});

test('preview handles blocked workers, propagates bad geometry and discards cancelled requests', async () => {
  const original = globalThis.Worker;
  try {
    globalThis.Worker = class {
      postMessage() { queueMicrotask(() => this.onerror(new Event('error', { cancelable: true }))); }
      terminate() {}
    };
    const request = { ...options, format: 'kit', method: 'hinge', couponOnly: true };
    assert.equal((await createPrintPreview(request)).groups.length, 1);
    await assert.rejects(createPrintPreview({ ...request, format: 'solid', selections: {} }), /Incomplete target/);
    let terminated = false;
    globalThis.Worker = class {
      postMessage() {}
      terminate() { terminated = true; }
    };
    const controller = new AbortController();
    const pending = createPrintPreview(request, controller.signal);
    controller.abort();
    assert.equal(await pending, null);
    assert.equal(terminated, true);
  } finally {
    globalThis.Worker = original;
  }
});

test('renderer keeps the visible face on top regardless of material draw order', () => {
  const original = globalThis.document;
  const buffer = {
    createImageData: (width, height) => ({ width, height, data: new Uint8ClampedArray(4 * width * height) }),
    putImageData(image) { this.image = image; },
  };
  globalThis.document = { createElement: () => ({ getContext: () => buffer }) };
  try {
    const renderer = createPrintRenderer();
    const ctx = new Proxy({}, { get: () => () => {} });
    const camera = { right: [1, 0, 0], up: [0, 1, 0], eye: [0, 0, 1] };
    const group = (name, z) => ({ name, positions: Float32Array.of(0, 0, z, 1, 0, z, 0, 1, z),
      triangles: Uint32Array.of(0, 1, 2), normals: Float32Array.of(0, 0, 1) });
    const groups = [group('links-TPU', 1), group('panels', 0)];
    for (const order of [groups, groups.slice().reverse()]) {
      renderer(ctx, { groups: order, dimensions: [1, 1, 1] }, camera, 80, 60, 1, 1, [0, 0]);
      const { data, width } = buffer.image;
      const p = 4 * (Math.floor(33 * 1.5) * width + Math.floor(33 * 1.5));
      assert.equal(data[p + 3], 255);
      assert.ok(data[p + 1] > data[p], 'TPU link in front should be teal');
    }
  } finally { globalThis.document = original; }
});
