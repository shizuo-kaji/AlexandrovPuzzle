import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern, partitionCross, PATTERNS } from '../web/geometry.js';
import { combinedNet } from '../web/net.js';
import { inset, simplified } from '../web/fabrication.js';
import { add, dot, next, norm, scale, sub, unit } from '../web/geometry/polygons.js';
import { createHingeCoupon, createHingeKit } from '../web/hinge-kit.js';
import { normalizeHingeSettings } from '../web/hinge-settings.js';
import { foldedFrameAt } from '../web/folded-print.js';
import { indexedMesh } from '../web/three-mf.js';
import { buildAssembledKitParts } from '../web/assembled-kit.js';
import { crossings, inspectSTL } from './mesh-helpers.mjs';

async function checkPanels(kit, count) {
  const { shells } = await inspectSTL(kit.panels, { spherical: false });
  assert.equal(shells.length, count, 'Each panel must be one independent shell');
  for (const { faces } of shells) {
    // Two faces per edge still allow a pinched vertex. Around each vertex,
    // the opposite edges of its incident triangles must form a single cycle.
    const links = new Map();
    for (const face of faces) {
      const keys = face.map((point) => point.join(','));
      for (let i = 0; i < 3; i++) {
        if (!links.has(keys[i])) links.set(keys[i], new Map());
        links.get(keys[i]).set(keys[(i + 1) % 3], keys[(i + 2) % 3]);
      }
    }
    for (const link of links.values()) {
      const first = link.keys().next().value;
      let current = first;
      const visited = new Set();
      while (!visited.has(current)) {
        visited.add(current);
        current = link.get(current);
      }
      assert.equal(current, first, 'Open fan around a vertex');
      assert.equal(visited.size, link.size, 'Pinched vertex');
    }
  }
  return shells;
}

async function checkSample(options, axisZ) {
  const { radialClearance, bottomRelief } = normalizeHingeSettings(options.hingeSettings);
  const shells = await checkPanels(createHingeCoupon(options), 3);
  for (const xAxis of [20, 36]) {
    // Measure through the shank inside each knuckle, just off the facet vertices.
    const walls = shells.map(({ faces }) =>
      crossings(faces, 0, [xAxis, 9.13, axisZ + 0.001]).filter((x) => Math.abs(x - xAxis) < 1.6),
    ).filter((hits) => hits.length).sort((a, b) => a[0] - b[0]);
    const [bore, pin] = walls;
    assert.equal(bore.length, 2);
    assert.equal(pin.length, 2);
    assert.ok(Math.abs((pin[1] - pin[0]) - 2.0) < 0.03, 'Pin diameter');
    assert.ok(Math.abs((pin[0] - bore[0]) - radialClearance) < 0.03, 'Left radial clearance');
    assert.ok(Math.abs((bore[1] - pin[1]) - radialClearance) < 0.03, 'Right radial clearance');
    const vertical = shells.flatMap(({ faces }) => crossings(faces, 2, [xAxis + 0.01, 9.13, 0]))
      .sort((a, b) => a - b);
    assert.equal(vertical.length, 6);
    const [, floor, pinBottom] = vertical;
    assert.ok(Math.abs(floor - (axisZ - 1 - radialClearance - bottomRelief)) < 0.005, 'Bearing floor');
    assert.ok(Math.abs(pinBottom - (axisZ - Math.sqrt(3) / 2)) < 0.001, 'Flat bridge underside');
    assert.ok(Math.abs(pinBottom - floor - (1 + radialClearance + bottomRelief - Math.sqrt(3) / 2)) < 0.005);
  }
}

test('both hinge sizes keep radial clearance at each production shaft height', async () => {
  await checkSample({}, 2.2);
  await checkSample({ completeTargets: ['O1', 'Q0'].map(getPattern) }, 4.8);
  await checkSample({ hingeSettings: { radialClearance: 0.20, bottomRelief: 0 } }, 2.2);
  await checkSample({ hingeSettings: { radialClearance: 0.55, bottomRelief: 0.20 } }, 2.2);
});

// Slice across the hole at each interval between printed knuckle ends.
// Each section has four walls: outer, bore, bore, outer. A closed hole
// would also pass this check, so probe the slit vertically from above.
function splitBearingSpans(shells, direction, centerline, start, end, axisZ) {
  const across = 1 - direction;
  const ends = new Set([start, end]);
  for (const { faces } of shells) for (const face of faces) for (const point of face) {
    if (point[direction] > start && point[direction] < end &&
        Math.abs(point[across] - centerline) < 2 && point[2] > 1.2) ends.add(point[direction]);
  }
  const cuts = [...ends].sort((a, b) => a - b), spans = [];
  for (const [i, lo] of cuts.slice(0, -1).entries()) {
    const hi = cuts[i + 1], probe = [0, 0, axisZ + 0.001];
    probe[direction] = (lo + hi) / 2;
    probe[across] = centerline + 0.01;
    const owners = shells.map(({ faces }, owner) => ({
      owner, hits: crossings(faces, across, probe).filter((v) => Math.abs(v - centerline) < 2.5),
    })).filter(({ hits }) => hits.length);
    if (!owners.length) continue;
    assert.equal(owners.length, 1, 'Opposing knuckles occupy the same axial interval');
    const { owner, hits } = owners[0];
    assert.equal(hits.length, 4, 'Unobstructed, two-sided bore');
    assert.ok(Math.abs((hits[1] + hits[2]) / 2 - centerline) < 0.02, 'Bores share the crease axis');
    const slit = crossings(shells[owner].faces, 2, probe);
    assert.ok(slit.length && Math.max(...slit) < axisZ, 'Pin can enter from above');
    spans.push({ length: hi - lo, owner, diameter: hits[2] - hits[1], station: probe[direction] });
  }
  return spans;
}

async function checkInstalledCubePins(model, options, spans) {
  const assembled = await buildAssembledKitParts('hinge', {
    model, net: model, options: { ...options, completeTargets: [model] },
  });
  const { vertices, triangles } = await indexedMesh(assembled['pins.stl']);
  // Invert the rigid frame of the panel on the near side of cube crease F3.
  // The crease axis in the folded model maps to (x, 120, 0) in this frame.
  const frame = foldedFrameAt(model, 40, 1)([1.5, 2.9]);
  const origin = frame([0, 0]);
  const axes = [frame([1, 0]), frame([0, 1]), frame([0, 0], 1)].map((v) => sub(v, origin));
  const local = vertices.map((v) => axes.map((axis) => dot(sub(v, origin), axis)));
  const faces = [];
  for (let i = 0; i < triangles.length; i += 3) {
    faces.push([local[triangles[i]], local[triangles[i + 1]], local[triangles[i + 2]]]);
  }
  for (const { station, diameter } of spans) {
    const hits = crossings(faces, 1, [station, 120, 0.001]).filter((v) => Math.abs(v - 120) < 2);
    assert.equal(hits.length, 2, 'One installed shaft at each bearing');
    assert.ok(Math.abs((hits[0] + hits[1]) / 2 - 120) < 0.01, 'Installed shaft is coaxial');
    assert.ok(Math.abs((hits[1] - hits[0]) - diameter - 0.05) < 0.01, '0.05 mm nominal diametral interference');
    const section = crossings(faces, 2, [station, 120.001, 0]).filter((v) => Math.abs(v) < 2);
    assert.equal(section.length, 2);
    assert.ok(Math.abs(section[0] + 0.52) < 0.001, 'Installed pin retains its printed flat');
  }
}

async function checkPrintedPins(kit) {
  const { shells } = await inspectSTL(kit.pins);
  assert.equal(shells.length, kit.pinPlacements.length);
  assert.equal(shells.length, kit.hingeCount, 'One cylindrical pin per joint');
  const boxes = shells.map(({ faces }) => {
    const points = faces.flat();
    const extent = (k) => [Math.min(...points.map((p) => p[k])), Math.max(...points.map((p) => p[k]))];
    const [lo, hi] = extent(0), [left, right] = extent(1);
    const length = hi - lo, center = (left + right) / 2;
    const position = kit.pinPlacements.find(({ printStart: [x, y] }) =>
      Math.abs(x - lo) < 1e-4 && Math.abs(y - center) < 1e-4);
    assert.ok(position && Math.abs(position.lengthMm - length) < 1e-4, 'Loose pin matches its placement drawing');
    const bedArea = faces.filter((f) => f.every((p) => p[2] === 0)).reduce((sum, [a, b, c]) =>
      sum + Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2, 0);
    assert.ok(bedArea > 0.9 * length, 'Every pin has a printable bottom face along its length');
    const radius = 0.875, belowAxis = 0.52;
    assert.ok(Math.abs((right - left) - 2 * radius) < 1e-4);
    assert.ok(Math.abs(extent(2)[1] - (radius + belowAxis)) < 1e-4);
    const chord = 2 * Math.sqrt(radius ** 2 - belowAxis ** 2);
    assert.ok(Math.abs(bedArea / length - chord) < 1e-4, 'Flat extends between both end caps');
    return [lo, hi, left, right];
  });
  for (const [i, a] of boxes.entries()) {
    for (const b of boxes.slice(i + 1)) {
      const separation = Math.max(b[0] - a[1], a[0] - b[1], b[2] - a[3], a[2] - b[3]);
      assert.ok(separation >= 1, 'Each loose pin clears every other pin on the bed');
    }
  }
  return boxes;
}

test('the straight-pin design has split bearings along both leaves of the coupon and a thin production edge', async () => {
  const options = { edgeMm: 40, hingeSettings: { style: 'filament' } };
  const cube = getPattern('C0');
  for (const [make, count, direction, centerline, start, end] of [
    [createHingeCoupon, 3, 1, 20, 0, 18],
    [(o) => createHingeKit(cube, o), 6, 0, 120, 40, 80],
  ]) {
    const kit = make(options);
    const panels = await checkPanels(kit, count);
    const roof = Math.max(...panels.flatMap(({ faces }) => faces.map((f) => Math.max(...f.map((p) => p[2])))));
    assert.ok(roof < 4, 'Slimmer than the standard 5.05 mm barrel');
    const scan = (mesh) => splitBearingSpans(mesh, direction, centerline, start, end, 1.8);
    const spans = scan(panels);
    assert.equal(new Set(spans.map((s) => s.owner)).size, 2);
    assert.ok(spans.reduce((sum, s) => sum + s.length, 0) > 0.70 * (end - start - 4.2),
      'The bearing surface should cover most of the usable edge');
    const loose = scan(await checkPanels(make({ ...options, hingeSettings: { style: 'filament', boreOffset: 0.10 } }), count));
    assert.equal(loose.length, spans.length);
    for (const [i, { diameter }] of spans.entries()) {
      assert.ok(Math.abs(loose[i].diameter - diameter - 0.15) < 0.015, 'Diametral fit adjustment');
      assert.ok(Math.abs(diameter - 1.70) < 0.015, 'Preload on a 1.75 mm pin');
    }
    await checkPrintedPins(kit);
    if (count === 6) await checkInstalledCubePins(cube, options, spans);
  }
});

test('a multi-column plate keeps long cylindrical pins clear of the next column', async () => {
  const targets = ['C0', 'T0', 'Q0', 'P0', 'O0'].map(getPattern);
  const sheet = combinedNet(targets[0], new Set(targets[0].creases.map((c) => c.id)), targets.slice(1));
  const kit = createHingeKit(sheet, { edgeMm: 55, completeTargets: targets, hingeSettings: { style: 'filament' } });
  const boxes = await checkPrintedPins(kit);
  const long = boxes.filter(([lo, hi]) => hi - lo > 15);
  assert.ok(new Set(long.map(([lo]) => lo)).size >= 2, 'Exercise long pins in multiple columns');
});

test('hinged cube, initial overlay, and partial fold keep their panels separate', async () => {
  const cube = getPattern('C0');
  await checkPanels(createHingeKit(cube, { edgeMm: 60 }), 6);
  const oct = getPattern('O1');
  const net = combinedNet(oct, new Set(oct.creases.map((c) => c.id)), [getPattern('Q0')]);
  await checkPanels(createHingeKit(net, { edgeMm: 60, completeTargets: [oct, getPattern('Q0')] }), 16);
  await checkPanels(createHingeKit(cube, { selected: ['F1'], edgeMm: 40 }), 2);
  await checkPanels(createHingeKit(cube, { selected: [], edgeMm: 40 }), 1);
});

test('opposing O1 hinges clear each other when the Q0 top flap folds flat', async () => {
  const [oct, quad] = ['O1', 'Q0'].map(getPattern);
  const net = combinedNet(oct, new Set(oct.creases.map((c) => c.id)), [quad]);
  const kit = createHingeKit(net, { edgeMm: 60, completeTargets: [oct, quad] });
  const { shells, bounds } = await inspectSTL(kit.panels, { spherical: false });
  const axisZ = bounds[2][1] - 2.85; // roof height above the shaft center
  const intervals = (y, z) => shells.flatMap(({ faces }) => {
    const hits = crossings(faces, 0, [0, y, z]);
    assert.equal(hits.length % 2, 0);
    return hits.filter((_, i) => !(i % 2)).map((lo, i) => [lo, hits[2 * i + 1]]);
  });
  // Q0 closes this flap by 180° about y = 60. The centers of its O1
  // fittings used to land atop the fittings in the square immediately below.
  let upperCount = 0, lowerCount = 0;
  for (let y = 15.13; y < 45; y += 0.5) {
    const upper = intervals(y, axisZ + 0.07), lower = intervals(120 - y, axisZ - 0.07);
    for (const [a, b] of upper) {
      for (const [c, d] of lower) {
        const overlap = Math.min(b, d, 110) - Math.max(a, c, 70);
        assert.ok(overlap <= 1e-5, 'Opposing hinge barrels overlap by ' + overlap + ' mm at y=' + y);
      }
    }
    upperCount += upper.filter(([a, b]) => b > 70 && a < 110).length;
    lowerCount += lower.filter(([a, b]) => b > 70 && a < 110).length;
  }
  assert.ok(upperCount > 0 && lowerCount > 0, 'Scan must cross hinges on both layers');
});

test('hinges reject a layout too small to capture the pins', () => {
  const net = { id: 'all', creases: PATTERNS.flatMap((p) => p.creases.map((c) => ({ ...c, id: p.id + c.id }))) };
  assert.throws(() => createHingeKit(net, { edgeMm: 20 }), RangeError);
});

test('short knuckles preserve all 17 joints of the 40 mm O1 and Q0 sheet', async () => {
  const [oct, flat] = ['O1', 'Q0'].map(getPattern);
  const sheet = combinedNet(oct, new Set(oct.creases.map((c) => c.id)), [flat]);
  const kit = createHingeKit(sheet, { edgeMm: 40, completeTargets: [oct, flat] });
  assert.equal(kit.hingeCount, 17);
  await checkPanels(kit, 16);
});

test('Q0 and O0 clear the approach to the doubled sheet before the final fold', () => {
  const targets = ['Q0', 'O0'].map(getPattern);
  const net = combinedNet(targets[0], new Set(targets[0].creases.map((c) => c.id)), targets.slice(1));
  // At 30.4 mm the endpoint-only planner accepted a layout whose barrel
  // roofs penetrated each other from 86% to 93% of the fold into Q0.
  assert.throws(() => createHingeKit(net, { edgeMm: 30.4, completeTargets: targets }), RangeError);
  assert.equal(createHingeKit(net, { edgeMm: 31, completeTargets: targets }).hingeCount, 17);
});

test('at 150 mm the five-target sheet keeps all 37 panels and 50 captive hinges', async () => {
  const targets = ['C0', 'T0', 'Q0', 'P1', 'O1'].map(getPattern);
  const [cube, ...overlays] = targets;
  const net = combinedNet(cube, new Set(cube.creases.map((c) => c.id)), overlays);
  const kit = createHingeKit(net, { edgeMm: 150, completeTargets: targets });
  assert.equal(kit.hingeCount, 50);
  await checkPanels(kit, 37);
});

test('all 15 acute panel tips on the minimum five-shape sheet have a printable 0.8 mm end face', async () => {
  const targets = ['C0', 'T0', 'Q0', 'P0', 'O0'].map(getPattern);
  const net = combinedNet(targets[0], new Set(targets[0].creases.map((c) => c.id)), targets.slice(1));
  const kit = createHingeKit(net, { edgeMm: 72.1, completeTargets: targets });
  const { shells } = await inspectSTL(kit.panels, { spherical: false });
  const key = (p, q) => [p, q].map((v) => v.slice(0, 2).map(Math.fround).join(',')).sort().join('|');
  const outlineEdges = new Set();
  for (const { faces } of shells) {
    for (const face of faces) {
      const floor = face.filter((p) => p[2] === 0);
      if (floor.length === 2) outlineEdges.add(key(...floor));
    }
  }
  let tips = 0;
  for (const cell of partitionCross(net.creases)) {
    const ring = inset(simplified(cell.map((p) => scale(p, 72.1))), 3.1);
    for (const [i, p] of ring.entries()) {
      const back = unit(sub(ring[(i + ring.length - 1) % ring.length], p));
      const ahead = unit(sub(next(ring, i), p));
      if (dot(back, ahead) <= Math.cos(Math.PI / 6)) continue;
      const length = 0.8 / norm(sub(back, ahead));
      assert.ok(outlineEdges.has(key(add(p, scale(back, length)), add(p, scale(ahead, length)))));
      tips++;
    }
  }
  assert.equal(tips, 15);
});
