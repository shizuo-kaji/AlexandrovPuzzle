import assert from 'node:assert/strict';
import test from 'node:test';
import { foldedFrameAt } from '../web/folded-print.js';
import { getPattern, partitionCross } from '../web/geometry.js';
import { add, center, dot, next, norm, onSegment, scale, sub, triangulate, unit } from '../web/geometry/polygons.js';
import { createHingeCoupon, createHingeKit } from '../web/hinge-kit.js';
import { selectedNet } from '../web/net.js';
import { indexedMesh } from '../web/three-mf.js';
import { assemblyPoint, crossings, inspectSTL } from './mesh-helpers.mjs';

function design(patterns, edgeMm) {
  const selected = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  const { net, ...settings } = selectedNet(patterns, selected);
  const options = { ...settings, edgeMm, hingeSettings: { style: 'cone' } };
  return { net, options, cells: partitionCross(net.creases), kit: createHingeKit(net, options) };
}

async function facets(blob) {
  const { vertices, triangles } = await indexedMesh(blob);
  return Array.from({ length: triangles.length / 3 }, (_, i) => [0, 1, 2].map((j) => vertices[triangles[3 * i + j]]));
}

function panelFaces(faces, layout) {
  let start = 0;
  return layout.panels.map(({ triangleCount }) => {
    const part = faces.slice(start, start + triangleCount);
    start += triangleCount;
    return part;
  });
}

function idealEdgeContact(faces, a, b) {
  const length = norm(sub(b, a)), axis = unit(sub(b, a));
  const segments = [];
  for (const tri of faces) {
    const t = tri.map((p) => sub(p, a)).filter((d) => norm(sub(d, scale(axis, dot(d, axis)))) < 0.0001)
      .map((d) => dot(d, axis));
    if (t.length < 2) continue;
    const lo = Math.max(0, Math.min(...t)), hi = Math.min(length, Math.max(...t));
    if (hi - lo > 0.0001) segments.push([lo, hi]);
  }
  segments.sort(([x], [y]) => x - y);
  const runs = [];
  for (const [lo, hi] of segments) {
    const last = runs.at(-1);
    if (last && lo < last[1] + 0.0001) last[1] = Math.max(last[1], hi);
    else runs.push([lo, hi]);
  }
  return runs;
}

test('the 20 mm cube has closed sections of real crest on each hinge and each paired perimeter edge', async () => {
  const mm = 20, model = getPattern('C0'), { net, options, cells, kit } = design(['C0'], mm);
  const folded = createHingeKit(net, options, model);
  const bodies = panelFaces(await facets(folded.panels), kit.snapLayout);
  const at = foldedFrameAt(model, mm, 1), mates = new Map();
  for (const [i, cell] of cells.entries()) {
    const face = at(center(cell));
    for (const [j, a] of cell.entries()) {
      const b = next(cell, j), seam = model.seams.find((s) => onSegment(a, s.a, s.b) && onSegment(b, s.a, s.b));
      const key = seam?.label ?? [a.join(','), b.join(',')].sort().join('|');
      if (!mates.has(key)) mates.set(key, []);
      mates.get(key).push({ i, a: face(scale(a, mm)), b: face(scale(b, mm)) });
    }
  }
  assert.equal(mates.size, 12);
  const latched = new Set(kit.snapLayout.latches.map((latch) => latch.label));
  for (const [key, [first, other]] of mates) {
    assert.ok(norm(sub(first.a, other.b)) < 0.0001 && norm(sub(first.b, other.a)) < 0.0001);
    const [left, right] = [first, other].map(({ i }) => idealEdgeContact(bodies[i], first.a, first.b));
    let contact = 0;
    for (const [a, b] of left) for (const [c, d] of right) contact += Math.max(0, Math.min(b, d) - Math.max(a, c));
    const minimum = key.includes('|') ? 5 : latched.has(key) ? 11 : 15;
    assert.ok(contact > minimum, 'Coincident printed crests on ' + key + ', ' + contact + ' mm');
  }
});

// A real detent has a seating valley followed by a spring-compression peak
// on the opening path, even after the tab takes up the available side play.
function intervalAtCenter(hits) {
  const right = hits.findIndex((s) => s >= 0);
  return right < 1 ? undefined : { right, lo: hits[right - 1], hi: hits[right] };
}

function detentProfile(slot, height, hand) {
  const probes = [];
  for (let u = 0.58; u < 1.48; u += 0.09) for (let z = 0.11; z < 1; z += 0.1) {
    const point = [u, 0, z - height], cut = intervalAtCenter(crossings(slot, 1, point));
    assert.ok(cut && cut.right % 2 === 0, 'The pad leaves an open insertion channel');
    probes.push({ point, pad: hand > 0 ? cut.hi : -cut.lo, guide: hand > 0 ? -cut.lo : cut.hi });
  }
  return (faces) => {
    let padStroke = -Infinity, lateralRoom = Infinity;
    for (const { point, pad, guide } of probes) {
      const hits = crossings(faces, 1, point);
      if (hits.length < 2) continue;
      const tip = hand > 0 ? hits.at(-1) : -hits[0], back = hand > 0 ? -hits[0] : hits.at(-1);
      padStroke = Math.max(padStroke, tip - pad);
      lateralRoom = Math.min(lateralRoom, guide - back);
    }
    assert.ok(lateralRoom >= -0.005, 'Tab clears the fixed guide along its approach');
    return { stroke: Math.max(0, padStroke), free: Math.max(0, padStroke - lateralRoom) };
  };
}

function checkRetention(strokes) {
  const seated = strokes.at(-1), peak = Math.max(...strokes.map((s) => s.stroke));
  assert.ok(seated.stroke > 0.04, 'The seated spring bears on the dimple');
  assert.ok(peak < 0.76, 'The spring can move through the available 0.80 mm slot');
  assert.ok(peak - seated.stroke > 0.08, 'Opening the seam must lift the pad out of a recess');
  const free = Math.max(...strokes.map((s) => s.free)) - seated.free;
  assert.ok(free > 0.10, 'There is a release barrier after taking up axial play, got ' + free);
}

function checkSolidShapes(tab, notch, height, mount) {
  for (const depth of [-0.03, 0.83, 1.79]) for (const z of [0.13, 0.38, 0.73]) {
    const section = intervalAtCenter(crossings(tab, 1, [depth, 0, z - height]));
    assert.ok(section?.right % 2 === 1 && section.hi - section.lo >= (z < 0.20 ? 2.8 : 3.0),
      'The tab stays solid across its broad root down to the bed');
  }
  const mouth = intervalAtCenter(crossings(notch, 1, [0.21, 0, 0.51 - height]));
  assert.ok(mouth && mouth.hi - mouth.lo > 4.3, 'A nominal 3.20 mm tab has a wide entry');
  const bottom = 0.20 + mount.notchDepth;
  const back = crossings(notch, 0, [0, 0.13, 0.47 - height]).filter((u) => u > 0.21);
  assert.ok(Math.abs(back[0] - bottom) < 1e-4, 'The through-notch has a solid back');
  for (const u of [0.87, 2.41, 4.11, 6.23]) {
    const hits = crossings(notch, 1, [u, 0, 0.51 - height]).map((v) => v * mount.springSide).sort((a, b) => a - b);
    const index = hits.findIndex((v) => v > 2.8 && v < 3.24);
    assert.ok(index >= 1 && hits[index] - hits[index - 1] >= 1.10, 'Protected spring spans at least two extrusion lines');
    assert.ok(hits[index + 1] - hits[index] >= 0.79, 'The spring relief is open');
  }
  const springXY = 2.47 * mount.springSide;
  assert.equal(crossings(notch, 2, [6.97, springXY, 0]).length, 2, 'Spring is anchored in the sheet');
}

function tabFacets(mesh, layout, tab, near) {
  return mesh.map((tri) => tri.map((p) => assemblyPoint(layout.panels[tab.panel - 1].printTransform, p)))
    .filter((tri) => tri.every((p) => Math.abs(dot(sub(p.slice(0, 2), tab.mouth), tab.direction)) < 1.601) &&
      tri.some((p) => dot(sub(p.slice(0, 2), tab.mouth), tab.inward) < near));
}

function inMountFrame(faces, point, map) {
  const origin = map(point.mouth);
  const basis = [map(add(point.mouth, point.inward)), map(add(point.mouth, point.direction)), map(point.mouth, 1)]
    .map((v) => sub(v, origin));
  return faces.map((tri) => tri.map((p) => basis.map((axis) => dot(sub(p, origin), axis))));
}

test('both heights of the cube-angle coupon retain the tab in a recessed spring detent', async () => {
  for (const height of [1.4, 2.65]) {
    const completeTargets = height === 2.65 ? ['O1', 'Q0'].map(getPattern) : [];
    const kit = createHingeCoupon({ hingeSettings: { style: 'cone' }, completeTargets });
    const { snapLayout: layout } = kit;
    assert.equal(layout.latches.length, 1);
    const [{ mounts }] = layout.latches;
    assert.deepEqual(mounts.map((m) => [m.panel, m.role]), [[1, 'male'], [3, 'female']]);
    const axes = layout.joints.map((j) => j.start[0]).sort((a, b) => a - b);
    const length = axes[0] - mounts[0].mouth[0];
    assert.equal(mounts[1].mouth[0] - axes[1], length);
    const cos = -(axes[1] - axes[0]) / (2 * length), sin = Math.sqrt(1 - cos * cos);
    function fold([x, y, z], i) {
      const s = i === 0 ? -sin : sin;
      return [axes[i] + cos * (x - axes[i]) - s * (z - height), y, s * (x - axes[i]) + cos * (z - height)];
    }
    const mouths = mounts.map((m, i) => fold([...m.mouth, height], i));
    assert.ok(norm(sub(mouths[0], mouths[1])) < 1e-6);
    const flat = panelFaces(await facets(kit.panels), layout);
    const bodies = mounts.map((m, i) => flat[m.panel - 1].map((tri) =>
      tri.map((v) => fold(assemblyPoint(layout.panels[m.panel - 1].printTransform, v), i))));
    const [tab, slot] = mounts;
    const maps = mounts.map((_, i) => (p, dz = 0) => fold([...p, dz + height], i));
    const male = inMountFrame(bodies[0], slot, maps[1]), female = inMountFrame(bodies[1], slot, maps[1]);
    checkSolidShapes(inMountFrame(bodies[0], tab, maps[0]), female, height, slot);
    const measure = detentProfile(female, height, slot.springSide);
    const tongue = tabFacets(flat[tab.panel - 1], layout, tab, 0.19);
    const angle = Math.acos(cos);
    const strokes = Array.from({ length: 31 }, (_, i) => {
      const theta = angle * (0.94 + i * 0.002), c = Math.cos(theta), s = Math.sin(theta);
      const position = (p, pivot, sign) => [pivot + c * (p[0] - pivot) - sign * s * (p[2] - height),
        p[1], sign * s*(p[0] - pivot) + c*(p[2] - height)];
      const tf = (p) => position(p, axes[0], -1);
      const receiver = (p, dz = 0) => position([...p, dz + height], axes[1], 1);
      return measure(inMountFrame(tongue.map((tri) => tri.map(tf)), slot, receiver));
    });
    checkRetention(strokes);
    const [a, b] = [male, female].map((faces) => idealEdgeContact(faces, [0, -25, 0], [0, 10, 0]));
    const contact = a.flatMap(([lo, hi]) => b.map(([x, y]) => Math.max(0, Math.min(hi, y) - Math.max(lo, x))));
    assert.ok(contact.reduce((sum, n) => sum + n, 0) > 20, 'The two printed edge crests meet beside the latch');
  }
});

// An edge on Q0 passes over other panels just before it finds its intended mate.
// Sample points from inside the actual printed tabs against the other sheets.
async function checkPassingTabs(target, cells, kit, mm, height) {
  const layout = kit.snapLayout, flat = panelFaces(await facets(kit.panels), layout);
  const panels = flat.map((faces, i) => {
    const mesh = faces.map((tri) => tri.map((v) => assemblyPoint(layout.panels[i].printTransform, v)));
    const coords = mesh.flat();
    const bounds = [0, 1, 2].map((k) => [Math.min(...coords.map((v) => v[k])), Math.max(...coords.map((v) => v[k]))]);
    return { mesh, bounds };
  });
  const samples = [];
  for (const { mounts: [tab, notch] } of layout.latches.filter((l) => l.target === target.id)) {
    for (const s of [-1.19, 0.046, 1.19]) for (let u = -0.14; u >= -height; u -= 0.32) {
      const xy = add(tab.mouth, add(scale(tab.direction, s), scale(tab.inward, u)));
      const z = crossings(panels[tab.panel - 1].mesh, 2, [...xy, 0]);
      for (let i = 0; i + 1 < z.length; i += 2) for (const q of [0.08, 0.5, 0.92]) {
        samples.push({ tab, notch, xy, z: z[i] + q * (z[i + 1] - z[i]) });
      }
    }
  }
  for (const step of [0.25, 0.5, 0.75, 0.8, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 0.99, 1]) {
    const at = foldedFrameAt(target, mm, step);
    const frames = cells.map((c) => at(center(triangulate(c)[0].map((i) => c[i]))));
    const inverse = frames.map((f) => {
      const o = f([0, 0]), axes = [f([1, 0]), f([0, 1]), f([0, 0], 1)].map((p) => sub(p, o));
      return (w) => axes.map((axis, k) => dot(sub(w, o), axis) + (k === 2 ? height : 0));
    });
    for (const { tab, notch, xy, z } of samples) {
      const world = frames[tab.panel - 1](xy, z - height);
      for (const [i, { mesh, bounds }] of panels.entries()) {
        if (i === tab.panel - 1 || i === notch.panel - 1) continue;
        const p = inverse[i](world);
        if (p.some((v, k) => v <= bounds[k][0] + 0.001 || v >= bounds[k][1] - 0.001)) continue;
        const hits = crossings(mesh, 2, p);
        for (let j = 0; j + 1 < hits.length; j += 2) {
          assert.ok(p[2] <= hits[j] + 0.001 || p[2] >= hits[j + 1] - 0.001,
            'Tab on panel ' + tab.panel + ' pierces panel ' + (i + 1) + ' at fold fraction ' + step);
        }
      }
    }
  }
}

for (const [patterns, mm, height, catchesPerShape] of [
  [['C0'], 20, 1.4, 2], [['Q0m'], 60, 1.4, 2], [['O1', 'Q0'], 34, 2.65, 2], [['C0', 'T0', 'Q0', 'P0', 'O0'], 60, 2.65, 1],
]) {
  test('spring detents engage the recessed solid tabs on each ' + patterns.join('+') + ' target', async () => {
    const { kit, net, cells, options } = design(patterns, mm), layout = kit.snapLayout;
    const { shells } = await inspectSTL(kit.panels, { spherical: false });
    assert.equal(shells.length, cells.length, 'Every catch is integral to a panel');
    assert.equal(kit.seamClipParts, undefined);
    assert.equal(layout.latches.length, patterns.length * catchesPerShape);
    for (const id of patterns) {
      const target = getPattern(id), at = foldedFrameAt(target, mm, 1), folded = createHingeKit(net, options, target);
      const frames = cells.map((cell) => at(center(triangulate(cell)[0].map((i) => cell[i]))));
      const bodies = panelFaces(await facets(folded.panels), layout);
      const catches = layout.latches.filter((c) => c.target === id);
      if (id === 'Q0') await checkPassingTabs(target, cells, kit, mm, height);
      const approach = Array.from({ length: 20 }, (_, i) => {
        const at = foldedFrameAt(target, mm, 0.9 + i / 200);
        return cells.map((c) => at(center(triangulate(c)[0].map((j) => c[j]))));
      });
      assert.equal(new Set(catches.map((c) => c.label)).size, catchesPerShape);
      for (const { label, mounts } of catches) {
        const male = mounts.find((m) => m.role === 'male'), female = mounts.find((m) => m.role === 'female');
        assert.notEqual(male.panel, female.panel);
        const origin = frames[female.panel - 1](female.mouth);
        assert.ok(norm(sub(origin, frames[male.panel - 1](male.mouth))) < 0.0001);
        for (const pose of approach) {
          const fixed = pose[male.panel - 1], o = fixed(male.mouth);
          const axis = unit(sub(fixed(add(male.mouth, male.direction)), o));
          const delta = sub(pose[female.panel - 1](female.mouth), o), along = dot(delta, axis);
          if (norm(sub(delta, scale(axis, along))) < 2.3) {
            assert.ok(Math.abs(along) < 1.2, 'The tab approaches its notch across the seam');
          }
        }
        const seamAtMount = (m) => target.seams.find((s) => s.label === label && onSegment(scale(m.mouth, 1 / mm), s.a, s.b));
        assert.ok(seamAtMount(male), 'The first mount is on the matching perimeter seam');
        const seam = seamAtMount(female);
        assert.ok(seam, 'The second mount is on the matching perimeter seam');
        const femaleFrame = frames[female.panel - 1], maleBody = bodies[male.panel - 1];
        const slot = inMountFrame(bodies[female.panel - 1], female, femaleFrame);
        const flat = panelFaces(await facets(kit.panels), layout);
        const localTab = tabFacets(flat[male.panel - 1], layout, male, 0.19);
        const measure = detentProfile(slot, height, female.springSide);
        const strokes = Array.from({ length: 60 }, (_, i) => {
          const t = 0.90 + i / 590, at = foldedFrameAt(target, mm, t);
          const frame = (m) => {
            const cell = cells[m.panel - 1];
            return at(center(triangulate(cell)[0].map((j) => cell[j])));
          };
          const moving = frame(male), receiver = frame(female);
          const world = localTab.map((tri) => tri.map(([x, y, z]) => moving([x, y], z - height)));
          return measure(inMountFrame(world, female, receiver));
        });
        checkRetention(strokes);
        const tongue = inMountFrame(maleBody, male, frames[male.panel - 1]);
        checkSolidShapes(tongue, slot, height, female);
        if (id === 'Q0m') {
          const projecting = tongue.flat().filter(([u, s]) => u < -0.1 && Math.abs(s) < 1.61);
          assert.ok(projecting.length > 0);
          assert.ok(Math.max(...projecting.map((v) => v[2] + height)) <= 1.0001,
            'The standalone multilayer tab fits within the printed sheet thickness');
        }
      }
    }
  });
}
