import assert from 'node:assert/strict';
import test from 'node:test';
import { area, center, containsPoint, dot, next, norm, onSegment, scale, sub, turn } from '../web/geometry/polygons.js';
import { getPattern, partitionCross } from '../web/geometry.js';
import { createHingeCoupon, createHingeKit } from '../web/hinge-kit.js';
import { selectedNet } from '../web/net.js';
import { convexHull } from '../web/print-bed.js';
import { assemblyPoint, crossings, inspectSTL } from './mesh-helpers.mjs';

function vertexClearance(hull, other) {
  let minimum = Infinity;
  for (const [i, a] of hull.entries()) {
    const edge = sub(next(hull, i), a);
    for (const p of other) {
      const relative = sub(p, a);
      const t = Math.max(0, Math.min(1, dot(relative, edge) / dot(edge, edge)));
      minimum = Math.min(minimum, norm(sub(relative, scale(edge, t))));
    }
  }
  return minimum;
}

function checkBedSeparation(shells) {
  const hulls = shells.map(({ faces }) => convexHull(faces.flat()).map(([x, y]) => [x, y]));
  const separated = (hull, other) => hull.some((p, i) => other.every((q) => turn(p, next(hull, i), q) < 0));
  for (const [i, a] of hulls.entries()) for (const b of hulls.slice(i + 1)) {
    assert.ok(separated(a, b) || separated(b, a), 'Projected hardware footprints must not overlap');
    assert.ok(Math.min(vertexClearance(a, b), vertexClearance(b, a)) >= 5.99,
      'Six millimeters between the complete rotated panels, including their projecting pivots');
  }
}

async function sample(boreOffset, raised = false) {
  const completeTargets = raised ? ['O1', 'Q0'].map(getPattern) : [];
  const kit = createHingeCoupon({ hingeSettings: { style: 'cone', boreOffset }, completeTargets });
  assert.equal(kit.pins, undefined, 'The pivots and sockets belong to the panels');
  const { shells } = await inspectSTL(kit.panels);
  assert.equal(shells.length, 3);
  checkBedSeparation(shells);
  const { panels, joints } = kit.snapLayout;
  const assembled = panels.map(({ printTransform, printOutline }) => {
    const shell = shells.find(({ faces }) => {
      const floor = faces.filter((f) => f.every((p) => p[2] === 0))
        .sort((a, b) => Math.abs(area(b)) - Math.abs(area(a)))[0];
      return containsPoint(printOutline, center(floor));
    });
    assert.ok(shell, 'Panel hardware and its numbered outline must move together');
    return shell.faces.map((f) => f.map((p) => assemblyPoint(printTransform, p)));
  });
  return { assembled, joints };
}

function intervals(hits) {
  assert.equal(hits.length % 2, 0, 'Closed material section');
  return hits.filter((_, i) => i % 2 === 0).map((lo, i) => [lo, hits[2 * i + 1]]);
}

function transverseSection(faces, station) {
  return intervals(crossings(faces, 0, [0, station, 0.001]));
}

function coneAndSocket(pair, station) {
  const sections = pair.map((faces) => transverseSection(faces, station));
  for (const [i, material] of sections.entries()) {
    const tip = material.find(([lo, hi]) => lo < 0 && hi > 0 && lo > -1.5 && hi < 1.5);
    if (!tip) continue;
    const seat = sections[1 - i];
    const left = seat.findLast(([, hi]) => hi < 0), right = seat.find(([lo]) => lo > 0);
    if (left && right && left[1] > -1.5 && right[0] < 1.5) {
      return { tip, mouth: [left[1], right[0]], socket: 1 - i, wall: Math.min(left[1] - left[0], right[1] - right[0]) };
    }
  }
}

function rotate([x, y, z], theta) {
  const c = Math.cos(theta), s = Math.sin(theta);
  return [c * x - s * z, y, s * x + c * z];
}

function jointFrame(assembled, xAxis, axisZ) {
  return assembled.map((faces) => faces.map((f) => f.map(([x, y, z]) => [x - xAxis, y, z - axisZ])));
}

test('one continuous hub carries two outward cones and captures both blind sockets', async () => {
  // The loosest supported fit must still have positive mechanical capture.
  const { assembled, joints } = await sample(0.15);
  const nominal = await sample(-0.10);
  const tight = await sample(-0.15);
  const sorted = joints.toSorted((a, b) => a.start[0] - b.start[0]);
  for (const [i, { start, end }] of sorted.entries()) {
    const axisZ = 1.40, pair = jointFrame(assembled.slice(i, i + 2), start[0], axisZ);
    const low = Math.min(start[1], end[1]), high = Math.max(start[1], end[1]);
    const bands = [];
    for (let s = low + 0.011; s < high; s += 0.025) {
      if (!coneAndSocket(pair, s)) continue;
      const last = bands.at(-1);
      if (!last || s - last.at(-1) > 0.04) bands.push([s]);
      else last.push(s);
    }
    assert.equal(bands.length, 2, 'Both ends engage the opposite leaf');
    const engagement = Math.min(...bands.map((band) => band.at(-1) - band[0]));
    assert.ok(engagement >= 0.30 && engagement <= 0.36, 'The tip is captured more deeply than the axial stop clearance');
    const defaultPair = jointFrame(nominal.assembled.slice(i, i + 2), start[0], axisZ);
    const tightPair = jointFrame(tight.assembled.slice(i, i + 2), start[0], axisZ);
    for (const band of bands) {
      const mid = band[Math.floor(band.length / 2)];
      for (const [leaves, correction] of [[pair, 0.15], [defaultPair, -0.10], [tightPair, -0.15]]) {
        const { tip, mouth } = coneAndSocket(leaves, mid);
        assert.ok(Math.abs((mouth[1] - mouth[0]) - (tip[1] - tip[0]) - correction) < 0.005,
          'Socket diameter follows the selected fit independently of capture');
      }
      const { socket } = coneAndSocket(pair, mid);
      const side = socket ? 1 : -1;
      // Across the relieved portion each side must have room to flex.
      // Just behind the slot the tongue must rejoin the panel body.
      const slice = (x) => intervals(crossings(pair[socket], 1, [side * x, 0, 0.6 - axisZ]));
      const relieved = slice(3.0), index = relieved.findIndex(([lo, hi]) => lo < mid && mid < hi);
      assert.ok(index > 0 && index < relieved.length - 1);
      const [lo, hi] = relieved[index];
      assert.ok(Math.abs((hi - lo) - 1.15) < 1e-4);
      assert.ok(Math.min(lo - relieved[index - 1][1], relieved[index + 1][0] - hi) > engagement);
      const root = slice(4.52).find(([a, b]) => a <= lo && b >= hi);
      assert.ok(root && root[1] - root[0] > hi - lo + 1, 'Cup rejoins the sheet behind its rounded slots');
      assert.ok(lo - relieved[index - 1][1] > 0.70 && relieved[index + 1][0] - hi > 0.70);
    }
    // The root and the body above it must remain solid throughout the span
    // between the cone bases. A fork with separate end supports fails here.
    const { socket } = coneAndSocket(pair, bands[0][0]);
    const towardHub = socket ? -1 : 1, midY = (low + high) / 2;
    const hubWidth = high - low - 3.60;
    assert.ok(hubWidth >= 3.199 && hubWidth <= 4.801);
    for (const [inset, z] of [[0, axisZ + 0.2], [0.70, 0.03], [1.12, 0.50], [1.15, 0.98], [2.05, 1.15]]) {
      const sections = intervals(crossings(pair[1 - socket], 1, [towardHub * inset, 0, z - axisZ]));
      const solid = sections.find(([a, b]) => a < midY && b > midY);
      assert.ok(solid && solid[0] <= midY - hubWidth / 2 + 0.002 &&
        solid[1] >= midY + hubWidth / 2 - 0.002, 'A single full-width hub joins the sheet');
    }
    const slopes = bands.map((band) => {
      const first = coneAndSocket(pair, band[1]), last = coneAndSocket(pair, band.at(-2));
      return last.tip[1] - first.tip[1];
    });
    assert.ok(slopes[0] > 0.10 && slopes[1] < -0.10, 'The two tapers point out from the same hub');
    for (let degrees = 0; degrees < 180; degrees += 5) {
      const turned = pair.map((faces) => faces.map((tri) => tri.map((p) => rotate(p, degrees * Math.PI / 180))));
      for (const band of bands) {
        const mid = band[Math.floor(band.length / 2)], section = coneAndSocket(turned, mid);
        assert.ok(section && section.wall > 0.35, 'A continuous wall blocks radial withdrawal at ' + degrees + ': ' + JSON.stringify(section));
      }
    }
    // Try to pull either way by less than the depth of the shallowest socket.
    // It takes just one actual material intersection to prevent that translation.
    const [male, female] = pair.map((faces) => intervals(crossings(faces, 1, [0.101, 0, 0.073])));
    for (const sign of [-1, 1]) {
      const gaps = male.flatMap(([a, b]) => female.map(([c, d]) => sign > 0 ? c - b : a - d))
        .filter((gap) => gap >= 0);
      assert.ok(Math.abs(Math.min(...gaps) - 0.10) < 0.002, 'Clearance to the blind socket back');
      const shift = sign * engagement * 0.85;
      const penetration = Math.max(...male.flatMap(([a, b]) => female.map(([c, d]) =>
        Math.min(b + shift, d) - Math.max(a + shift, c))));
      assert.ok(penetration > 0.05, 'Axial travel hits the opposite stop before one side can disengage');
    }
  }
});

// Section the exported solids along their common axis while the panels move
// directly together in their flat plane. The end of each socket may spread
// along that axis, but the center of the receiver and the male hub stay rigid.
async function insertionTravel(axisZ) {
  const { assembled, joints } = await sample(-0.10, axisZ > 2);
  for (const [jointIndex, joint] of joints.toSorted((a, b) => a.start[0] - b.start[0]).entries()) {
    const pair = jointFrame(assembled.slice(jointIndex, jointIndex + 2), joint.start[0], axisZ);
    const lo = Math.min(joint.start[1], joint.end[1]), hi = Math.max(joint.start[1], joint.end[1]);
    const mid = (lo + hi) / 2, probe = lo + 1.49;
    const { socket } = coneAndSocket(pair, probe), sign = socket ? 1 : -1;
    // The step also sets the radial spacing for straight-in assembly.
    const step = 0.075, steps = 48;
    const opening = Array.from({ length: steps + 1 }, () => [0, 0]);
    for (let z = 0.037 - axisZ; z < 1.44; z += 0.08) {
      const sections = pair.map((faces) => {
        const band = faces.filter((face) => face.some((p) => p[2] <= z) && face.some((p) => p[2] >= z));
        return Array.from({ length: 94 }, (_, j) =>
          intervals(crossings(band, 1, [sign * (step * j - 1.667), 0, z])));
      });
      // Searching for the one central interval also detects any sheet or
      // rim which blocks the hub before its cones arrive at the sockets.
      for (let x = 0; x < 45; x++) {
        const receiver = sections[socket][x];
        for (let d = 0; d <= steps; d++) {
          const hub = sections[1 - socket][x + d].find(([a, b]) => a < mid && b > mid);
          if (!hub) continue;
          assert.ok(!receiver.some(([a, b]) => a < mid && b > mid), 'Receiver leaves an insertion path for the solid hub');
          const left = receiver.findLast(([, b]) => b < mid), right = receiver.find(([a]) => a > mid);
          if (left) opening[d][0] = Math.max(opening[d][0], left[1] - hub[0]);
          if (right) opening[d][1] = Math.max(opening[d][1], hub[1] - right[0]);
        }
      }
    }
    assert.deepEqual(opening.at(-1), [0, 0], 'A flat, straight-in approach starts clear');
    for (let side = 0; side < 2; side++) {
      const peak = Math.max(...opening.map((p) => p[side]));
      assert.ok(peak > 0.30 && peak < 0.36, 'Maximum cup travel stays within the side relief: ' + peak);
      assert.ok(opening[0][side] > 0.02 && opening[0][side] < 0.06, 'Both cups spring back onto the seated taper');
    }
  }
}

for (const axisZ of [1.40, 2.65]) {
  test('straight insertion snaps both cups over the solid hub at height ' + axisZ, () => insertionTravel(axisZ));
}

// Intersect actual facets with a plane perpendicular to the hinge axis.
// A rigid rotation keeps each point of the mating leaves in that plane.
function profile(faces, y) {
  const segments = [];
  for (const tri of faces) {
    const hits = [];
    for (const [i, a] of tri.entries()) {
      const b = tri[(i + 1) % 3];
      if ((a[1] - y) * (b[1] - y) >= 0) continue;
      const t = (y - a[1]) / (b[1] - a[1]);
      hits.push([a[0] + t * (b[0] - a[0]), a[2] + t * (b[2] - a[2])]);
    }
    if (hits.length === 2) segments.push(hits);
  }
  return segments;
}

function sidesCross([a, b], [c, d]) {
  function straddles(p, q, r, s) {
    const dx = q[0] - p[0], dz = q[1] - p[1], length = Math.hypot(dx, dz);
    const distance = (v) => (dx * (v[1] - p[1]) - dz * (v[0] - p[0])) / length;
    const u = distance(r), v = distance(s);
    // Two Float32 crest faces at 180 degrees may coincide to a few microns.
    return Math.min(u, v) < -0.00005 && Math.max(u, v) > 0.00005;
  }
  return straddles(a, b, c, d) && straddles(c, d, a, b);
}

for (const axisZ of [1.40, 2.65]) {
  test('coupon bodies, flexures and cheeks clear a full fold at shaft height ' + axisZ + ' mm', async () => {
    const { assembled, joints } = await sample(0.15, axisZ === 2.65);
    for (const [i, joint] of joints.toSorted((a, b) => a.start[0] - b.start[0]).entries()) {
      const pair = jointFrame(assembled.slice(i, i + 2), joint.start[0], axisZ);
      const planes = [...new Set(pair.flat(2).map((p) => p[1]))].sort((a, b) => a - b);
      for (let k = 1; k < planes.length; k++) {
        if (planes[k] - planes[k - 1] < 1e-4) continue;
        const y = (planes[k] + planes[k - 1]) / 2;
        const [fixed, moving] = pair.map((faces) => profile(faces, y));
        for (let degrees = 0; degrees <= 180; degrees += 5) {
          const c = Math.cos(degrees * Math.PI / 180), s = Math.sin(degrees * Math.PI / 180);
          const posed = moving.map((seg) => seg.map(([x, z]) => [c * x - s * z, s * x + c * z]));
          assert.ok(fixed.every((a) => posed.every((b) => !sidesCross(a, b))),
            'Shells cross at y=' + y + ' mm, ' + degrees + ' degrees');
        }
      }
    }
  });
}

test('every shared edge has snap pivots on both downloadable overlay sheets', async () => {
  for (const [patterns, edgeMm, expected] of [
    [['O1', 'Q0'], 34, 17],
    [['C0', 'T0', 'Q0', 'P0', 'O0'], 60, 37],
  ]) {
    const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
    const { net, ...options } = selectedNet(patterns, selections);
    const kit = createHingeKit(net, { ...options, edgeMm, hingeSettings: { style: 'cone' } });
    const cells = partitionCross(net.creases);
    const { shells, bounds } = await inspectSTL(kit.panels, { spherical: false });
    assert.ok(bounds.slice(0, 2).every(([lo, hi]) => hi - lo <= 240), 'All panels fit a single plate with room at its edges');
    assert.equal(shells.length, cells.length);
    checkBedSeparation(shells);
    const edges = new Map();
    for (const [panel, cell] of cells.entries()) for (const [i, a] of cell.entries()) {
      const b = next(cell, i), key = [a.join(','), b.join(',')].sort().join('|');
      if (!edges.has(key)) edges.set(key, { a: scale(a, edgeMm), b: scale(b, edgeMm), owners: [] });
      edges.get(key).owners.push(panel);
    }
    const shared = [...edges.values()].filter((e) => e.owners.length === 2);
    assert.equal(shared.length, expected);
    for (const { a, b, owners } of shared) {
      const joints = kit.snapLayout.joints.filter(({ start, end }) => onSegment(start, a, b) && onSegment(end, a, b));
      assert.ok(joints.length);
      if (joints.length < 2) continue;
      const tangent = scale(sub(b, a), 1 / norm(sub(b, a))), inward = [-tangent[1], tangent[0]];
      const station = (p) => dot(sub(p, a), tangent);
      const spans = joints.map(({ start, end }) => [station(start), station(end)].sort((u, v) => u - v))
        .sort(([u], [v]) => u - v);
      const pair = owners.map((panel) => shells[panel].faces.map((tri) => tri.map((p) => {
        const [x, y, z] = assemblyPoint(kit.snapLayout.panels[panel].printTransform, p), xy = [x, y];
        return [dot(sub(xy, a), inward), station(xy), z];
      })));
      // At a handedness change the panel steps between the hub and socket
      // cutouts. Inspect the actual walls on either side of each joint.
      for (let j = 1; j < spans.length; j++) {
        const left = spans[j - 1][1], right = spans[j][0];
        if (right - left > 1) continue;
        for (let s = left - 0.31; s < right + 0.32; s += 0.13) {
          const [fixed, moving] = pair.map((faces) => profile(faces, s));
          assert.ok(fixed.every((e) => moving.every((f) => !sidesCross(e, f))), 'Clear between adjacent hinge modules');
        }
      }
    }
  }
});
