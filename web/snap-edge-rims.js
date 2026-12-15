// A narrow ridge brings the inside edge of each leaf close to the fold axis.
// Its flat crest has enough width to receive a perimeter extrusion. The ridge
// ends locally where a socket, spring, or a knuckle on the folded sheet passes.
import { add, center, dot, next, norm, onSegment, scale, sub, triangulate, unit } from './geometry/polygons.js';
import earcut from './vendor/earcut.js';
import { foldedFrameAt } from './folded-print.js';

const crestWidth = 0.55, footWidth = 1.35;

// Clip a line against a box and return the interval on the edge in mm.
function insideBox(from, to, lo, hi, length) {
  let start = 0, end = 1;
  for (let k = 0; k < 3; k++) {
    const d = to[k] - from[k];
    if (Math.abs(d) < 1e-9) {
      if (from[k] < lo[k] || from[k] > hi[k]) return;
    } else {
      const a = (lo[k] - from[k]) / d, b = (hi[k] - from[k]) / d;
      start = Math.max(start, Math.min(a, b));
      end = Math.min(end, Math.max(a, b));
    }
  }
  if (end > start) return [start * length, end * length];
}

// Store obstacles in a joint's orthonormal axes so diagonal creases do not
// erase the whole bounding rectangle of a folded knuckle.
function foldedObstacles(panels, modules, targets, mm) {
  if (!mm || !targets.length) return [];
  const centers = panels.map((p) => center(triangulate(p.loop)[0].map((i) => p.loop[i])));
  return targets.map((target) => {
    const frames = foldedFrameAt(target, mm, 1);
    const maps = new Map(panels.map((panel, i) => [panel, frames(scale(centers[i], 1 / mm))]));
    const boxes = [];
    for (const { joint, module, perimeter } of modules) for (const [owner, l, r, port, socket] of module.ears) {
      const map = maps.get(owner.panel), first = add(joint.a, scale(joint.direction, l));
      const origin = map(first);
      const along = unit(sub(map(add(first, joint.direction)), origin));
      const inward = [-joint.direction[1], joint.direction[0]];
      const across = unit(sub(map(add(first, inward)), origin));
      const up = unit(sub(map(first, 1), origin));
      const project = (p) => {
        const delta = sub(p, origin);
        return [dot(delta, along), dot(delta, across), dot(delta, up)];
      };
      // Enclose the projecting cone as well as the cheek and the sloping
      // part of a ridge alongside it. Heights are relative to the pivot.
      const reach = socket ? 0 : 0.75;
      const lo = [-(port === l ? reach : 0) - footWidth, -1.75 - footWidth, -4];
      const hi = [r - l + (port === r ? reach : 0) + footWidth, 1.75 + footWidth, 1.55 + footWidth];
      boxes.push({ project, lo, hi, perimeter });
    }
    return { maps, boxes };
  });
}

function clearRuns(a, b, side, panel, poses, length) {
  const blocked = [];
  for (const { maps, boxes } of poses) {
    const map = maps.get(panel);
    const from = map(a), to = map(b);
    for (const { project, lo, hi, perimeter } of boxes) {
      const start = project(from), end = project(to);
      // A parallel rim's foot projects across the joint. Reserve 1 mm along
      // a hinge for its socket to flex, or 0.2 mm alongside a fixed catch.
      const parallel = Math.abs(end[0] - start[0]) > length * (1 - 1e-8);
      const trim = parallel ? footWidth - (perimeter ? 0.2 : 1.0) : 0;
      const hit = insideBox(start, end, [lo[0] + trim, lo[1], lo[2]], [hi[0] - trim, hi[1], hi[2]], length);
      if (hit) blocked.push(hit);
    }
  }
  // On a sample or an edited net there may be no known final pose. Keep
  // its flexible tongue and receiver shoulders clear in their own plane.
  const dir = unit(sub(b, a)), pos = (p) => dot(sub(p, a), dir);
  for (const [start, end] of side.rimClearances ?? []) blocked.push([pos(start), pos(end)]);
  for (const feature of [...side.roots, ...side.slots]) {
    const x = feature.map(pos);
    // The detent bends into its own relief cut. Only the other side of
    // this slit carries a crest, so its foot can end close to the cut.
    const gap = side.detentCuts?.has(feature) ? 0.14 : side.keyRoots?.has(feature) ? 0.30 : 0.50;
    blocked.push([Math.min(...x) - gap, Math.max(...x) + gap]);
  }
  blocked.sort((x, y) => x[0] - y[0]);
  const clear = [];
  let last = 0;
  for (const [lo, hi] of blocked) {
    if (hi <= last || lo >= length) continue;
    if (lo > last) clear.push([last, lo]);
    last = Math.max(last, hi);
  }
  if (last < length) clear.push([last, length]);
  return clear;
}

// Earcut can omit vertices collinear with a rim or hole edge. Restore them
// on that cap boundary for a watertight weld to the separately made walls.
export function capFaces(rings) {
  const points = rings.flat(), holes = [], corners = [];
  let start = 0;
  for (const ring of rings) {
    if (start) holes.push(corners.length);
    for (const [i, p] of ring.entries()) {
      const prev = ring[(i + ring.length - 1) % ring.length];
      if (!onSegment(p, prev, next(ring, i))) corners.push(start + i);
    }
    start += ring.length;
  }
  // Use integer coordinates only to make triangulation decisions. Opposing
  // notches can end along the same line but differ by round-off in world XY.
  const xy = corners.flatMap((i) => points[i].map((v) => Math.round(v * 100000)));
  const ids = earcut(xy, holes).map((i) => corners[i]), faces = [];
  function edge(a, b) {
    const along = sub(b, a);
    return [a, ...points.filter((p) => p !== a && p !== b && onSegment(p, a, b))
      .sort((p, q) => dot(sub(p, q), along))];
  }
  for (let i = 0; i < ids.length; i += 3) {
    const triangle = ids.slice(i, i + 3).map((id) => points[id]);
    if (triangle.some((p, j) => onSegment(p, next(triangle, j), triangle[(j + 2) % 3]))) continue;
    // A diagonal may cross other vertices collinear with the ends of two
    // opposing cutouts. Split it identically on both incident triangles.
    const border = triangle.flatMap((p, k) => edge(p, next(triangle, k)));
    if (border.length === 3) faces.push(border);
    else {
      const inside = center(triangle);
      border.forEach((a, k) => faces.push([a, next(border, k), inside]));
    }
  }
  return faces;
}

// Trim a crest where its rectangular foot would cross a cutout or a crest on
// the adjoining edge. Work in local coordinates until the last mesh operation.
function allowedFootprint(a, b, n, obstacles, ranges) {
  const t = unit(sub(b, a)), blocked = [];
  for (const [p, q] of obstacles) {
    const offset = sub(p, a), v = sub(q, p);
    const y = dot(offset, n), dy = dot(v, n);
    let lo = 0, hi = 1;
    if (Math.abs(dy) < 1e-9) {
      if (y < 0.015 || y > footWidth + 0.08) continue;
    } else {
      const u = (0.015 - y) / dy, w = (footWidth + 0.08 - y) / dy;
      lo = Math.max(lo, Math.min(u, w));
      hi = Math.min(hi, Math.max(u, w));
      if (hi < lo) continue;
    }
    const x = dot(offset, t), dx = dot(v, t);
    const p0 = x + lo * dx, p1 = x + hi * dx;
    blocked.push([Math.min(p0, p1) - 0.12, Math.max(p0, p1) + 0.12]);
  }
  for (const [l, r] of blocked) {
    ranges = ranges.flatMap(([a, b]) => r <= a || l >= b ? [[a, b]] :
      [[a, Math.min(b, l)], [Math.max(a, r), b]].filter(([x, y]) => y > x));
  }
  return ranges;
}

export function prepareSnapRims(panels, modules, targets, edgeMm, axisHeight, sheetHeight) {
  // A 45-degree end ramp reaches the low pivot in 0.40 mm while leaving
  // the entire socket clearance outside its footprint.
  const bearingRamp = Math.min(0.55, axisHeight - sheetHeight);
  const poses = foldedObstacles(panels, modules, targets, edgeMm);
  const keyedSides = new Set(modules.filter((m) => m.perimeter)
    .flatMap(({ module }) => module.ears.map(([owner]) => owner.side)));
  for (const panel of panels) {
    const strips = new Map();
    panel.refineRim = (original, open) => {
      const rim = [], seams = new Set();
      const obstacles = original.map((p, i) => [p, next(original, i)]);
      for (const side of panel.sides) for (const foot of side.hubFootprints ?? []) {
        foot.forEach((p, i) => obstacles.push([p, next(foot, i)]));
      }
      for (const [i, a] of original.entries()) {
        const b = next(original, i);
        if (open.has(i)) seams.add(rim.length);
        rim.push(a);
        if (open.has(i)) continue;
        const side = panel.sides.find((s) => onSegment(a, s.start, s.end) && onSegment(b, s.start, s.end));
        if (!side) continue;
        const t = unit(sub(b, a)), n = [-t[1], t[0]], length = norm(sub(b, a));
        const at = (s, u) => add(a, add(scale(t, s), scale(n, u)));
        const clearance = clearRuns(a, b, side, panel, poses, length);
        const setback = dot(sub(a, side.a), n);
        const besideCatch = keyedSides.has(side) || side.detentCuts;
        const endGap = besideCatch ? 0.08 : 0.15;
        for (let [lo, hi] of allowedFootprint(a, b, n, obstacles, clearance)) {
          lo = Math.max(endGap, lo);
          hi = Math.min(length - endGap, hi);
          if (hi - lo < 0.85) continue;
          // A short run beside the tab or its socket needs a full-height
          // crest close to both ends to contact the opposite edge.
          const rampLength = besideCatch ? 0.12 : side.roots.length ? bearingRamp : 0.55;
          const ramp = Math.min(rampLength, (hi - lo) / 4);
          const stations = [lo, lo + ramp, hi - ramp, hi];
          const front = stations.map((s) => at(s, 0));
          const strip = stations.map((s, k) => {
            const raised = k === 1 || k === 2;
            // Only the crest projects from the 0.20 mm setback back to
            // the mathematical edge. Its line lies on the rotation axis.
            return [at(s, raised ? -setback : 0), at(s, crestWidth - setback), at(s, footWidth)];
          });
          strips.set(rim.length, strip);
          rim.push(...front);
          const footprint = [front[0], front[3], strip[3][2], strip[0][2]];
          footprint.forEach((p, j) => obstacles.push([p, next(footprint, j)]));
        }
      }
      return { rim, open: seams };
    };
    panel.rimTop = (tris, rim, open, place, height) => {
      const toWorld = (p, z) => place([...p, z]);
      const top = rim.map((p) => toWorld(p, height)), flat = [];
      for (let i = 0; i < rim.length; i++) {
        const strip = strips.get(i);
        if (!strip) {
          flat.push(rim[i], ...(panel.hubFeet?.get(rim[i]) ?? []));
          continue;
        }
        const rows = strip.map((row, k) => row.map((p, j) =>
          toWorld(p, (k === 1 || k === 2) && j < 2 ? axisHeight : height)));
        for (let k = 0; k < 4; k++) top[i + k] = rows[k][0];
        for (let k = 0; k < 3; k++) for (let j = 0; j < 2; j++) {
          tris.push([rows[k][j], rows[k + 1][j], rows[k + 1][j + 1]],
            [rows[k][j], rows[k + 1][j + 1], rows[k][j + 1]]);
        }
        flat.push(strip[0][0], strip[0][1], ...strip.map((row) => row[2]), strip[3][1], strip[3][0]);
        i += 3;
      }
      for (const face of capFaces([flat])) tris.push(face.map((p) => toWorld(p, height)));
      return top;
    };
  }
}
