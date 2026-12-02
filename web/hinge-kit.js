import { partitionCross } from './geometry.js';
import { edgeLength } from './dimensions.js';
import { binarySTL, inset, simplified } from './fabrication.js';
import { add, area, center, dot, next, norm, onSegment, scale, sub, triangulate, turn, unit } from './geometry/polygons.js';
import earcut from './vendor/earcut.js';
import { placeFoldedHinges } from './hinge-layout.js';
import { createPanelFolder } from './folded-print.js';
import { normalizeHingeSettings } from './hinge-settings.js';
import { squareBedPlacement } from './print-bed.js';

// All heights and running clearances stay in mm when the net is resized.
const plateHeight = 1.6, axisZ = 2.2;
// Short creases can carry narrower ears while keeping the same pin, bore and
// running clearances. Each compact ear is still three 0.4 mm lines wide.
// A 2.4 mm sleeve gives a 3.4 mm unsupported pin span. Leave the saved
// length at the ends of the edge so regular stations keep their clearance.
const regular = { sleeveHalf: 1.2, cheekLength: 2.4, margin: 1.1 };
const compact = { sleeveHalf: 0.8, cheekLength: 1.2, margin: 0.25 };
const fitError = () => new RangeError('A print-in-place hinge needs more room along a shared edge.');
const edgeKey = (a, b) => [a.join(','), b.join(',')].sort().join('|');
const flat = (p) => p;

// A flat underside lets the captive pin bridge between its two end cheeks.
const pin = [];
for (let i = 0; i < 24; i++) {
  if (i > 16 && i < 20) continue;
  const a = i * Math.PI / 12;
  pin.push([Math.cos(a), axisZ + Math.sin(a)]);
}
// Omitting tangents above 45 degrees creates a printable roof on the bore.
const tangents = Array.from({ length: 24 }, (_, i) => i).filter((i) => i <= 3 || i >= 9);
function hingeProfile(lift, setback, { radialClearance, bottomRelief }) {
  // Cross sections are (distance toward the owning panel, Z). The two
  // points at the setback form the weld to the panel's vertical wall.
  const leaf = [
    [-1.15, 0], [setback, 0], [setback, plateHeight], [2.35, plateHeight],
    [2.35, 3.05], [0.35, 5.05], [-0.35, 5.05], [-2.35, 3.05], [-2.35, 1.2],
  ];
  const boreRadius = 1 + radialClearance;
  // Keep the nominal dimensions exact to the supported 0.01 mm precision
  // before triangulating rings with collinear vertices.
  const lowerBoreDepth = Number((boreRadius + bottomRelief).toFixed(2));
  const bearing = tangents.map((step, i) => {
    const a = step * Math.PI / 12, b = (tangents[i + 1] ?? 24) * Math.PI / 12;
    const angle = (a + b) / 2, offset = 1 / Math.cos((b - a) / 2);
    // Widen only the bottom of the bore to allow for bridge sag.
    const depth = Math.sin(angle) < 0 ? lowerBoreDepth : boreRadius;
    return [boreRadius * offset * Math.cos(angle), axisZ + depth * offset * Math.sin(angle) + lift];
  });
  return {
    roof: leaf.map(([u, z]) => [u, z > plateHeight ? z + lift : z]),
    bearing,
    shaft: pin.map(([u, z]) => [u, z + lift]),
  };
}

function sideWalls(tris, toWorld, ring, lo, hi, omit = -1) {
  ring.forEach((p, i) => {
    if (i === omit) return;
    const q = next(ring, i);
    const a = toWorld(lo, p), b = toWorld(lo, q);
    const c = toWorld(hi, q), d = toWorld(hi, p);
    tris.push([a, b, c], [a, c, d]);
  });
}

function knuckle(tris, toWorld, lo, hi, middle, pinEnd, { roof, bearing, shaft }) {
  sideWalls(tris, toWorld, roof, lo, hi, 1);
  if (middle) sideWalls(tris, toWorld, [...bearing].reverse(), lo, hi);
  for (const s of [lo, hi]) {
    // Leave an opening for the integral pin on each cheek's inside end.
    const hole = middle ? bearing : Math.abs(s) === pinEnd ? shaft : [];
    const section = [...roof, ...hole];
    const ids = earcut(section.flat(), hole.length ? [roof.length] : []);
    for (let i = 0; i < ids.length; i += 3) {
      const face = ids.slice(i, i + 3).map((j) => toWorld(s, section[j]));
      tris.push(s === lo ? face.reverse() : face);
    }
  }
}

function panelGeometry(loop, setback) {
  const outline = simplified(loop), ring = inset(outline, setback);
  const sides = outline.map((a, i) => ({
    a, b: next(outline, i), start: ring[i], end: next(ring, i), roots: [],
  }));
  return { loop, ring, sides };
}

function jointSpace(first, second, axialGap, compactOnly = false) {
  const direction = unit(sub(first.b, first.a));
  const along = (p) => dot(sub(p, first.a), direction);
  const intervals = [first, second].map(({ side }) =>
    [along(side.start), along(side.end)].sort((a, b) => a - b),
  );
  const start = Math.max(0, ...intervals.map(([x]) => x));
  const end = Math.min(along(first.b), ...intervals.map(([, x]) => x));
  const regularLength = 2 * (regular.sleeveHalf + axialGap + regular.cheekLength + regular.margin);
  const { sleeveHalf, cheekLength, margin } = !compactOnly && end - start >= regularLength ? regular : compact;
  const pinEnd = sleeveHalf + axialGap, hingeEnd = pinEnd + cheekLength;
  const lo = start + hingeEnd + margin, hi = end - hingeEnd - margin;
  if (hi < lo) throw fitError();
  return { a: first.a, b: first.b, first, second, direction, lo, hi, station: (lo + hi) / 2, sleeveHalf, pinEnd, hingeEnd };
}

function addJoint(tris, joint, profile, setback) {
  const { first, second, direction, station, sleeveHalf, pinEnd, hingeEnd } = joint;
  const center = add(first.a, scale(direction, station));
  for (const owner of [first, second]) {
    const t = unit(sub(owner.b, owner.a)), n = [-t[1], t[0]];
    const point = (s, u) => add(center, add(scale(t, s), scale(n, u)));
    const toWorld = (s, [u, z]) => owner.panel.place([...point(s, u), z]);
    const sleeve = owner === second;
    const spans = sleeve ? [[-sleeveHalf, sleeveHalf]] : [[-hingeEnd, -pinEnd], [pinEnd, hingeEnd]];
    for (const [a, b] of spans) {
      owner.side.roots.push([point(a, setback), point(b, setback)]);
      knuckle(tris, toWorld, a, b, sleeve, pinEnd, profile);
    }
    if (!sleeve) sideWalls(tris, toWorld, profile.shaft, -pinEnd, pinEnd);
  }
}

// Put a 0.8 mm flat across a needle-like tip, leaving at least 0.8 mm
// alongside any hinge weld. Both distances are two nominal 0.4 mm lines.
function panelTip(previous, { start, end, roots }) {
  const back = unit(sub(previous.start, start)), forward = unit(sub(end, start));
  if (dot(back, forward) <= Math.cos(Math.PI / 6)) return [start];
  const trim = 0.8 / norm(sub(back, forward));
  const room = (corner, root) => root ? norm(sub(root, start)) - 0.8 : norm(sub(corner, start)) / 2;
  if (trim >= room(previous.start, previous.roots.at(-1)?.[1]) ||
      trim >= room(end, roots[0]?.[0])) return [start];
  return [add(start, scale(back, trim)), add(start, scale(forward, trim))];
}

function panelBody(tris, { sides, place }) {
  for (const { start, end, roots } of sides) {
    const dir = sub(end, start);
    roots.sort(([a], [b]) => dot(sub(a, b), dir));
  }
  const outline = sides.map((s) => s.start);
  const convex = sides.every(({ start, end }, i) => turn(start, end, next(sides, i).end) >= 0);
  const tips = convex ? sides.map((side, i) => panelTip(sides[(i + sides.length - 1) % sides.length], side)) : null;
  // Leave tiny panels intact when trimming would cost too much bed contact.
  const useTips = tips && area(tips.flat()) >= Math.max(4, area(outline) * 0.95);
  const rim = [], open = new Set();
  for (const [i, { start, roots }] of sides.entries()) {
    rim.push(...(useTips ? tips[i] : [start]));
    for (const [a, b] of roots) {
      open.add(rim.length);
      rim.push(a, b);
    }
  }
  const base = rim.map((p) => place([...p, 0])), top = rim.map((p) => place([...p, plateHeight]));
  for (const indices of triangulate(rim)) {
    tris.push(indices.map((i) => base[i]).reverse(), indices.map((i) => top[i]));
  }
  rim.forEach((_, i) => {
    if (!open.has(i)) tris.push([base[i], next(base, i), next(top, i)], [base[i], next(top, i), top[i]]);
  });
}

function sharedEdges(panels) {
  const joints = new Map();
  for (const panel of panels) {
    panel.loop.forEach((a, i) => {
      const b = next(panel.loop, i), key = edgeKey(a, b);
      const side = panel.sides.find((s) => onSegment(a, s.a, s.b) && onSegment(b, s.a, s.b));
      if (!side) throw fitError();
      if (!joints.has(key)) joints.set(key, []);
      joints.get(key).push({ a, b, side, panel });
    });
  }
  return [...joints.values()].filter((v) => v.length === 2);
}

// Before a folded placement can work, even the shortest knuckle must fit
// along each shared edge of the two inset panels. A projected endpoint has
// the form slope * squareEdge + offset: panel corners scale, the inset stays
// fixed in millimeters. Every end must clear every start, including the original segment.
export function hingeSizeBounds(model, hingeSettings) {
  const { panelGap, axialGap } = normalizeHingeSettings(hingeSettings);
  const cells = partitionCross(model.creases);
  const shared = sharedEdges(cells.map((loop) => panelGeometry(loop, panelGap / 2)));
  const length = 2 * (compact.sleeveHalf + axialGap + compact.cheekLength + compact.margin);
  let minimum = 0;
  for (const owners of shared) {
    const { a, b } = owners[0];
    const span = sub(b, a), dir = unit(span);
    const starts = [[0, 0]], ends = [[dot(span, dir), 0]];
    for (const { side } of owners) {
      const projected = [[side.a, side.start], [side.b, side.end]].map(([corner, shifted]) => [
        dot(sub(corner, a), dir), dot(sub(shifted, corner), dir),
      ]);
      // A production panel keeps the direction of every inset edge.
      projected.sort((p, q) => p[0] - q[0]);
      starts.push(projected[0]);
      ends.push(projected[1]);
    }
    for (const [aSlope, aOffset] of starts) {
      for (const [bSlope, bOffset] of ends) {
        minimum = Math.max(minimum, (length + aOffset - bOffset) / (bSlope - aSlope));
      }
    }
  }
  return { minimum, panelCount: cells.length, hingeCount: shared.length };
}

function build(cells, name, options, sample = false, foldedTarget) {
  const settings = normalizeHingeSettings(options.hingeSettings);
  const setback = settings.panelGap / 2;
  const panels = cells.map((loop) => panelGeometry(loop, setback)), tris = [];
  for (const { ring, sides } of panels) {
    if (!(area(ring) > 4) || sides.some(({ a, b, start, end }) =>
      dot(sub(end, start), sub(b, a)) <= 1e-5)) throw fitError();
  }
  const shared = sharedEdges(panels);
  let stations = shared.map(([a, b]) => jointSpace(a, b, settings.axialGap));
  const composite = (options.targets?.length ?? options.completeTargets?.length ?? 0) > 1;
  const targets = composite ? options.completeTargets ?? [] : [];
  // The raised axis leaves 0.35 mm between a barrel roof and the opposing
  // panel in the doubled sheet. Space opposing barrels apart along the folds.
  const lift = targets.some((q) => q.id.startsWith('Q')) ? 2.6 : 0;
  const profile = hingeProfile(lift, setback, settings);
  if (targets.length && !sample) {
    const fit = (layout) => placeFoldedHinges(layout, targets, options.edgeMm, setback, profile, axisZ + lift);
    if (!fit(stations)) {
      stations = shared.map(([a, b]) => jointSpace(a, b, settings.axialGap, true));
      if (!fit(stations)) throw fitError();
    }
  }
  const folder = foldedTarget && createPanelFolder(foldedTarget, options.edgeMm, axisZ + lift);
  for (const panel of panels) {
    panel.place = flat;
    if (folder) {
      const ear = triangulate(panel.loop)[0].map((i) => panel.loop[i]);
      const place = folder(center(ear));
      // Begin with the same float32 vertices that weld together in the STL.
      panel.place = (p) => place(p.map(Math.fround));
    }
  }
  for (const station of stations) addJoint(tris, station, profile, setback);
  for (const panel of panels) panelBody(tris, panel);
  const result = { panels: binarySTL(tris, name), panelCount: panels.length, hingeCount: stations.length };
  if (options.measureSize) {
    // The 3MF exporter receives float32 STL vertices and rotates them on the bed.
    const points = tris.flat().map((p) => p.map(Math.fround));
    const { width, depth } = squareBedPlacement(points);
    const height = points.reduce((h, p) => Math.max(h, p[2]), 0);
    result.sizeMm = [width, depth, height];
  }
  return result;
}

export function createHingeKit(model, options = {}, foldedTarget) {
  const { edgeMm: requestedEdge = 40, selected } = options;
  const edgeMm = edgeLength(requestedEdge);
  const ids = new Set(selected ?? model.creases.map((c) => c.id));
  const cells = partitionCross(model.creases.filter((c) => ids.has(c.id)));
  const scaledCells = cells.map((loop) => loop.map((p) => scale(p, edgeMm)));
  return build(scaledCells, model.id + ' hinged sheet', { ...options, edgeMm }, false, foldedTarget);
}

export function createHingeCoupon(options = {}) {
  // The long and short edges exercise both production hinge sizes. Separate
  // tabs let the maker hold the center and check each joint independently.
  const { axialGap, panelGap } = normalizeHingeSettings(options.hingeSettings);
  const regularLength = 2 * (regular.sleeveHalf + axialGap + regular.cheekLength + regular.margin);
  // Keep both sample joints representative even at the widest settings.
  const extra = Math.max(0, regularLength + panelGap + 0.01 - 18) / 2;
  const cells = [
    [[4, -4 - extra], [20, -extra], [20, 18 + extra], [4, 22 + extra]],
    [[20, -extra], [36, -extra], [36, 3], [36, 15], [36, 18 + extra], [20, 18 + extra]],
    [[36, 3], [52, -4], [52, 22], [36, 15]],
  ];
  return build(cells, 'Captive hinge sample', options, true);
}
