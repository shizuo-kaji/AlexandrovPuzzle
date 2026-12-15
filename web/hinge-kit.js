import { partitionCross } from './geometry.js';
import { panelNaming } from './panel-names.js';
import { edgeLength } from './dimensions.js';
import { binarySTL, inset, simplified } from './fabrication.js';
import { add, area, center, dot, next, norm, onSegment, scale, sub, triangulate, turn, unit } from './geometry/polygons.js';
import earcut from './vendor/earcut.js';
import {
  addSnapCones, planSnapCones, packSnapPanels, snapStationFits, coneRoofAboveAxis,
  minConeLength, snapPanelSetback, snapPlateHeight, snapPocketDepth, snapAxisHeight,
} from './snap-cones.js';
import { capFaces, prepareSnapRims } from './snap-edge-rims.js';
import { addCouponLatch, addPerimeterLatches } from './snap-seam-latches.js';
import { placeFoldedHinges } from './hinge-layout.js';
import { createPanelFolder } from './folded-print.js';
import { normalizeHingeSettings } from './hinge-settings.js';
import { measurePrintGroups } from './print-bed.js';
import { bedPoint } from './panel-packing.js';
import { createSprungHingeCoupon, createSprungHingeKit, sprungHingeFits, sprungHingeSizeBounds } from './sprung-hinge.js';
import { createRPinHingeCoupon, createRPinHingeKit, rpinKitFits, rpinSizeBounds } from './rpin-kit.js';
import {
  holdingSetback, minimumHoldingSpan, holdingStation, holdingEnvelope,
  addHoldingHinges, holdingAxisHeight, holdingPlateHeight,
} from './holding-hinges.js';

// All heights and running clearances stay in mm when the net is resized.
const plateHeight = 1.6, axisZ = 2.2;
// Short creases can carry narrower ears while keeping the same pin, bore and
// running clearances. Each compact ear is still three 0.4 mm lines wide.
// A 2.4 mm sleeve gives a 3.4 mm unsupported pin span. Leave the saved
// length at the ends of the edge so regular stations keep their clearance.
const regular = { sleeveHalf: 1.2, cheekLength: 2.4, margin: 1.1 };
const compact = { sleeveHalf: 0.8, cheekLength: 1.2, margin: 0.25 };
const fitError = () => new RangeError('A hinge needs more room along a shared edge.');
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

// The triangles of each panel, in the panels' order, when every connected
// piece of the sheet covers the inside of exactly one panel; else null.
// Knuckles weld to their panels, so a piece is a panel with its knuckles.
function trianglesByPanel(tris, panels) {
  const parent = tris.map((_, i) => i);
  const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  const owner = new Map();
  tris.forEach((t, i) => {
    for (const p of t) {
      const key = p.map(Math.fround).join(',');
      if (owner.has(key)) parent[find(i)] = find(owner.get(key));
      else owner.set(key, i);
    }
  });
  const pieces = new Map();
  tris.forEach((t, i) => {
    const root = find(i);
    if (!pieces.has(root)) pieces.set(root, []);
    pieces.get(root).push(t);
  });
  if (pieces.size !== panels.length) return null;
  const covers = (piece, [x, y]) => piece.some(([a, b, c]) => {
    const d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (Math.abs(d) < 1e-12) return false;
    const u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / d;
    const v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / d;
    return u >= 0 && v >= 0 && u + v <= 1;
  });
  const list = [...pieces.values()], used = new Set();
  const groups = panels.map(({ ring }) => {
    // Inside the panel, away from its edges: the middle of its largest ear.
    const ear = triangulate(ring).map((t) => t.map((i) => ring[i]))
      .reduce((best, t) => (Math.abs(area(t)) > Math.abs(area(best)) ? t : best));
    const hits = list.filter((piece) => covers(piece, center(ear)));
    if (hits.length !== 1 || used.has(hits[0])) return null;
    used.add(hits[0]);
    return hits[0];
  });
  return groups.every(Boolean) ? groups : null;
}

function panelGeometry(loop, setback) {
  const outline = simplified(loop), ring = inset(outline, setback);
  const sides = outline.map((a, i) => ({
    a, b: next(outline, i), start: ring[i], end: next(ring, i), roots: [], slots: [], pockets: [],
  }));
  return { loop, ring, sides };
}

function availableSpan(first, second) {
  const direction = unit(sub(first.b, first.a));
  const along = (p) => dot(sub(p, first.a), direction);
  const intervals = [first, second].map(({ side }) =>
    [along(side.start), along(side.end)].sort((a, b) => a - b),
  );
  const start = Math.max(0, ...intervals.map(([x]) => x));
  const end = Math.min(along(first.b), ...intervals.map(([, x]) => x));
  return { a: first.a, b: first.b, first, second, direction, start, end };
}

function jointSpace(span, axialGap, compactOnly = false) {
  const { start, end } = span;
  const regularLength = 2 * (regular.sleeveHalf + axialGap + regular.cheekLength + regular.margin);
  const { sleeveHalf, cheekLength, margin } = !compactOnly && end - start >= regularLength ? regular : compact;
  const pinEnd = sleeveHalf + axialGap, hingeEnd = pinEnd + cheekLength;
  const lo = start + hingeEnd + margin, hi = end - hingeEnd - margin;
  if (hi < lo) throw fitError();
  return { ...span, lo, hi, station: (lo + hi) / 2, sleeveHalf, pinEnd, hingeEnd };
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
function panelTip(previous, { start, end, roots, slots, pockets }) {
  const back = unit(sub(previous.start, start)), forward = unit(sub(end, start));
  if (dot(back, forward) <= Math.cos(Math.PI / 6)) return [start];
  const trim = 0.8 / norm(sub(back, forward));
  const room = (corner, features) => features.length
    ? Math.min(...features.map((p) => norm(sub(p, start)))) - 0.8
    : norm(sub(corner, start)) / 2;
  const behind = [...previous.roots, ...previous.slots, ...previous.pockets].map((points) => points.at(-1));
  const ahead = [...roots, ...slots, ...pockets].map((points) => points[0]);
  if (trim >= room(previous.start, behind) || trim >= room(end, ahead)) return [start];
  return [add(start, scale(back, trim)), add(start, scale(forward, trim))];
}

function pocketSteps(side) {
  if (!side.pockets.length) return [];
  const t = unit(sub(side.end, side.start));
  const inward = [-t[1], t[0]];
  const along = (p) => dot(sub(p, side.start), t);
  // Pocket outlines can step between a short fixed arm and a deeper socket
  // clearance. Keep those internal transitions even if adjacent mouths merge.
  const steps = [], mouths = [];
  for (const p of side.pockets) {
    mouths.push([p[0], p[1], p.at(-2), p.at(-1)]);
    for (let i = 2; i < p.length - 2; i += 2) steps.push({ points: p.slice(i, i + 2), weld: false });
  }
  const bites = mouths.sort((a, b) => along(a[0]) - along(b[0]));
  const merged = [];
  for (const p of bites) {
    const prev = merged.at(-1);
    if (prev && along(p[0]) < along(prev[3]) + 0.65) {
      // Adjacent modules can put the fixed arm on opposite panels. Keep
      // both backing depths across the small gap between their mouths,
      // otherwise the panel slopes into the next module's rotating cheek.
      if (along(p[0]) >= along(prev[3]) - 1e-7 && Math.abs(dot(sub(p[1], prev[2]), inward)) > 1e-7) {
        steps.push({ points: [prev[2], p[1]], weld: false });
      }
      if (along(p[3]) > along(prev[3])) { prev[2] = p[2]; prev[3] = p[3]; }
    } else merged.push([...p]);
  }
  return steps.concat(merged.flatMap(([a, b, c, d]) => [
    { points: [a, b], weld: false }, { points: [c, d], weld: false },
  ]));
}

function panelBody(tris, panel, height) {
  const { sides, place } = panel;
  for (const { start, end, roots } of sides) {
    const dir = sub(end, start);
    roots.sort(([a], [b]) => dot(sub(a, b), dir));
  }
  const outline = sides.map((s) => s.start);
  const convex = sides.every(({ start, end }, i) => turn(start, end, next(sides, i).end) >= 0);
  const tips = convex ? sides.map((side, i) => panelTip(sides[(i + sides.length - 1) % sides.length], side)) : null;
  // Leave tiny panels intact when trimming would cost too much bed contact.
  const useTips = tips && area(tips.flat()) >= Math.max(4, area(outline) * 0.95);
  let rim = [], open = new Set();
  for (const [i, { start, roots }] of sides.entries()) {
    rim.push(...(useTips ? tips[i] : [start]));
    const side = sides[i], direction = sub(side.end, start);
    const events = [...roots.map((points) => ({ points, weld: true })),
      ...side.slots.map((points) => ({ points, weld: false })), ...pocketSteps(side)];
    events.sort((a, b) => dot(sub(a.points[0], b.points[0]), direction));
    for (const { points, weld } of events) {
      if (norm(sub(rim.at(-1), points[0])) > 1e-7) rim.push(points[0]);
      if (weld) open.add(rim.length - 1);
      rim.push(...points.slice(1));
    }
  }
  if (panel.refineRim) ({ rim, open } = panel.refineRim(rim, open));
  const base = rim.map((p) => place([...p, 0]));
  if (panel.rimTop) {
    for (const face of capFaces([rim])) tris.push(face.map((p) => place([...p, 0])).reverse());
  }
  const indices = panel.rimTop ? [] : triangulate(rim);
  for (const tri of indices) tris.push(tri.map((i) => base[i]).reverse());
  const top = panel.rimTop ? panel.rimTop(tris, rim, open, place, height) : rim.map((p) => place([...p, height]));
  if (!panel.rimTop) for (const tri of indices) tris.push(tri.map((i) => top[i]));
  rim.forEach((_, i) => {
    if (open.has(i)) return;
    const face = [base[i], next(base, i), next(top, i), top[i]];
    const pad = panel.edgePads?.get(rim[i]);
    if (pad) pad(tris, face);
    else tris.push([face[0], face[1], face[2]], [face[0], face[2], face[3]]);
  });
  return sides.some((s) => s.pockets.length || s.slots.length) ? rim : useTips ? tips.flat() : outline;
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
  const settings = normalizeHingeSettings(hingeSettings);
  if (settings.style === 'sprung') return sprungHingeSizeBounds(model);
  if (settings.style === 'rpin') return rpinSizeBounds(model, settings);
  const holding = settings.style !== 'standard';
  const setback = settings.style === 'cone' ? snapPanelSetback : holding ? holdingSetback : settings.panelGap / 2;
  const cells = partitionCross(model.creases);
  const shared = sharedEdges(cells.map((loop) => panelGeometry(loop, setback)));
  const length = holding ? minimumHoldingSpan(settings.style === 'cone' ? minConeLength : undefined) : 2 * (compact.sleeveHalf + settings.axialGap + compact.cheekLength + compact.margin);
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
  const holding = settings.style !== 'standard', snap = settings.style === 'cone';
  const setback = settings.style === 'cone' ? snapPanelSetback : holding ? holdingSetback : settings.panelGap / 2;
  const panels = cells.map((loop) => panelGeometry(loop, setback)), tris = [];
  for (const { ring, sides } of panels) {
    if (!(area(ring) > 4) || sides.some(({ a, b, start, end }) =>
      dot(sub(end, start), sub(b, a)) <= 1e-5)) throw fitError();
  }
  const spans = sharedEdges(panels).map(([a, b]) => availableSpan(a, b));
  const composite = (options.targets?.length ?? options.completeTargets?.length ?? 0) > 1;
  const targets = holding || composite ? options.completeTargets ?? [] : [];
  // In a multilayer Q net, raise the axis so the opposing flat panel can
  // clear the roof. The planner also staggers barrels facing each other.
  const raised = composite && targets.some((q) => q.id.startsWith('Q'));
  const lift = raised ? 2.6 : 0;
  const axisHeight = snap ? snapAxisHeight(raised) : holding ? holdingAxisHeight(raised) : axisZ + lift;
  const halfWidth = snap ? snapPocketDepth : setback;
  const profile = holding ? holdingEnvelope(axisHeight, snap ? coneRoofAboveAxis : undefined, halfWidth) : hingeProfile(lift, setback, settings);
  if (snap) profile.stationFits = snapStationFits;
  const fit = (layout) => sample || (!holding && !targets.length) ||
    placeFoldedHinges(layout, targets, options.edgeMm, halfWidth, profile, axisHeight);
  let stations, modules;
  if (holding) {
    // Use the full edge wherever the fold path allows it. Multilayer nets can
    // require shorter, staggered bearings where two edges face each other.
    const sampleShort = snap && sample && spans.reduce((a, b) => b.end - b.start < a.end - a.start ? b : a);
    for (const fraction of [1, 0.75, 0.5, 0.25, 0]) {
      stations = spans.map((span) => holdingStation(span, span === sampleShort ? 0 : fraction, snap ? minConeLength : undefined));
      if (fit(stations) && (!snap || (modules = planSnapCones(stations)))) break;
      if (fraction === 0) throw fitError();
    }
  } else {
    stations = spans.map((span) => jointSpace(span, settings.axialGap));
    if (!fit(stations)) {
      stations = spans.map((span) => jointSpace(span, settings.axialGap, true));
      if (!fit(stations)) throw fitError();
    }
  }
  const folder = foldedTarget && createPanelFolder(foldedTarget, options.edgeMm, axisHeight);
  for (const panel of panels) {
    panel.place = flat;
    if (snap) panel.tris = [];
    if (folder) {
      const ear = triangulate(panel.loop)[0].map((i) => panel.loop[i]);
      const place = folder(center(ear));
      // Begin with the same float32 vertices that weld together in the STL.
      panel.place = (p) => place(p.map(Math.fround));
    }
  }
  let pinTris = [], pinPlacements, snapJoints, seamPlan;
  if (snap) {
    const complete = sample ? [] : targets;
    // The first station on each crease is structural. A longer crease may
    // give up a supplementary station to make room for a perimeter catch.
    const joints = new Set(), extra = [];
    const essential = modules.filter((record) => {
      if (joints.has(record.joint)) { extra.push(record); return false; }
      joints.add(record.joint);
      return true;
    });
    snapJoints = addSnapCones(essential, settings, axisHeight);
    seamPlan = sample ? addCouponLatch(panels, axisHeight) :
      addPerimeterLatches(panels, complete, options.edgeMm, axisHeight, essential, extra);
    const retained = extra.filter(({ module }) => !seamPlan.omitted.has(module));
    snapJoints.push(...addSnapCones(retained, settings, axisHeight));
    modules = [...essential, ...retained];
    prepareSnapRims(panels, [...modules, ...seamPlan.modules], complete, options.edgeMm, axisHeight, snapPlateHeight);
  } else if (holding) {
    const parts = addHoldingHinges(tris, stations, settings, axisHeight, !!folder);
    pinTris = parts.pinTris;
    pinPlacements = parts.pinPlacements;
  } else {
    for (const station of stations) addJoint(tris, station, profile, setback);
  }
  const height = snap ? snapPlateHeight : holding ? holdingPlateHeight : plateHeight;
  const outlines = panels.map((panel) => panelBody(snap ? panel.tris : tris, panel, height));
  if (snap) {
    if (!folder) packSnapPanels(panels);
    for (const panel of panels) {
      for (const face of panel.tris) {
        tris.push(folder ? face : face.map((p) => [...bedPoint(panel.printTransform, p), p[2]]));
      }
    }
  }
  // Separate panels joined by loose pins: one part per panel, in order.
  let splitCounts;
  if (holding && !snap && !folder && !sample) {
    const groups = trianglesByPanel(tris, panels);
    if (groups) {
      tris.length = 0;
      for (const group of groups) for (const t of group) tris.push(t);
      splitCounts = groups.map((group) => group.length);
    }
  }
  const result = { panels: binarySTL(tris, name), panelCount: panels.length, hingeCount: stations.length };
  if (splitCounts) result.splitCounts = splitCounts;
  if (snap && !folder) result.snapLayout = {
    panels: panels.map((panel, i) => ({
      outline: outlines[i], printOutline: outlines[i].map((p) => bedPoint(panel.printTransform, p)),
      printTransform: panel.printTransform, triangleCount: panel.tris.length,
    })),
    joints: snapJoints,
    latches: seamPlan.latches,
  };
  if (pinTris.length) result.pins = binarySTL(pinTris, settings.style + ' hinge pins');
  if (pinPlacements) {
    result.pinPlacements = pinPlacements;
    result.panelOutlines = outlines;
  }
  if (options.measureSize) {
    const groups = [tris, pinTris].filter((faces) => faces.length)
      .map((faces) => faces.flat().map((p) => p.map(Math.fround)));
    const { width, depth, height } = measurePrintGroups(groups, snap && !folder);
    result.sizeMm = [width, depth, height];
  }
  return result;
}

export function createHingeKit(model, options = {}, foldedTarget) {
  const { edgeMm: requestedEdge = 40, selected } = options;
  const edgeMm = edgeLength(requestedEdge);
  const { style } = normalizeHingeSettings(options.hingeSettings);
  if (style === 'sprung') return createSprungHingeKit(model, { ...options, edgeMm }, foldedTarget);
  if (style === 'rpin') return createRPinHingeKit(model, { ...options, edgeMm }, foldedTarget);
  const ids = new Set(selected ?? model.creases.map((c) => c.id));
  const cells = partitionCross(model.creases.filter((c) => ids.has(c.id)));
  const scaledCells = cells.map((loop) => loop.map((p) => scale(p, edgeMm)));
  const completeTargets = options.completeTargets ?? (
    !options.targets && model.panels && model.creases.every((c) => ids.has(c.id)) ? [model] : []
  );
  const kit = build(scaledCells, model.id + ' hinged sheet', { ...options, edgeMm, completeTargets }, false, foldedTarget);
  // Panels come out in the order of the cells.
  const { code, names } = panelNaming(cells);
  if (kit.snapLayout || kit.splitCounts) {
    kit.panelCode = code;
    kit.panelNames = names;
    kit.snapLayout?.panels.forEach((panel, i) => { panel.name = names[i]; });
  }
  return kit;
}

// Whether a kit fits at the given size. The sprung-cheek planner answers
// without building the panels.
export function hingeKitFits(model, options = {}) {
  const { style } = normalizeHingeSettings(options.hingeSettings);
  if (style === 'sprung') return sprungHingeFits(model, { ...options, edgeMm: edgeLength(options.edgeMm ?? 40) });
  if (style === 'rpin') return rpinKitFits(model, { ...options, edgeMm: edgeLength(options.edgeMm ?? 40) });
  try {
    createHingeKit(model, options);
    return true;
  } catch (error) {
    if (error instanceof RangeError) return false;
    throw error;
  }
}

export function createHingeCoupon(options = {}) {
  // The long and short edges exercise both production hinge sizes. Separate
  // tabs let the maker hold the center and check each joint independently.
  const settings = normalizeHingeSettings(options.hingeSettings);
  if (settings.style === 'sprung') return createSprungHingeCoupon();
  if (settings.style === 'rpin') return createRPinHingeCoupon(settings);
  const holding = settings.style !== 'standard';
  // Keep both captive sample joints representative even at the widest settings.
  let extra = 0;
  if (!holding) {
    const regularLength = 2 * (regular.sleeveHalf + settings.axialGap + regular.cheekLength + regular.margin);
    extra = Math.max(0, regularLength + settings.panelGap + 0.01 - 18) / 2;
  }
  // The 16 mm base is the hypotenuse of a right isosceles triangle.
  // Closing the snap sample therefore tests the same 90° seam as the cube.
  const left = settings.style === 'cone' ? 20 - 16 / Math.SQRT2 : 4, right = 56 - left;
  const top = settings.style === 'cone' ? 31 : 22;
  const cells = [
    [[left, -4 - extra], [20, -extra], [20, 18 + extra], [left, top + extra]],
    [[20, -extra], [36, -extra], [36, 3], [36, 15], [36, 18 + extra], [20, 18 + extra]],
    [[36, 3], [right, -4], [right, top], ...(settings.style === 'cone' ? [[right - 7, top - 2]] : []), [36, 15]],
  ];
  return build(cells, holding ? settings.style + ' friction hinge sample' : 'Captive hinge sample', options, true);
}
