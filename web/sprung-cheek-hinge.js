// A press-in hinge printed in one material without a pause. A rigid hub on
// leaf A carries a short cylindrical pin at each end. Leaf B holds each pin in
// a rigid open fork, which takes every axial and most radial loads, and in a
// sprung cheek beyond it. The cheek slides outward on an in-plane parallel
// flexure while the pin goes down its lead-in, then springs back over the pin
// tip. A pull back up the fork slot meets the round bore of the cheek, whose
// contact normal has no axial component, so the load cannot open the spring.
//
// Coordinates: the fold axis runs along x through (y, z) = (0, plate). Both
// leaves are printed with the outer face on the bed. Leaf A lies at y < 0 and
// folds up towards the inner side; leaf B lies at y > 0.
import { Solid, arc, box, loftX, prism, toTriangles, unionAll } from './csg.js';

export const SPRUNG_CHEEK_DEFAULTS = Object.freeze({
  plate: 2.0, // leaf thickness; the axis lies on the inner face
  setback: 0.10, // each plate edge stands back from the fold line
  width: 24, leafA: 11, leafB: 18,
  pinRadius: 1.0,
  pinFlat: 0.15, // flat on the underside of the pin for a cleaner overhang
  pinChamfer: 0.2,
  clearance: 0.18, // radial, in the fork slot and in the cheek bore
  hubLength: 5.0, hubRadius: 2.0,
  axialGap: 0.15,
  forkThickness: 1.2, forkWall: 0.9, forkLift: 0.45,
  printGap: 0.5, // between the fork and the sprung cheek
  cheekWidth: 2.4, legWidth: 0.9, cheekHalf: 1.95,
  blockDepth: 4.8, legLength: 11,
  // A tongue on the sprung cheek runs under a roof in the rigid plate beside
  // the fork. A pull up the fork slot lifts the cheek onto that roof instead
  // of bending the legs out of the plane.
  // The gap over the tongue is two 0.2 mm layers so the bridged roof stays free.
  tongueFrom: 3.3, tongueTo: 4.5, tongueHeight: 1.0, tongueGap: 0.25, tongueLift: 0.4, tongueTip: 0.2, tongueSpare: 0.25,
  engagement: 0.65, // overlap of the pin tip with the sprung cheek
  stopMargin: 0.2, // extra travel before the cheek meets the plate
  boreMargin: 0.3, // free depth behind the pin tip
  // Roof of the cheek bore: a 45-degree teardrop, or flat at the top of the
  // bore, bridged across it. The flat roof lowers the cheek by 0.49 mm.
  boreRoof: 'teardrop',
  ledge: 0.25, // full face above the bore before the lead-in starts
  sweep: 0.3, // radial clearance of a turning part from the other leaf
  segments: 36,
});

// A shorter joint for kits with small panels. It keeps the tested spring
// and engagement; the hub, the forks and the fork-to-cheek gap are shorter,
// and the flat bore roof lowers the cheek. Along the edge it spans 13.6 mm
// instead of 15.2 mm.
export const COMPACT_JOINT = Object.freeze({ hubLength: 4.0, forkThickness: 1.0, printGap: 0.4, boreRoof: 'flat' });

// The compact joint made narrower along the edge, with shorter spring legs
// two wall lines wide: pair 4 of the narrow coupon, printed and tested in
// PLA. The cheek, the forks and the hub are shorter, so it spans 12.0 mm
// along the edge, and the cut behind the forks is 12.3 mm deep instead of
// 15.8 mm. The legs strain about 3% on insertion, and the spring is about
// twice as stiff.
export const NARROW_JOINT = Object.freeze({
  ...COMPACT_JOINT, hubLength: 3.6, forkThickness: 0.8, cheekWidth: 2.0, legLength: 7.5, legWidth: 0.8,
});

export function sprungCheekLayout(options = {}) {
  const p = { ...SPRUNG_CHEEK_DEFAULTS, ...options };
  const T = p.plate, rb = p.pinRadius + p.clearance;
  const xFork = p.hubLength / 2 + p.axialGap;
  const xCheek = xFork + p.forkThickness + p.printGap;
  const travel = p.engagement + p.stopMargin;
  const xOuter = xCheek + p.cheekWidth + travel;
  const pinLength = p.axialGap + p.forkThickness + p.printGap + p.engagement;
  const lead = p.engagement + 0.15;
  const boreTop = p.boreRoof === 'flat' ? rb : rb * Math.SQRT2;
  const cheekTop = T + boreTop + p.ledge + lead;
  const forkTop = T + rb + p.forkLift;
  const forkHalf = rb + p.forkWall;
  // Chamfer the top corners of the cheek so the turning leaf clears it.
  const cheekCorner = Math.max(0.4, p.cheekHalf - Math.sqrt(Math.max(0, 2.95 ** 2 - (cheekTop - T) ** 2)));
  const cheekReach = Math.max(Math.hypot(p.cheekHalf - cheekCorner, cheekTop - T),
    Math.hypot(p.cheekHalf, cheekTop - cheekCorner - T));
  const forkReach = Math.max(Math.hypot(forkHalf - 0.4, forkTop - T), Math.hypot(forkHalf, forkTop - 0.4 - T));
  const pocketA = Math.max(cheekReach, forkReach) + p.sweep;
  const legEnd = p.blockDepth + p.legLength;
  const tongueReach = travel + p.tongueSpare;
  // A guided beam pair: each leg bends in an S between two clamped ends.
  const strain = (deflection) => 3 * p.legWidth * deflection / p.legLength ** 2;
  return {
    ...p, rb, xFork, xCheek, xOuter, travel, pinLength, lead, boreTop, cheekTop, forkTop, forkHalf,
    cheekCorner, cheekReach, pocketA, legEnd, tongueReach,
    pinTip: p.hubLength / 2 + pinLength,
    insertStrain: strain(p.engagement + 0.05),
    stopStrain: strain(travel),
    // Two legs of PLA (E ≈ 3 GPa) in N/mm, for the guide and the test notes.
    springRate: 2 * 3000 * T * p.legWidth ** 3 / p.legLength ** 3,
  };
}

const mirrorX = (solid) => solid.map(([x, y, z]) => [-x, y, z], true);
const bothSides = (solid) => solid.union(mirrorX(solid));

function stadiumSlot(x0, x1, y0, y1, roundStart) {
  const r = (x1 - x0) / 2, cx = (x0 + x1) / 2;
  const end = arc(cx, y1 - r, r, 0, Math.PI, 10);
  const start = roundStart ? arc(cx, y0 + r, r, Math.PI, 2 * Math.PI, 10) : [[x0, y0], [x1, y0]];
  return prism([...start, ...end], 'z', -1, 9);
}

// The pin is round where it turns, with a small flat on its underside.
function pinRing(L, scale = 1) {
  const T = L.plate, r = L.pinRadius, flat = T - r + L.pinFlat, n = L.segments;
  const ring = [];
  const pts = Array.from({ length: n }, (_, i) => {
    const t = -Math.PI / 2 + 2 * Math.PI * (i + 0.5) / n;
    return [r * Math.cos(t), T + r * Math.sin(t)];
  });
  for (let i = 0; i < n; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    const ina = a[1] >= flat, inb = b[1] >= flat;
    if (ina) ring.push(a);
    if (ina !== inb) {
      const t = (flat - a[1]) / (b[1] - a[1]);
      ring.push([a[0] + t * (b[0] - a[0]), flat]);
    }
  }
  return ring.map(([y, z]) => [y * scale, T + (z - T) * scale]);
}

function teardrop(L) {
  const T = L.plate, r = L.rb;
  if (L.boreRoof === 'flat') return [[r, T + r], [-r, T + r], ...arc(0, T, r, Math.PI, 2 * Math.PI, 30)];
  return [[0, T + r * Math.SQRT2], ...arc(0, T, r, 0.75 * Math.PI, 2.25 * Math.PI, 30)];
}

// Ordered body operations of one joint in its own frame: x along the axis,
// y into leaf B, z up from the outer face. A kit applies stage k of every
// joint on a panel before stage k + 1, so one joint never cuts away what
// another has added. Leaf A has two stages and leaf B five.
export function jointStages(side, options = {}) {
  const L = sprungCheekLayout(options), T = L.plate;
  if (side === 'A') {
    const R = L.hubRadius;
    const hub = prism([[-R - 0.5, 0], [R, 0], ...arc(0, T, R, 0, Math.PI, 24), [-R - 0.5, T]], 'x',
      -L.hubLength / 2, L.hubLength / 2);
    const ring = pinRing(L), tip = pinRing(L, (L.pinRadius - L.pinChamfer) / L.pinRadius);
    const x0 = L.hubLength / 2;
    const pin = loftX([{ x: x0 - 0.4, ring }, { x: L.pinTip - L.pinChamfer, ring }, { x: L.pinTip, ring: tip }]);
    return [
      ['subtract', bothSides(box([L.hubLength / 2, -L.pocketA, -1], [L.xOuter + 0.2, 1, T + 1]))],
      ['union', unionAll([hub, bothSides(pin)])],
    ];
  }
  const xc = L.xCheek, w = L.legWidth, c = L.cheekWidth;
  const pocket = box([-L.xFork, -1, -1], [L.xFork, L.hubRadius + L.sweep, T + 1]);
  const slots = bothSides(unionAll([
    stadiumSlot(xc - L.printGap, xc, -5, L.legEnd, false),
    stadiumSlot(xc + w, xc + c - w, L.blockDepth, L.legEnd, true),
    stadiumSlot(xc + c, xc + c + L.travel, -5, L.legEnd, false),
  ]));
  const fork = prism(forkProfile(L), 'x', L.xFork, L.xFork + L.forkThickness);
  const g = L.tongueGap, xr = L.xFork + L.forkThickness;
  const roofed = box([xr - L.tongueReach - L.tongueTip, L.tongueFrom - g, -1], [xr + 0.05, L.tongueTo + g, L.tongueHeight + L.tongueLift]);
  const tongue = box([xr - L.tongueReach, L.tongueFrom, 0], [xc + 0.3, L.tongueTo, L.tongueHeight]);
  // Clear the pin path through the forks and the blind bores of the cheeks.
  const passage = prism([[L.rb, 9], [-L.rb, 9], ...arc(0, T, L.rb, Math.PI, 2 * Math.PI, 30)], 'x',
    L.xFork - 0.05, L.xFork + L.forkThickness + 0.05);
  const bore = prism(teardrop(L), 'x', xc - 0.3, xc + L.engagement + L.boreMargin);
  return [
    ['subtract', pocket.union(slots)],
    ['union', bothSides(fork).union(bothSides(cheek(L)))],
    ['subtract', bothSides(roofed)],
    ['union', bothSides(tongue)],
    ['subtract', bothSides(passage).union(bothSides(bore))],
  ];
}

export function applyStages(body, stages) {
  for (const [op, solid] of stages) body = body[op](solid);
  return body;
}

// Plate regions each joint cuts, in its own frame, and the box above the
// inner face that its knuckles sweep when leaf A turns from 0 to 180 degrees.
export function jointFootprint(options = {}) {
  const L = sprungCheekLayout(options);
  return {
    A: { half: L.xOuter + 0.2, depth: L.pocketA },
    B: { half: L.xOuter, depth: L.legEnd },
    envelope: [[-L.xOuter, -L.hubRadius - 0.6, L.plate], [L.xOuter, L.hubRadius + 0.6, L.cheekTop]],
    // Room for a hub and its pins on a panel that is not its partner.
    ghost: { half: L.pinTip + 0.3, depth: L.hubRadius + L.sweep },
  };
}

// The cut a leaf needs on a panel that faces it in place of its partner.
export function ghostCut(kind, options = {}) {
  const L = sprungCheekLayout(options), T = L.plate;
  if (kind === 'hub') return box([-L.pinTip - 0.3, -1, -1], [L.pinTip + 0.3, L.hubRadius + L.sweep, T + 1]);
  return jointStages('A', options)[0][1];
}

export function leafA(options = {}, marks = 0) {
  const L = sprungCheekLayout(options), T = L.plate, half = L.width / 2;
  const plate = box([-half, -L.leafA, 0], [half, -L.setback, T]).subtract(...notches(L, marks, -L.leafA));
  return applyStages(plate, jointStages('A', options));
}

// Count marks: notches 1 mm deep in the back edge of either leaf.
function notches(L, count, y) {
  return Array.from({ length: count }, (_, i) => {
    const x = -L.width / 2 + 2.5 + 2.2 * i;
    return box([x - 0.6, y - 1, -1], [x + 0.6, y + 1, L.plate + 1]);
  });
}

function forkProfile(L) {
  const T = L.plate, r = L.rb, Y = L.forkHalf, top = L.forkTop, k = 0.4, lead = 0.3;
  return [[-Y, 0], [1.5, 0], [1.5, T], [Y, T], [Y, top - k], [Y - k, top], [r + lead, top], [r, top - lead],
    ...arc(0, T, r, 0, -Math.PI, 30), [-r, top - lead], [-r - lead, top], [-Y + k, top], [-Y, top - k]];
}

function cheek(L) {
  const T = L.plate, Y = L.cheekHalf, top = L.cheekTop, k = L.cheekCorner, x0 = L.xCheek;
  const across = prism([[-Y, 0], [1.5, 0], [1.5, T], [Y, T], [Y, top - k], [Y - k, top], [-Y + k, top], [-Y, top - k]],
    'x', x0, x0 + L.cheekWidth);
  // The face recedes at 45 degrees near the top: the lead-in for the pin tip.
  // Profile points are (z, x) for an extrusion along y.
  const lead = prism([[0, x0 - 0.1], [0, x0 + L.cheekWidth + 0.1], [top + 0.5, x0 + L.cheekWidth + 0.1],
    [top + 0.5, x0 + L.lead + 0.5], [top - L.lead, x0], [top - L.lead - 0.1, x0 - 0.1]], 'y', -Y - 1, 2.5);
  return across.intersect(lead);
}

export function leafB(options = {}, marks = 0) {
  const L = sprungCheekLayout(options), T = L.plate, half = L.width / 2;
  const plate = box([-half, L.setback, 0], [half, L.leafB, T]).subtract(...notches(L, marks, L.leafB));
  return applyStages(plate, jointStages('B', options));
}

// Turn leaf A about the fold axis by theta (0 flat, 180 face to face) and
// then move it by an offset in the frame of leaf B.
export function poseA(solid, options, theta, offset = [0, 0, 0]) {
  const T = sprungCheekLayout(options).plate, a = theta * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return solid.map(([x, y, z]) => {
    const v = z - T;
    return [x + offset[0], y * c + v * s + offset[1], T - y * s + v * c + offset[2]];
  });
}

// The moving cheek block with its tongue, cut out of leaf B for checks.
export function cheekParts(options = {}) {
  const L = sprungCheekLayout(options), B = leafB(options), xr = L.xFork + L.forkThickness;
  const tongue = B.intersect(box([xr - L.tongueReach - 0.01, L.tongueFrom - 0.01, -1], [L.xCheek + 0.01, L.tongueTo + 0.01, L.tongueHeight + 0.01]));
  const block = B.intersect(box([L.xCheek, -L.cheekHalf - 1, -1], [L.xCheek + L.cheekWidth, L.blockDepth, 9])).union(tongue);
  return { block, tongue, fixed: B.subtract(block), layout: L };
}

// Coupon variants side by side: leaf A in front, leaf B behind it. Each leaf
// carries as many notches in its back edge as its variant number. A variant
// is an engagement in mm or { label, options }.
export const COUPON_ENGAGEMENTS = Object.freeze([0.5, 0.65, 0.8]);
// The tested middle pair beside the compact joint, for creases and for seams.
export const COMPACT_COUPON = Object.freeze([
  { label: 'standard', options: {} },
  { label: 'compact', options: COMPACT_JOINT },
  { label: 'compact seam', options: { ...COMPACT_JOINT, stopMargin: 0.4 } },
]);

export function sprungCheekCoupon(variants = COUPON_ENGAGEMENTS, options = {}, center = [90, 90]) {
  const parts = [];
  const pitch = (options.width ?? SPRUNG_CHEEK_DEFAULTS.width) + 6;
  variants.map((v) => typeof v === 'number' ? { label: `e${v.toFixed(2)}`, options: { engagement: v } } : v)
    .forEach(({ label: name, options: own }, i) => {
      const o = { ...options, ...own }, L = sprungCheekLayout(o);
      const x = (i - (variants.length - 1) / 2) * pitch;
      const label = `${i + 1} ${name}`;
      parts.push({ name: `A${label}`, solid: leafA(o, i + 1), offset: [x, 0, 0], engagement: L.engagement, options: o });
      parts.push({ name: `B${label}`, solid: leafB(o, i + 1), offset: [x, L.hubRadius + 5 + L.forkHalf, 0], engagement: L.engagement, options: o });
    });
  for (const part of parts) part.tris = toTriangles(part.solid);
  // Centre the whole set on the bed.
  const all = parts.flatMap(({ tris, offset }) => tris.flat().map((p) => [p[0] + offset[0], p[1] + offset[1]]));
  const mid = [0, 1].map((k) => {
    const [lo, hi] = all.reduce(([l, h], p) => [Math.min(l, p[k]), Math.max(h, p[k])], [Infinity, -Infinity]);
    return (lo + hi) / 2;
  });
  for (const part of parts) {
    const d = [part.offset[0] - mid[0] + center[0], part.offset[1] - mid[1] + center[1], 0];
    part.shift = d;
    part.placed = part.tris.map((t) => t.map((p) => [p[0] + d[0], p[1] + d[1], p[2]]));
  }
  return parts;
}

export { Solid };
