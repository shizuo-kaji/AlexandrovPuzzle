// Print-in-place 45-degree cone internal hinges + zero-pin coaxial XY-spring
// perimeter seam snaps + high-strength symmetric insertable twin-pin waist hinge.
//
// Coordinates in joint frame:
//   x: along crease/seam axis
//   y: into leaf B / even panel (y > 0) from leaf A / odd panel (y < 0)
//   z: up from the outer bed face (z = 0 outer, z = plate inner = fold axis)
import { arc, box, loftX, prism, toTriangles, unionAll } from './csg.js';

export const RPIN_DEFAULTS = Object.freeze({
  plate: 2.00,
  setback: 0.15,
  barrelRadius: 2.20,
  rootDepth: 2.85,
  pocketDepth: 2.42,

  // 45-degree cone internal hinge (3-knuckle A1 - B - A2) with loose effortless clearance
  coneA1: [-4.45, -2.15],
  coneB: [-1.89, 1.89],
  coneA2: [2.15, 4.45],
  coneBaseR: 1.22,
  coneTipR: 0.26,
  coneLen: 0.96,
  coneGapXY: 0.32, // horizontal clearance at bed pose (0.226 mm normal to 45-deg slope)
  coneGapZ: 0.36,  // vertical Z clearance at bed pose (0.255 mm normal to 45-deg slope)
  coneCam: 0.00,   // pure axisymmetric cone (zero cam drag)
  coneSegments: 24,

  // Symmetric center-bay insertable twin-pin waist hinge (strong double-shear barrel banks)
  waistBarrelR: 2.20,
  waistRootDepth: 2.85,
  waistPocketDepth: 2.45,
  waistBayDepth: 2.90,
  waistBoreR: 1.25,
  waistPinWidth: 2.10,
  waistPinThick: 1.96,
  waistPinChamfer: 0.48,
  waistPinBarb: 0.22,
  waistPinHeadW: 3.20,
  waistPinHeadH: 2.75,

  // Perimeter built-in coaxial XY-spring snap (0..135 deg omnidirectional, no external R-pin)
  seamBarrelR: 1.95,
  seamRootDepth: 2.80,
  seamPocketDepth: 2.35,
  seamHubHalf: 1.35,
  seamGapAx: 0.14,
  seamGapR: 0.16,
  seamEngagement: 0.32,
  seamTipR: 0.48,
  seamCheekWidth: 0.96,
  seamSlotWidth: 0.76,
  seamSpringDepth: 4.50,
});

// Compact hinge profile: narrower cone span (7.30 vs 8.90 mm) so 4-shape half-sheets
// fit 66 mm on one 256 mm P2S plate with wide edge margins.
export const RPIN_COMPACT_OVERRIDES = Object.freeze({
  coneA1: [-3.65, -1.75],
  coneB: [-1.49, 1.49],
  coneA2: [1.75, 3.65],
  coneLen: 0.88,
});

export function rpinJointOptions(coneProfile = 'compact', extra = {}) {
  return { ...RPIN_DEFAULTS, ...(coneProfile === 'compact' ? RPIN_COMPACT_OVERRIDES : {}), ...extra };
}

// Self-supporting barrel cross section in (y, z) around fold axis (0, T).
function barrelSection(R, T, rootDepth) {
  const yBed = -(R * Math.SQRT2 - T);
  return [
    [yBed, 0],
    [rootDepth, 0],
    [rootDepth, T],
    ...arc(0, T, R, 0.25 * Math.PI, 1.25 * Math.PI, 20),
  ];
}

function barrelSolid(x0, x1, side, L = RPIN_DEFAULTS, R = L.barrelRadius, rootD = L.rootDepth) {
  const s = prism(barrelSection(R, L.plate, rootD), 'x', x0, x1);
  return side === 'A' ? s.map(([x, y, z]) => [x, -y, z], true) : s;
}

function pocketSolid(x0, x1, side, L = RPIN_DEFAULTS, depth = L.pocketDepth) {
  const b = box([x0, -0.5, -0.5], [x1, depth, L.plate + 0.5]);
  return side === 'A' ? b.map(([x, y, z]) => [x, -y, z], true) : b;
}

function ellipseRing(ry, rz, T, n) {
  return Array.from({ length: n }, (_, i) => {
    const a = (2 * Math.PI * i) / n;
    return [ry * Math.cos(a), T + rz * Math.sin(a)];
  });
}

function circleRing(r, T, n = 24) {
  return ellipseRing(r, r, T, n);
}

// Self-supporting 45-deg bottom-keel ring centered at (0, T) of radius r for XY-spring frustum heads.
function keelRingAt(r, T) {
  const zBot = Math.max(0, T - r * Math.SQRT2);
  const yFlat = Math.max(0.03, r * Math.SQRT2 - T);
  const topArc = arc(0, T, r, -0.25 * Math.PI, 1.25 * Math.PI, 18);
  return [
    [0, zBot],
    [yFlat, zBot + (zBot > 0 ? 0.03 : 0)],
    ...topArc,
    [-yFlat, zBot + (zBot > 0 ? 0.03 : 0)],
  ];
}

// ------------------------------------------------------------------
// 1. Print-in-place 45-degree Cone Internal Hinge (A1 - B - A2)
// ------------------------------------------------------------------
export function coneHingeStages(side, options = {}) {
  const L = { ...RPIN_DEFAULTS, ...options };
  const T = L.plate;
  const cam = L.coneCam ?? 0;
  const rTip = Math.max(0.24, L.coneBaseR - L.coneLen);
  if (side === 'A') {
    const [a10, a11] = L.coneA1;
    const [a20, a21] = L.coneA2;
    const pocket = pocketSolid(L.coneB[0] - 0.18, L.coneB[1] + 0.18, 'A', L);
    const b1 = barrelSolid(a10, a11, 'A', L);
    const b2 = barrelSolid(a20, a21, 'A', L);
    const baseRing = ellipseRing(L.coneBaseR + cam, L.coneBaseR - cam, T, L.coneSegments);
    const tipRing = ellipseRing(rTip + cam, Math.max(0.18, rTip - cam), T, L.coneSegments);
    const coneLeft = loftX([
      { x: a11 - 0.25, ring: baseRing },
      { x: a11, ring: baseRing },
      { x: a11 + L.coneLen, ring: tipRing },
    ]);
    const coneRight = loftX([
      { x: a20 - L.coneLen, ring: tipRing },
      { x: a20, ring: baseRing },
      { x: a20 + 0.25, ring: baseRing },
    ]);
    return [
      ['subtract', pocket],
      ['union', unionAll([b1, b2, coneLeft, coneRight])],
    ];
  }
  // side === 'B'
  const [b0, b1] = L.coneB;
  const pLeft = pocketSolid(L.coneA1[0] - 0.18, b0, 'B', L);
  const pRight = pocketSolid(b1, L.coneA2[1] + 0.18, 'B', L);
  const centerBarrel = barrelSolid(b0, b1, 'B', L);
  const gapXY = L.coneGapXY ?? 0.32;
  const gapZ = L.coneGapZ ?? 0.36;
  const rAtMouth = L.coneBaseR - (b0 - L.coneA1[1]) + 0.05;
  const ryOpen = rAtMouth + cam + gapXY;
  const rzOpen = rAtMouth - cam + gapZ;
  const xDeepLeft = L.coneA1[1] + L.coneLen + 0.35;
  const xDeepRight = L.coneA2[0] - L.coneLen - 0.35;
  const dxLeft = xDeepLeft - (b0 - 0.05);
  const dxRight = (b1 + 0.05) - xDeepRight;
  const sockLeft = loftX([
    { x: b0 - 0.08, ring: ellipseRing(ryOpen + 0.03, rzOpen + 0.03, T, L.coneSegments) },
    { x: xDeepLeft, ring: ellipseRing(Math.max(0.24, ryOpen - dxLeft), Math.max(0.24, rzOpen - dxLeft), T, L.coneSegments) },
  ]);
  const sockRight = loftX([
    { x: xDeepRight, ring: ellipseRing(Math.max(0.24, ryOpen - dxRight), Math.max(0.24, rzOpen - dxRight), T, L.coneSegments) },
    { x: b1 + 0.08, ring: ellipseRing(ryOpen + 0.03, rzOpen + 0.03, T, L.coneSegments) },
  ]);
  return [
    ['subtract', unionAll([pLeft, pRight])],
    ['union', centerBarrel],
    ['subtract', unionAll([sockLeft, sockRight])],
  ];
}

// ------------------------------------------------------------------
// 2. Built-in Coaxial XY-Spring Perimeter Snap (no external R-pin)
// ------------------------------------------------------------------
function seamSpec(L) {
  return {
    R: L.seamBarrelR,
    rootDepth: L.seamRootDepth,
    pocketDepth: L.seamPocketDepth,
    hHalf: L.seamHubHalf,
    gapAx: L.seamGapAx,
    gapR: L.seamGapR,
    eng: L.seamEngagement,
    rTip: L.seamTipR,
    cheekW: L.seamCheekWidth,
    slotW: L.seamSlotWidth,
    springDepth: L.seamSpringDepth,
  };
}

export function snapFootprint(kind, role, options = {}) {
  const L = { ...RPIN_DEFAULTS, ...options };
  const s = seamSpec(L);
  const isSpring = role === 'odd' || role === 'spring';
  const springEnd = s.hHalf + s.gapAx + s.cheekW + s.slotW;
  return isSpring
    ? { halfSpan: springEnd, depth: s.springDepth, hubHalf: s.hHalf }
    : { halfSpan: springEnd + 0.15, depth: Math.max(s.rootDepth, s.pocketDepth), hubHalf: s.hHalf, pocketDepth: s.pocketDepth, rootDepth: s.rootDepth };
}

function mirrorY(stages, flip) {
  if (!flip) return stages;
  return stages.map(([op, solid]) => [op, solid.map(([x, y, z]) => [x, -y, z], true)]);
}

// Build stages assuming: 'spring' owns y < 0 (side A) and 'hub' owns y > 0 (side B).
function coaxialSnapStages(snapRole, ownerSide, spec, L) {
  const T = L.plate;
  const { R, rootDepth, pocketDepth, hHalf, gapAx, gapR, eng, rTip, cheekW, slotW, springDepth } = spec;
  const xRidge = hHalf + gapAx;
  const xOuter = xRidge + cheekW;
  const xSlotEnd = xOuter + slotW;
  const coneReach = xRidge + eng;

  if (snapRole === 'hub') {
    const pocketOut = xSlotEnd + 0.15;
    const pockets = unionAll([
      box([-pocketOut, -0.5, -0.5], [-hHalf, pocketDepth, T + 0.5]),
      box([hHalf, -0.5, -0.5], [pocketOut, pocketDepth, T + 0.5]),
    ]);
    const rBase = rTip + (coneReach - hHalf);
    const barrel = prism(barrelSection(R, T, rootDepth), 'x', -hHalf, hHalf);
    const coneL = loftX([
      { x: -coneReach, ring: circleRing(rTip, T, 24) },
      { x: -hHalf, ring: circleRing(rBase, T, 24) },
      { x: -hHalf + 0.25, ring: circleRing(rBase, T, 24) },
    ]);
    const coneR = loftX([
      { x: hHalf - 0.25, ring: circleRing(rBase, T, 24) },
      { x: hHalf, ring: circleRing(rBase, T, 24) },
      { x: coneReach, ring: circleRing(rTip, T, 24) },
    ]);
    const stages = [
      ['subtract', pockets],
      ['union', unionAll([barrel, coneL, coneR])],
    ];
    return mirrorY(stages, ownerSide === 'A');
  }

  // snapRole === 'spring' (canonical side A: y < 0)
  const rMaleAtRidge = rTip + (coneReach - xRidge);
  const rRidge = rMaleAtRidge + gapR;
  const rOuter = Math.min(R, rRidge + cheekW * 0.92);
  const cuts = unionAll([
    box([-xRidge, -pocketDepth, -0.5], [xRidge, 0.5, T + 0.5]),
    box([-xSlotEnd, -springDepth, -0.5], [-xRidge, 0.5, T + 0.5]),
    box([xRidge, -springDepth, -0.5], [xSlotEnd, 0.5, T + 0.5]),
  ]);

  const yBack = -(springDepth + 0.35);
  const beamSec = [[yBack, 0], [-L.setback, 0], [-L.setback, T], [yBack, T]];
  const beamL = prism(beamSec, 'x', -xOuter, -xRidge);
  const beamR = prism(beamSec, 'x', xRidge, xOuter);
  const headL = loftX([
    { x: -xOuter, ring: keelRingAt(rOuter, T) },
    { x: -xRidge, ring: keelRingAt(rRidge + 0.04, T) },
  ]);
  const headR = loftX([
    { x: xRidge, ring: keelRingAt(rRidge + 0.04, T) },
    { x: xOuter, ring: keelRingAt(rOuter, T) },
  ]);

  const xDeep = coneReach + 0.12;
  const rDeep = Math.max(0.24, rRidge - (xDeep - xRidge));
  const sockL = loftX([
    { x: -xDeep, ring: circleRing(rDeep, T, 24) },
    { x: -(xRidge - 0.06), ring: circleRing(rRidge + 0.06, T, 24) },
  ]);
  const sockR = loftX([
    { x: xRidge - 0.06, ring: circleRing(rRidge + 0.06, T, 24) },
    { x: xDeep, ring: circleRing(rDeep, T, 24) },
  ]);

  const stages = [
    ['subtract', cuts],
    ['union', unionAll([beamL, beamR, headL, headR])],
    ['subtract', unionAll([sockL, sockR])],
  ];
  return mirrorY(stages, ownerSide === 'B');
}

export function seamStages(role, options = {}) {
  const L = { ...RPIN_DEFAULTS, ...options };
  const snapRole = role === 'odd' ? 'spring' : 'hub';
  const ownerSide = role === 'odd' ? 'A' : 'B';
  return coaxialSnapStages(snapRole, ownerSide, seamSpec(L), L);
}

// ------------------------------------------------------------------
// 3. Symmetric Center-Bay Insertable Twin-Pin Waist Hinge
// ------------------------------------------------------------------
function waistSpec(waistMode = '6k', L = RPIN_DEFAULTS) {
  if (waistMode === '4k') {
    return {
      waistMode: '4k',
      halfSpan: 18.80,
      depth: L.waistBayDepth,
      pinStop: 7.60,
      headLen: 1.95,
      shaftLen: 10.85,
      barbStart: 9.60,
      barbPeak: 10.07,
      slotStart: 6.75,
      barrelsA: [[-17.35, -12.70], [7.70, 12.35]],
      barrelsB: [[-12.35, -7.70], [12.70, 17.35]],
      pocketsA: [
        [-18.80, -17.47, L.waistPocketDepth],
        [-12.52, 7.55, L.waistBayDepth],
        [12.52, 18.80, L.waistPocketDepth],
      ],
      pocketsB: [
        [-18.80, -12.52, L.waistPocketDepth],
        [-7.55, 12.52, L.waistBayDepth],
        [17.47, 18.80, L.waistPocketDepth],
      ],
      bores: [[-17.80, -7.20], [7.20, 17.80]],
    };
  }
  if (waistMode === 'coupon') {
    return {
      waistMode: 'coupon',
      halfSpan: 11.50,
      depth: L.waistBayDepth,
      pinStop: -5.95,
      headLen: 2.40,
      shaftLen: 13.00,
      barbStart: 11.75,
      barbPeak: 12.22,
      slotStart: 8.80,
      barrelsA: [[-5.85, -2.20], [2.20, 5.85]],
      barrelsB: [[-1.85, 1.85]],
      pocketsA: [
        [-11.50, -6.00, L.waistBayDepth],
        [-2.02, 2.02, L.waistPocketDepth],
        [5.97, 7.45, L.waistPocketDepth],
      ],
      pocketsB: [
        [-11.50, -2.02, L.waistBayDepth],
        [2.02, 7.45, L.waistPocketDepth],
      ],
      bores: [[-6.30, 6.30]],
    };
  }
  // Default '6k': 3 left + center drop-in bay + 3 right (two opposing twin pins)
  return {
    waistMode: '6k',
    halfSpan: 22.45,
    depth: L.waistBayDepth,
    pinStop: 9.20,
    headLen: 2.40,
    shaftLen: 13.00,
    barbStart: 11.75,
    barbPeak: 12.22,
    slotStart: 8.80,
    barrelsA: [[-21.00, -17.35], [-12.95, -9.30], [13.30, 17.00]],
    barrelsB: [[-17.00, -13.30], [9.30, 12.95], [17.35, 21.00]],
    pocketsA: [
      [-22.45, -21.12, L.waistPocketDepth],
      [-17.18, -13.12, L.waistPocketDepth],
      [-9.15, 13.12, L.waistBayDepth],
      [17.18, 22.45, L.waistPocketDepth],
    ],
    pocketsB: [
      [-22.45, -17.18, L.waistPocketDepth],
      [-13.12, 9.15, L.waistBayDepth],
      [13.12, 17.18, L.waistPocketDepth],
      [21.12, 22.45, L.waistPocketDepth],
    ],
    bores: [[-21.50, -8.80], [8.80, 21.50]],
  };
}

export function waistFootprint(waistMode = '6k', options = {}) {
  const L = { ...RPIN_DEFAULTS, ...options };
  const s = waistSpec(waistMode, L);
  return { halfSpan: s.halfSpan, depth: s.depth, barrelR: L.waistBarrelR, waistMode: s.waistMode };
}

function teardropBore(r, T) {
  return [
    [0, T + r * Math.SQRT2],
    ...arc(0, T, r, 0.75 * Math.PI, 2.25 * Math.PI, 18),
  ];
}

export function waistStages(side, options = {}) {
  const L = { ...RPIN_DEFAULTS, ...options };
  const T = L.plate;
  const spec = waistSpec(options.waistMode ?? '6k', L);
  const rawPockets = side === 'A' ? spec.pocketsA : spec.pocketsB;
  const rawBarrels = side === 'A' ? spec.barrelsA : spec.barrelsB;
  const pockets = rawPockets.map(([x0, x1, depth]) => pocketSolid(x0, x1, side, L, depth));
  const barrels = rawBarrels.map(([x0, x1]) => barrelSolid(x0, x1, side, L, L.waistBarrelR, L.waistRootDepth));
  const boreSec = teardropBore(L.waistBoreR, T);
  const bores = spec.bores.map(([x0, x1]) => prism(boreSec, 'x', x0, x1));
  return [
    ['subtract', unionAll(pockets)],
    ['union', unionAll(barrels)],
    ['subtract', unionAll(bores)],
  ];
}

function octSec(w, h, c) {
  return [
    [-w / 2 + c, 0], [w / 2 - c, 0], [w / 2, c], [w / 2, h - c],
    [w / 2 - c, h], [-w / 2 + c, h], [-w / 2, h - c], [-w / 2, c],
  ];
}

// Flat-printed chamfered octagonal locking waist pin (z = 0..waistPinHeadH on bed).
// Split-tip lateral barb clicks past the outer barrel bank while the shaft stays solid across shear gaps.
export function waistPinSolid(options = {}) {
  const L = { ...RPIN_DEFAULTS, ...options };
  const spec = waistSpec(options.waistMode === '4k' ? '4k' : '6k', L);
  const w = L.waistPinWidth;
  const h = L.waistPinThick;
  const c = L.waistPinChamfer;
  const headGrip = prism(octSec(L.waistPinHeadW, L.waistPinHeadH, 0.45), 'x', -spec.headLen, -0.05);
  const shaftAndNose = loftX([
    { x: -0.20, ring: octSec(w, h, c) },
    { x: spec.barbStart, ring: octSec(w, h, c) },
    { x: spec.barbPeak, ring: octSec(w + 2 * L.waistPinBarb, h, c) },
    { x: spec.shaftLen, ring: octSec(1.50, h - 0.20, 0.35) },
  ]);
  const tipSlot = box([spec.slotStart, -0.25, -0.5], [spec.shaftLen + 0.20, 0.25, 3.5]);
  return headGrip.union(shaftAndNose).subtract(tipSlot);
}

// Transform flat bed pin(s) into the seated position(s) in the waist joint frame.
export function poseWaistPins(pinSolid, options = {}) {
  const L = { ...RPIN_DEFAULTS, ...options };
  const T = L.plate;
  const h = L.waistPinThick;
  const spec = waistSpec(options.waistMode ?? '6k', L);
  if (spec.waistMode === 'coupon') {
    return [pinSolid.map(([x, y, z]) => [spec.pinStop + x, y, z - h / 2 + T])];
  }
  const leftPin = pinSolid.map(([x, y, z]) => [-spec.pinStop - x, -y, z - h / 2 + T]);
  const rightPin = pinSolid.map(([x, y, z]) => [spec.pinStop + x, y, z - h / 2 + T]);
  return [leftPin, rightPin];
}

// ------------------------------------------------------------------
// 4. Fold-Up Coupon (Test Sample) for Bambu Lab P2S
// ------------------------------------------------------------------
// 3-panel fold-up sample (left loose 45-deg cone hinge, right insertable 3-knuckle
// waist hinge + 1 flat waist pin, outer apex zero-pin snap seam) + 2 small cone friction comparison pairs.
export function createRPinCoupon(options = {}) {
  const L = rpinJointOptions(options.coneProfile, options);
  const T = L.plate, sb = L.setback;
  const W = 24;
  const leg = W / Math.SQRT2; // 16.9706 mm (apex closes cleanly at 90 deg)
  const lenY = 26;

  let center = box([sb, 0, 0], [W - sb, lenY, T]);
  let left = box([-leg, 0, 0], [-sb, lenY, T]);
  let right = box([W + sb, 0, 0], [W + leg, lenY, T]);

  const toFrame = (solid, origin, yDir) => {
    const xDir = [yDir[1], -yDir[0]];
    return solid.map(([lx, ly, lz]) => [
      origin[0] + lx * xDir[0] + ly * yDir[0],
      origin[1] + lx * xDir[1] + ly * yDir[1],
      lz,
    ]);
  };
  const apply = (panel, frame, stages) => {
    for (const [op, s] of stages) panel = panel[op](toFrame(s, frame.o, frame.y));
    return panel;
  };

  // Left crease (x = 0, y = 13): loose 45-deg print-in-place cone hinge
  const leftCrease = { o: [0, 13], y: [1, 0] };
  left = apply(left, leftCrease, coneHingeStages('A', L));
  center = apply(center, leftCrease, coneHingeStages('B', L));

  // Right crease (x = W, y = 13): insertable 3-knuckle waist hinge (slides in coupon-waist-pin)
  const rightCrease = { o: [W, 13], y: [1, 0] };
  center = apply(center, rightCrease, waistStages('A', { ...L, waistMode: 'coupon' }));
  right = apply(right, rightCrease, waistStages('B', { ...L, waistMode: 'coupon' }));

  // Perimeter snap seam on outer edges: left (x = -leg) = odd spring, right (x = W + leg) = even hub
  const leftSeam = { o: [-leg, 13], y: [-1, 0] };
  const rightSeam = { o: [W + leg, 13], y: [-1, 0] };
  left = apply(left, leftSeam, seamStages('odd', L));
  right = apply(right, rightSeam, seamStages('even', L));

  // Cut 1, 2, 3 identification notches on back edge of left, center, right
  const markNotch = (panel, xMid, count) => {
    for (let i = 0; i < count; i++) {
      panel = panel.subtract(box([xMid - 1.5 + i * 2.2 - 0.5, -0.5, T - 0.45], [xMid - 1.5 + i * 2.2 + 0.5, 2.5, T + 0.5]));
    }
    return panel;
  };
  left = markNotch(left, -leg / 2, 1);
  center = markNotch(center, W / 2, 2);
  right = markNotch(right, W + leg / 2, 3);

  if (options.mouseEars === true || options.mouseEars === 'on') {
    const earAt = (cx, cy) => {
      const pts = Array.from({ length: 12 }, (_, i) => {
        const a = (2 * Math.PI * i) / 12;
        return [cx + 3.2 * Math.cos(a), cy + 3.2 * Math.sin(a)];
      });
      return prism(pts, 'z', 0, 0.20);
    };
    left = left.union(unionAll([earAt(-leg + 1.5, -1.8), earAt(-leg + 1.5, lenY + 1.8)]));
    right = right.union(unionAll([earAt(W + leg - 1.5, -1.8), earAt(W + leg - 1.5, lenY + 1.8)]));
  }

  // Two small friction comparison tabs bracketing the new loose 0.32/0.36 default
  const makeHingePair = (opts, count, ox, oy) => {
    let a = box([-13, -9, 0], [-sb, 9, T]);
    let b = box([sb, -9, 0], [13, 9, T]);
    a = apply(a, { o: [0, 0], y: [1, 0] }, coneHingeStages('A', opts));
    b = apply(b, { o: [0, 0], y: [1, 0] }, coneHingeStages('B', opts));
    for (let i = 0; i < count; i++) {
      const ny = -3 + i * 2.2;
      a = a.subtract(box([-13.5, ny - 0.5, T - 0.45], [-10.5, ny + 0.5, T + 0.5]));
      b = b.subtract(box([10.5, ny - 0.5, T - 0.45], [13.5, ny + 0.5, T + 0.5]));
    }
    return [a.translate([ox, oy, 0]), b.translate([ox, oy, 0])];
  };
  const [lightA, lightB] = makeHingePair({ ...L, coneGapXY: 0.38, coneGapZ: 0.42, coneCam: 0.00 }, 1, -3, 41);
  const [tightA, tightB] = makeHingePair({ ...L, coneGapXY: 0.25, coneGapZ: 0.30, coneCam: 0.00 }, 3, 27, 41);
  const couponWaistPin = waistPinSolid({ ...L, waistMode: '6k' }).translate([6, 56, 0]);

  const items = [
    { name: 'coupon-left', solid: left },
    { name: 'coupon-center', solid: center },
    { name: 'coupon-right', solid: right },
    { name: 'coupon-waist-pin', solid: couponWaistPin },
    { name: 'coupon-hinge-light-A', solid: lightA },
    { name: 'coupon-hinge-light-B', solid: lightB },
    { name: 'coupon-hinge-tight-A', solid: tightA },
    { name: 'coupon-hinge-tight-B', solid: tightB },
  ];

  // Center the coupon on [128, 128] (P2S bed center)
  const allPts = items.flatMap((it) => it.solid.polygons.flatMap((p) => p.vertices));
  const loX = Math.min(...allPts.map((p) => p[0])), hiX = Math.max(...allPts.map((p) => p[0]));
  const loY = Math.min(...allPts.map((p) => p[1])), hiY = Math.max(...allPts.map((p) => p[1]));
  const shift = [128 - (loX + hiX) / 2, 128 - (loY + hiY) / 2, 0];

  return items.map((it) => {
    const placed = it.solid.translate(shift);
    const tris = toTriangles(placed);
    return { name: it.name, solid: placed, tris };
  });
}
