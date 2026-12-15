import test from 'node:test';
import assert from 'node:assert/strict';
import { box, manifoldReport, toTriangles } from '../web/csg.js';
import { binarySTL } from '../web/fabrication.js';
import { convexHull } from '../web/print-bed.js';
import { smallestGap } from './polygon-gap.mjs';
import {
  RPIN_COMPACT_OVERRIDES, RPIN_DEFAULTS, coneHingeStages, createRPinCoupon,
  poseWaistPins, rpinJointOptions, seamStages, snapFootprint, waistPinSolid, waistStages,
} from '../web/rpin-hinge.js';
import { createHalfSheetKit, foldedHalfSheetAssembly, halfSheetPlacementSVG } from '../web/halfsheet-kit.js';

const applyStages = (body, stages) => {
  for (const [op, solid] of stages) body = body[op](solid);
  return body;
};

const apart = ([alo, ahi], [blo, bhi]) =>
  [0, 1, 2].some((k) => ahi[k] < blo[k] - 1e-4 || bhi[k] < alo[k] - 1e-4);

test('45-degree cone hinge turns 0..135 deg smoothly without clash and locks against pull-out', () => {
  const L = RPIN_DEFAULTS;
  const A = applyStages(box([-10, -12, 0], [10, -L.setback, L.plate]), coneHingeStages('A'));
  const B = applyStages(box([-10, L.setback, 0], [10, 12, L.plate]), coneHingeStages('B'));
  const rotA = (deg, off = [0, 0, 0]) => {
    const r = (deg * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r), T = L.plate;
    return A.map(([x, y, z]) => {
      const v = z - T;
      return [x + off[0], y * c + v * s + off[1], T - y * s + v * c + off[2]];
    });
  };
  for (const deg of [0, 30, 60, 90, 120, 135]) {
    assert.ok(rotA(deg).intersect(B).volume() < 1e-6, `Cone clash at ${deg} deg`);
  }
  assert.ok(rotA(0, [0, 0, 0.55]).intersect(B).volume() > 1e-4, 'Cone locks against Z pull-out');
  assert.ok(rotA(0, [0, -0.55, 0]).intersect(B).volume() > 1e-4, 'Cone locks against Y pull-out');
  assert.ok(rotA(0, [0.55, 0, 0]).intersect(B).volume() > 1e-4, 'Cone locks against axial shift');
});

test('perimeter built-in XY-spring coaxial snap fits 0..135 deg, enters cleanly, and retains omnidirectionally', () => {
  const L = RPIN_DEFAULTS;
  const Odd = applyStages(box([-10, -12, 0], [10, -L.setback, L.plate]), seamStages('odd'));
  const Even = applyStages(box([-10, L.setback, 0], [10, 12, L.plate]), seamStages('even'));
  const rotEven = (deg, off = [0, 0, 0]) => {
    const r = (deg * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r), T = L.plate;
    return Even.map(([x, y, z]) => {
      const v = z - T;
      return [x + off[0], y * c - v * s + off[1], T + y * s + v * c + off[2]];
    });
  };
  for (const deg of [0, 54.1, 90, 102, 120, 131.8, 135]) {
    assert.ok(Odd.intersect(rotEven(deg)).volume() < 1e-6, `Coaxial snap clash at ${deg} deg`);
  }
  // Rigid body (excluding flexing spring cheeks) clears flat Z-down AND 90-deg radial entry
  const fp = snapFootprint('seam', 'odd', L);
  const rigidMask = box([-12, -13, -1], [12, 2, 6]).subtract(box([-(fp.halfSpan - L.seamSlotWidth + 0.05), -fp.depth, -0.1], [fp.halfSpan - L.seamSlotWidth + 0.05, 2.5, 5]));
  const rigidOdd = Odd.intersect(rigidMask);
  for (const d of [2.0, 1.0, 0.4, 0.0]) {
    assert.ok(rigidOdd.intersect(rotEven(90, [0, d, 0])).volume() < 1e-6, `90-deg radial approach dy=${d}`);
    assert.ok(rigidOdd.intersect(rotEven(0, [0, 0, d])).volume() < 1e-6, `Flat Z approach dz=${d}`);
  }
  // Seated detent resists +Y, +Z, and -Z separation
  assert.ok(Odd.intersect(rotEven(90, [0, 0.45, 0])).volume() > 1e-3, 'Snap resists radial separation (+Y)');
  assert.ok(Odd.intersect(rotEven(90, [0, 0, 0.45])).volume() > 1e-3, 'Snap resists radial separation (+Z)');
  assert.ok(Odd.intersect(rotEven(90, [0, 0, -0.45])).volume() > 1e-3, 'Snap resists radial separation (-Z)');
});

test('symmetric 6-knuckle insertable twin-pin waist drops in sequentially, turns 0..135 deg, and locks via tip barb', () => {
  const L = RPIN_DEFAULTS;
  const WA = applyStages(box([-30, -12, 0], [30, -L.setback, L.plate]), waistStages('A', { ...L, waistMode: '6k' }));
  const WB = applyStages(box([-30, L.setback, 0], [30, 12, L.plate]), waistStages('B', { ...L, waistMode: '6k' }));
  const pin = waistPinSolid(L);
  const pinNoBarb = waistPinSolid({ ...L, waistPinBarb: 0 });
  for (const [name, s] of [['WA', WA], ['WB', WB], ['waist-pin', pin]]) {
    const r = manifoldReport(toTriangles(s));
    assert.equal(r.open + r.inconsistent, 0, `${name} manifold`);
  }
  const [p1, p2] = poseWaistPins(pin, L);
  const [p1Rigid, p2Rigid] = poseWaistPins(pinNoBarb, L);
  const rotB = (deg) => {
    const r = (deg * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r), T = L.plate;
    return WB.map(([x, y, z]) => [x, y * c - (z - T) * s, T + y * s + (z - T) * c]);
  };
  for (const deg of [0, 54.1, 90, 120, 135]) {
    const rB = rotB(deg);
    assert.ok(WA.intersect(rB).volume() < 1e-6, `Waist hinge clash at ${deg} deg`);
    assert.ok(p1Rigid.intersect(WA).volume() < 1e-6 && p1Rigid.intersect(rB).volume() < 1e-6, `Pin 1 clash at ${deg} deg`);
    assert.ok(p2Rigid.intersect(WA).volume() < 1e-6 && p2Rigid.intersect(rB).volume() < 1e-6, `Pin 2 clash at ${deg} deg`);
  }
  // Pin 2 drops straight vertically into remaining bay [-6.80, +9.30] AFTER Pin 1 is already seated!
  for (const dz of [4.0, 2.0, 0.5, 0.0]) {
    const p2Drop = p2.translate([-13.10, 0, dz]);
    assert.ok(p2Drop.intersect(p1).volume() < 1e-6, `Sequential drop Pin 2 vs Pin 1 at dz=${dz}`);
    assert.ok(p2Drop.intersect(WA).volume() < 1e-6 && p2Drop.intersect(WB).volume() < 1e-6, `Sequential drop Pin 2 vs panels at dz=${dz}`);
  }
  // Split-tip barb locks each pin against backing out toward the center bay
  assert.ok(p1.translate([0.80, 0, 0]).intersect(WA).volume() > 1e-3, 'Pin 1 tip barb resists backing out');
  assert.ok(p2.translate([-0.80, 0, 0]).intersect(WB).volume() > 1e-3, 'Pin 2 tip barb resists backing out');
});

test('coupon exports 8 closed bed-resting manifold meshes (incl. waist pin) and folds cleanly to 90-deg apex', async () => {
  const coupon = createRPinCoupon();
  assert.equal(coupon.length, 8);
  assert.ok(coupon.some((c) => c.name === 'coupon-waist-pin'));
  for (const item of coupon) {
    const r = manifoldReport(item.tris);
    assert.equal(r.open + r.inconsistent, 0, `${item.name} manifold`);
    assert.doesNotThrow(() => binarySTL(item.tris, item.name));
    const zs = item.tris.flat().map((p) => p[2]);
    assert.equal(Math.min(...zs), 0, `${item.name} sits on bed z=0`);
    assert.ok(item.tris.some((t) => t.every((p) => p[2] === 0)), `${item.name} has flat bed face`);
  }
  const L = RPIN_DEFAULTS, W = 24, T = L.plate;
  const center = coupon.find((c) => c.name === 'coupon-center').solid;
  const left = coupon.find((c) => c.name === 'coupon-left').solid;
  const right = coupon.find((c) => c.name === 'coupon-right').solid;
  const cBox = center.bounds;
  const y0 = cBox[0][1];
  const cEdgeXs = center.polygons.flatMap((p) => p.vertices)
    .filter(([, y, z]) => Math.abs(y - y0) < 1e-4 && Math.abs(z) < 1e-4)
    .map(([x]) => x);
  const x0 = Math.min(...cEdgeXs) - L.setback;
  const xW = x0 + W;
  const foldAroundX = (solid, xPivot, deg) => {
    const r = (deg * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r);
    return solid.map(([x, y, z]) => {
      const dx = x - xPivot, dz = z - T;
      return [xPivot + dx * c + dz * s, y, T - dx * s + dz * c];
    });
  };
  const leftFolded = foldAroundX(left, x0, 135);
  const rightFolded = foldAroundX(right, xW, -135);
  assert.ok(leftFolded.intersect(center).volume() < 1e-6, 'Coupon left-center 135 deg');
  assert.ok(rightFolded.intersect(center).volume() < 1e-6, 'Coupon right-center 135 deg');
  assert.ok(leftFolded.intersect(rightFolded).volume() < 1e-6, 'Coupon apex 90 deg seam');
});

const kit = createHalfSheetKit({ patterns: ['C0', 'T1', 'P1m', 'O0m'], edgeMm: 75.0 });

test('halfsheet kit produces 25 closed panels + 4 flat waist pins (0 R-pins) within P2S bed', () => {
  assert.equal(kit.panels.length, 25);
  assert.equal(kit.placedCones.length >= 28, true);
  assert.equal(kit.waistJoints.length, 1);
  assert.equal(kit.waistJoint.waistMode, '6k');
  assert.equal(kit.seamStations.length, 14);
  assert.equal(kit.waistPins.length, 4);
  assert.equal(kit.rPins.length, 0);

  for (const p of [...kit.panels, ...kit.waistPins]) {
    const tris = p.placed ?? p.tris;
    const label = p.name ?? `panel-${p.number}`;
    const r = manifoldReport(tris);
    assert.equal(r.open + r.inconsistent, 0, `${label} manifold`);
    assert.doesNotThrow(() => binarySTL(tris, label));
    let minZ = Infinity;
    for (const tri of tris) for (const [x, y, z] of tri) {
      if (z < minZ) minZ = z;
      assert.ok(x >= 7.0 && x <= 249.0, `${label} x=${x} inside bed rim`);
      assert.ok(y >= 5.5 && y <= 250.5, `${label} y=${y} inside bed rim`);
      assert.ok(!(x >= 150 && x <= 219 && y >= 232), `${label} (${x},${y}) clears P2S wipe zone`);
    }
    assert.equal(minZ, 0, `${label} sits on z=0`);
  }

  const upperHull = convexHull(kit.panels.filter((p) => p.half === 'upper').flatMap((p) => p.placed.flat()));
  const lowerHull = convexHull(kit.panels.filter((p) => p.half === 'lower').flatMap((p) => p.placed.flat()));
  assert.ok(smallestGap([upperHull, lowerHull]) >= 6.0, 'Upper and lower halfsheets keep >= 6 mm gap');

  const svg = halfSheetPlacementSVG(kit, 'ja');
  assert.ok(svg.includes('<svg') && svg.includes('C0') && svg.includes('O0m'));
});

test('all four folded shapes (C0, T1, P1m, O0m) close with zero panel 3D interference', () => {
  for (const t of kit.targets) {
    const asm = foldedHalfSheetAssembly(kit, t.id);
    const solids = kit.panels.map((p) => {
      const f = asm.frameOf.get(p);
      return p.solid.map(([x, y, z]) => f([x, y], z - kit.L.plate));
    });
    const bbs = solids.map((s) => s.bounds);
    for (let i = 0; i < solids.length; i++) {
      for (let j = i + 1; j < solids.length; j++) {
        if (apart(bbs[i], bbs[j])) continue;
        assert.ok(solids[i].intersect(solids[j]).volume() < 1e-5, `${t.id}: P${kit.panels[i].number} vs P${kit.panels[j].number}`);
      }
    }
  }
});

test('compact 66mm 1-plate kit (with symmetric waist & mouse-ears) folds cleanly with >= 17 mm bed margins', () => {
  const Lc = rpinJointOptions('compact');
  const A = applyStages(box([-10, -12, 0], [10, -Lc.setback, Lc.plate]), coneHingeStages('A', Lc));
  const B = applyStages(box([-10, Lc.setback, 0], [10, 12, Lc.plate]), coneHingeStages('B', Lc));
  const rotA = (deg) => {
    const r = (deg * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r), T = Lc.plate;
    return A.map(([x, y, z]) => [x, y * c + (z - T) * s, T - y * s + (z - T) * c]);
  };
  for (const deg of [0, 45, 90, 135]) assert.ok(rotA(deg).intersect(B).volume() < 1e-6, `compact cone @ ${deg} deg`);
  assert.ok(A.intersect(B.translate([0, 0, 0.55])).volume() > 1e-3, 'compact cone locks Z');

  const compactKit = createHalfSheetKit({
    patterns: ['C0', 'T1', 'P1m', 'O0m'], edgeMm: 66,
    plateLayout: 'single', coneProfile: 'compact', mouseEars: true,
  });
  assert.equal(compactKit.plates.length, 1);
  assert.equal(compactKit.useWaist, true);
  assert.equal(compactKit.waistJoints.length, 1);
  assert.equal(compactKit.waistPins.length, 4);
  for (const p of [...compactKit.panels, ...compactKit.waistPins]) {
    const tris = p.placed ?? p.tris;
    const r = manifoldReport(tris);
    assert.equal(r.open + r.inconsistent, 0, `compact ${p.name} manifold`);
    for (const tri of tris) for (const [x, y] of tri) {
      assert.ok(x >= 17 && x <= 239 && y >= 17 && y <= 239, `compact margin (${x.toFixed(1)}, ${y.toFixed(1)})`);
      assert.ok(!(x >= 150 && x <= 219 && y >= 232), 'compact clears wipe zone');
    }
  }
  for (const t of compactKit.targets) {
    const asm = foldedHalfSheetAssembly(compactKit, t.id);
    const solids = compactKit.panels.map((p) => p.solid.map(([x, y, z]) => asm.frameOf.get(p)([x, y], z - compactKit.L.plate)));
    const bbs = solids.map((s) => s.bounds);
    for (let i = 0; i < solids.length; i++) for (let j = i + 1; j < solids.length; j++) {
      if (!apart(bbs[i], bbs[j])) assert.ok(solids[i].intersect(solids[j]).volume() < 1e-5, `compact ${t.id}: P${i} vs P${j}`);
    }
  }
});

test('two-plate centered 75mm kit keeps >= 18 mm margins on Plate 1 and >= 50 mm on Plate 2', () => {
  const twoPlateKit = createHalfSheetKit({
    patterns: ['C0', 'T1', 'P1m', 'O0m'], edgeMm: 75,
    plateLayout: 'two-plate', coneProfile: 'standard', mouseEars: true,
  });
  assert.equal(twoPlateKit.plates.length, 2);
  const [p1, p2] = twoPlateKit.plates;
  assert.equal(p1.panels.length, 18);
  assert.equal(p1.waistPins.length, 0);
  assert.equal(p2.panels.length, 7);
  assert.equal(p2.waistPins.length, 4);
  for (const p of p1.panels) {
    assert.equal(manifoldReport(p.placed).open + manifoldReport(p.placed).inconsistent, 0);
    for (const tri of p.placed) for (const [x, y] of tri) {
      assert.ok(x >= 18 && x <= 238 && y >= 18 && y <= 238, `plate1 margin (${x.toFixed(1)}, ${y.toFixed(1)})`);
      assert.ok(!(x >= 150 && x <= 219 && y >= 232), 'plate1 clears wipe zone');
    }
  }
  for (const p of [...p2.panels, ...p2.waistPins]) {
    const tris = p.placed ?? p.tris;
    assert.equal(manifoldReport(tris).open + manifoldReport(tris).inconsistent, 0);
    for (const tri of tris) for (const [x, y] of tri) {
      assert.ok(x >= 50 && x <= 206 && y >= 50 && y <= 206, `plate2 margin (${x.toFixed(1)}, ${y.toFixed(1)})`);
    }
  }
  assert.ok(RPIN_COMPACT_OVERRIDES.coneLen < RPIN_DEFAULTS.coneLen);
});
