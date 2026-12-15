import test from 'node:test';
import assert from 'node:assert/strict';
import { box, toTriangles, manifoldReport } from '../web/csg.js';
import { binarySTL } from '../web/fabrication.js';
import {
  COMPACT_COUPON, COMPACT_JOINT, COUPON_ENGAGEMENTS, cheekParts, leafA, leafB, poseA, sprungCheekCoupon, sprungCheekLayout,
} from '../web/sprung-cheek-hinge.js';
import { inspectSTL } from './mesh-helpers.mjs';

const right = box([0, -20, -5], [20, 30, 20]);
const touches = (a, b) => a.intersect(b).volume() > 1e-7;

test('both leaves export as closed shells standing on the bed', async () => {
  const L = sprungCheekLayout();
  for (const [solid, spherical] of [[leafA({}, 2), true], [leafB({}, 2), false]]) {
    const tris = toTriangles(solid);
    assert.deepEqual(manifoldReport(tris).open, 0);
    const { components, bounds } = await inspectSTL(binarySTL(tris, 'leaf'), { spherical });
    assert.equal(components, 1);
    assert.ok(bounds[2][1] <= L.plate + 3.0, 'Knuckles stay low on the inner side');
  }
});

test('leaf A turns from flat to face to face without touching leaf B', () => {
  for (const engagement of [COUPON_ENGAGEMENTS[0], COUPON_ENGAGEMENTS.at(-1)]) {
    const o = { engagement }, A = leafA(o), B = leafB(o);
    for (let theta = 0; theta <= 180; theta += 15) assert.ok(!touches(poseA(A, o, theta), B), `theta ${theta}`);
  }
});

test('pressing the hub in pushes only the sprung cheeks, and by the set engagement', () => {
  for (const engagement of COUPON_ENGAGEMENTS) {
    const o = { engagement }, L = sprungCheekLayout(o), A = leafA(o), B = leafB(o).intersect(right);
    let push = 0;
    for (const theta of [0, 90]) {
      for (let lift = 3.6; lift > 0.29; lift -= 0.1) {
        const contact = poseA(A, o, theta, [0, 0, lift]).intersect(B);
        if (contact.volume() < 1e-7) continue;
        const [lo, hi] = contact.bounds;
        assert.ok(lo[0] >= L.xCheek - 1e-6, 'Only the sprung cheek is in the way');
        push = Math.max(push, hi[0] - L.xCheek);
      }
      assert.ok(!touches(poseA(A, o, theta), B), 'Seated pin is free');
    }
    assert.ok(Math.abs(push - engagement) < 1e-3);
  }
});

test('a seated pin is locked against a pull up the fork slot, even after an axial shift', () => {
  for (const engagement of COUPON_ENGAGEMENTS) {
    const o = { engagement }, L = sprungCheekLayout(o), A = leafA(o), B = leafB(o);
    for (const theta of [0, 90, 180]) {
      assert.ok(!touches(poseA(A, o, theta, [0, 0, 0.2]), B), 'Running clearance');
      for (const shift of [-L.axialGap, L.axialGap]) {
        assert.ok(touches(poseA(A, o, theta, [shift, 0, 0.35]), B), `Locked at theta ${theta}`);
      }
    }
    // The far pin keeps most of its engagement when the hub bears on one fork.
    const [, hi] = poseA(A, o, 0, [-L.axialGap, 0, 0.45]).intersect(B.intersect(right)).bounds;
    assert.ok(hi[0] - L.xCheek > engagement - L.axialGap - L.pinChamfer);
  }
});

test('rigid forks carry the axial and the other radial loads', () => {
  const L = sprungCheekLayout(), A = leafA(), B = leafB();
  assert.ok(!touches(poseA(A, {}, 0, [L.axialGap - 0.01, 0, 0]), B));
  assert.ok(touches(poseA(A, {}, 0, [L.axialGap + 0.02, 0, 0]), B), 'Hub bears on a fork');
  for (const offset of [[0, 0.25, 0], [0, -0.25, 0], [0, 0, -0.4]]) assert.ok(touches(poseA(A, {}, 0, offset), B));
});

test('the cheek moves freely to its stop and lands on the rigid roof when lifted', () => {
  for (const engagement of COUPON_ENGAGEMENTS) {
    const { block, fixed, layout: L } = cheekParts({ engagement });
    assert.ok(!touches(block, fixed));
    assert.ok(!touches(block.translate([L.travel - 0.01, 0, 0]), fixed), 'Free to the stop');
    assert.ok(touches(block.translate([L.travel + 0.05, 0, 0]), fixed), 'Stop');
    assert.ok(!touches(block.translate([L.travel, 0, L.tongueLift - 0.02]), fixed));
    assert.ok(touches(block.translate([L.travel, 0, L.tongueLift + 0.05]), fixed), 'Anti-lift roof');
    assert.ok(L.stopStrain < 0.025, 'Leg strain at the stop');
  }
});

test('the coupon puts six named leaves on a 180 mm bed', async () => {
  const parts = sprungCheekCoupon();
  assert.deepEqual(parts.map((p) => p.name), ['A1 e0.50', 'B1 e0.50', 'A2 e0.65', 'B2 e0.65', 'A3 e0.80', 'B3 e0.80']);
  const { components, bounds } = await inspectSTL(binarySTL(parts.flatMap((p) => p.placed), 'coupon'), { spherical: false });
  assert.equal(components, 6);
  for (const k of [0, 1]) assert.ok(bounds[k][0] >= 0 && bounds[k][1] <= 180);
});

test('the compact joint keeps the spring, the snap and the lock in less space', async () => {
  const S = sprungCheekLayout();
  for (const o of [COMPACT_JOINT, { ...COMPACT_JOINT, stopMargin: 0.4 }]) {
    const L = sprungCheekLayout(o), A = leafA(o), B = leafB(o), Br = B.intersect(right);
    assert.ok(L.xOuter < S.xOuter && L.cheekTop < S.cheekTop, 'Shorter and lower');
    assert.equal(L.engagement, S.engagement);
    assert.equal(L.legWidth, S.legWidth);
    for (const solid of [A, B]) assert.equal(manifoldReport(toTriangles(solid)).open, 0);
    for (let theta = 0; theta <= 180; theta += 15) assert.ok(!touches(poseA(A, o, theta), B), `theta ${theta}`);
    let push = 0;
    for (const theta of [0, 90]) {
      for (let lift = 3.6; lift > 0.29; lift -= 0.1) {
        const contact = poseA(A, o, theta, [0, 0, lift]).intersect(Br);
        if (contact.volume() < 1e-7) continue;
        const [lo, hi] = contact.bounds;
        assert.ok(lo[0] >= L.xCheek - 1e-6, 'Only the sprung cheek is in the way');
        push = Math.max(push, hi[0] - L.xCheek);
      }
    }
    assert.ok(Math.abs(push - L.engagement) < 1e-3);
    // The flat roof faces the D-flat at 180 degrees, so the pin rises a little
    // further there before it locks.
    for (const [theta, locked] of [[0, 0.3], [90, 0.3], [180, 0.4]]) {
      assert.ok(!touches(poseA(A, o, theta, [0, 0, 0.15]), B), 'Running clearance');
      for (const shift of [-L.axialGap, L.axialGap]) {
        assert.ok(touches(poseA(A, o, theta, [shift, 0, locked]), B), `Locked at theta ${theta}`);
      }
    }
    assert.ok(touches(poseA(A, o, 0, [L.axialGap + 0.02, 0, 0]), B), 'Hub bears on a fork');
    for (const offset of [[0, 0.25, 0], [0, -0.25, 0], [0, 0, -0.4]]) assert.ok(touches(poseA(A, o, 0, offset), B));
    const { block, fixed } = cheekParts(o);
    assert.ok(!touches(block.translate([L.travel - 0.01, 0, 0]), fixed), 'Free to the stop');
    assert.ok(touches(block.translate([L.travel + 0.05, 0, 0]), fixed), 'Stop');
    assert.ok(touches(block.translate([L.travel, 0, L.tongueLift + 0.05]), fixed), 'Anti-lift roof');
    assert.ok(L.stopStrain < 0.025, 'Leg strain at the stop');
  }
});

test('the compact coupon pairs the standard joint with both compact ones', async () => {
  const parts = sprungCheekCoupon(COMPACT_COUPON, {}, [128, 128]);
  assert.deepEqual(parts.map((p) => p.name),
    ['A1 standard', 'B1 standard', 'A2 compact', 'B2 compact', 'A3 compact seam', 'B3 compact seam']);
  const { components, bounds } = await inspectSTL(binarySTL(parts.flatMap((p) => p.placed), 'coupon'), { spherical: false });
  assert.equal(components, 6);
  for (const k of [0, 1]) assert.ok(bounds[k][0] >= 0 && bounds[k][1] <= 256);
});
