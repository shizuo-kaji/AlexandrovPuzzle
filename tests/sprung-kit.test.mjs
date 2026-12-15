import test from 'node:test';
import assert from 'node:assert/strict';
import { getPattern } from '../web/geometry.js';
import { foldedFrameAt } from '../web/folded-print.js';
import { binarySTL } from '../web/fabrication.js';
import { box, manifoldReport } from '../web/csg.js';
import { createSprungKit, sprungKitLayout } from '../web/sprung-kit.js';
import { COMPACT_JOINT } from '../web/sprung-cheek-hinge.js';
import { SPRUNG_JOINT } from '../web/sprung-hinge.js';
import { convexHull } from '../web/print-bed.js';
import { smallestGap } from './polygon-gap.mjs';

const sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const crossp = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => a.map((v) => v / Math.hypot(...a));

const cube = createSprungKit(getPattern('C0'), { edgeMm: 60 });
// The compact joint lets most patterns fit at 55-60 mm, among them this
// nine-panel tetrahedron at 55 mm.
const tetra = createSprungKit(getPattern('T0'), { edgeMm: 55, joint: COMPACT_JOINT });

// Folded frames and local cuts of one kit.
function folded(kit) {
  const at = foldedFrameAt(kit.target, kit.mm, 1);
  const frames = new Map(kit.panels.map((p) => [p, at(p.interior)]));
  const fold = (panel, solid) => solid.map(([x, y, z]) => frames.get(panel)([x, y], z - kit.L.plate));
  // The neighbourhood of one joint side, cut from its panel.
  const near = (side) => side.panel.solid.intersect(box([-12, -22, -1], [12, 22, 9]).map(([x, y, z]) =>
    [side.frame.o[0] + x * side.frame.x[0] + y * side.frame.y[0], side.frame.o[1] + x * side.frame.x[1] + y * side.frame.y[1], z]));
  // Distance along the joint axis from its middle, in the folded frame of B.
  const axial = (j) => {
    const f = frames.get(j.B.panel), o = f(j.B.frame.o, 0);
    const x = sub(f([j.B.frame.o[0] + j.B.frame.x[0], j.B.frame.o[1] + j.B.frame.x[1]], 0), o);
    return (p) => Math.abs(dot(sub(p, o), x));
  };
  return { frames, fold, near, axial };
}
const vertices = (solid) => solid.polygons.flatMap((p) => p.vertices);

// Each closed joint is free at the running clearance, locked by the given
// lift and, on the way in, only the sprung cheek is in the way.
function checkSeated(kit, free, locked) {
  const { frames, fold, near, axial } = folded(kit);
  for (const j of kit.joints) {
    const A = near(j.A), B = fold(j.B.panel, near(j.B));
    const f = frames.get(j.B.panel), n = sub(f(j.B.frame.o, 1), f(j.B.frame.o, 0));
    const pulled = (h) => fold(j.A.panel, A).map((p) => p.map((v, i) => v + n[i] * h));
    assert.ok(pulled(0).intersect(B).volume() < 1e-7, 'Seated');
    assert.ok(pulled(free).intersect(B).volume() < 1e-7, 'Running clearance');
    assert.ok(pulled(locked).intersect(B).volume() > 1e-6, 'Locked');
    const x = axial(j), L = kit.kinds[j.kind].L;
    for (const h of [3.0, 2.0, 1.2, 0.6]) {
      for (const p of vertices(pulled(h).intersect(B))) assert.ok(x(p) >= L.xCheek - 1e-3, 'Only the sprung cheek is in the way');
    }
  }
}

// Each seam closes while its fork panel turns about its own crease: the forks
// never stop the swing and the cheeks move by e but stay short of their stops.
// Two seams between the same two panels close together. A contact nearer the
// other one, inside its neighbourhood, is its cheek and is checked with it.
// Returns the largest push.
function checkSwing(kit) {
  const { frames, fold, near, axial } = folded(kit);
  const seams = kit.joints.filter((j) => j.kind === 'seam');
  const centre = (j) => frames.get(j.B.panel)(j.B.frame.o, 0);
  let most = 0;
  for (const j of seams) {
    const twins = seams.filter((g) => g !== j && g.A.panel === j.A.panel && g.B.panel === j.B.panel)
      .map((g) => ({ o: centre(g), x: axial(g) }));
    const panel = j.B.panel, f = frames.get(panel), L = kit.kinds.seam.L;
    const [a, b] = j.axis.map((p) => f(p.map((v) => v * kit.mm), 0)), k = unit(sub(b, a));
    const turn = (solid, angle) => solid.map((p) => {
      const v = sub(p, a), kv = crossp(k, v), kd = dot(k, v), c = Math.cos(angle), s = Math.sin(angle);
      return v.map((w, i) => w * c + kv[i] * s + k[i] * kd * (1 - c) + a[i]);
    });
    const o = f(j.B.frame.o, 0), n = sub(f(j.B.frame.o, 1), o);
    const sign = dot(sub(turn({ map: (fn) => fn(o) }, 0.01), o), n) < 0 ? 1 : -1;
    const A = fold(j.A.panel, near(j.A)), B = fold(panel, near(j.B)), x = axial(j);
    let push = 0;
    for (let deg = 12; deg >= 0; deg -= 0.5) {
      const angle = sign * deg * Math.PI / 180, contact = A.intersect(turn(B, angle));
      for (const p of vertices(turn(contact, -angle))) {
        const d = Math.hypot(...sub(p, o));
        if (twins.some((g) => Math.hypot(...sub(p, g.o)) < d && g.x(p) < 12)) continue;
        assert.ok(x(p) >= L.xCheek - 0.02, 'The fork never stops the swing');
        push = Math.max(push, x(p) - L.xCheek);
      }
    }
    assert.ok(push >= L.engagement - 1e-3 && push <= L.travel - 0.15, `cheek push ${push.toFixed(2)} within its travel`);
    most = Math.max(most, push);
  }
  return most;
}

function checkApart(kit) {
  const { fold } = folded(kit);
  const solids = kit.panels.map((p) => fold(p, p.solid));
  for (let i = 0; i < solids.length; i++) for (let k = i + 1; k < solids.length; k++) {
    assert.ok(solids[i].intersect(solids[k]).volume() < 1e-6, `panels ${kit.panels[i].number} and ${kit.panels[k].number}`);
  }
}

test('the cube kit puts a joint on every crease and seam and folds each seam shut last', () => {
  assert.equal(cube.panels.length, 6);
  for (const task of cube.tasks) assert.ok(task.chosen.length >= 1, `${task.kind} ${task.label ?? ''}`);
  assert.deepEqual(cube.tasks.filter((t) => t.kind === 'seam').map((t) => t.label).sort(), [...'ABCDEFG']);
  // Every panel but the one on the table moves once.
  const fixed = cube.panels.find((p) => p.step === -1).name;
  assert.deepEqual(cube.steps.map((s) => s.panel).sort(), cube.panels.map((p) => p.name).filter((n) => n !== fixed).sort());
  assert.deepEqual(cube.steps.flatMap((s) => s.closes).sort(), [...'ABCDEFG']);
  // A seam closes with the last crease on its tree path. That crease belongs
  // to the panel that carries the forks, and it folds after the others.
  const when = new Map(cube.steps.map((s, k) => [s.index, k]));
  for (const j of cube.joints.filter((j) => j.kind === 'seam')) {
    assert.equal(j.last, j.B.panel.step, `seam ${j.task.label}`);
    for (const i of j.before) assert.ok(when.get(i) < when.get(j.last), `seam ${j.task.label}`);
    assert.ok(cube.steps[when.get(j.last)].closes.includes(j.task.label));
  }
  assert.ok(cube.kinds.seam.L.travel > cube.kinds.crease.L.travel, 'Seam cheeks have extra travel');
});

test('every panel is a closed shell lying flat on the bed', () => {
  for (const panel of cube.panels) {
    const report = manifoldReport(panel.tris);
    assert.equal(report.open + report.inconsistent, 0);
    assert.doesNotThrow(() => binarySTL(panel.placed, 'panel'), 'No degenerate facets');
    const zs = panel.placed.flat().map((p) => p[2]);
    assert.equal(zs.reduce((a, b) => Math.min(a, b)), 0);
    assert.ok(panel.placed.some((t) => t.every((p) => p[2] === 0)), 'The outer face is on the bed');
  }
});

test('in the closed cube each joint is free, locked against a pull and snaps over the cheeks only', () => {
  checkSeated(cube, 0.2, 0.35);
});

test('a seam closes by turning its fork panel about its own crease', () => checkSwing(cube));

test('no two panels meet in the closed cube', () => checkApart(cube));

test('the compact joint serves a 55 mm tetrahedron', () => {
  assert.equal(tetra.panels.length, 9);
  for (const task of tetra.tasks) assert.ok(task.chosen.length >= 1, `${task.kind} ${task.label ?? ''}`);
  assert.equal(tetra.L.hubLength, COMPACT_JOINT.hubLength);
  for (const panel of tetra.panels) assert.equal(manifoldReport(panel.tris).open, 0);
  checkSeated(tetra, 0.15, 0.4);
  checkSwing(tetra);
  checkApart(tetra);
});

// The smallest sizes the app finds on its 5 mm grid, with the joint in the kits.
function smallest(id, edgeMm) {
  const kit = createSprungKit(getPattern(id), { edgeMm, joint: SPRUNG_JOINT });
  assert.equal(kit.L.legLength, SPRUNG_JOINT.legLength);
  for (const task of kit.tasks) assert.ok(task.chosen.length >= 1, `${id}: ${task.kind} ${task.label ?? ''}`);
  for (const panel of kit.panels) {
    assert.equal(manifoldReport(panel.tris).open, 0);
    assert.ok(panel.marks.room >= 1, `${id}: marks of ${panel.name}: ${panel.marks.room.toFixed(2)} mm`);
  }
  checkSeated(kit, 0.15, 0.35);
  const push = checkSwing(kit);
  checkApart(kit);
  // On the bed the panels keep 6 mm apart.
  const hulls = kit.panels.map((panel) => convexHull(panel.placed.flat()));
  assert.ok(smallestGap(hulls) >= 6 - 1e-6, `${id}: gap on the bed ${smallestGap(hulls).toFixed(3)} mm`);
  const xs = hulls.flat().map((p) => p[0]), ys = hulls.flat().map((p) => p[1]);
  return { kit, push, bed: Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) };
}

test('the joint in the kits serves a 40 mm cube', () => smallest('C0', 40));

test('a seam closing near its crease pushes its cheek further but stays clear of the stop', () => {
  // In the 45 mm tetrahedron two seams sit close to the crease that closes
  // them, where the arc pushes each cheek more than 0.2 mm past e.
  const { kit, push, bed } = smallest('T1', 45);
  assert.ok(push > kit.kinds.seam.L.engagement + 0.2, `largest push ${push.toFixed(3)} mm`);
  // Nested on the bed, its triangles take a square 12 mm smaller than in rows.
  assert.ok(bed < 160, `printed in ${bed.toFixed(1)} mm`);
});

test('a small panel crowded by its joints takes smaller tally marks, still a millimetre clear', () => {
  // In the 45 mm pentahedron, panel 8 is a narrow triangle with eight marks
  // to place: one slot and three dimples.
  const kit = createSprungKit(getPattern('P0'), { edgeMm: 45, joint: SPRUNG_JOINT });
  assert.ok(kit.panels.some((panel) => panel.marks.size < 1));
  for (const panel of kit.panels) assert.ok(panel.marks.room >= 1, `marks of ${panel.name}: ${panel.marks.room.toFixed(2)} mm`);
});

test('two seams between the same two panels close together in the 45 mm pentahedron', () => smallest('P1m', 45));

test('the planner explains a seam it cannot serve', () => {
  assert.throws(() => sprungKitLayout(getPattern('Q0'), { edgeMm: 60 }), /Sprung-cheek kit: /);
});
