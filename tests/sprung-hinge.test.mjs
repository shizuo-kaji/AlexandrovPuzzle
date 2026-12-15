import test from 'node:test';
import assert from 'node:assert/strict';
import { getPattern } from '../web/geometry.js';
import { HINGE_STYLES, hingeSettingFields, normalizeHingeSettings } from '../web/hinge-settings.js';
import { createHingeCoupon, createHingeKit, hingeKitFits, hingeSizeBounds } from '../web/hinge-kit.js';
import { buildKitParts } from '../web/kits.js';
import { buildAssembledKitParts } from '../web/assembled-kit.js';
import { resolvePrintDesign } from '../web/export-design.js';
import { placedMeshes } from '../web/three-mf.js';
import { instructionsText } from '../web/build-guide.js';
import { minimumHingeEdgeSearch } from '../web/optimize-design.js';
import { SPRUNG_JOINT } from '../web/sprung-hinge.js';
import { createSprungKit, sprungKitLayout, sprungSizeBounds } from '../web/sprung-kit.js';
import { flipCaps, manifoldReport } from '../web/csg.js';

const sprung = { style: 'sprung' };
const all = (id) => ({ [id]: getPattern(id).creases.map((c) => c.id) });
const request = (id, edgeMm) => ({ format: 'kit', method: 'hinge', target: id, patterns: [id], selections: all(id), edgeMm, hingeSettings: sprung });
const facetCount = async (stl) => new DataView(await stl.arrayBuffer()).getUint32(80, true);
const finish = (search) => {
  let step = search.next();
  while (!step.done) step = search.next();
  return step.value;
};

test('the sprung-cheek joint is a hinge style with its tested dimensions fixed', () => {
  assert.ok(HINGE_STYLES.includes('sprung'));
  assert.deepEqual(hingeSettingFields('sprung'), {});
  assert.deepEqual(normalizeHingeSettings(sprung), sprung);
});

test('a sprung-cheek cube kit numbers its panels, maps its joints and lists the folding order', async () => {
  const design = resolvePrintDesign({ ...request('C0', 45), lang: 'ja' });
  const { parts, files, details, panelCounts, panelSplits } = await buildKitParts('hinge', design.net, design.options, false, true);
  const counts = panelCounts['panels-hinged.stl'];
  assert.equal(counts.length, 6);
  assert.equal(counts.reduce((a, b) => a + b), await facetCount(parts['panels-hinged.stl']));
  // One slicer object per panel, in the order of the dimples and the map,
  // named as in every kit: the code of the net and the number.
  const meshes = await placedMeshes({ 'panels-hinged.stl': parts['panels-hinged.stl'] }, panelCounts, panelSplits);
  const code = details.panelCode;
  assert.match(code, /^[A-Z]{3}$/);
  assert.deepEqual(meshes.map((m) => m.name), [1, 2, 3, 4, 5, 6].map((k) => code + k));
  const map = files['hinge-placement.svg'];
  for (const k of [1, 2, 3, 4, 5, 6]) assert.match(map, new RegExp('>' + code + k + '<'));
  for (const seam of 'ABCDEFG') assert.match(map, new RegExp('>' + seam + '<'));
  assert.equal(details.foldSteps.length, 5);
  assert.deepEqual(details.foldSteps.flatMap((s) => s.closes).sort(), [...'ABCDEFG']);
  assert.ok(details.hingeCount >= 5 && details.seamJointCount >= 7, 'At least one joint on every crease and seam');
  const text = instructionsText('hinge', 'ja', details);
  assert.match(text, /折る順番/);
  for (const { crease, panel } of details.foldSteps) assert.match(text, new RegExp(`折り線 ${crease} で ${panel} を折ります`));
  assert.match(text, new RegExp(`パネルの名前　${code}1〜${code}6`));
  // The sample holds one crease pair and one seam pair.
  const sample = await buildKitParts('hinge', design.net, design.options, true);
  assert.equal(sample.panelCounts['sample-hinge.stl'].length, 4);
});

test('the assembled sprung-cheek cube closes into a cube of the chosen size', async () => {
  const design = resolvePrintDesign(request('C0', 45));
  const parts = await buildAssembledKitParts('hinge', design);
  const view = new DataView(await parts['panels-hinged.stl'].arrayBuffer());
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < view.getUint32(80, true); i++) for (let j = 0; j < 3; j++) for (let d = 0; d < 3; d++) {
    const v = view.getFloat32(96 + 50 * i + 12 * j + 4 * d, true);
    lo[d] = Math.min(lo[d], v);
    hi[d] = Math.max(hi[d], v);
  }
  // The outer faces stand a plate thickness outside the 45 mm target.
  for (let d = 0; d < 3; d++) assert.ok(Math.abs(hi[d] - lo[d] - 49) < 0.5, `axis ${d}: ${(hi[d] - lo[d]).toFixed(2)} mm`);
});

test('the edge search asks the sprung-cheek planner without building panels', () => {
  const edge = finish(minimumHingeEdgeSearch({ patterns: ['C0'], selections: all('C0'), hingeSettings: sprung }));
  // The scan steps through multiples of 5 mm.
  assert.ok(edge > 35 && edge <= 45 && edge % 5 === 0, `minimum ${edge} mm`);
  const design = resolvePrintDesign(request('C0', edge));
  assert.ok(hingeKitFits(design.net, design.options));
  assert.ok(!hingeKitFits(design.net, { ...design.options, edgeMm: 30 }));
  // A target folded flat has no room for the cheeks at any size.
  assert.equal(hingeSizeBounds(getPattern('Q0'), sprung).minimum, Infinity);
  assert.equal(finish(minimumHingeEdgeSearch({ patterns: ['Q0'], selections: all('Q0'), hingeSettings: sprung })), null);
  assert.throws(() => createHingeKit(getPattern('Q0'), { edgeMm: 80, hingeSettings: sprung }), RangeError);
  assert.equal(createHingeCoupon({ hingeSettings: sprung }).panelCount, 4);
});

test('one sheet with shared seam joints folds into the cube, tetrahedron, pentahedron and octahedron', () => {
  const ids = ['C0', 'T1', 'P1m', 'O0m'];
  const selections = Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  const design = resolvePrintDesign({ format: 'kit', method: 'hinge', target: 'C0', patterns: ids, selections, edgeMm: 110, hingeSettings: sprung });
  const { completeTargets } = design.options;
  assert.ok(sprungSizeBounds({ ...design.net, targets: completeTargets }, SPRUNG_JOINT).minimum <= 110);
  // 110 mm is the smallest size on the 5 mm grid of the size scan, within
  // its shorter search budget.
  const kit = sprungKitLayout(design.net, { edgeMm: 110, completeTargets, joint: SPRUNG_JOINT, scan: true });
  assert.deepEqual(kit.targets.map((t) => t.id), ids);
  // Fifteen pairs of perimeter edges, each glued by some target, always an
  // odd edge to an even one, and each served by a joint.
  const seams = kit.tasks.filter((t) => t.kind === 'seam');
  assert.equal(seams.length, 15);
  for (const task of seams) {
    assert.notEqual(task.edges[0] % 2, task.edges[1] % 2);
    assert.ok(task.chosen.length >= 1, 'seam ' + task.label);
  }
  // Each target closes its own seven seams on its folding order.
  kit.targets.forEach((target, i) => {
    const closes = kit.stepsByTarget[i].flatMap((s) => s.closes).sort();
    assert.deepEqual(closes, seams.filter((t) => t.targets.includes(target)).map((t) => t.label).sort());
  });
  // Some leaves serve pairs that different targets glue; wherever a target
  // leaves a leaf unmated, the edge it meets has room for it.
  const groups = kit.placed.filter((p) => p.kind === 'seam');
  assert.ok(groups.some((g) => g.covers.size > 1));
  for (const group of groups) for (const target of kit.targets) for (const leaf of group.stations) {
    const other = target.partner[leaf.edge];
    assert.ok(group.stations.some((s) => s.edge === other) || group.rooms.some((r) => r.edge === other));
  }
  // The sheet hangs together, and every panel is hinged along two sides.
  assert.ok(kit.bare.length < kit.tasks.filter((t) => t.kind === 'crease').length);
});

test('the shared sheet prints at 110 mm: closed panels and no flat facets', () => {
  // A room once left a flat facet a little over a micron long, which the STL
  // writer refused.
  const ids = ['C0', 'T1', 'P1m', 'O0m'];
  const selections = Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  const design = resolvePrintDesign({ format: 'kit', method: 'hinge', target: 'C0', patterns: ids, selections, edgeMm: 110, hingeSettings: sprung });
  const kit = createSprungKit(design.net, { edgeMm: 110, completeTargets: design.options.completeTargets, joint: SPRUNG_JOINT, scan: true });
  assert.equal(kit.panels.length, 25);
  for (const panel of kit.panels) {
    // Tally marks: P24 is four slots and four dimples, clear of the rim,
    // of every joint and of every room.
    assert.equal(panel.marks.count, Math.floor(panel.number / 5) + panel.number % 5);
    assert.ok(panel.marks.room >= 1, 'marks of P' + panel.number);
    const { open, inconsistent } = manifoldReport(panel.tris);
    assert.deepEqual({ open, inconsistent }, { open: 0, inconsistent: 0 }, 'P' + panel.number);
    for (const [a, b, c] of panel.tris) {
      const u = b.map((x, k) => x - a[k]), v = c.map((x, k) => x - a[k]);
      const n = Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]);
      assert.ok(n > 1e-7, 'flat facet in P' + panel.number);
    }
  }
});

test('a flat cap facet is flipped away and the shell stays closed', () => {
  // A tetrahedron whose base is split at M, the midpoint of AB, and closed
  // by the flat facet (A, M, B) against the side (A, B, D).
  const A = [0, 0, 0], B = [1, 0, 0], C = [0, 1, 0], D = [0, 0, 1], M = [0.5, 0, 0];
  const tris = flipCaps([[A, C, M], [M, C, B], [A, M, B], [A, B, D], [A, D, C], [B, C, D]]);
  const volume = tris.reduce((sum, [a, b, c]) => sum +
    (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6, 0);
  const { open, inconsistent } = manifoldReport(tris);
  assert.deepEqual({ open, inconsistent }, { open: 0, inconsistent: 0 });
  assert.ok(Math.abs(volume - 1 / 6) < 1e-12);
  for (const [a, b, c] of tris) {
    const u = b.map((x, k) => x - a[k]), v = c.map((x, k) => x - a[k]);
    assert.ok(Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) > 1e-7);
  }
});

test('the build notes give one folding order for each shape of a shared sheet', () => {
  const step = (crease, panel, closes) => ({ crease, panel, closes });
  const details = {
    hingeSettings: sprung, panelCount: 25, hingeCount: 50, seamJointCount: 18,
    foldStepsByTarget: [
      { target: 'C0', fixed: 'UUA1', steps: [step('E2', 'UUA11', []), step('E4', 'UUA13', ['12-13', '9-10'])] },
      { target: 'T1', fixed: 'UUA3', steps: [step('E7', 'UUA3', ['2-3'])] },
    ],
  };
  const ja = instructionsText('hinge', 'ja', details), en = instructionsText('hinge', 'en', details);
  assert.match(ja, /折る順番：C0（UUA1を机に置いたまま）/);
  assert.match(ja, /折る順番：T1（UUA3を机に置いたまま）/);
  assert.match(ja, /折り線 E4 で UUA13 を折ります。外周の辺 12-13、9-10 が閉じます。/);
  assert.match(ja, /逆に外して平らに戻します/);
  assert.match(en, /Folding order for T1 \(UUA3 stays on the table\)/);
  assert.match(en, /Which edges to glue together is the puzzle/);
});
