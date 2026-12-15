import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateRawSync } from 'node:zlib';
import { createPlaced3MF } from '../web/three-mf.js';
import { PRINTERS, ROOM, alignmentDots, apply, extent, gap, hullOf, objectName, overlaps, panelsOf, partLabel, placeReprints, placedParts, read3MF, readZip, shellsOf, slicerShift } from '../scripts/reprint-layout.mjs';
import { plateSVG } from '../web/reprint-map.js';
import { getPattern } from '../web/geometry.js';
import { resolvePrintDesign } from '../web/export-design.js';
import { buildKitParts } from '../web/kits.js';
import { placedMeshes } from '../web/three-mf.js';

const { bed: BED, keepOut: WIPE } = PRINTERS.p2s;
const P2S = { bed: BED, keepOut: WIPE };

const square = (x, y, a) => [[x, y], [x + a, y], [x + a, y + a], [x, y + a]];
const slab = (name, x, y, a, h = 2) => {
  const v = [...square(x, y, a).map(([p, q]) => [p, q, 0]), ...square(x, y, a).map(([p, q]) => [p, q, h])];
  const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7];
  return { name, vertices: v, triangles: Uint32Array.from(f) };
};
const bytes = async (groups) => Buffer.from(await (await createPlaced3MF(groups)).arrayBuffer());
const middle = (hull) => [0, 1].map((k) => (Math.min(...hull.map((p) => p[k])) + Math.max(...hull.map((p) => p[k]))) / 2);
const [x0, y0, x1] = [WIPE[0][0] - ROOM.clear, WIPE[0][1] - ROOM.clear, WIPE[1][0] + ROOM.clear];
const keepBox = [[x0, y0], [x1, y0], [x1, BED], [x0, BED]];
const centreOf = (hulls) => extent(hulls.flat()).map(([lo, hi]) => (lo + hi) / 2);

// Every new hull on the bed, clear of the wipe zone and of its neighbours.
function assertRoomy(plates) {
  for (const plate of plates) {
    for (const [i, part] of plate.entries()) {
      for (const [x, y] of part.hull) {
        assert.ok(x >= ROOM.rim - 1e-6 && x <= BED - ROOM.rim + 1e-6 && y >= ROOM.rim - 1e-6 && y <= BED - ROOM.rim + 1e-6, `${part.label} keeps the rim`);
      }
      assert.ok(!overlaps(part.hull, keepBox), `${part.label} keeps clear of the wipe zone`);
      for (const other of plate.slice(i + 1)) assert.ok(gap(part.hull, other.hull) >= ROOM.pitch - 1e-6, `${part.label} and ${other.label} keep apart`);
    }
  }
}

test('part labels name the objects of the kits', () => {
  assert.equal(objectName('P14'), 'panel-14');
  assert.equal(objectName('p7'), 'panel-7');
  assert.equal(objectName('14'), 'panel-14');
  assert.equal(objectName('L3'), 'link-3');
  assert.equal(objectName('panel-2'), 'panel-2');
  assert.equal(partLabel('panel-14'), 'P14');
  assert.equal(partLabel('link-3'), 'L3');
  assert.equal(partLabel('sample'), 'sample');
});

test('3MF files of the kits read back with their names and bed positions', async () => {
  const parts = read3MF(await bytes([slab('panel-1', 30, 40, 20), slab('panel-2', 100, 120, 10)]));
  assert.deepEqual(parts.map((p) => p.name), ['panel-1', 'panel-2']);
  assert.deepEqual(hullOf(parts[1].vertices).sort(), square(100, 120, 10).sort());
  assert.equal(parts[0].triangles.length, 36);
});

test('build transforms apply and deflated archives open', () => {
  const model = `<?xml version="1.0"?><model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>
<object id="5" type="model" name="panel-9"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/><vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="3"/></vertices>
<triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/></triangles></mesh></object></resources>
<build><item objectid="5" transform="0 1 0 -1 0 0 0 0 1 50 60 0"/></build></model>`;
  const files = { '_rels/.rels': '<Relationships><Relationship Target="/3D/3dmodel.model" Id="r" Type="t"/></Relationships>', '3D/3dmodel.model': model };
  const local = [], central = [];
  let offset = 0;
  for (const [name, text] of Object.entries(files)) {
    const raw = Buffer.from(text), packed = deflateRawSync(raw), path = Buffer.from(name);
    const head = Buffer.alloc(30);
    head.writeUInt32LE(0x04034b50, 0); head.writeUInt16LE(20, 4); head.writeUInt16LE(8, 8);
    head.writeUInt32LE(packed.length, 18); head.writeUInt32LE(raw.length, 22); head.writeUInt16LE(path.length, 26);
    const entry = Buffer.alloc(46);
    entry.writeUInt32LE(0x02014b50, 0); entry.writeUInt16LE(20, 4); entry.writeUInt16LE(20, 6); entry.writeUInt16LE(8, 10);
    entry.writeUInt32LE(packed.length, 20); entry.writeUInt32LE(raw.length, 24); entry.writeUInt16LE(path.length, 28); entry.writeUInt32LE(offset, 42);
    local.push(head, path, packed);
    central.push(entry, path);
    offset += 30 + path.length + packed.length;
  }
  const directory = Buffer.concat(central), end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(2, 8); end.writeUInt16LE(2, 10);
  end.writeUInt32LE(directory.length, 12); end.writeUInt32LE(offset, 16);
  const zip = Buffer.concat([...local, directory, end]);
  assert.equal(readZip(zip).get('3D/3dmodel.model').toString(), model);
  const [part] = read3MF(zip);
  assert.equal(part.name, 'panel-9');
  // A quarter turn, then a shift by (50, 60).
  assert.deepEqual(part.vertices.slice(0, 3), [[50, 60, 0], [50, 70, 0], [40, 60, 0]]);
});

test('a part that failed near the rim moves to the middle as it lay', () => {
  const [[part]] = placeReprints([{ label: 'P1', hull: square(25, 25, 30) }], P2S);
  assert.deepEqual(middle(part.hull), [BED / 2, BED / 2], 'in the very middle');
  assert.deepEqual(alignmentDots([part.hull], BED), [], 'so the slicer keeps it there unaided');
  assert.equal(part.pose.q, 0);
  assert.deepEqual(part.score.slice(0, 2), [0, 0]);
});

test('a part that failed in the middle leaves its place', () => {
  const hull = square(113, 113, 30);
  const [[part]] = placeReprints([{ label: 'P2', hull }], P2S);
  assert.ok(gap(part.hull, hull) >= ROOM.away, 'clear of where it failed');
  assert.equal(part.pose.q, 0);
  const [x, y] = middle(part.hull);
  assert.ok(Math.hypot(x - BED / 2, y - BED / 2) <= 30 + ROOM.away + ROOM.step * 2, 'and still near the middle');
});

test('the parts keep clear of where any of them failed, the rim and each other', () => {
  const parts = [{ label: 'P3', hull: square(113, 113, 30) }, { label: 'P4', hull: [[60, 150], [120, 150], [60, 190]] }, { label: 'P5', hull: square(150, 60, 40) }];
  const plates = placeReprints(parts, P2S);
  assert.equal(plates.length, 1);
  assertRoomy(plates);
  for (const part of plates[0]) {
    for (const old of parts) assert.ok(gap(part.hull, old.hull) >= ROOM.away - 1e-6, `${part.label} clear of where ${old.label} failed`);
  }
});

test('the pose moves the mesh as it moves the hull', () => {
  const tri = [[60, 150], [120, 150], [60, 190]];
  const [[part]] = placeReprints([{ label: 'P4', hull: tri }, { label: 'P5', hull: square(110, 110, 40) }], P2S).map((p) => p.filter((q) => q.label === 'P4'));
  assert.deepEqual(part.hull, tri.map((p) => apply(part.pose, p)));
  assert.deepEqual(apply(part.pose, [60, 150, 1.5]).slice(2), [1.5]);
});

test('a whole plate that failed spreads to more plates rather than crowding one', () => {
  const parts = Array.from({ length: 12 }, (_, i) => ({ label: `P${i + 1}`, hull: square(25 + 52 * (i % 4), 25 + 52 * Math.floor(i / 4), 45) }));
  const plates = placeReprints(parts, { ...P2S, others: false });
  assert.ok(plates.length >= 2);
  for (const part of plates.flat()) assert.ok(gap(part.hull, parts.find((p) => p.label === part.label).hull) >= ROOM.away - 1e-6, `${part.label} leaves its place`);
  assert.equal(plates.flat().length, 12);
  assertRoomy(plates);
});

test('the reprint script writes the named parts, or a number map of each plate', async () => {
  const kit = mkdtempSync(join(tmpdir(), 'reprint-'));
  writeFileSync(join(kit, 'plate-1.3mf'), await bytes([slab('panel-1', 30, 30, 40), slab('panel-2', 150, 40, 40)]));
  writeFileSync(join(kit, 'plate-2.3mf'), await bytes([slab('panel-3', 60, 60, 50)]));
  writeFileSync(join(kit, 'sample-hinge.3mf'), await bytes([slab('panel-1', 0, 0, 5)]));
  const script = fileURLToPath(new URL('../scripts/reprint.mjs', import.meta.url));
  execFileSync(process.execPath, [script, kit, 'P1', '3'], { stdio: 'pipe' });
  const out = join(kit, 'reprint-P1-P3');
  assert.deepEqual(readdirSync(out).sort(), ['NOTE-en.txt', 'NOTE-ja.txt', 'P1-P3-map-en.svg', 'P1-P3-map.svg', 'P1-P3-preview.png', 'P1-P3.3mf']);
  // Where the slicer puts each file: plate-1 spans x 30..190, y 30..80, so
  // panel-1 printed at (48, 103); panel-3 alone printed in the middle.
  const objects = read3MF(readFileSync(join(out, 'P1-P3.3mf')));
  const shift = slicerShift(objects.map((o) => o.vertices), BED);
  const opened = (o) => hullOf(o.vertices.map(([x, y]) => [x + shift.dx, y + shift.dy]));
  const panels = objects.filter((o) => o.name.startsWith('panel-'));
  assert.deepEqual(panels.map((p) => p.name), ['panel-1', 'panel-3']);
  // Two of the three panels are named, so each need only leave its own place.
  for (const [panel, old] of [[panels[0], square(48, 103, 40)], [panels[1], square(103, 103, 50)]]) {
    assert.ok(gap(opened(panel), old) >= ROOM.away - 1e-6, `${panel.name} clear of where it printed`);
  }
  // Run again: a new folder, never the old one.
  execFileSync(process.execPath, [script, kit, 'P1', '3'], { stdio: 'pipe' });
  assert.ok(readdirSync(kit).includes('reprint-P1-P3-2'));
  execFileSync(process.execPath, [script, kit], { stdio: 'pipe' });
  assert.deepEqual(readdirSync(join(kit, 'part-numbers')).sort(), ['plate-1-numbers-en.svg', 'plate-1-numbers.svg', 'plate-2-numbers-en.svg', 'plate-2-numbers.svg']);
  assert.throws(() => execFileSync(process.execPath, [script, kit, 'P9'], { stdio: 'pipe' }), /P9 is in none/);
});

test('a file lands where the slicer centres it, and kit sheets split into numbered panels', () => {
  const shift = slicerShift([[[10, 20, 0], [50, 40, 0]], [[90, 0, 0]]], 256);
  assert.deepEqual([shift.dx, shift.dy, shift.fits], [78, 108, true]);
  assert.equal(slicerShift([[[0, 0, 0], [300, 10, 0]]], 256).fits, false);
  const a = slab('x', 0, 0, 10), b = slab('x', 30, 0, 10);
  const sheet = { name: 'panels-rigid', vertices: [...a.vertices, ...b.vertices], triangles: Uint32Array.from([...a.triangles, ...b.triangles.map((v) => v + 8)]) };
  assert.equal(shellsOf(sheet).length, 2);
  assert.deepEqual(panelsOf([sheet, slab('links-TPU', 0, 50, 5)]).map((p) => [p.name, p.label, p.vertices.length]), [['panel-1', 'P1', 8], ['panel-2', 'P2', 8]]);
  assert.deepEqual(panelsOf([slab('panel-4', 0, 0, 5), slab('pins', 9, 9, 2)]).map((p) => p.label), ['P4']);
  assert.deepEqual(panelsOf([slab('pins', 9, 9, 2)]), []);
});

test('alignment dots centre a plate whose parts sit off the middle', () => {
  assert.deepEqual(alignmentDots([square(108, 108, 40)], BED), []);
  const hulls = [square(40, 120, 30)], dots = alignmentDots(hulls, BED);
  assert.equal(dots.length, 2);
  assert.deepEqual(centreOf([...hulls, ...dots.map((d) => d.hull)]), [BED / 2, BED / 2]);
  for (const dot of dots) {
    assert.ok(gap(dot.hull, hulls[0]) > 5);
    assert.ok(!overlaps(dot.hull, keepBox));
    assert.equal(dot.triangles.length, 36);
  }
});

test('the pick map makes each panel a checkbox and shows the picked ones', () => {
  const svg = plateSVG({ bed: BED, keepOut: WIPE, parts: [{ label: 'P1', hull: square(20, 20, 30) }, { label: 'P2', hull: square(80, 20, 30) }],
    selected: new Set(['P2']), pick: true, lang: 'en', partNames: { P1: 'Panel P1', P2: 'Panel P2' } });
  assert.match(svg, /data-part="P1" role="checkbox" tabindex="0" aria-checked="false" aria-label="Panel P1"/);
  assert.match(svg, /data-part="P2" role="checkbox" tabindex="0" aria-checked="true"/);
  assert.match(svg, /nozzle wipe zone/);
});

// The app's kits, laid out as their 3MF: every panel can be picked, and the
// reprint keeps it away from where the slicer printed it.
for (const [method, style] of [['hinge', 'cone'], ['hinge', 'filament'], ['tape'], ['magnet']]) {
  test(`the app reprints panels of a ${style ?? method} kit away from where they printed`, async () => {
    const request = { format: 'kit', method, target: 'C0', patterns: ['C0'], selections: { C0: getPattern('C0').creases.map((c) => c.id) },
      edgeMm: 60, lang: 'en', paper: 'A4', fileType: '3mf', ...(style ? { hingeSettings: { style } } : {}) };
    const { net, options } = resolvePrintDesign(request);
    const { parts, panelCounts, panelSplits, details } = await buildKitParts(method, net, options, false);
    const objects = await placedMeshes(parts, panelCounts, panelSplits);
    const panels = panelsOf(objects);
    assert.equal(panels.length, 6);
    assert.deepEqual(panels.map((p) => p.label).sort(), [1, 2, 3, 4, 5, 6].map((k) => details.panelCode + k));
    const shift = slicerShift(objects.map((o) => o.vertices), BED);
    assert.ok(shift.fits);
    const old = panels.map((p) => ({ ...p, hull: hullOf(p.vertices.map(([x, y]) => [x + shift.dx, y + shift.dy])) }));
    const chosen = [old[0], old[3]];
    const plates = placeReprints(chosen, P2S);
    assert.equal(plates.length, 1);
    assertRoomy(plates);
    const meshes = [...placedParts(plates[0], shift), ...alignmentDots(plates[0].map((p) => p.hull), BED)];
    // Open the plate as the slicer does and look again.
    const opened = slicerShift(meshes.map((m) => m.vertices), BED);
    assert.ok(Math.abs(opened.dx) < 0.3 && Math.abs(opened.dy) < 0.3, 'the slicer leaves the plate where it is');
    for (const mesh of meshes.filter((m) => m.name.startsWith('panel-'))) {
      const hull = hullOf(mesh.vertices);
      for (const before of chosen) assert.ok(gap(hull, before.hull) >= ROOM.away - 0.01, `${mesh.name} clear of ${before.label}`);
    }
  });
}

test('the reprint script takes panels by their names, with or without the code', async () => {
  const kit = mkdtempSync(join(tmpdir(), 'reprint-'));
  writeFileSync(join(kit, 'plate-1.3mf'), await bytes([slab('QBP1', 30, 30, 40), slab('QBP2', 150, 40, 40)]));
  writeFileSync(join(kit, 'plate-2.3mf'), await bytes([slab('QBP3', 60, 60, 50)]));
  const script = fileURLToPath(new URL('../scripts/reprint.mjs', import.meta.url));
  execFileSync(process.execPath, [script, kit, 'qbp1', '3'], { stdio: 'pipe' });
  const out = join(kit, 'reprint-QBP1-QBP3');
  assert.ok(readdirSync(out).includes('QBP1-QBP3.3mf'));
  const objects = read3MF(readFileSync(join(out, 'QBP1-QBP3.3mf')));
  assert.deepEqual(objects.filter((o) => !o.name.startsWith('align-dot')).map((o) => o.name).sort(), ['QBP1', 'QBP3']);
  assert.throws(() => execFileSync(process.execPath, [script, kit, 'XCT2'], { stdio: 'pipe' }), /not of this kit/);
});
