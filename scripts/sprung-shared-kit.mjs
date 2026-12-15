// Write a sprung-cheek kit for one sheet that folds into several shapes, on
// one 256 mm plate when its panels nest there, else split across plates: per
// plate a 3MF with one named object per panel and an STL, then previews,
// placement maps, the paper template and build notes. With --plates=N the
// panels are spread over N plates with more room around them.
// Usage: node scripts/sprung-shared-kit.mjs [patterns = C0,T1,P1m,O0m] [edge mm = 128.4] [dir] [--plates=N]
// The directory must not exist yet, so a printed kit is never overwritten.
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { getPattern } from '../web/geometry.js';
import { area } from '../web/geometry/polygons.js';
import { resolvePrintDesign } from '../web/export-design.js';
import { foldedFrameAt } from '../web/folded-print.js';
import { binarySTL, createNetPDF } from '../web/fabrication.js';
import { create3MF, createPlaced3MF } from '../web/three-mf.js';
import { manifoldReport } from '../web/csg.js';
import { createSprungKit } from '../web/sprung-kit.js';
import { SPRUNG_JOINT, createSprungHingeCoupon, sprungPlacementSVG } from '../web/sprung-hinge.js';
import { instructionsText } from '../web/build-guide.js';
import { convexHull, squareBedPlacement } from '../web/print-bed.js';
import { bedPoint, packPanelHulls } from '../web/panel-packing.js';
import { render } from './render-mesh.mjs';
import { nestOnBed } from '../web/bed-nesting.js';

const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const spread = Number(process.argv.find((a) => a.startsWith('--plates='))?.slice(9) ?? 0);
const [list = 'C0,T1,P1m,O0m', edge = '128.4'] = args;
const ids = list.split(',');
const root = fileURLToPath(new URL('../', import.meta.url));
const name = `sprung-kit-${ids.join('-')}-${edge}` + (spread ? `-${spread}plates` : '');
const out = args[2] ?? join(root, 'dist', name);
if (existsSync(out)) throw new Error(`${out} exists: choose another directory`);

// Bambu P2S: a 256 mm bed whose back edge keeps x 153 to 216 mm, y over
// 235 mm, clear for wiping the nozzle (wrapping_exclude_area in its
// profile). Keep 6 mm clear at the rim, 3 mm clear of that zone and 6 mm
// between panels, as the app's single-plate layout does.
const BED = 256, RIM = 6, PITCH = 6, WIPE = [[153 - 3, 235 - 3], [216 + 3, BED]];
// Spread over set plates: 10 mm between panels, 20 mm in from the rim and
// 15 mm clear of the wipe zone, the group centred on the bed.
const ROOMY = { rim: 20, pitch: 10, wipe: [[153 - 15, 235 - 15], [216 + 15, BED]] };

const started = Date.now();
const selections = Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
const { net, options } = resolvePrintDesign({
  format: 'kit', method: 'hinge', target: ids[0], patterns: ids, selections,
  edgeMm: Number(edge), lang: 'ja', paper: 'A4', fileType: 'stl', hingeSettings: { style: 'sprung' },
});
const kit = createSprungKit(net, { edgeMm: Number(edge), selected: options.selected, completeTargets: options.completeTargets, joint: SPRUNG_JOINT });
if (kit.targets.map((t) => t.id).join() !== ids.join()) throw new Error(`Served ${kit.targets.map((t) => t.id)}, asked for ${ids}`);
const panels = [...kit.panels].sort((a, b) => a.number - b.number);
for (const panel of panels) {
  const { open, inconsistent } = manifoldReport(panel.tris);
  if (open || inconsistent) throw new Error(`Panel ${panel.number} is not closed`);
}
const creaseCount = kit.placed.filter((p) => p.kind === 'crease').length;
const seamCount = kit.joints.length - creaseCount;
const groups = kit.placed.filter((p) => p.kind === 'seam');
const leafCount = groups.reduce((n, g) => n + g.stations.length, 0), roomCount = groups.reduce((n, g) => n + g.rooms.length, 0);
console.log(`${ids.join('+')} at ${edge} mm: ${panels.length} panels, ${creaseCount} crease and ${seamCount} seam joints, ${Date.now() - started} ms`);

// One plate if every panel nests on it. Otherwise plates by first fit in
// decreasing order of hull area: each plate is packed
// as the app packs one sheet, turned to fit the square bed, then given the
// first quarter turn and position that keep it on the bed and off the wipe
// zone.
const hulls = panels.map((p) => convexHull(p.tris.flat()));
const compose = (A, B) => ({
  cos: A.cos * B.cos - A.sin * B.sin, sin: A.sin * B.cos + A.cos * B.sin,
  dx: A.cos * B.dx - A.sin * B.dy + A.dx, dy: A.sin * B.dx + A.cos * B.dy + A.dy,
});
// Separating axes for a convex polygon and an axis-aligned box.
function meets(poly, [[x0, y0], [x1, y1]]) {
  const box = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
  const axes = [[1, 0], [0, 1], ...poly.map((p, i) => {
    const q = poly[(i + 1) % poly.length];
    return [q[1] - p[1], p[0] - q[0]];
  })];
  return axes.every(([ax, ay]) => {
    const span = (pts) => pts.reduce(([lo, hi], [x, y]) => [Math.min(lo, ax * x + ay * y), Math.max(hi, ax * x + ay * y)], [Infinity, -Infinity]);
    const [a0, a1] = span(poly), [b0, b1] = span(box);
    return a1 > b0 && b1 > a0;
  });
}
function pack(members) {
  const placements = packPanelHulls(members.map((i) => hulls[i]), PITCH);
  const sheet = squareBedPlacement(members.flatMap((i, k) => hulls[i].map((q) => bedPoint(placements[k], q))));
  const flat = { cos: sheet.cos, sin: sheet.sin, dx: -sheet.minX, dy: -sheet.minY };
  for (let q = 0; q < 4; q++) {
    const cos = Math.round(Math.cos(q * Math.PI / 2)), sin = Math.round(Math.sin(q * Math.PI / 2));
    const corners = [[0, 0], [sheet.width, 0], [sheet.width, sheet.depth], [0, sheet.depth]].map(([x, y]) => [cos * x - sin * y, sin * x + cos * y]);
    const lo = [0, 1].map((k) => Math.min(...corners.map((c) => c[k]))), hi = [0, 1].map((k) => Math.max(...corners.map((c) => c[k])));
    const size = [hi[0] - lo[0], hi[1] - lo[1]];
    if (size.some((s) => s > BED - 2 * RIM)) continue;
    const spots = (k) => [(BED - size[k]) / 2, RIM, BED - RIM - size[k]];
    for (const x of spots(0)) for (const y of spots(1)) {
      const turn = { cos, sin, dx: x - lo[0], dy: y - lo[1] };
      const transforms = placements.map((pose) => compose(turn, compose(flat, pose)));
      if (members.every((i, k) => !meets(hulls[i].map((p) => bedPoint(transforms[k], p)), WIPE))) {
        return { members, transforms, size, fits: true };
      }
    }
  }
  return { members, fits: false };
}
const plates = [];
const extent = (placed) => {
  const xs = placed.flat().map((p) => p[0]), ys = placed.flat().map((p) => p[1]);
  return { lo: [Math.min(...xs), Math.min(...ys)], hi: [Math.max(...xs), Math.max(...ys)] };
};
if (spread) {
  // Deal the panels by decreasing hull area, each to the plate with the
  // least area so far, then nest every plate and centre it.
  const loads = Array.from({ length: spread }, () => ({ members: [], area: 0 }));
  for (const i of panels.map((_, i) => i).sort((a, b) => Math.abs(area(hulls[b])) - Math.abs(area(hulls[a])))) {
    const plate = loads.reduce((a, b) => (b.area < a.area ? b : a));
    plate.members.push(i);
    plate.area += Math.abs(area(hulls[i]));
  }
  for (const { members } of loads) {
    const nest = nestOnBed(members.map((i) => hulls[i]), { width: BED, rim: ROOMY.rim, pitch: ROOMY.pitch, keepOut: [ROOMY.wipe], trials: 20 });
    if (!nest) throw new Error(`${members.map((i) => panels[i].name)} do not fit one plate with room`);
    const placed = members.map((i, k) => hulls[i].map((p) => bedPoint(nest.poses[k], p)));
    const { lo, hi } = extent(placed);
    const shift = [0, 1].map((k) => (BED - hi[k] - lo[k]) / 2);
    const centred = placed.map((hull) => hull.map(([x, y]) => [x + shift[0], y + shift[1]]));
    const clear = centred.every((hull) => !meets(hull, ROOMY.wipe));
    const transforms = nest.poses.map((pose) => (clear ? { ...pose, dx: pose.dx + shift[0], dy: pose.dy + shift[1] } : pose));
    plates.push({ members, transforms, size: [hi[0] - lo[0], hi[1] - lo[1]], fits: true });
  }
}
const nested = !spread && nestOnBed(hulls, { width: BED, rim: RIM, pitch: PITCH, keepOut: [WIPE], trials: 50 });
if (nested) {
  const placedHulls = hulls.map((hull, i) => hull.map((p) => bedPoint(nested.poses[i], p)));
  const xs = placedHulls.flat().map((p) => p[0]), ys = placedHulls.flat().map((p) => p[1]);
  plates.push({ members: panels.map((_, i) => i), transforms: nested.poses, size: [Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)], fits: true });
}
if (!spread && !nested) for (const i of panels.map((_, i) => i).sort((a, b) => Math.abs(area(hulls[b])) - Math.abs(area(hulls[a])))) {
  let k = plates.findIndex((plate) => pack([...plate.members, i]).fits);
  if (k < 0) {
    if (!pack([i]).fits) throw new Error(`${panels[i].name} does not fit the bed`);
    k = plates.push({ members: [] }) - 1;
  }
  plates[k] = pack([...plates[k].members, i]);
}
for (const [k, plate] of plates.entries()) {
  const order = plate.members.map((i, j) => [i, j]).sort((a, b) => panels[a[0]].number - panels[b[0]].number);
  plate.panels = order.map(([i, j]) => ({
    panel: panels[i], tris: panels[i].tris.map((t) => t.map((p) => [...bedPoint(plate.transforms[j], p), p[2]])),
  }));
  console.log(`plate ${k + 1}: ${plate.size.map((s) => s.toFixed(1)).join(' x ')} mm, ${plate.panels.map((p) => p.panel.name).join(' ')}`);
}

await mkdir(out, { recursive: true });
const palette = [[110, 150, 215], [232, 158, 88], [120, 190, 130], [210, 120, 150], [170, 140, 210], [220, 200, 100],
  [100, 190, 200], [200, 150, 110], [150, 170, 90], [230, 130, 110]];
const color = (panel) => palette[(panel.number - 1) % palette.length];
for (const [k, plate] of plates.entries()) {
  const base = `plate-${k + 1}`;
  const stl = binarySTL(plate.panels.flatMap((p) => p.tris), `${ids.join('+')} sprung-cheek kit, ${base}`);
  await writeFile(join(out, base + '.stl'), Buffer.from(await stl.arrayBuffer()));
  const groups = plate.panels.map(({ panel, tris }) => {
    const index = new Map(), vertices = [], triangles = [];
    for (const t of tris) for (const p of t) {
      const key = p.join(',');
      if (!index.has(key)) {
        index.set(key, vertices.length);
        vertices.push(p.map((x) => Math.fround(x)));
      }
      triangles.push(index.get(key));
    }
    return { name: panel.name, vertices, triangles: Uint32Array.from(triangles) };
  });
  await writeFile(join(out, base + '.3mf'), Buffer.from(await (await createPlaced3MF(groups)).arrayBuffer()));
  // The bed outline as two thin slabs keeps every plate preview at one scale.
  const frame = [[0, 0], [BED, 0], [BED, BED], [0, BED]].map(([x, y]) => [x, y, -0.2]);
  const draw = [...plate.panels.map(({ panel, tris }) => ({ tris, color: color(panel) })),
    { tris: [[frame[0], frame[1], frame[2]], [frame[0], frame[2], frame[3]]], color: [235, 235, 235] }];
  await writeFile(join(out, `preview-${base}.png`), render(draw, { azimuth: 0, elevation: 90, width: 900, height: 900 }));
}

// Previews of the sheet and of every shape it folds into.
const folded = (target, progress) => {
  const at = foldedFrameAt(target, kit.mm, progress);
  return panels.map((panel) => {
    const frame = at(panel.interior);
    return { tris: panel.tris.map((t) => t.map(([x, y, z]) => frame([x, y], z - kit.L.plate))), color: color(panel) };
  });
};
await writeFile(join(out, 'preview-sheet.png'), render(folded(kit.targets[0], 0), { azimuth: 0, elevation: 90, width: 1100, height: 1000 }));
for (const target of kit.targets) {
  await writeFile(join(out, `preview-${target.id}.png`), render(folded(target, 1), { azimuth: -35, elevation: 30, width: 900, height: 800 }));
}

// The joint sample, as the app's kit includes it.
const sample = createSprungHingeCoupon();
await writeFile(join(out, 'sample-hinge.stl'), Buffer.from(await sample.panels.arrayBuffer()));
const sample3MF = await create3MF({ 'sample-hinge.stl': sample.panels }, { 'sample-hinge.stl': sample.triangleCounts });
await writeFile(join(out, 'sample-hinge.3mf'), Buffer.from(await sample3MF.arrayBuffer()));

// The app's placement map and build notes, and the paper template.
await writeFile(join(out, 'hinge-placement.svg'), sprungPlacementSVG(kit, net, 'ja'));
await writeFile(join(out, 'hinge-placement-en.svg'), sprungPlacementSVG(kit, net, 'en'));
const pdf = createNetPDF(net, { ...options, targets: kit.targets });
await writeFile(join(out, 'template.pdf'), Buffer.from(await pdf.arrayBuffer()));
const listed = (steps) => steps.map(({ crease, panel, closes }) => ({ crease, panel, closes }));
// The panel that stays on the table: the lowest numbered of the root face.
const fixed = (target) => panels.find((p) => p.steps.get(target) === -1).name;
const files = [...plates.flatMap((_, k) => [`plate-${k + 1}.3mf`, `plate-${k + 1}.stl`]), 'sample-hinge.3mf', 'sample-hinge.stl', 'hinge-placement.svg', 'template.pdf'];
const details = {
  hingeSettings: { style: 'sprung' }, patterns: ids, completeTargets: ids, edgeMm: Number(edge), files,
  panelCount: panels.length, panelCode: kit.code, hingeCount: creaseCount, seamJointCount: seamCount,
  foldSteps: listed(kit.steps),
  foldStepsByTarget: kit.targets.map((target, i) => ({ target: target.id, fixed: fixed(target), steps: listed(kit.stepsByTarget[i]) })),
};
for (const lang of ['ja', 'en']) await writeFile(join(out, `BUILD-${lang}.txt`), instructionsText('hinge', lang, details));

// Notes for the trial print.
const plateLines = (ja) => plates.map((plate, k) => (ja ? `  plate-${k + 1}：` : `  plate-${k + 1}: `) +
  plate.panels.map((p) => p.panel.name).join(ja ? '，' : ', '));
const names = { C: ['立方体', 'cube'], T: ['四面体', 'tetrahedron'], P: ['五面体', 'pentahedron'], O: ['八面体', 'octahedron'] };
const shapes = (ja) => kit.targets.map((t) => (names[t.id[0]]?.[ja ? 0 : 1] ?? '') + ' ' + t.id).join(ja ? '，' : ', ');
const one = plates.length === 1;
const notes = {
  ja: [`試作キット：一枚で${kit.targets.length}つの形（${shapes(true)}），ばね頬継手，一辺 ${edge} mm`, '',
    '■ 内容',
    one ? `パネル ${panels.length} 枚を 1 枚のプレートに並べてあります．` : `パネル ${panels.length} 枚を ${plates.length} 枚のプレートに分けてあります．`,
    ...plateLines(true),
    `折り線の継手が ${creaseCount} 個．外周の辺には継手の片側（ハブかフォーク）が ${leafCount} 個と，灰色の逃げが ${roomCount} 個あります．形ごとに相手のいない継手は，向かい合う辺の逃げに収まります．`,
    `パネルの名前（${kit.code}1，${kit.code}2 …）は，展開図の記号 ${kit.code} と，展開図の上の行から左から右へ振った番号です．番号は内側の面のくぼみで，長いくぼみが 5，丸いくぼみが 1 です（7 なら長い 1 つと丸い 2 つ）．名前は 3MF 内の部品名，配置図，折る順番と同じです．`,
    'sample-hinge.3mf は折り線と外周の辺の継手の試験片です．継手は細い継手の試験片の組 4 と同じ形で，外周の辺の継手だけストッパーまでの余裕が 0.2 mm 多くなっています．印刷は任意です．', '',
    '■ 印刷',
    (one ? 'plate-1.3mf を開いて印刷します．' : 'plate-1.3mf から順に，プレートごとに開いて印刷します．') + 'Bambu Lab P2S，0.4 mm ノズル，0.20mm Standard，Bambu PLA Basic，サポートなし．',
    ...(spread ? ['パネル同士は 10 mm，プレートの縁から 20 mm 以上離し，プレートの中央に寄せてあります．'] : []),
    '外側の面を下にして並べてあります．' + (one ? 'preview-plate-1.png が配置です．' : 'preview-plate-N.png が各プレートの配置です．'), '',
    '■ 組み立て',
    'BUILD-ja.txt と hinge-placement.svg を見てください．赤い数字が外周の辺の番号 1〜14 です．',
    '平らなうちに折り線の継手をすべてつなぎ，作りたい形の「折る順番」に書いたパネルを机に置いて，その順に折ります．',
    'どの辺とどの辺を貼り合わせるかがパズルなので，まず順番を見ずに試すのもよいでしょう．', '',
    '■ 失敗した部品だけを刷り直す',
    `node scripts/reprint.mjs <このフォルダー> ${kit.code}14 ${kit.code}15 のように名前（番号だけでも可）を指定すると，その部品だけを，前回の場所を避けてプレートの中央寄りに置いた 3MF を，このフォルダーの reprint-${kit.code}14-${kit.code}15 に書き出します．名前を指定しなければ，各プレートの部品の名前の図を part-numbers に書き出します．`, '',
    '■ 確かめてほしいこと',
    `・${kit.targets.length}つの形がそれぞれ閉じるか．引っかかったら，形，手順の番号，外周の辺の組（例：1-2）．`,
    '・使わない継手が灰色の逃げに収まり，閉じるのを邪魔しないか．',
    '・外周の辺の継手を爪で外して平らに戻し，別の形に折り直せるか．何度か繰り返して緩くなる継手はないか．',
    '・細いパネルの折り線の継手が無理なく回るか．',
    '・パネル番号のくぼみが読めるか．',
    '・割れた部品があれば，パネルの名前と場所．', ''],
  en: [`Trial kit: one sheet, ${kit.targets.length} shapes (${shapes(false)}), sprung-cheek joints, ${edge} mm edge`, '',
    'CONTENTS',
    one ? `${panels.length} panels on one plate:` : `${panels.length} panels on ${plates.length} plates:`,
    ...plateLines(false),
    `${creaseCount} crease joints. The perimeter edges carry ${leafCount} joint halves (hubs or forks) and ${roomCount} grey rooms. In each shape, a joint half without a partner rests in the room cut in the edge it meets.`,
    `A panel name (${kit.code}1, ${kit.code}2, …) is the mark ${kit.code} of this net and a number running along the rows of the net from the top, left to right. The marks on the inner face give the number: a long slot counts 5 and a round dimple 1, so 7 has one slot and two dimples. The names match the 3MF parts, the map and the folding order.`,
    'sample-hinge.3mf holds a crease joint and a seam joint. The joint is pair 4 of the narrow coupon; the seam joint has 0.2 mm more travel before its stop. Printing it is optional.', '',
    'PRINTING',
    (one ? 'Open and print plate-1.3mf. ' : 'Open and print each plate on its own, starting with plate-1.3mf. ') + 'Bambu Lab P2S, 0.4 mm nozzle, 0.20mm Standard, Bambu PLA Basic, no supports.',
    ...(spread ? ['The panels keep 10 mm apart and at least 20 mm from the rim of the plate, gathered in its middle.'] : []),
    'The panels lie outer face down. ' + (one ? 'preview-plate-1.png shows the plate.' : 'preview-plate-N.png shows each plate.'), '',
    'ASSEMBLY',
    'See BUILD-en.txt and hinge-placement-en.svg. The red numbers 1 to 14 are the perimeter edges.',
    'Join every crease while the sheet is flat, keep the panel named in the folding order for the shape you want on the table and fold in that order.',
    'Which edges meet is the puzzle, so you may like to try without the folding order first.', '',
    'REPRINTING FAILED PARTS',
    `node scripts/reprint.mjs <this folder> ${kit.code}14 ${kit.code}15 (or just the numbers) writes those parts alone to reprint-${kit.code}14-${kit.code}15 in this folder, on a fresh plate near its middle and away from where they failed. Without part names it writes a map of every plate with its part names to part-numbers.`, '',
    'PLEASE CHECK',
    `- Does each of the ${kit.targets.length} shapes close? If something catches: the shape, the step and the seam (for example 1-2).`,
    '- Do the unused joints rest in their grey rooms without getting in the way?',
    '- Can you open the seams with a fingernail, flatten the sheet and fold another shape? Does any joint loosen after several refolds?',
    '- Do the crease joints on slim panels turn freely?',
    '- Can you read the panel marks?',
    '- Any broken part: panel name and where.', ''],
};
for (const [lang, lines] of Object.entries(notes)) await writeFile(join(out, `TRIAL-${lang}.txt`), lines.join('\n'));
console.log(`wrote ${out} in ${((Date.now() - started) / 1000).toFixed(0)} s`);
