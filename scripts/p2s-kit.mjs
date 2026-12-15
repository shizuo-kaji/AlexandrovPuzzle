// Write the app's double-cone hinge kit (cone) or TPU snap-link kit (snap)
// as a trial kit for the Bambu P2S: plates that keep clear of the wipe zone
// and leave room around the panels, then previews, maps, the samples, the
// paper template and notes.
// Usage: node scripts/p2s-kit.mjs cone|snap [patterns = C0,T0,Q0,P0,O0] [edge mm = 60 or 80] [dir]
// The directory must not exist yet, so a printed kit is never overwritten.
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { getPattern } from '../web/geometry.js';
import { area } from '../web/geometry/polygons.js';
import { kitFileLabel, resolvePrintDesign } from '../web/export-design.js';
import { buildKitParts } from '../web/kits.js';
import { binarySTL, createNetPDF } from '../web/fabrication.js';
import { createPlaced3MF } from '../web/three-mf.js';
import { instructionsText } from '../web/build-guide.js';
import { convexHull } from '../web/print-bed.js';
import { bedPoint } from '../web/panel-packing.js';
import { nestOnBed } from '../web/bed-nesting.js';
import { render } from './render-mesh.mjs';

const [kind, list = 'C0,T0,Q0,P0,O0', edgeArg, dirArg] = process.argv.slice(2);
if (!['cone', 'snap'].includes(kind)) throw new Error('Usage: node scripts/p2s-kit.mjs cone|snap [patterns] [edge mm] [dir]');
const method = kind === 'cone' ? 'hinge' : 'snap', style = kind === 'cone' ? 'cone' : undefined;
const edge = Number(edgeArg ?? (kind === 'cone' ? 60 : 80));
const ids = list.split(',');
const root = fileURLToPath(new URL('../', import.meta.url));
const out = dirArg ?? join(root, 'dist', `${ids.join('-')}-${kitFileLabel(method, style)}-${edge}mm-p2s`);
if (existsSync(out)) throw new Error(`${out} exists: choose another directory`);

// Bambu P2S: a 256 mm bed whose back edge keeps x 153 to 216 mm, y over
// 235 mm, clear for wiping the nozzle. A full plate packed 6 mm apart and
// 6 mm from the rim failed as spaghetti, so nested panels keep 10 mm apart,
// 20 mm in from the rim and 15 mm clear of the wipe zone.
const BED = 256, WIPE = [[153, 235], [216, BED]];
const ROOMY = { rim: 20, pitch: 10, wipe: [[153 - 15, 235 - 15], [216 + 15, BED]] };

const started = Date.now();
const selections = Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
const request = { format: 'kit', method, target: ids[0], patterns: ids, selections, edgeMm: edge, lang: 'ja', paper: 'A4', fileType: 'stl' };
if (style) request.hingeSettings = { style };
const { net, options } = resolvePrintDesign(request);
const { parts, files: maps, details, panelSplits } = await buildKitParts(method, net, options, false, true);
// Panels as every kit names them (see web/panel-names.js): code + number.
const code = details.panelCode;
const named = async (part) => {
  const all = await triangles(parts[part]), { counts, names } = panelSplits[part];
  let first = 0;
  return counts.map((count, i) => {
    const tris = all.slice(first, first += count);
    return { name: names[i], number: Number(names[i].slice(code.length)), tris, hull: footprint(tris) };
  });
};

async function triangles(blob) {
  const b = Buffer.from(await blob.arrayBuffer()), n = b.readUInt32LE(80), tris = [];
  for (let t = 0; t < n; t++) {
    const o = 84 + t * 50 + 12;
    tris.push([0, 1, 2].map((v) => [0, 1, 2].map((c) => b.readFloatLE(o + v * 12 + c * 4))));
  }
  return tris;
}
// Closed shells joined by shared vertices, in the order they first appear.
function shells(tris) {
  const parent = new Map(), key = (p) => p.join(',');
  const find = (k) => { while (parent.get(k) !== k) k = parent.get(k); return k; };
  for (const t of tris) for (const p of t) if (!parent.has(key(p))) parent.set(key(p), key(p));
  for (const t of tris) for (const p of t.slice(1)) parent.set(find(key(p)), find(key(t[0])));
  const groups = new Map();
  for (const t of tris) {
    const r = find(key(t[0]));
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r).push(t);
  }
  return [...groups.values()];
}
const footprint = (tris) => convexHull(tris.flat().map(([x, y]) => [x, y]));
const extent = (polys) => {
  const pts = polys.flat();
  return { lo: [0, 1].map((k) => Math.min(...pts.map((p) => p[k]))), hi: [0, 1].map((k) => Math.max(...pts.map((p) => p[k]))) };
};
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
const moved = (tris, pose) => tris.map((t) => t.map((p) => [...bedPoint(pose, p), p[2]]));
// Centre a group of parts on the bed as they lie, turned by quarter turns
// only if it must be (and may be) to clear the rim and the wipe zone.
function centred(items, rim, wipe, turns = 4) {
  for (let q = 0; q < turns; q++) {
    const cos = Math.round(Math.cos(q * Math.PI / 2)), sin = Math.round(Math.sin(q * Math.PI / 2));
    const turned = items.map((item) => item.hull.map((p) => bedPoint({ cos, sin, dx: 0, dy: 0 }, p)));
    const { lo, hi } = extent(turned);
    const dx = (BED - hi[0] - lo[0]) / 2, dy = (BED - hi[1] - lo[1]) / 2;
    const placed = turned.map((hull) => hull.map(([x, y]) => [x + dx, y + dy]));
    const box = extent(placed);
    if (Math.min(...box.lo, BED - box.hi[0], BED - box.hi[1]) < rim) continue;
    if (placed.some((hull) => meets(hull, wipe))) continue;
    return { pose: { cos, sin, dx, dy }, size: [hi[0] - lo[0], hi[1] - lo[1]] };
  }
  throw new Error(`${items.length} parts do not fit the bed ${rim} mm in from its rim`);
}

const palette = [[110, 150, 215], [232, 158, 88], [120, 190, 130], [210, 120, 150], [170, 140, 210], [220, 200, 100],
  [100, 190, 200], [200, 150, 110], [150, 170, 90], [230, 130, 110]];
const color = (number) => palette[(number - 1) % palette.length];
const frame = [[0, 0], [BED, 0], [BED, BED], [0, BED]].map(([x, y]) => [x, y, -0.2]);
const bedTris = [[frame[0], frame[1], frame[2]], [frame[0], frame[2], frame[3]]];
const preview = (pieces) => render([...pieces, { tris: bedTris, color: [235, 235, 235] }], { azimuth: 0, elevation: 90, width: 900, height: 900 });
const mesh = (name, tris) => {
  const index = new Map(), vertices = [], list = [];
  for (const t of tris) for (const p of t) {
    const key = p.join(',');
    if (!index.has(key)) {
      index.set(key, vertices.length);
      vertices.push(p.map((x) => Math.fround(x)));
    }
    list.push(index.get(key));
  }
  return { name, vertices, triangles: Uint32Array.from(list) };
};
// A plate map: the bed seen from above, every panel with its name.
function plateMap(title, panels, ja) {
  const dec = (x) => Number(x.toFixed(2)), s = 0.8, pad = 12, flip = ([x, y]) => [pad + x * s, pad + 10 + (BED - y) * s];
  const w = BED * s + 2 * pad, h = BED * s + 2 * pad + 10;
  const svg = [`<svg xmlns="http://www.w3.org/2000/svg" width="${dec(w)}mm" height="${dec(h)}mm" viewBox="0 0 ${dec(w)} ${dec(h)}" font-family="sans-serif" fill="#242b29">`,
    '<rect width="100%" height="100%" fill="white"/>',
    `<text x="${pad}" y="${pad + 2}" font-size="4.2" font-weight="bold">${title}</text>`,
    `<rect x="${pad}" y="${pad + 10}" width="${dec(BED * s)}" height="${dec(BED * s)}" fill="#f2f1ec" stroke="#888" stroke-width="0.3"/>`];
  const [a, b] = [flip([WIPE[0][0], WIPE[1][1]]), flip([WIPE[1][0], WIPE[0][1]])];
  svg.push(`<rect x="${dec(a[0])}" y="${dec(a[1])}" width="${dec(b[0] - a[0])}" height="${dec(b[1] - a[1])}" fill="#e3d9d0"/>`);
  svg.push(`<text x="${dec((a[0] + b[0]) / 2)}" y="${dec(b[1] - 3)}" font-size="2.6" text-anchor="middle" fill="#8a6d55">${ja ? 'ノズル拭き取り域' : 'nozzle wipe zone'}</text>`);
  svg.push(`<text x="${dec(pad + BED * s / 2)}" y="${dec(h - 3)}" font-size="3" text-anchor="middle">${ja ? '手前（上から見た図）' : 'front (seen from above)'}</text>`);
  for (const { number, name, hull } of panels) {
    const pts = hull.map(flip);
    const c = pts.reduce(([x, y], p) => [x + p[0] / pts.length, y + p[1] / pts.length], [0, 0]);
    svg.push(`<polygon points="${pts.map((p) => p.map(dec).join(',')).join(' ')}" fill="rgb(${color(number)})" fill-opacity="0.35" stroke="#45443c" stroke-width="0.3"/>`);
    svg.push(`<text x="${dec(c[0])}" y="${dec(c[1] + 1.6)}" font-size="4.2" text-anchor="middle" font-weight="bold">${name}</text>`);
  }
  svg.push('</svg>');
  return svg.join('\n');
}

await mkdir(out, { recursive: true });
const written = [];
const write = async (name, data) => {
  await writeFile(join(out, name), typeof data === 'string' ? data : Buffer.from(data instanceof Blob ? await data.arrayBuffer() : data));
  written.push(name);
};
const write3MF = async (name, groups) => write(name, await createPlaced3MF(groups));
// Parts that print on their own plate as they come, centred.
async function single(name, tris, label) {
  const items = shells(tris).map((t) => ({ tris: t, hull: footprint(t) }));
  const { pose } = centred(items, 10, ROOMY.wipe);
  await write3MF(name + '.3mf', items.map((item, k) => mesh(items.length > 1 ? `${label}-${k + 1}` : label, moved(item.tris, pose))));
}

let plates;
if (kind === 'cone') {
  // Panels named as on hinge-placement.svg.
  const panels = await named('panels-hinged.stl');
  // Deal the panels by decreasing hull area, each to the plate with the
  // least area so far, nest every plate with room and centre it. One more
  // plate if they do not fit.
  for (let count = 2; !plates; count++) {
    const loads = Array.from({ length: count }, () => ({ members: [], area: 0 }));
    for (const panel of [...panels].sort((a, b) => Math.abs(area(b.hull)) - Math.abs(area(a.hull)))) {
      const plate = loads.reduce((a, b) => (b.area < a.area ? b : a));
      plate.members.push(panel);
      plate.area += Math.abs(area(panel.hull));
    }
    const nests = loads.map(({ members }) => nestOnBed(members.map((p) => p.hull), { width: BED, rim: ROOMY.rim, pitch: ROOMY.pitch, keepOut: [ROOMY.wipe], trials: 20 }));
    if (nests.some((nest) => !nest)) continue;
    plates = loads.map(({ members }, k) => {
      const items = members.map((panel, j) => ({ ...panel, tris: moved(panel.tris, nests[k].poses[j]), hull: panel.hull.map((p) => bedPoint(nests[k].poses[j], p)) }));
      const { pose, size } = centred(items, ROOMY.rim, ROOMY.wipe);
      return { size, panels: items.map((item) => ({ ...item, tris: moved(item.tris, pose), hull: item.hull.map((p) => bedPoint(pose, p)) })).sort((a, b) => a.number - b.number) };
    });
  }
  await single('sample-hinge', await triangles(parts['sample-hinge.stl']), 'sample');
} else {
  // The panels lie as on snap-placement.svg, 2.8 mm apart, its top at the
  // back of the bed. The flat sheet is larger than the bed, so it goes on two
  // plates, cut between the second and third rows of squares: the top square
  // and the row with both arms on one plate, the two squares below on the
  // other. Neither plate is turned, so the drawing still applies.
  const panels = await named('panels-rigid.stl');
  const middle = (panel) => panel.hull.reduce((s, p) => s + p[1], 0) / panel.hull.length;
  const groups = [panels.filter((p) => middle(p) >= 2 * edge), panels.filter((p) => middle(p) < 2 * edge)];
  plates = groups.map((members) => {
    const { pose, size } = centred(members, 8, ROOMY.wipe, 1);
    return { size, panels: members.map((item) => ({ ...item, tris: moved(item.tris, pose), hull: item.hull.map((p) => bedPoint(pose, p)) })) };
  });
  await single('links-TPU', await triangles(parts['links-TPU.stl']), 'link');
  await single('sample-rigid', await triangles(parts['sample-rigid.stl']), 'sample-plate');
  await single('sample-TPU', await triangles(parts['sample-TPU.stl']), 'sample-link');
}

for (const [k, plate] of plates.entries()) {
  const base = `plate-${k + 1}`;
  await write3MF(base + '.3mf', plate.panels.map(({ name, tris }) => mesh(name, tris)));
  await write(`preview-${base}.png`, preview(plate.panels.map(({ number, tris }) => ({ tris, color: color(number) }))));
  if (kind === 'cone') {
    await write(`${base}-map.svg`, plateMap(`plate-${k + 1}：パネルの名前（hinge-placement.svg と同じ）`, plate.panels, true));
    await write(`${base}-map-en.svg`, plateMap(`plate-${k + 1}: panel names (as on hinge-placement.svg)`, plate.panels, false));
  } else {
    await write(`${base}-map.svg`, plateMap(`plate-${k + 1}：パネルの名前（snap-placement.svg の数字はボタンの番号で，別のものです）`, plate.panels, true));
    await write(`${base}-map-en.svg`, plateMap(`plate-${k + 1}: panel names (the numbers on snap-placement.svg are stud numbers)`, plate.panels, false));
  }
  const box = extent(plate.panels.map((p) => p.hull));
  console.log(`${base}: ${plate.size.map((s) => s.toFixed(1)).join(' x ')} mm, rim ${Math.min(...box.lo, BED - box.hi[0], BED - box.hi[1]).toFixed(1)} mm, ${plate.panels.length} panels`);
}
for (const [name, blob] of Object.entries(maps)) await write(name, blob);
const guideTargets = ids.map(getPattern);
await write('template.pdf', createNetPDF(net, { ...options, targets: guideTargets }));
details.patterns = ids;
details.completeTargets = guideTargets.filter((target) => options.completeTargets?.includes(target));
details.files = [...written];
for (const lang of ['ja', 'en']) await write(`BUILD-${lang}.txt`, instructionsText(method, lang, details));

// Notes for the trial print.
const names = { C: ['立方体', 'cube'], T: ['四面体', 'tetrahedron'], Q: ['二重四角形', 'doubly covered square'], P: ['五面体', 'pentahedron'], O: ['八面体', 'octahedron'] };
const shapes = (ja) => ids.map((id) => (names[id[0]]?.[ja ? 0 : 1] ?? '') + ' ' + id).join(ja ? '，' : ', ');
const plateLines = (ja) => plates.map((plate, k) => (ja ? `  plate-${k + 1}：` : `  plate-${k + 1}: `) + plate.panels.map((p) => p.name).join(ja ? '，' : ', '));
const notes = kind === 'cone' ? {
  ja: [`試作キット：両端円錐ヒンジ，${ids.length}つの形（${shapes(true)}），一辺 ${edge} mm`, '',
    '■ 内容',
    `パネル ${plates.reduce((n, p) => n + p.panels.length, 0)} 枚を ${plates.length} 枚のプレートに分けてあります．`, ...plateLines(true),
    '形はアプリの最新版と同じです．X1C 用だった 2 プレート版から，P2S のノズル拭き取り域を避け，余白を広げて並べ直しました．',
    `パネルの名前（${code}1，${code}2 …）は，展開図の記号 ${code} と，展開図の上の行から左から右へ振った番号です．パネルには刻印がないので，プレートから外す前に plate-N-map.svg を見て名前か番号を書いてください．名前は hinge-placement.svg の組立配置，3MF 内の部品名と同じです．`,
    'sample-hinge.3mf はヒンジと外周の留め具の試験片です．先に印刷して，押し込みと外しの固さを確かめてください．', '',
    '■ 印刷',
    'plate-1.3mf から順に，プレートごとに開いて印刷します．Bambu Lab P2S，0.4 mm ノズル，0.20mm Standard，Bambu PLA Basic，サポートなし．',
    'パネル同士は 10 mm，プレートの縁から 20 mm 以上離し，プレートの中央に寄せてあります．preview-plate-N.png が各プレートの配置です．', '',
    '■ 組み立て',
    'BUILD-ja.txt と hinge-placement.svg を見てください．', '',
    '■ 失敗した部品だけを刷り直す',
    `node scripts/reprint.mjs <このフォルダー> ${code}14 ${code}15 のように名前（番号だけでも可）を指定すると，その部品だけを，前回の場所を避けてプレートの中央寄りに置いた 3MF を，このフォルダーの reprint-${code}14-${code}15 に書き出します．名前を指定しなければ，各プレートの部品の名前の図を part-numbers に書き出します．`, '',
    '■ 確かめてほしいこと',
    `・${ids.length}つの形がそれぞれ閉じるか．引っかかったら，形と場所．`,
    '・ヒンジを押し込む力と，外す力．緩すぎるか固すぎるヒンジはないか．',
    '・外周の留め具が閉じた形を保つか．外して別の形に折り直せるか．',
    '・割れた部品があれば，パネルの名前と場所．', ''],
  en: [`Trial kit: double-cone hinges, ${ids.length} shapes (${shapes(false)}), ${edge} mm edge`, '',
    'CONTENTS',
    `${plates.reduce((n, p) => n + p.panels.length, 0)} panels on ${plates.length} plates:`, ...plateLines(false),
    'The parts are those of the latest version in the app. They were laid out again from the two-plate version for the X1C, clear of the nozzle wipe zone of the P2S and with more room.',
    `A panel name (${code}1, ${code}2, …) is the mark ${code} of this net and a number running along the rows of the net from the top, left to right. The panels carry no marks, so before taking them off the plate, write the names or numbers on them from plate-N-map-en.svg. The names are those of the assembled net on hinge-placement.svg and of the 3MF parts.`,
    'sample-hinge.3mf holds a hinge and a perimeter latch. Print it first to judge how hard they press in and come apart.', '',
    'PRINTING',
    'Open and print each plate on its own, starting with plate-1.3mf. Bambu Lab P2S, 0.4 mm nozzle, 0.20mm Standard, Bambu PLA Basic, no supports.',
    'The panels keep 10 mm apart and at least 20 mm from the rim of the plate, gathered in its middle. preview-plate-N.png shows each plate.', '',
    'ASSEMBLY',
    'See BUILD-en.txt and hinge-placement.svg.', '',
    'REPRINTING FAILED PARTS',
    `node scripts/reprint.mjs <this folder> ${code}14 ${code}15 (or just the numbers) writes those parts alone to reprint-${code}14-${code}15 in this folder, on a fresh plate near its middle and away from where they failed. Without part names it writes a map of every plate with its part names to part-numbers.`, '',
    'PLEASE CHECK',
    `- Does each of the ${ids.length} shapes close? If something catches: the shape and where.`,
    '- How hard do the hinges press in and come apart? Is any too loose or too tight?',
    '- Do the perimeter latches hold a closed shape? Can you open them and fold another shape?',
    '- Any broken part: panel name and where.', ''],
} : {
  ja: [`試作キット：TPU スナップリンク，${ids.length}つの形（${shapes(true)}），一辺 ${edge} mm`, '',
    '■ 内容',
    `硬いパネル ${plates.reduce((n, p) => n + p.panels.length, 0)} 枚（PLA）と，柔らかいリンク ${details.hingeLinks + details.seamLinks} 本（TPU）です．`,
    `折り線のリンクが ${details.hingeLinks} 本，外周を留めるリンクが ${details.seamLinks} 本です．リンクはどれも同じ形です．`,
    `${ids.length}つの形を一枚で作ると，一辺 75 mm ではボタンとリンクが細いパネルに収まらず，76 mm から収まります．ここでは ${edge} mm にしました．`,
    'パネルは snap-placement.svg と同じ並びで，すき間 2.8 mm で置いてあります．図の上がプレートの奥です．一枚の展開図はプレートより大きいので，上から 2 段目と 3 段目の間でおおよそ 2 つに分けました．',
    '  plate-1：上の正方形と両腕のある段', '  plate-2：下の正方形 2 つ',
    'プレートから外したら，印刷したときの向きのまま，plate-1 の手前に plate-2 を並べると snap-placement.svg と同じ並びになります．',
    `パネルの名前（${code}1，${code}2 …）は，展開図の記号 ${code} と，展開図の上の行から左から右へ振った番号です．plate-N-map.svg にあり，3MF 内の部品名と同じです．snap-placement.svg の数字はボタンの番号で，パネルの番号とは別です．`,
    'sample-rigid.3mf と sample-TPU.3mf は試験片（ボタン付きの板 2 枚とリンク 1 本）です．先に印刷して，リンクのはめ外しを確かめてください．', '',
    '■ 印刷',
    'パネル：plate-1.3mf，plate-2.3mf，sample-rigid.3mf．Bambu Lab P2S，0.4 mm ノズル，0.20mm Standard，Bambu PLA Basic，サポートなし，ボタンを上に．',
    'リンク：links-TPU.3mf，sample-TPU.3mf．TPU（Bambu TPU 95A など）．TPU は AMS を通さず，外部スプールから送ってください．',
    'preview-plate-N.png が各プレートの配置です．', '',
    '■ 組み立て',
    'BUILD-ja.txt と snap-placement.svg を見てください．緑の線ごとにリンクを 1 本はめ，外周は作る形の行にある番号のボタン同士をつなぎます．', '',
    '■ 失敗した部品だけを刷り直す',
    `node scripts/reprint.mjs <このフォルダー> ${code}14 ${code}15 のように名前（番号だけでも可）を指定すると，その部品だけを，前回の場所を避けてプレートの中央寄りに置いた 3MF を，このフォルダーの reprint-${code}14-${code}15 に書き出します．名前を指定しなければ，各プレートの部品の名前の図を part-numbers に書き出します．`, '',
    '■ 確かめてほしいこと',
    '・リンクの穴がボタンの頭を越えてはまるか．はめる力と外す力．',
    `・${ids.length}つの形がそれぞれ閉じるか．特に二重四角形 Q0 のように 180° 折り返す折り線で，リンクのくびれが切れたり伸びきったりしないか．`,
    '・細いパネルのボタンがリンクを引いたときに折れないか．',
    '・割れた部品があれば，場所．', ''],
  en: [`Trial kit: TPU snap links, ${ids.length} shapes (${shapes(false)}), ${edge} mm edge`, '',
    'CONTENTS',
    `${plates.reduce((n, p) => n + p.panels.length, 0)} rigid panels (PLA) and ${details.hingeLinks + details.seamLinks} soft links (TPU).`,
    `${details.hingeLinks} links join creases and ${details.seamLinks} close the perimeter. All links are the same.`,
    `For one sheet with the ${ids.length} shapes, the studs and links do not fit the slim panels at a 75 mm edge but do from 76 mm. This kit is ${edge} mm.`,
    'The panels lie as on snap-placement.svg, 2.8 mm apart, the top of the drawing at the back of the plate. The sheet is larger than the plate, so it is cut roughly between the second and third rows of squares.',
    '  plate-1: the top square and the row with both arms', '  plate-2: the two squares below',
    'Off the plates, keep the panels the way they printed and put plate-2 in front of plate-1: they then lie as on snap-placement.svg.',
    `A panel name (${code}1, ${code}2, …) is the mark ${code} of this net and a number running along the rows of the net from the top, left to right. The names are on plate-N-map-en.svg and are those of the 3MF parts. The numbers on snap-placement.svg are those of the studs, not of the panels.`,
    'sample-rigid.3mf and sample-TPU.3mf are the sample: two studded plates and one link. Print them first to judge how the links snap on and off.', '',
    'PRINTING',
    'Panels: plate-1.3mf, plate-2.3mf, sample-rigid.3mf. Bambu Lab P2S, 0.4 mm nozzle, 0.20mm Standard, Bambu PLA Basic, no supports, studs up.',
    'Links: links-TPU.3mf, sample-TPU.3mf, in TPU (for example Bambu TPU 95A), fed from the external spool rather than the AMS.',
    'preview-plate-N.png shows each plate.', '',
    'ASSEMBLY',
    'See BUILD-en.txt and snap-placement.svg. Fit one link across each green line; for the perimeter, join the numbered studs in the row of your shape.', '',
    'REPRINTING FAILED PARTS',
    `node scripts/reprint.mjs <this folder> ${code}14 ${code}15 (or just the numbers) writes those parts alone to reprint-${code}14-${code}15 in this folder, on a fresh plate near its middle and away from where they failed. Without part names it writes a map of every plate with its part names to part-numbers.`, '',
    'PLEASE CHECK',
    '- Do the link eyes pass over the stud heads? How hard do the links go on and come off?',
    `- Does each of the ${ids.length} shapes close? Above all at the creases that turn through 180°, as in the doubly covered square Q0: does the narrow waist of a link tear or overstretch?`,
    '- Do the studs on slim panels hold when a link pulls?',
    '- Any broken part: where.', ''],
};
for (const [lang, lines] of Object.entries(notes)) await write(`TRIAL-${lang}.txt`, lines.join('\n'));
console.log(`wrote ${out} in ${((Date.now() - started) / 1000).toFixed(0)} s`);
