// Write a full sprung-cheek kit for one pattern: 3MF with one named object per
// panel, STL, previews and build notes.
// Usage: node scripts/sprung-kit.mjs [pattern = C0] [edge mm = 60] [dir]
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { getPattern } from '../web/geometry.js';
import { foldedFrameAt } from '../web/folded-print.js';
import { binarySTL } from '../web/fabrication.js';
import { createPlaced3MF } from '../web/three-mf.js';
import { manifoldReport } from '../web/csg.js';
import { createSprungKit } from '../web/sprung-kit.js';
import { render } from './render-mesh.mjs';

const [id = 'C0', edge = '60'] = process.argv.slice(2);
const root = fileURLToPath(new URL('../', import.meta.url));
const out = process.argv[4] ?? join(root, 'dist', `sprung-kit-${id}-${edge}`);
await mkdir(out, { recursive: true });

const started = Date.now();
const kit = createSprungKit(getPattern(id), { edgeMm: Number(edge) });
const panels = [...kit.panels].sort((a, b) => a.number - b.number);
for (const panel of panels) {
  const report = manifoldReport(panel.tris);
  if (report.open) throw new Error(`Panel ${panel.name} is not closed`);
}
console.log(`${id} at ${edge} mm: ${panels.length} panels, ${kit.joints.length} joints, ${Date.now() - started} ms`);

// Centre the packed sheet on a 256 mm bed (Bambu P2S, X1, P1 and A1).
const BED = 256;
const all = panels.flatMap((p) => p.placed.flat());
const extent = [0, 1].map((k) => all.reduce(([lo, hi], p) => [Math.min(lo, p[k]), Math.max(hi, p[k])], [Infinity, -Infinity]));
const size = extent.map(([lo, hi]) => hi - lo);
if (size.some((s) => s > BED - 10)) throw new Error(`The sheet is ${size.map((s) => s.toFixed(0)).join(' x ')} mm: too big for one bed`);
const shift = extent.map(([lo, hi]) => BED / 2 - (lo + hi) / 2);
for (const panel of panels) panel.placed = panel.placed.map((t) => t.map(([x, y, z]) => [x + shift[0], y + shift[1], z]));
console.log(`sheet ${size.map((s) => s.toFixed(1)).join(' x ')} mm`);
const name = `sprung-kit-${id}-${edge}`;
const stl = binarySTL(panels.flatMap((p) => p.placed), `${id} sprung-cheek kit`);
await writeFile(join(out, name + '.stl'), Buffer.from(await stl.arrayBuffer()));
const groups = panels.map((panel) => {
  const index = new Map(), vertices = [], triangles = [];
  for (const t of panel.placed) for (const p of t) {
    const key = p.join(',');
    if (!index.has(key)) {
      index.set(key, vertices.length);
      vertices.push(p.map((x) => Math.fround(x)));
    }
    triangles.push(index.get(key));
  }
  return { name: panel.name, vertices, triangles: Uint32Array.from(triangles) };
});
await writeFile(join(out, name + '.3mf'), Buffer.from(await (await createPlaced3MF(groups)).arrayBuffer()));

// Previews: the bed, the half-folded net and the closed shape cut open.
const palette = [[110, 150, 215], [232, 158, 88], [120, 190, 130], [210, 120, 150], [170, 140, 210], [220, 200, 100],
  [100, 190, 200], [200, 150, 110], [150, 170, 90], [230, 130, 110]];
const color = (panel) => palette[(panel.number - 1) % palette.length];
const folded = (progress) => {
  const at = foldedFrameAt(kit.target, kit.mm, progress);
  return panels.map((panel) => {
    const frame = at(panel.interior);
    return { tris: panel.tris.map((t) => t.map(([x, y, z]) => frame([x, y], z - kit.L.plate))), color: color(panel) };
  });
};
const views = {
  'preview-bed.png': [panels.map((p) => ({ tris: p.placed, color: color(p) })), { azimuth: 0, elevation: 90, width: 1100, height: 1000 }],
  'preview-bed-angle.png': [panels.map((p) => ({ tris: p.placed, color: color(p) })), { azimuth: -25, elevation: 50, width: 1200, height: 900 }],
};
if (kit.target) {
  views['preview-folding.png'] = [folded(0.55), { azimuth: -30, elevation: 35, width: 1100, height: 900 }];
  views['preview-folded.png'] = [folded(1), { azimuth: -35, elevation: 30, width: 900, height: 800 }];
}
for (const [file, [draw, view]] of Object.entries(views)) await writeFile(join(out, file), render(draw, view));

// Placement drawing of the flat net, seen from the inner side as on the bed.
function placementSVG() {
  const pts = panels.flatMap((p) => p.loop);
  const lo = [0, 1].map((k) => Math.min(...pts.map((p) => p[k]))), hi = [0, 1].map((k) => Math.max(...pts.map((p) => p[k])));
  const m = 18, s = 3, W = (hi[0] - lo[0]) * s + 2 * m, H = (hi[1] - lo[1]) * s + 2 * m;
  const X = (p) => (m + (p[0] - lo[0]) * s).toFixed(1), Y = (p) => (m + (hi[1] - p[1]) * s).toFixed(1);
  const at = (p) => `x="${X(p)}" y="${Y(p)}"`;
  const local = (f, u, v) => [f.o[0] + u * f.x[0] + v * f.y[0], f.o[1] + u * f.x[1] + v * f.y[1]];
  const out = [`<svg xmlns="http://www.w3.org/2000/svg" width="${W.toFixed(0)}" height="${H.toFixed(0)}" viewBox="0 0 ${W.toFixed(0)} ${H.toFixed(0)}" font-family="Helvetica, Arial, sans-serif">`,
    `<rect width="100%" height="100%" fill="white"/>`];
  for (const p of panels) {
    const [r, g, b] = color(p);
    out.push(`<polygon points="${p.loop.map((q) => X(q) + ',' + Y(q)).join(' ')}" fill="rgb(${r},${g},${b})" fill-opacity="0.35" stroke="#333" stroke-width="1.2"/>`);
  }
  for (const j of kit.joints) {
    const L = kit.kinds[j.kind].L, f = j.B.frame;
    const rect = [[-L.xOuter, 0], [L.xOuter, 0], [L.xOuter, L.legEnd], [-L.xOuter, L.legEnd]].map(([u, v]) => local(f, u, v));
    out.push(`<polygon points="${rect.map((q) => X(q) + ',' + Y(q)).join(' ')}" fill="none" stroke="#555" stroke-width="0.8" stroke-dasharray="3 2"/>`);
    const hub = local(j.A.frame, 0, -2.5);
    out.push(`<circle cx="${X(hub)}" cy="${Y(hub)}" r="5" fill="#222"/>`);
    if (j.kind === 'seam') for (const side of ['A', 'B']) {
      const q = local(j[side].frame, 0, side === 'A' ? -7 : 8);
      out.push(`<text ${at(q)} font-size="15" font-weight="bold" fill="#b00" text-anchor="middle" dominant-baseline="middle">${j.task.label}</text>`);
    }
  }
  for (const p of panels) {
    const c = p.loop.reduce((acc, q) => [acc[0] + q[0] / p.loop.length, acc[1] + q[1] / p.loop.length], [0, 0]);
    out.push(`<text ${at(c)} font-size="34" font-weight="bold" fill="#222" text-anchor="middle" dominant-baseline="middle">${p.name}</text>`);
  }
  for (const t of kit.tasks.filter((t) => t.kind === 'crease')) {
    const step = kit.steps.find((s) => {
      const moving = panels.find((p) => p.name === s.panel);
      return t.panels.includes(moving) && t.panels.some((p) => p.step === moving.step - 1 || p === moving);
    });
    const mid = [(t.a[0] + t.b[0]) / 2, (t.a[1] + t.b[1]) / 2];
    const label = kit.target.creases.find((c) => {
      const a = c.a.map((v) => v * kit.mm), b = c.b.map((v) => v * kit.mm);
      const cross = (u, v) => u[0] * v[1] - u[1] * v[0], d = [b[0] - a[0], b[1] - a[1]];
      return Math.abs(cross([mid[0] - a[0], mid[1] - a[1]], d)) < 1e-6 * Math.hypot(...d) &&
        (mid[0] - a[0]) * d[0] + (mid[1] - a[1]) * d[1] > 0 && (mid[0] - b[0]) * d[0] + (mid[1] - b[1]) * d[1] < 0;
    })?.id ?? '';
    void step;
    out.push(`<text ${at(mid)} font-size="13" fill="#036" text-anchor="middle" dominant-baseline="middle" stroke="white" stroke-width="3" paint-order="stroke">${label}</text>`);
  }
  out.push(`<text x="${m}" y="${(H - 5).toFixed(0)}" font-size="11" fill="#444">${id} ${edge} mm, inner side up. Black dot: hub (A). Dashed box: forks and sprung cheeks (B). Red letters: seams. Blue: creases.</text>`);
  out.push('</svg>');
  return out.join('\n');
}
if (kit.target) await writeFile(join(out, 'placement.svg'), placementSVG());

// Build and test notes.
const creaseCount = kit.joints.filter((j) => j.kind === 'crease').length, seamCount = kit.joints.length - creaseCount;
const S = kit.kinds.seam.L, C = kit.kinds.crease.L;
const stepLines = (ja) => kit.steps.map((s, i) => {
  const moving = panels.find((p) => p.name === s.panel);
  const flat = panels.filter((p) => p.step > moving.step && kit.target.tree[p.step] && panels.find((q) => q.target === kit.target.tree[p.step].parent) === moving);
  const closes = s.closes.length ? (ja ? `継ぎ目 ${s.closes.join('，')} が閉じる．` : ` Closes seam${s.closes.length > 1 ? 's' : ''} ${s.closes.join(', ')}.`) : '';
  const rest = flat.length ? (ja ? `（${flat.map((p) => p.name).join('，')} は ${s.panel} と平らなまま）` : ` (${flat.map((p) => p.name).join(', ')} stays flat with ${s.panel}.)`) : '';
  return ja ? `  ${i + 1}. 折り目 ${s.crease} で ${s.panel} を折る．${closes}${rest}` : `  ${i + 1}. Fold ${s.panel} on crease ${s.crease}.${closes}${rest}`;
});
const notes = {
  ja: [`${id} 試作キット：ばね頬継手，1 辺 ${edge} mm`, '',
    '■ 内容',
    `${kit.code}1〜${kit.code}${panels.length} の ${panels.length} 枚．番号は内側の面のくぼみで表します（3MF 内の名前も同じ）．`,
    `継手は ${kit.joints.length} 個：折り目に ${creaseCount} 個，継ぎ目に ${seamCount} 個．`,
    `どれも試験片の中央の組（e = ${C.engagement.toFixed(2)} mm）と同じ形です．継ぎ目の継手だけ，ばね頬の逃げ幅を ${C.travel.toFixed(2)} mm から ${S.travel.toFixed(2)} mm に増やしてあります．`, '',
    '■ 印刷',
    'Bambu Lab P2S，0.4 mm ノズル，0.20mm Standard，Bambu PLA Basic．サポートなし．',
    '外側の面を下にして並べてあります（試しスライス：約 1 時間 38 分，46 g）．', '',
    '■ 1．折り目をつなぐ（平らなまま）',
    'placement.svg のとおりにパネルを並べます．ハブ（黒丸，ピンの付いた円筒）の付いたパネルを，フォーク側（点線の枠）のパネルの上から押し込むと「ぱちっ」と入ります．',
    'このときは，どの角度からでも押し込めます．', '',
    '■ 2．折る順番と継ぎ目',
    `P1 を机に置いたまま，次の順に折ってください．`,
    ...stepLines(true),
    '各手順で動かすパネルには，そこで閉じる継ぎ目のばね頬が付いています．ヒンジを回して閉じれば，フォークがハブにまっすぐかぶさり，最後に「ぱちっ」と入ります．',
    '順番を変えると，フォークがハブに斜めに当たって入りにくくなります．', '',
    '■ 3．確かめてほしいこと',
    '・折り目の感触が試験片の中央と同じか．',
    '・各継ぎ目が閉じるか．引っかかったら，その手順と継ぎ目の文字．',
    '・閉じた立方体のがたつき．強く押したり引いたりして外れる継手があるか．',
    '・外し方：折り目は，ばね頬の 45° の面を爪で外へ押しながら持ち上げます．',
    '  継ぎ目は閉じた後は内側に手が届きません．外側の面の辺沿いにある小さな穴から，つまようじなどで頬の斜面を押して外せるか試してください．',
    '・割れた部品があれば，パネル番号と場所．', ''],
  en: [`${id} trial kit: sprung-cheek joints, ${edge} mm edge`, '',
    'CONTENTS',
    `${panels.length} panels, ${kit.code}1 to ${kit.code}${panels.length}. The marks on the inner face give the number (the 3MF names match).`,
    `${kit.joints.length} joints: ${creaseCount} on creases and ${seamCount} on seams.`,
    `All have the shape of the middle coupon pair (e = ${C.engagement.toFixed(2)} mm). Seam joints only give their cheeks more travel: ${S.travel.toFixed(2)} mm instead of ${C.travel.toFixed(2)} mm.`, '',
    'PRINTING',
    'Bambu Lab P2S, 0.4 mm nozzle, 0.20mm Standard, Bambu PLA Basic, no supports.',
    'The panels lie outer face down (trial slice: about 1 h 38 min, 46 g).', '',
    '1. JOIN THE CREASES (FLAT)',
    'Lay the panels out as in placement.svg. Press the panel with the hub (black dot, a cylinder with pins) down into the forks (dashed box) of its neighbour until it snaps in. Any angle works.', '',
    '2. FOLDING ORDER AND SEAMS',
    'Keep P1 on the table and fold in this order:',
    ...stepLines(false),
    'The panel that moves in each step carries the sprung cheeks of the seams it closes. Turned on its hinge, its forks come straight down onto the hubs and snap in at the end.',
    'In another order the forks would meet the hubs at an angle.', '',
    '3. PLEASE CHECK',
    '- Does a crease feel like the middle coupon pair?',
    '- Does every seam close? If one catches, which step and which seam letter?',
    '- Play in the closed cube. Does any joint come off when pushed or pulled hard?',
    '- Removal: lift a crease joint while pushing the 45-degree face of its cheek outwards with a fingernail.',
    '  A closed seam cannot be reached from inside. Try pushing the cheek slope with a toothpick through the small holes along the edges of the outer faces.',
    '- Any broken part: panel number and where.', ''],
};
for (const [lang, lines] of Object.entries(notes)) await writeFile(join(out, `BUILD-${lang}.txt`), lines.join('\n'));
console.log(JSON.stringify(kit.steps));
