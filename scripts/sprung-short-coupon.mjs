// Write a coupon of compact sprung-cheek joints with shorter spring legs
// beside the compact joint now in the kits: STL, 3MF with one named object
// per leaf, previews and test notes. Shorter legs make the cut behind each
// fork shallower, so the kits can be smaller.
// Usage: node scripts/sprung-short-coupon.mjs [dir]
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { binarySTL } from '../web/fabrication.js';
import { createPlaced3MF } from '../web/three-mf.js';
import { COMPACT_JOINT, leafB, sprungCheekCoupon, sprungCheekLayout } from '../web/sprung-cheek-hinge.js';
import { toTriangles } from '../web/csg.js';
import { render } from './render-mesh.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = process.argv[2] ?? join(root, 'dist', 'sprung-short-coupon');
if (existsSync(out)) throw new Error(`${out} exists: choose another directory`);
await mkdir(out, { recursive: true });

export const SHORT_COUPON = [
  { label: 'compact', options: COMPACT_JOINT },
  { label: 'legs 9.5', options: { ...COMPACT_JOINT, legLength: 9.5 } },
  { label: 'legs 9.5 x 0.8', options: { ...COMPACT_JOINT, legLength: 9.5, legWidth: 0.8 } },
  { label: 'legs 9 x 0.8', options: { ...COMPACT_JOINT, legLength: 9, legWidth: 0.8 } },
];
// Smallest sizes on the 5 mm grid of the app's size search, from the kit
// planner with the seam push limit taken from the stop clearance and a second
// station order for shared sheets; C0+T1+P1m+O0m is the shared sheet.
const SIZES = [
  { C0: 40, T1: 50, P1m: 55, O0m: 55, shared: 125 },
  { C0: 40, T1: 50, P1m: 50, O0m: 55, shared: 120 },
  { C0: 40, T1: 50, P1m: 50, O0m: 55, shared: 120 },
  { C0: 40, T1: 50, P1m: 50, O0m: 55, shared: 120 },
];

// Centred on a 256 mm bed (Bambu P2S).
const parts = sprungCheekCoupon(SHORT_COUPON, {}, [128, 128]);
const stl = binarySTL(parts.flatMap((p) => p.placed), 'Short-leg sprung-cheek coupon');
await writeFile(join(out, 'sprung-short-coupon.stl'), Buffer.from(await stl.arrayBuffer()));
const groups = parts.map(({ name, placed }) => {
  const index = new Map(), vertices = [], triangles = [];
  for (const t of placed) for (const p of t) {
    const key = p.join(',');
    if (!index.has(key)) {
      index.set(key, vertices.length);
      vertices.push(p.map((x) => Math.fround(x)));
    }
    triangles.push(index.get(key));
  }
  return { name, vertices, triangles: Uint32Array.from(triangles) };
});
await writeFile(join(out, 'sprung-short-coupon.3mf'), Buffer.from(await (await createPlaced3MF(groups)).arrayBuffer()));

const blue = [110, 150, 215], orange = [232, 158, 88];
await writeFile(join(out, 'preview-bed.png'), render(parts.map((p, i) => ({ tris: p.placed, color: i % 2 ? orange : blue })),
  { azimuth: -25, elevation: 55, width: 1200, height: 760 }));
// Leaf B of the compact joint and of the shortest legs, from above.
const top = [SHORT_COUPON[0], SHORT_COUPON[3]].map(({ options }, i) => ({
  tris: toTriangles(leafB(options).translate([i * 28, 0, 0])), color: orange,
}));
await writeFile(join(out, 'preview-leaf-b.png'), render(top, { azimuth: 0, elevation: 90, width: 1000, height: 600 }));

const rows = SHORT_COUPON.map(({ label, options }, i) => {
  const L = sprungCheekLayout(options);
  return {
    pair: i + 1, label, legs: `${L.legWidth} x ${L.legLength}`, cutDepthMm: +L.legEnd.toFixed(1),
    insertStrainPct: +(100 * L.insertStrain).toFixed(2), springNPerMm: +L.springRate.toFixed(1), ...SIZES[i],
  };
});
console.table(rows);
const R = rows[0];
const line = (r, ja) => ja
  ? `- ${r.pair}：脚 ${r.legs} mm．切り込みの深さ ${r.cutDepthMm} mm，押し込み時のひずみ ${r.insertStrainPct}%，ばね定数 約 ${r.springNPerMm} N/mm（1 の ${(r.springNPerMm / R.springNPerMm).toFixed(2)} 倍）．`
  : `- ${r.pair}: legs ${r.legs} mm. Cut depth ${r.cutDepthMm} mm, strain on insertion ${r.insertStrainPct}%, spring rate about ${r.springNPerMm} N/mm (${(r.springNPerMm / R.springNPerMm).toFixed(2)} times pair 1).`;
const sizes = (r, ja) => ja
  ? `  最小の一辺：C0 ${r.C0}，T1 ${r.T1}，P1m ${r.P1m}，O0m ${r.O0m}，4 形状の共有シート ${r.shared} mm．`
  : `  Smallest edge: C0 ${r.C0}, T1 ${r.T1}, P1m ${r.P1m}, O0m ${r.O0m}, the four-shape sheet ${r.shared} mm.`;
await writeFile(join(out, 'TEST-ja.txt'), [
  '短い脚のばね頬継手の試験片', '',
  '中身',
  '- 4 組（A1/B1〜A4/B4）．後ろの辺の切り欠きの数が組番号です．',
  '- B 側（フォークとばね頬の側）の長い切り込みは，ばねの脚の長さで決まります．脚を短くすると切り込みが浅くなり，キットを小さくできます．',
  ...rows.flatMap((r) => [line(r, true), sizes(r, true)]),
  '- 1 は今のキットの継手（前回の小型試験片の 2 と同じ形）で，比べるための基準です．',
  '- 脚以外（掛かり代 e = 0.65 mm，フォーク，ハブ，頬）は 1 と同じです．',
  '- 脚の幅 0.8 mm は壁の線 2 本（約 0.4 mm ずつ）です．', '',
  '印刷',
  '- P2S，0.20mm Standard，PLA．サポートなし．外面を下にそのまま置きます．',
  '- 確認点：0.8 mm の脚が 2 本の線できれいに出ているか（3，4）．', '',
  '試してほしいこと（1 と比べて）',
  '1. 押し込みの力と「ぱちっ」の感触．固すぎないか．',
  '2. 真上に引いたときの保持．',
  '3. 爪で頬を押して外せるか．外す・はめるを 20 回ほど繰り返して，脚の白化やひび，緩みが出ないか．',
  '4. 0〜180° の開閉の滑らかさ．', '',
  'よい組があれば，それをキットの継手にします．どれも 1 と同じなら，2 か 3 で 4 形状のシートが 125 → 120 mm になります．', '',
].join('\n'));
await writeFile(join(out, 'TEST-en.txt'), [
  'Sprung-cheek joint coupon with shorter legs', '',
  'Contents',
  '- Four pairs (A1/B1 to A4/B4). The number of notches in the back edge is the pair number.',
  '- On leaf B (forks and sprung cheeks) the long cut is set by the length of the spring legs. Shorter legs make it shallower, so the kits can be smaller.',
  ...rows.flatMap((r) => [line(r, false), sizes(r, false)]),
  '- Pair 1 is the joint in the kits now (pair 2 of the compact coupon), for comparison.',
  '- Everything but the legs (engagement e = 0.65 mm, forks, hub, cheek) is as in pair 1.',
  '- A 0.8 mm leg is two wall lines of about 0.4 mm.', '',
  'Printing',
  '- P2S, 0.20mm Standard, PLA, no supports, outer face down as placed.',
  '- Check that the 0.8 mm legs (pairs 3 and 4) come out as two clean lines.', '',
  'Please compare with pair 1',
  '1. Pressing force and click. Is it too stiff?',
  '2. Hold when pulled straight up.',
  '3. Removal with a fingernail on the cheek. Take it apart and put it together about 20 times: do the legs whiten, crack or loosen?',
  '4. Smoothness from 0 to 180 degrees.', '',
  'A pair that works becomes the kit joint. If pairs 2 or 3 feel like pair 1, the four-shape sheet shrinks from 125 to 120 mm.', '',
].join('\n'));
console.log('Wrote', out);
