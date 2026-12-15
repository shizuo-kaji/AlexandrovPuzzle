// Write a coupon of compact sprung-cheek joints made narrower along the edge,
// with spring legs 0.8 mm wide and shorter from pair to pair: STL, 3MF with
// one named object per leaf, previews and test notes. The joint's length
// along the edge and the depth of the cut behind its forks set how small the
// kits can be; shorter legs make the cut shallower but strain the legs more.
// The notes give the smallest sizes the kit planner finds for each pair and,
// for reference, for the joint now in the kits, which is not printed.
// Usage: node scripts/sprung-narrow-coupon.mjs [dir]
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { binarySTL } from '../web/fabrication.js';
import { createPlaced3MF } from '../web/three-mf.js';
import { COMPACT_JOINT, leafB, sprungCheekCoupon, sprungCheekLayout } from '../web/sprung-cheek-hinge.js';
import { toTriangles } from '../web/csg.js';
import { sprungKitLayout } from '../web/sprung-kit.js';
import { resolvePrintDesign } from '../web/export-design.js';
import { getPattern } from '../web/geometry.js';
import { render } from './render-mesh.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = process.argv[2] ?? join(root, 'dist', 'sprung-narrow-coupon');
if (existsSync(out)) throw new Error(`${out} exists: choose another directory`);

// Narrower by 0.8 mm on each side: a thinner cheek (two 0.8 mm legs and the
// 0.4 mm slot between them), thinner forks and a shorter hub. The stop margin
// stays, since a seam closing near its crease uses it.
const NARROW = { cheekWidth: 2.0, forkThickness: 0.8, hubLength: 3.6 };
export const NARROW_COUPON = [11, 9.5, 8.5, 7.5].map((legLength) => ({
  label: `narrow, legs ${legLength} x 0.8`, options: { ...COMPACT_JOINT, ...NARROW, legLength, legWidth: 0.8 },
}));
const CURRENT = { label: 'compact (in the kits)', options: COMPACT_JOINT };

// Smallest edge on the 5 mm grid of the app's size search.
const SHAPES = ['C0', 'T1', 'P1m', 'O0m'];
function smallest(ids, joint, from) {
  const selections = Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  for (let mm = from; mm <= 200; mm += 5) {
    const { net, options } = resolvePrintDesign({ target: ids[0], patterns: ids, selections, format: 'kit', method: 'hinge',
      edgeMm: mm, hingeSettings: { style: 'sprung' } });
    try {
      sprungKitLayout(net, { edgeMm: mm, completeTargets: options.completeTargets, joint, scan: true });
      return mm;
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
    }
  }
  return null;
}
const sizes = [CURRENT, ...NARROW_COUPON].map(({ label, options }) => {
  const row = Object.fromEntries(SHAPES.map((id) => [id, smallest([id], options, 30)]));
  row.shared = smallest(SHAPES, options, 100);
  console.log(label, row);
  return row;
});

await mkdir(out, { recursive: true });
// Centred on a 256 mm bed (Bambu P2S).
const parts = sprungCheekCoupon(NARROW_COUPON, {}, [128, 128]);
const stl = binarySTL(parts.flatMap((p) => p.placed), 'Narrow sprung-cheek coupon');
await writeFile(join(out, 'sprung-narrow-coupon.stl'), Buffer.from(await stl.arrayBuffer()));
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
await writeFile(join(out, 'sprung-narrow-coupon.3mf'), Buffer.from(await (await createPlaced3MF(groups)).arrayBuffer()));

const blue = [110, 150, 215], orange = [232, 158, 88];
await writeFile(join(out, 'preview-bed.png'), render(parts.map((p, i) => ({ tris: p.placed, color: i % 2 ? orange : blue })),
  { azimuth: -25, elevation: 55, width: 1200, height: 760 }));
// Leaf B of the joint in the kits and of the narrow joint with the shortest legs, from above.
const top = [CURRENT, NARROW_COUPON[3]].map(({ options }, i) => ({
  tris: toTriangles(leafB(options).translate([i * 28, 0, 0])), color: orange,
}));
await writeFile(join(out, 'preview-leaf-b.png'), render(top, { azimuth: 0, elevation: 90, width: 1000, height: 600 }));

// The largest push on a seam cheek: the engagement and what a seam closing
// near its crease adds (at most 0.23 mm, see sprung-kit.js).
const SEAM_PUSH = 0.23;
const rows = [CURRENT, ...NARROW_COUPON].map(({ label, options }, i) => {
  const L = sprungCheekLayout(options), strain = (d) => +(100 * 3 * L.legWidth * d / L.legLength ** 2).toFixed(2);
  return {
    pair: i, label, legs: `${L.legWidth} x ${L.legLength}`, spanMm: +(2 * L.xOuter).toFixed(1), cutDepthMm: +L.legEnd.toFixed(1),
    insertStrainPct: +(100 * L.insertStrain).toFixed(2), seamStrainPct: strain(L.engagement + SEAM_PUSH),
    springNPerMm: +L.springRate.toFixed(1), ...sizes[i],
  };
});
console.table(rows);
const [R, ...pairs] = rows;
const line = (r, ja) => ja
  ? `- ${r.pair ? r.pair : '参考（今の継手，印刷しません）'}：脚 ${r.legs} mm．辺に沿った長さ ${r.spanMm} mm，切り込みの深さ ${r.cutDepthMm} mm．` +
    `ひずみ：押し込み時 ${r.insertStrainPct}%，折り目近くの継ぎ目を閉じるとき最大 ${r.seamStrainPct}%．ばね定数 約 ${r.springNPerMm} N/mm` +
    (r.pair ? `（今の継手の ${(r.springNPerMm / R.springNPerMm).toFixed(2)} 倍）．` : '．')
  : `- ${r.pair ? r.pair : 'For reference, the joint in the kits now (not printed)'}: legs ${r.legs} mm. Length along the edge ${r.spanMm} mm, cut depth ${r.cutDepthMm} mm. ` +
    `Strain ${r.insertStrainPct}% on insertion, at most ${r.seamStrainPct}% while a seam closes near its crease. Spring rate about ${r.springNPerMm} N/mm` +
    (r.pair ? ` (${(r.springNPerMm / R.springNPerMm).toFixed(2)} times the joint now in the kits).` : '.');
const fit = (r, ja) => ja
  ? `  最小の一辺：C0 ${r.C0}，T1 ${r.T1}，P1m ${r.P1m}，O0m ${r.O0m}，4 形状の共有シート ${r.shared} mm．`
  : `  Smallest edge: C0 ${r.C0}, T1 ${r.T1}, P1m ${r.P1m}, O0m ${r.O0m}, the four-shape sheet ${r.shared} mm.`;
await writeFile(join(out, 'TEST-ja.txt'), [
  '細いばね頬継手の試験片（切り込みの深さ違い）', '',
  '中身',
  '- 4 組（A1/B1〜A4/B4）．後ろの辺の切り欠きの数が組番号です．',
  '- キットの大きさは，継手の辺に沿った長さと，B 側（フォークとばね頬の側）の切り込みの深さで決まります．',
  '- どの組も細い継手です．今の継手より頬の幅 2.4 → 2.0 mm，フォークの厚さ 1.0 → 0.8 mm，ハブの長さ 4.0 → 3.6 mm で，片側 0.8 mm ずつ短くなります．',
  '- 組ごとに違うのはばねの脚の長さだけです．1 から 4 へ脚が短くなり，切り込みが浅くなるほど，脚のひずみとばねの固さが増します．',
  ...pairs.flatMap((r) => [line(r, true), fit(r, true)]),
  line(R, true), fit(R, true),
  '- 掛かり代 e = 0.65 mm とストッパーまでの余裕は，どの組も今の継手と同じです．',
  '- 脚の幅 0.8 mm は壁の線 2 本です．2 本の脚の間の溝は 0.4 mm（フォークと頬の間の隙間と同じ幅）です．', '',
  '印刷',
  '- P2S，0.20mm Standard，PLA．サポートなし．外面を下にそのまま置きます．',
  '- 確認点：脚の間の 0.4 mm の溝が埋まらずに開いているか．0.8 mm のフォークが欠けずに出ているか．', '',
  '試してほしいこと（手元の今の継手，小型試験片の 2 と比べて）',
  '1. 押し込みの力と「ぱちっ」の感触．固すぎないか，1 は柔らかすぎないか．',
  '2. 真上に引いたときの保持．',
  '3. 爪で頬を押して外せるか．外す・はめるを 20 回ほど繰り返して，脚の白化やひび，緩みが出ないか．どの組から出始めるか．',
  '4. 0〜180° の開閉の滑らかさ．細いフォークでピンががたつかないか．', '',
  '白化やひびが出ない組のうち，切り込みが最も浅いものをキットの継手にします．', '',
].join('\n'));
await writeFile(join(out, 'TEST-en.txt'), [
  'Narrow sprung-cheek joint coupon, cuts of four depths', '',
  'Contents',
  '- Four pairs (A1/B1 to A4/B4). The number of notches in the back edge is the pair number.',
  '- How small a kit can be is set by the length of a joint along its edge and by the depth of the cut on leaf B (forks and sprung cheeks).',
  '- Every pair is the narrow joint: a cheek 2.0 mm wide instead of 2.4, forks 0.8 mm thick instead of 1.0 and a hub 3.6 mm long instead of 4.0, so 0.8 mm shorter on each side than the joint now in the kits.',
  '- Only the spring legs differ. From pair 1 to pair 4 they get shorter: the cut gets shallower, and the legs strain more and the spring gets stiffer.',
  ...pairs.flatMap((r) => [line(r, false), fit(r, false)]),
  line(R, false), fit(R, false),
  '- The engagement e = 0.65 mm and the margin before the stop are those of the joint now in the kits.',
  '- A 0.8 mm leg is two wall lines. The slot between the two legs is 0.4 mm, as wide as the gap between fork and cheek.', '',
  'Printing',
  '- P2S, 0.20mm Standard, PLA, no supports, outer face down as placed.',
  '- Check that the 0.4 mm slot between the legs stays open, and that the 0.8 mm forks come out whole.', '',
  'Please compare with the joint you have now (pair 2 of the compact coupon)',
  '1. Pressing force and click. Is it too stiff, or pair 1 too soft?',
  '2. Hold when pulled straight up.',
  '3. Removal with a fingernail on the cheek. Take it apart and put it together about 20 times: do the legs whiten, crack or loosen? From which pair on?',
  '4. Smoothness from 0 to 180 degrees. Does the pin rattle in the thinner forks?', '',
  'The pair with the shallowest cut that neither whitens nor cracks becomes the kit joint.', '',
].join('\n'));
console.log('Wrote', out);
