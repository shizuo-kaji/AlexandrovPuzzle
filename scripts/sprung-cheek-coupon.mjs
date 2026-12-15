// Write the sprung-cheek hinge fit coupon: STL, 3MF with one named object per
// leaf, preview images and test notes. Usage: node scripts/sprung-cheek-coupon.mjs [dir]
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { binarySTL } from '../web/fabrication.js';
import { createPlaced3MF } from '../web/three-mf.js';
import { box, toTriangles } from '../web/csg.js';
import { COUPON_ENGAGEMENTS, leafA, leafB, poseA, sprungCheekCoupon, sprungCheekLayout } from '../web/sprung-cheek-hinge.js';
import { render } from './render-mesh.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = process.argv[2] ?? join(root, 'dist', 'sprung-cheek-coupon');
await mkdir(out, { recursive: true });

const parts = sprungCheekCoupon();
const stl = binarySTL(parts.flatMap((p) => p.placed), 'Sprung-cheek hinge coupon');
await writeFile(join(out, 'sprung-cheek-coupon.stl'), Buffer.from(await stl.arrayBuffer()));

const groups = parts.map(({ name, tris, shift }) => {
  const index = new Map(), vertices = [], triangles = [];
  for (const t of tris) for (const p of t) {
    if (!index.has(p)) {
      index.set(p, vertices.length);
      vertices.push([p[0] + shift[0], p[1] + shift[1], p[2]].map((x) => Math.fround(x)));
    }
    triangles.push(index.get(p));
  }
  return { name, vertices, triangles: Uint32Array.from(triangles) };
});
const threeMF = await createPlaced3MF(groups);
await writeFile(join(out, 'sprung-cheek-coupon.3mf'), Buffer.from(await threeMF.arrayBuffer()));

// Previews of the middle variant.
const blue = [110, 150, 215], orange = [232, 158, 88];
const o = { engagement: COUPON_ENGAGEMENTS[1] };
const A = leafA(o, 2), B = leafB(o, 2);
const right = box([-0.01, -20, -5], [14, 30, 20]);
const views = {
  'preview-bed.png': [parts.map((p, i) => ({ tris: p.placed, color: i % 2 ? orange : blue })), { azimuth: -25, elevation: 55, width: 1100, height: 760 }],
  'preview-folded-90.png': [[{ tris: toTriangles(poseA(A, o, 90)), color: blue }, { tris: toTriangles(B), color: orange }], { azimuth: -40, elevation: 28 }],
  'preview-leaf-b-joint.png': [[{ tris: toTriangles(B.intersect(right)), color: orange }], { azimuth: -30, elevation: 40 }],
  'preview-leaf-a-joint.png': [[{ tris: toTriangles(A.intersect(right)), color: blue }], { azimuth: -30, elevation: 35 }],
  'preview-axis-section.png': [[{ tris: toTriangles(poseA(A, o, 0).intersect(box([0.5, 0, -5], [12, 30, 20]))), color: blue },
    { tris: toTriangles(B.intersect(box([0.5, 0, -5], [12, 30, 20]))), color: orange }], { azimuth: 0, elevation: 8, width: 1000, height: 500 }],
};
for (const [name, [groupsToDraw, view]] of Object.entries(views)) await writeFile(join(out, name), render(groupsToDraw, view));

// Measure each variant on the meshes: cheek push-out, and the lock that is
// left on the far pin after the hub has moved over by the axial gap.
const rows = COUPON_ENGAGEMENTS.map((e, i) => {
  const v = { engagement: e }, L = sprungCheekLayout(v), a = leafA(v), b = leafB(v).intersect(right);
  const [, hi] = poseA(a, v, 0, [-L.axialGap, 0, 0.45]).intersect(b).bounds;
  return { variant: i + 1, notches: i + 1, engagementMm: e, lockAfterShiftMm: +(hi[0] - L.xCheek).toFixed(2),
    travelStopMm: +L.travel.toFixed(2), legStrainPct: +(100 * L.insertStrain).toFixed(2), springPerCheekNmm: +(L.springRate).toFixed(1) };
});
console.table(rows);
const L = sprungCheekLayout();
const table = (ja) => rows.map((r) => ja
  ? `  ${r.variant}（切り欠き ${r.notches} 個）：e = ${r.engagementMm.toFixed(2)} mm，軸方向に寄った後の掛かり ${r.lockAfterShiftMm.toFixed(2)} mm，脚のひずみ ${r.legStrainPct.toFixed(1)} %`
  : `  ${r.variant} (${r.notches} notch${r.notches > 1 ? 'es' : ''}): e = ${r.engagementMm.toFixed(2)} mm, lock after axial shift ${r.lockAfterShiftMm.toFixed(2)} mm, leg strain ${r.legStrainPct.toFixed(1)} %`).join('\n');
await writeFile(join(out, 'TEST-ja.txt'), `ばね頬ヒンジ（一時停止なし・単一材料）試験片

中身
- 3 組（A1/B1，A2/B2，A3/B3）．後ろの辺の切り欠きの数が組番号です．
- 違いは頬の掛かり代 e だけです．
${table(true)}
- 共通：板厚 ${L.plate} mm，ピン径 ${2 * L.pinRadius} mm，半径すき間 ${L.clearance} mm，軸方向すき間 ${L.axialGap} mm．

印刷
- サポートなし．外面を下にそのまま置きます．0.2 mm 層，壁 3 周以上．
- まず PLA で試し，脚や頬が白化・破損したら PETG で再試験してください．
- 確認点：ピン下面の垂れ，頬の下の舌が屋根と分かれているか，0.5 mm の溝が埋まっていないか．

組み立て
- B を机に置き，A のハブを B の二つのフォークの間へ上から押し込みます．A の角度は 0〜180° のどれでも構いません．
- 頬が外へ逃げてから戻り，「ぱちっ」と鳴れば完了です．
- 外すとき：頬の上の 45° 面を爪で外向き（ハブと反対側）に押しながら A を持ち上げます．

試験と合格の目安（組ごと）
1. 指で押し込めるか．力の印象（軽い／ちょうどよい／重い）．
2. 0° と 180° の間を 500 回開閉して，がたが増えず，白化や割れがないこと．
3. A を B から真上へ引き離す力で外れないこと（目安 2 kg．設計上の推定は約 20 N）．
4. 組んだ状態で 1 m から落として外れないこと．
5. 着脱を 50 回繰り返しても「ぱちっ」が残ること．
6. 24 時間組んだまま置いても保持力が落ちないこと．

返してほしい情報
- 材料と機種，どの組がいちばんよかったか．
- 失敗した場合はその場所（ピン，フォーク，頬，脚，舌と屋根）と様子．
`);
await writeFile(join(out, 'TEST-en.txt'), `Sprung-cheek hinge coupon (no pause, one material)

Contents
- Three pairs (A1/B1, A2/B2, A3/B3). The number of notches in the back edge is the pair number.
- Only the cheek engagement e differs:
${table(false)}
- Common: plate ${L.plate} mm, pin diameter ${2 * L.pinRadius} mm, radial clearance ${L.clearance} mm, axial gap ${L.axialGap} mm.

Printing
- No supports. Outer face down as placed. 0.2 mm layers, at least 3 walls.
- Try PLA first; if a leg or cheek whitens or breaks, repeat in PETG.
- Check: sag under the pins, the tongue under each cheek free of its roof, and no 0.5 mm slot closed.

Assembly
- Put B on the table and press the hub of A down between the two forks of B, with A at any angle from 0 to 180 degrees.
- The cheeks move outwards and spring back with a click.
- To take it apart, push the 45-degree face on top of a cheek outwards (away from the hub) with a fingernail and lift A.

Tests and targets (each pair)
1. Can it be pressed in by hand? Note the force (light, right, heavy).
2. 500 cycles between 0 and 180 degrees without extra play, whitening or cracks.
3. A pulled straight up off B stays on (about 2 kg; the design estimate is about 20 N).
4. Survives a 1 m drop assembled.
5. Still clicks after 50 assemblies.
6. Holds as well after 24 hours assembled.

Please report
- Material, printer, and which pair worked best.
- For a failure, where it happened (pin, fork, cheek, leg, tongue and roof) and how.
`);
console.log('Wrote', out);
