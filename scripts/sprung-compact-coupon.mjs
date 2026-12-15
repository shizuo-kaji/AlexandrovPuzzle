// Write the compact sprung-cheek joint coupon beside the tested standard pair:
// STL, 3MF with one named object per leaf, previews and test notes.
// Usage: node scripts/sprung-compact-coupon.mjs [dir]
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { binarySTL } from '../web/fabrication.js';
import { createPlaced3MF } from '../web/three-mf.js';
import { box, toTriangles } from '../web/csg.js';
import { COMPACT_COUPON, leafA, leafB, poseA, sprungCheekCoupon, sprungCheekLayout } from '../web/sprung-cheek-hinge.js';
import { render } from './render-mesh.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = process.argv[2] ?? join(root, 'dist', 'sprung-compact-coupon');
await mkdir(out, { recursive: true });

// Centred on a 256 mm bed (Bambu P2S).
const parts = sprungCheekCoupon(COMPACT_COUPON, {}, [128, 128]);
const stl = binarySTL(parts.flatMap((p) => p.placed), 'Compact sprung-cheek coupon');
await writeFile(join(out, 'sprung-compact-coupon.stl'), Buffer.from(await stl.arrayBuffer()));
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
await writeFile(join(out, 'sprung-compact-coupon.3mf'), Buffer.from(await (await createPlaced3MF(groups)).arrayBuffer()));

const blue = [110, 150, 215], orange = [232, 158, 88];
const o = COMPACT_COUPON[1].options, A = leafA(o, 2), B = leafB(o, 2);
const cut = box([0.5, 0, -5], [12, 30, 20]);
const views = {
  'preview-bed.png': [parts.map((p, i) => ({ tris: p.placed, color: i % 2 ? orange : blue })), { azimuth: -25, elevation: 55, width: 1100, height: 760 }],
  'preview-compact-90.png': [[{ tris: toTriangles(poseA(A, o, 90)), color: blue }, { tris: toTriangles(B), color: orange }], { azimuth: -40, elevation: 28 }],
  'preview-compact-section.png': [[{ tris: toTriangles(poseA(A, o, 0).intersect(cut)), color: blue },
    { tris: toTriangles(B.intersect(cut)), color: orange }], { azimuth: 0, elevation: 8, width: 1000, height: 500 }],
};
for (const [name, [draw, view]] of Object.entries(views)) await writeFile(join(out, name), render(draw, view));

const rows = COMPACT_COUPON.map(({ label, options }, i) => {
  const L = sprungCheekLayout(options);
  return { pair: i + 1, label, alongEdgeMm: +(2 * L.xOuter).toFixed(1), cheekAboveFaceMm: +(L.cheekTop - L.plate).toFixed(2),
    travelMm: +L.travel.toFixed(2), stopStrainPct: +(100 * L.stopStrain).toFixed(1) };
});
console.table(rows);
const S = sprungCheekLayout(), C = sprungCheekLayout(COMPACT_COUPON[1].options);
await writeFile(join(out, 'TEST-ja.txt'), `小型ばね頬継手の試験片

中身
- 3 組（A1/B1，A2/B2，A3/B3）．後ろの辺の切り欠きの数が組番号です．
- 1：標準（前回の試験片の中央の組と同じ形）．比べるための基準です．
- 2：小型．辺に沿った長さ ${(2 * S.xOuter).toFixed(1)} → ${(2 * C.xOuter).toFixed(1)} mm．
- 3：小型の継ぎ目用．2 と同じ形で，ばね頬の逃げ幅だけ ${C.travel.toFixed(2)} → ${sprungCheekLayout(COMPACT_COUPON[2].options).travel.toFixed(2)} mm．
- 小型で変えた点：ハブ長 ${S.hubLength} → ${C.hubLength} mm，フォーク厚 ${S.forkThickness} → ${C.forkThickness} mm，フォークと頬のすき間 ${S.printGap} → ${C.printGap} mm，
  頬の穴の天井を涙形から平ら（橋渡し）に変更（頬の高さが ${(S.cheekTop - S.plate).toFixed(2)} → ${(C.cheekTop - C.plate).toFixed(2)} mm）．
- 変えていない点：ばね（脚 ${S.legWidth} × ${S.legLength} mm，2 本），掛かり代 e = ${S.engagement} mm，ピン径 ${2 * S.pinRadius} mm，板厚 ${S.plate} mm．

印刷
- P2S，0.20mm Standard，PLA．サポートなし．外面を下にそのまま置きます．
- 確認点：頬の穴の平らな天井がきれいに橋渡しされているか，0.4 mm のすき間が埋まっていないか，ピン下面の垂れ．

試してほしいこと（1 と比べて）
1. 押し込みの力と「ぱちっ」の感触．
2. 0〜180° の開閉の滑らかさとがた．180° に折ったときの浮き（2，3 は約 0.3 mm 浮いてから止まる設計です）．
3. 真上に引いたときの保持．
4. フォークや短くなったハブの割れ，白化．
5. 爪で頬を押して外せるか．

結果がよければ，60 mm で Q 以外の 7 パターンに入る小型版をキットに使います．
`);
await writeFile(join(out, 'TEST-en.txt'), `Compact sprung-cheek joint coupon

Contents
- Three pairs (A1/B1, A2/B2, A3/B3). The number of notches in the back edge is the pair number.
- 1: standard, the middle pair of the first coupon, for comparison.
- 2: compact. Length along the edge ${(2 * S.xOuter).toFixed(1)} -> ${(2 * C.xOuter).toFixed(1)} mm.
- 3: compact for seams: as 2, with cheek travel ${C.travel.toFixed(2)} -> ${sprungCheekLayout(COMPACT_COUPON[2].options).travel.toFixed(2)} mm.
- Compact changes: hub ${S.hubLength} -> ${C.hubLength} mm, fork ${S.forkThickness} -> ${C.forkThickness} mm, fork-to-cheek gap ${S.printGap} -> ${C.printGap} mm,
  and a flat bridged roof in the cheek bore instead of a teardrop (cheek height ${(S.cheekTop - S.plate).toFixed(2)} -> ${(C.cheekTop - C.plate).toFixed(2)} mm).
- Unchanged: spring (two legs ${S.legWidth} x ${S.legLength} mm), engagement e = ${S.engagement} mm, pin diameter ${2 * S.pinRadius} mm, plate ${S.plate} mm.

Printing
- P2S, 0.20mm Standard, PLA, no supports, outer face down as placed.
- Check the bridged roof of each cheek bore, the 0.4 mm gaps, and any sag under the pins.

Please compare with pair 1
1. Pressing force and click.
2. Smoothness and play from 0 to 180 degrees. At 180 degrees pairs 2 and 3 lift about 0.3 mm before they lock, by design.
3. Hold when pulled straight up.
4. Cracks or whitening in the forks or the shorter hub.
5. Removal with a fingernail on the cheek.

If it works, the compact joint fits all patterns except Q at 60 mm.
`);
console.log('Wrote', out);
