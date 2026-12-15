// Write a P2S 4-shape trial kit (C0, T1, P1m, O0m) using the R-pin + 45-deg
// cone hinge system. Supports 1-plate, centered 2-plate (--two-plate), compact
// cone profile (--compact), edge length (--edge=66), and mouse-ears (on by default):
// Usage: node scripts/p2s-halfsheet-kit.mjs [--two-plate] [--compact|--standard] [--edge=66] [--no-mouse-ears] [dir]
import { existsSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { binarySTL, createNetPDF } from '../web/fabrication.js';
import { createPlaced3MF } from '../web/three-mf.js';
import { createRPinCoupon } from '../web/rpin-hinge.js';
import {
  createHalfSheetKit, foldedHalfSheetAssembly, halfSheetPlacementSVG,
} from '../web/halfsheet-kit.js';
import { render } from './render-mesh.mjs';

const args = process.argv.slice(2);
const twoPlate = args.includes('--two-plate');
const standard = args.includes('--standard');
const compact = args.includes('--compact') || (!standard && !twoPlate);
const noEars = args.includes('--no-mouse-ears');
const edgeArg = args.find((a) => a.startsWith('--edge='));
const edgeMm = edgeArg ? Number(edgeArg.slice(7)) : (compact ? 66.0 : 75.0);
const dirArg = args.find((a) => !a.startsWith('--'));

const plateLayout = twoPlate ? 'two-plate' : 'single';
const coneProfile = compact ? 'compact' : 'standard';
const mouseEars = !noEars;

const root = fileURLToPath(new URL('../', import.meta.url));
const defaultName = `C0-T1-P1m-O0m-rpin-${edgeMm}mm-${twoPlate ? '2plate' : compact ? '1plate-compact' : 'halfsheet'}-p2s`;
const out = dirArg ?? join(root, 'dist', defaultName);
if (existsSync(out)) throw new Error(`${out} exists: choose another directory`);

const started = Date.now();
const kit = createHalfSheetKit({
  patterns: ['C0', 'T1', 'P1m', 'O0m'],
  edgeMm,
  plateLayout,
  coneProfile,
  mouseEars,
});
const coupon = createRPinCoupon({ coneProfile, mouseEars });

await mkdir(out, { recursive: true });
const write = async (name, data) => {
  const buf = typeof data === 'string'
    ? data
    : Buffer.from(data instanceof Blob ? await data.arrayBuffer() : data);
  await writeFile(join(out, name), buf);
};

const toGroup = (name, tris) => {
  const index = new Map(), vertices = [], triangles = [];
  for (const t of tris) for (const p of t) {
    const key = p.join(',');
    if (!index.has(key)) {
      index.set(key, vertices.length);
      vertices.push(p.map((x) => Math.fround(x)));
    }
    triangles.push(index.get(key));
  }
  return { name, vertices, triangles: Uint32Array.from(triangles) };
};

const BED = 256;
const palette = [
  [110, 150, 215], [232, 158, 88], [120, 190, 130], [210, 120, 150], [170, 140, 210],
  [220, 200, 100], [100, 190, 200], [200, 150, 110], [150, 170, 90], [230, 130, 110],
];
const colorOf = (n) => palette[(n - 1) % palette.length];
const frame = [[0, 0], [BED, 0], [BED, BED], [0, BED]].map(([x, y]) => [x, y, -0.25]);
const wipeRect = [[153, 235], [216, 235], [216, 256], [153, 256]].map(([x, y]) => [x, y, -0.1]);
const bedOverlay = [
  { tris: [[frame[0], frame[1], frame[2]], [frame[0], frame[2], frame[3]]], color: [236, 236, 234] },
  { tris: [[wipeRect[0], wipeRect[1], wipeRect[2]], [wipeRect[0], wipeRect[2], wipeRect[3]]], color: [220, 200, 188] },
];

// 1) Plate 3MF / STL & Top/Angle previews
for (const pl of kit.plates) {
  const pNum = pl.index + 1;
  const groups = [
    ...pl.panels.map((p) => toGroup(p.name, p.placed)),
    ...pl.waistPins.map((wp) => toGroup(wp.name, wp.tris)),
    ...pl.rPins.map((rp) => toGroup(rp.name, rp.tris)),
  ];
  await write(`plate-${pNum}.3mf`, await createPlaced3MF(groups));
  const allTris = [
    ...pl.panels.flatMap((p) => p.placed),
    ...pl.waistPins.flatMap((wp) => wp.tris),
    ...pl.rPins.flatMap((rp) => rp.tris),
  ];
  await write(`plate-${pNum}.stl`, binarySTL(allTris, `C0+T1+P1m+O0m ${edgeMm}mm plate-${pNum} P2S`));

  const renderPieces = [
    ...pl.panels.map((p) => ({ tris: p.placed, color: colorOf(p.number) })),
    ...pl.waistPins.map((wp) => ({ tris: wp.tris, color: [195, 70, 60] })),
    ...pl.rPins.map((rp) => ({ tris: rp.tris, color: [220, 105, 50] })),
    ...bedOverlay,
  ];
  await write(`preview-plate-${pNum}.png`, render(renderPieces, { azimuth: 0, elevation: 90, width: 950, height: 950 }));
  await write(`preview-plate-${pNum}-angle.png`, render(renderPieces, { azimuth: -25, elevation: 48, width: 1050, height: 900 }));
}

// 2) Sample coupon
await write('sample-coupon.3mf', await createPlaced3MF(coupon.map((c) => toGroup(c.name, c.tris))));
await write('sample-coupon.stl', binarySTL(coupon.flatMap((c) => c.tris), `45-deg cone (${coneProfile}) + R-pin coupon`));

const couponColors = [
  colorOf(1), colorOf(2), colorOf(3),
  [195, 70, 60],
  [120, 190, 130], [120, 190, 130],
  [170, 140, 210], [170, 140, 210],
];
await write('preview-coupon.png', render(
  coupon.map((c, i) => ({ tris: c.tris, color: couponColors[i] ?? [180, 180, 180] })),
  { azimuth: -25, elevation: 48, width: 1000, height: 850 },
));

// 3) Folded shape previews
for (const t of kit.targets) {
  const asm = foldedHalfSheetAssembly(kit, t.id);
  const pieces = [
    ...asm.panelTris.map(({ panel, tris }) => ({ tris, color: colorOf(panel.number) })),
    ...(asm.waistPinTris.length ? [{ tris: asm.waistPinTris, color: [195, 70, 60] }] : []),
    ...asm.rPinMeshes.map((rp) => ({ tris: rp.tris, color: [220, 105, 50] })),
  ];
  await write(`preview-${t.id}.png`, render(pieces, { azimuth: -35, elevation: 28, width: 900, height: 800 }));
}

// 4) Placement SVG, template PDF, and trial notes
await write('placement-ja.svg', halfSheetPlacementSVG(kit, 'ja'));
await write('placement-en.svg', halfSheetPlacementSVG(kit, 'en'));
await write('template.pdf', createNetPDF(kit.net, {
  edgeMm: kit.edgeMm, paper: 'A4', lang: 'ja', targets: kit.targets,
}));

const seamTable = kit.seamPairsByTarget.map(({ target, pairs }) =>
  `  ${target.id.padEnd(4)}: ` + pairs.slice().sort((a, b) => a.label.localeCompare(b.label))
    .map((p) => `${p.label}(${p.oddEdge}-${p.evenEdge})`).join('  '),
);
const waistPair = kit.waistJoint ? `${kit.waistJoint.A.panel.name}-${kit.waistJoint.B.panel.name}` : 'なし';

await write('TRIAL-ja.txt', [
  `試作キット：P2S ${kit.plates.length}プレート・4形状（C0, T1, P1m, O0m）`,
  `方式：${coneProfile === 'compact' ? '小型' : '標準'}・軽め45°円錐ヒンジ ＋ 腰・対称6節差し込み2本ピン（計${kit.waistPins.length}本＝使用2＋予備2） ＋ 外周一体スナップ（一辺 ${kit.edgeMm} mm、剥がれ防止タブ: ${mouseEars ? 'あり' : 'なし'}）`,
  '',
  '■ 同梱物',
  '1. sample-coupon.3mf（試験片：中央の窓から腰ピンを右の軸受けへカチッと差し込み、左の軽め円錐ヒンジと頂部90°の外周スナップを確認してください）',
  ...kit.plates.map((pl) => `2-${pl.index + 1}. plate-${pl.index + 1}.3mf（パネル ${pl.panels.length} 枚${pl.waistPins.length ? `・腰ピン ${pl.waistPins.length} 本` : ''}）`),
  '',
  '■ Bambu Studio 印刷設定（周辺剥がれ対策）',
  '・プリンタ：Bambu Lab P2S（0.4 mm ノズル）、プレート：Textured PEI Plate（外周を中性洗剤で洗浄）',
  '・フィラメント：PLA、層高：0.20 mm、サポート：オフ、Aux ファン：0%（OFF）推奨',
  '・plate-*.3mf を開いたら「自動配置（Arrange）」は押さず、そのまま印刷してください。',
  mouseEars ? '・外周の薄い丸タブ（0.20 mm）は印刷後に手でパキッと折り取ってください。' : '',
  '',
  `■ 腰ピン連結（${waistPair}） & 外周Rピン対応表`,
  ...seamTable,
  '',
].filter((l) => l !== undefined).join('\n'));

await write('TRIAL-en.txt', [
  `Trial Kit: Bambu P2S ${kit.plates.length}-Plate 4-Shape Kit (C0, T1, P1m, O0m)`,
  `System: ${coneProfile} loose 45-deg Cone Hinges + Symmetric Twin-Pin Waist (${kit.waistPins.length} pins: 2 active + 2 spare) + Built-in Snap Seams (${kit.edgeMm} mm edge, mouse-ears: ${mouseEars ? 'ON' : 'OFF'})`,
  '',
  '■ CONTENTS',
  '1. sample-coupon.3mf (Slide the waist pin into the right hinge until it clicks, flex the loose left cone hinge & test the 90-deg perimeter snap)',
  ...kit.plates.map((pl) => `2-${pl.index + 1}. plate-${pl.index + 1}.3mf (${pl.panels.length} panels${pl.waistPins.length ? `, ${pl.waistPins.length} waist pins` : ''})`),
  '',
  '■ PRINTING (Bambu Studio)',
  '- P2S 0.4 mm nozzle, PLA, 0.20 mm Standard, Supports OFF, Aux cooling fan 0% (OFF), wash plate rim with dish soap',
  '- Do NOT click Auto-Arrange; layouts stay clear of the nozzle wipe zone.',
  mouseEars ? '- Snap off the 0.20 mm corner mouse-ear tabs cleanly after printing.' : '',
  '',
  `■ WAIST (${waistPair}) & R-PIN SEAM TABLE`,
  ...seamTable,
  '',
].filter((l) => l !== undefined).join('\n'));

console.log(`Wrote ${out} (${kit.plates.length} plate(s), ${coneProfile}, ears=${mouseEars}) in ${((Date.now() - started) / 1000).toFixed(1)} s`);
