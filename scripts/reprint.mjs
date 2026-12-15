// Reprint the parts of a kit that failed. Name them as on the kit's maps
// (QBP14, or just 14, for a panel; L3 for link-3) after the kit's folder, or after
// some of its 3MF files or a downloaded kit ZIP. They go on a fresh plate,
// each nearest the middle of the plate while keeping clear of where it and
// the other named parts failed, so that a bad patch of the plate or a
// crowded corner does not fail them again. Named no parts, it draws instead
// every plate of the kit with the number of each part on it. The app's
// export dialog offers the same for its own kits.
// Usage: node scripts/reprint.mjs <kit folder | file.3mf | kit.zip>... [QBP14 QBP15 L3 ...]
//          [--printer=p2s|bambu|mini] [--out=dir] [--away=mm]
// The output goes to a new folder reprint-QBP14-QBP15 (or part-numbers) beside
// the 3MF files, or to --out; an existing folder is never written into.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';
import { createPlaced3MF } from '../web/three-mf.js';
import { plateSVG, shapeOf, PALETTE } from '../web/reprint-map.js';
import { render } from './render-mesh.mjs';
import { PRINTERS, ROOM, alignmentDots, hullOf, objectName, panelsOf, partLabel, placeReprints, placedParts, read3MF, readZip, slicerShift } from './reprint-layout.mjs';

const usage = 'Usage: node scripts/reprint.mjs <kit folder | file.3mf | kit.zip>... [QBP14 QBP15 L3 ...] [--printer=p2s|bambu|mini] [--out=dir] [--away=mm]';
const args = process.argv.slice(2);
const flags = Object.fromEntries(args.filter((a) => a.startsWith('--')).map((a) => a.slice(2).split('=')));
const words = args.filter((a) => !a.startsWith('--'));
const paths = words.filter((a) => existsSync(a)), labels = words.filter((a) => !existsSync(a));
if (!paths.length) throw new Error(usage);
const printer = PRINTERS[flags.printer ?? 'p2s'];
if (!printer) throw new Error(usage);
const { bed, keepOut = null } = printer;

// Every 3MF in the folders (not the samples, whose parts reuse the names),
// the files named, and the 3MF files inside any ZIP named.
const sources = [];
for (const path of paths) {
  if (statSync(path).isDirectory()) {
    for (const name of readdirSync(path).sort()) {
      if (name.endsWith('.3mf') && !name.startsWith('sample')) sources.push({ file: name, data: readFileSync(join(path, name)) });
    }
  } else if (path.endsWith('.zip')) {
    for (const [name, data] of readZip(readFileSync(path))) {
      if (name.endsWith('.3mf') && !basename(name).startsWith('sample')) sources.push({ file: basename(name), data });
    }
  } else sources.push({ file: basename(path), data: readFileSync(path) });
}
if (!sources.length) throw new Error('no 3MF files found');

// Each file as the slicer lays it on the plate: its parts (panels, by name
// or as the shells of one panel object, and links) and its other objects.
const plates = sources.map(({ file, data }) => {
  const objects = read3MF(data), shift = slicerShift(objects.map((o) => o.vertices), bed);
  const onPlate = (o) => ({ ...o, vertices: o.vertices.map(([x, y, z]) => [x + shift.dx, y + shift.dy, z]) });
  const parts = [...panelsOf(objects), ...objects.filter((o) => /^link-\d+$/.test(o.name)).map((o) => ({ ...o, label: partLabel(o.name) }))]
    .map((o) => ({ ...onPlate(o), file }))
    .map((o) => ({ ...o, hull: hullOf(o.vertices), material: /tpu/i.test(file) || o.name.startsWith('link-') ? 'TPU' : '' }));
  const taken = new Set(parts.map((p) => p.name));
  const rest = objects.filter((o) => !taken.has(o.name) && !/^panels(-|$)/.test(o.name)).map((o) => ({ hull: hullOf(onPlate(o).vertices) }));
  return { file, parts, rest, fits: shift.fits };
});
const found = new Map();
for (const plate of plates) for (const part of plate.parts) {
  if (!found.has(part.name)) found.set(part.name, []);
  found.get(part.name).push({ ...part, plate });
}
const names = [...new Set(labels.map((label) => objectName(label, [...found.keys()])))];
const parts = names.map((name) => {
  const hits = found.get(name) ?? [];
  if (!hits.length) {
    const known = [...found.keys()].map(partLabel);
    throw new Error(`${partLabel(name)} is in none of ${sources.map((s) => s.file).join(', ')}; ` +
      (known.length ? `they hold ${known.slice(0, 40).join(' ')}${known.length > 40 ? ' …' : ''}` : 'they hold no separate panels'));
  }
  if (hits.length > 1) throw new Error(`${partLabel(name)} is in ${hits.map((h) => h.file).join(' and ')}: name the one 3MF file you printed`);
  return hits[0];
});

const away = Number(flags.away ?? ROOM.away);
// When at most half the parts on the plates they came from failed, a bad
// place may be to blame: keep every part clear of all their old places.
// Otherwise each part need only leave its own. A file larger than the plate
// was split in the slicer, so its old places are unknown.
const fromPlates = [...new Set(parts.map((p) => p.plate))];
const known = fromPlates.every((p) => p.fits);
const others = known && parts.length <= fromPlates.reduce((n, p) => n + p.parts.length, 0) / 2;
const tag = parts.length <= 6 ? parts.map((p) => p.label).join('-') : `${parts.slice(0, 3).map((p) => p.label).join('-')}-and-${parts.length - 3}-more`;
const folder = parts.length ? `reprint-${tag}` : 'part-numbers';
let out = flags.out ?? join(statSync(paths[0]).isDirectory() ? paths[0] : dirname(paths[0]), folder);
for (let k = 2; existsSync(out) && !flags.out; k++) out = join(dirname(out), `${folder}-${k}`);
if (existsSync(out)) throw new Error(`${out} exists: choose another folder`);
await mkdir(out, { recursive: true });
const written = [];
const write = async (name, data) => {
  await writeFile(join(out, name), typeof data === 'string' ? data : Buffer.from(data instanceof Blob ? await data.arrayBuffer() : data));
  written.push(name);
};
const dec = (x) => Number(x.toFixed(1));
const lang = (ja) => (ja ? 'ja' : 'en');

// Named no parts: a number map of every plate, then stop.
if (!parts.length) {
  for (const { file, parts: shown, rest } of plates) {
    const base = file.replace(/\.3mf$/, '');
    const map = (ja) => plateSVG({ bed, keepOut, parts: shown, faint: rest, lang: lang(ja), mm: true,
      title: ja ? `${file}：部品の番号` : `${file}: part numbers`,
      legend: ja ? '印刷に失敗した部品は、この名前で node scripts/reprint.mjs <キットのフォルダー> QBP14 QBP15 のように指定します（番号だけでも可）。'
        : 'Name parts that failed as shown: node scripts/reprint.mjs <kit folder> QBP14 QBP15 (or just the numbers)' });
    await write(`${base}-numbers.svg`, map(true));
    await write(`${base}-numbers-en.svg`, map(false));
  }
  console.log(`${out}\n  ${written.join('\n  ')}`);
  process.exit(0);
}

const frame = [[0, 0], [bed, 0], [bed, bed], [0, bed]].map(([x, y]) => [x, y, -0.2]);
const bedTris = [[frame[0], frame[1], frame[2]], [frame[0], frame[2], frame[3]]];
const notes = { ja: [], en: [] };
let dotted = false;
for (const material of [...new Set(parts.map((p) => p.material))]) {
  const group = parts.filter((p) => p.material === material);
  const laid = placeReprints(group, { bed, keepOut, away, others, own: known });
  for (const [k, plate] of laid.entries()) {
    plate.sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true }));
    const name = `${tag}${material ? '-' + material : ''}${laid.length > 1 ? `-plate-${k + 1}` : ''}`;
    const dots = alignmentDots(plate.map((p) => p.hull), bed);
    dotted ||= dots.length > 0;
    const meshes = [...placedParts(plate), ...dots];
    await write(`${name}.3mf`, await createPlaced3MF(meshes));
    const placed = plate.map((p) => ({ label: p.label, hull: p.hull, from: group.find((g) => g.name === p.name).hull }));
    const map = (ja) => plateSVG({ bed, keepOut, lang: lang(ja), mm: true, extra: dots,
      parts: group.map((p) => ({ label: `${p.label} (${p.file.replace(/\.3mf$/, '')})`, hull: p.hull })), placed,
      title: ja ? `再印刷 ${name}${material ? '（TPU）' : ''}` : `Reprint ${name}${material ? ' (TPU)' : ''}`,
      legend: ja ? '塗り：今回の位置　破線：前回の位置（括弧内は前回のファイル）' : 'filled: this plate   dashed: where it was before (the file in brackets)' });
    await write(`${name}-map.svg`, map(true));
    await write(`${name}-map-en.svg`, map(false));
    const pieces = meshes.map((m, i) => {
      const tris = [];
      for (let t = 0; t < m.triangles.length; t += 3) tris.push([0, 1, 2].map((j) => m.vertices[m.triangles[t + j]]));
      return { tris, color: PALETTE[i % PALETTE.length] };
    });
    await write(`${name}-preview.png`, render([...pieces, { tris: bedTris, color: [235, 235, 235] }], { azimuth: 0, elevation: 90, width: 900, height: 900 }));
    notes.ja.push(`${name}.3mf${material ? '（TPU で印刷）' : ''}`);
    notes.en.push(`${name}.3mf${material ? ' (print in TPU)' : ''}`);
    for (const part of plate) {
      const [ox, oy] = shapeOf(group.find((g) => g.name === part.name).hull).centre, [nx, ny] = shapeOf(part.hull).centre;
      const [own, near, turned] = part.score;
      notes.ja.push(`  ${part.label}：前回 ${part.file} の x ${dec(ox)}, y ${dec(oy)} mm → 今回 x ${dec(nx)}, y ${dec(ny)} mm` +
        (turned ? `，${[0, 90, 180, 270][part.pose.q]}° 回しました` : '') +
        (own ? `．前回の位置から ${away} mm 離せませんでした` : near ? '．他の失敗した部品の前回の位置には掛かります' : ''));
      notes.en.push(`  ${part.label}: before in ${part.file} at x ${dec(ox)}, y ${dec(oy)} mm; now at x ${dec(nx)}, y ${dec(ny)} mm` +
        (turned ? `, turned ${[0, 90, 180, 270][part.pose.q]}°` : '') +
        (own ? `; it could not keep ${away} mm from where it was` : near ? '; it lies where another failed part was' : ''));
    }
  }
}
const sourcesLine = [...new Set(parts.map((p) => p.file))].join(', ');
await write('NOTE-ja.txt', [
  `再印刷：${parts.map((p) => p.label).join('，')}（${sourcesLine} から）`, '',
  ...notes.ja, '',
  '位置は，Bambu Studio が 3MF を開いたときと同じく，ファイル全体をプレートの中央に置いたときの値です．',
  !known ? '元の 3MF がプレートより大きく，スライサーで分けて印刷したはずなので，前回の場所は考えずにプレートの中央寄りに並べました．'
    : others ? `どの部品も，前回自分が失敗した場所からも，一緒に指定した他の部品が失敗した場所からも ${away} mm 以上離し，その中でできるだけプレートの中央に寄せました．`
      : `指定した部品が元のプレートの半分を超えるので，失敗は場所のせいではないと見て，どの部品も前回自分が失敗した場所から ${away} mm 以上離すだけにし，できるだけプレートの中央に寄せました．`,
  `部品同士は ${ROOM.pitch} mm，プレートの縁から ${ROOM.rim} mm 以上${keepOut ? `，ノズル拭き取り域から ${ROOM.clear} mm 以上` : ''}離してあります．`,
  '向きは前回のままで，前回の場所を避けられないときだけ 90° ずつ回します．',
  ...(dotted ? ['Bambu Studio は 3MF を開くと全体をプレートの中央へ動かすので，部品が上の位置に来るよう，プレートの対角の隅に小さな位置合わせ点を 2 つ入れてあります．開いた後なら削除して構いません．'] : []),
  '部品に番号が付いていなければ，取り外す前に -map.svg を見て番号を書いてください．', '',
  '印刷の前に：前回失敗した辺りのプレートを中性洗剤で洗うか，アルコールで拭いてください．',
  'それでも同じ部品が失敗するときは，Bambu Studio でその部品を選び，ブリムを「外側のみ」にして試してください．', '',
].join('\n'));
await write('NOTE-en.txt', [
  `Reprint: ${parts.map((p) => p.label).join(', ')} (from ${sourcesLine})`, '',
  ...notes.en, '',
  'Positions are those on the plate when the whole file sits in its middle, as Bambu Studio places a 3MF it opens.',
  !known ? 'The original 3MF is larger than the plate and so was split in the slicer: the old places are unknown, and the parts simply gather in the middle of the plate.'
    : others ? `Each part keeps ${away} mm from where it failed and from where the other named parts failed, and lies as near the middle of the plate as it then can.`
      : `More than half the parts on their plates are named, so the place is unlikely to be to blame: each part keeps ${away} mm only from where it failed itself, and lies as near the middle of the plate as it then can.`,
  `Parts keep ${ROOM.pitch} mm apart and ${ROOM.rim} mm in from the rim${keepOut ? `, ${ROOM.clear} mm from the nozzle wipe zone` : ''}.`,
  'Each keeps its heading, and turns by quarter turns only when it cannot otherwise leave its old place.',
  ...(dotted ? ['Bambu Studio moves a 3MF it opens into the middle of the plate. Two small alignment dots in opposite corners keep the parts where they are shown; delete them once the file is open if you like.'] : []),
  'If the parts carry no numbers, write them on from the -map.svg before you take them off.', '',
  'Before printing, wash the plate where they failed with dish soap or wipe it with alcohol.',
  'If the same part fails again, select it in Bambu Studio and give it an outer brim.', '',
].join('\n'));
console.log(`${out}\n  ${written.join('\n  ')}`);
