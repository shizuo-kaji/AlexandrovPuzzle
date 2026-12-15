import { cp, mkdir, readdir, rm, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { getPattern } from '../web/geometry.js';
import { exportDesign, kitFileLabel, resolvePrintDesign } from '../web/export-design.js';
import { buildKitParts } from '../web/kits.js';
import { placedMeshes, createPlaced3MF } from '../web/three-mf.js';
import { convexHull } from '../web/print-bed.js';
import { zipFiles } from '../web/archive.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const output = join(root, 'dist');
const models = join(output, 'models');
await mkdir(models, { recursive: true });
// Keep the meshes behind earlier revision-specific download links.
for (const name of await readdir(models)) {
  if (!/-(?:short-arm|short-latch|tab-notch|press-fit)\.3mf$/.test(name)) {
    await rm(join(models, name), { recursive: true, force: true });
  }
}
await rm(join(output, 'web'), { recursive: true, force: true });
await cp(join(root, 'index.html'), join(output, 'index.html'));
await cp(join(root, 'web'), join(output, 'web'), { recursive: true });
// Rotate only in the bed plane. A shallow bounding rectangle for each panel
// lets two small plates hold the panels with clearance for toolpaths.
function bedBox(mesh) {
  const [ox, oy] = mesh.vertices[0];
  let best;
  for (let deg = 0; deg < 180; deg++) {
    const angle = deg * Math.PI / 180, cos = Math.cos(angle), sin = Math.sin(angle);
    const project = ([x, y, z]) => [(x - ox) * cos - (y - oy) * sin, (x - ox) * sin + (y - oy) * cos, z];
    let left = Infinity, bottom = Infinity, right = -Infinity, top = -Infinity;
    for (const p of mesh.vertices) {
      const [x, y] = project(p);
      left = Math.min(left, x); right = Math.max(right, x);
      bottom = Math.min(bottom, y); top = Math.max(top, y);
    }
    const w = right - left, h = top - bottom;
    if (w >= h && (!best || w * h < best.w * best.h)) best = { mesh, project, left, bottom, w, h };
  }
  return best;
}

function readyPlates(groups) {
  const plates = [], limit = 196, gap = 8;
  for (const box of groups.map(bedBox).sort((a, b) => b.h - a.h)) {
    let chosen, row;
    for (const plate of plates) {
      row = plate.rows.find((r) => r.x + box.w <= limit && r.height >= box.h);
      if (!row && plate.nextY + box.h <= limit) {
        row = { x: 0, y: plate.nextY, height: box.h };
        plate.rows.push(row);
        plate.nextY += box.h + gap;
      }
      if (row) { chosen = plate; break; }
    }
    if (!chosen) {
      row = { x: 0, y: 0, height: box.h };
      chosen = { rows: [row], nextY: box.h + gap, groups: [] };
      plates.push(chosen);
    }
    // Leave space for the X1C's front-left excluded corner as well as the skirt.
    const dx = 21 + row.x - box.left, dy = 9 + row.y - box.bottom;
    const vertices = box.mesh.vertices.map((p) => {
      const [x, y, z] = box.project(p);
      return [x + dx, y + dy, z];
    });
    chosen.groups.push({ ...box.mesh, vertices });
    row.x += box.w + gap;
  }
  return plates.map((p) => p.groups);
}

async function writeReadyPlates(request, basename) {
  const { net, options } = resolvePrintDesign(request);
  const { parts, files, panelCounts, panelSplits } = await buildKitParts('hinge', net, options, false, true);
  const { 'sample-hinge.stl': sampleSTL, ...bodyParts } = parts;
  const body = await placedMeshes(bodyParts, panelCounts, panelSplits);
  const plates = readyPlates(body);
  if (plates.length !== 2) throw new Error('The five-form snap kit must fit its two print plates.');
  const archive = { 'hinge-placement.svg': files['hinge-placement.svg'] };
  for (const [i, groups] of plates.entries()) archive['plate' + (i + 1) + '.3mf'] = await createPlaced3MF(groups);
  archive['PRINT.txt'] = [
    'plate1.3mf と plate2.3mf を1ファイルずつ開き、原寸・配置済みの向きで印刷してください。',
    '各部品の間隔は8 mm以上です。部品名はスライサーのオブジェクト一覧で確認できます。',
    'hinge-placement.svg の「組立配置」と外周の留め位置の表を使って組み立てます。同図の「印刷配置」は一括STL用です。',
    '',
    'Open plate1.3mf and plate2.3mf separately. Print each plate at actual size in its supplied layout.',
    'The parts have at least 8 mm of clearance. Check the part names in your slicer before lifting them.',
    'Use the assembled net and seam-latch table in hinge-placement.svg. The print-layout view in that diagram is for the combined STL.',
    '',
  ].join('\n');
  const zip = await zipFiles(archive);
  await writeFile(join(models, basename + '-2plates.zip'), new Uint8Array(await zip.arrayBuffer()));
  const sample = await placedMeshes({ 'sample-hinge.stl': sampleSTL }, panelCounts);
  const combined = await fiveShapePlateWithSample(body, sample);
  await writeFile(join(models, basename + '-with-sample-1plate.3mf'), new Uint8Array(await combined.arrayBuffer()));
}

// placedMeshes moves the lower-left corner of each packed group to the origin.
function layoutSpan(groups) {
  let width = 0, depth = 0;
  for (const { vertices } of groups) {
    for (const [x, y] of vertices) {
      width = Math.max(width, x);
      depth = Math.max(depth, y);
    }
  }
  return { width, depth };
}

function translateLayout(groups, dx, dy) {
  for (const { vertices } of groups) {
    for (const point of vertices) {
      point[0] += dx;
      point[1] += dy;
    }
  }
}

function outsideEdge(hull, other) {
  return hull.some(([x, y], i) => {
    const [x2, y2] = hull[(i + 1) % hull.length];
    const dx = x2 - x, dy = y2 - y;
    return other.every(([px, py]) => dy * (px - x) - dx * (py - y) > 0);
  });
}

// Disjoint convex polygons are closest at a vertex and an edge (possibly its
// endpoint). A separating edge normal alone underestimates corner-to-corner gaps.
function verticesClear(hull, other, gap) {
  return hull.every(([x, y], i) => {
    const [x2, y2] = hull[(i + 1) % hull.length];
    const dx = x2 - x, dy = y2 - y, length2 = dx * dx + dy * dy;
    return other.every(([px, py]) => {
      const t = Math.max(0, Math.min(1, ((px - x) * dx + (py - y) * dy) / length2));
      return Math.hypot(px - x - t * dx, py - y - t * dy) >= gap;
    });
  });
}

function separatedHulls(a, b, gap) {
  return (outsideEdge(a, b) || outsideEdge(b, a)) &&
    verticesClear(a, b, gap) && verticesClear(b, a, gap);
}

function fiveShapePlateWithSample(body, sample) {
  if (body.length !== 30 || sample.length !== 3) throw new Error('Unexpected five-shape kit contents.');
  const bed = 256, margin = 5, gap = 6, exclusionDepth = 28;
  const { width, depth } = layoutSpan(body);
  // Move the whole kit to the right edge, preserving its numbered placement map.
  translateLayout(body, bed - margin - width, (bed - depth) / 2);
  // Place the samples end to end along the left edge, beyond the X1C exclusion.
  let nextY = exclusionDepth + gap;
  for (const [i, mesh] of sample.entries()) {
    const box = bedBox(mesh);
    mesh.name = 'sample-' + (i + 1);
    mesh.vertices = mesh.vertices.map((p) => {
      const [long, short, z] = box.project(p);
      return [margin + short - box.bottom, nextY + box.left + box.w - long, z];
    });
    nextY += box.w + gap;
  }
  const groups = [...body, ...sample];
  const occupied = [[[0, 0], [18, 0], [18, 28], [0, 28]]];
  for (const mesh of groups) {
    const hull = convexHull(mesh.vertices);
    if (hull.some(([x, y]) => Math.min(x, y, bed - x, bed - y) < margin - 0.001) ||
        occupied.some((other) => !separatedHulls(hull, other, gap - 0.001))) {
      throw new Error(mesh.name + ' exceeds the clearance of the five-shape plate with its sample.');
    }
    occupied.push(hull);
  }
  return createPlaced3MF(groups);
}

// The downloadable snap kits use a 256 mm X1C plate. placedMeshes has already
// rotated the complete layout into the bed plane and moved its XY minima to zero.
async function snapPrintPlate(request) {
  const { net, options } = resolvePrintDesign(request);
  const { parts, panelCounts, panelSplits } = await buildKitParts('hinge', net, options, request.couponOnly);
  const groups = await placedMeshes(parts, panelCounts, panelSplits);
  const { width, depth } = layoutSpan(groups);
  // Keep 4 mm around the bed and its 18 × 28 mm front-left exclusion.
  const bed = 256, margin = 4, cornerWidth = 18;
  const dx = Math.max((bed - width) / 2, cornerWidth + margin);
  const dy = (bed - depth) / 2;
  if (dx + width > bed - margin || dy < margin) {
    throw new Error('Snap kit exceeds the X1C single-plate layout.');
  }
  translateLayout(groups, dx, dy);
  return createPlaced3MF(groups);
}

async function writeKit(patterns, method, edgeMm, sampleFilename, hingeStyle, withReadyPlates = false) {
  const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  const kit = { format: 'kit', method, target: patterns[0], patterns, selections, edgeMm, lang: 'ja', paper: 'A4' };
  if (hingeStyle) kit.hingeSettings = { style: hingeStyle };
  const design = method === 'hinge' && !hingeStyle ? 'hinged' : kitFileLabel(method, hingeStyle);
  const basename = `${patterns.join('-')}-${design}-${edgeMm}mm`;
  const files = [[basename + '.3mf', '3mf', false], [basename + '.zip', 'stl', false]];
  if (sampleFilename) files.push([sampleFilename, '3mf', true]);
  if (sampleFilename && hingeStyle === 'cone') files.push([sampleFilename.replace('.3mf', '.zip'), 'stl', true]);
  for (const [filename, fileType, couponOnly] of files) {
    const request = { ...kit, fileType, couponOnly };
    const blob = hingeStyle === 'cone' && fileType === '3mf'
      ? await snapPrintPlate(request)
      : (await exportDesign(request)).blob;
    await writeFile(join(models, filename), new Uint8Array(await blob.arrayBuffer()));
  }
  if (withReadyPlates) {
    await cp(join(models, basename + '.3mf'), join(models, basename + '-1plate.3mf'));
    await writeReadyPlates(kit, basename);
  }
  // Keep the new hub distinct from previously printed revisions.
  if (hingeStyle === 'cone') {
    const revisionFiles = sampleFilename ? [sampleFilename] : [];
    if (withReadyPlates) revisionFiles.push(basename + '-1plate.3mf', basename + '-with-sample-1plate.3mf');
    for (const filename of revisionFiles) {
      await cp(join(models, filename), join(models, filename.replace('.3mf', '-double-cone.3mf')));
    }
    for (const oldLabel of ['hinge-snap-cone-integral', 'hinge-snap-cone-compact']) {
      const previous = basename.replace(design, oldLabel);
      for (const suffix of ['.3mf', '.zip', ...(withReadyPlates ? ['-2plates.zip'] : [])]) {
        await cp(join(models, basename + suffix), join(models, previous + suffix));
      }
    }
  }
}
await writeKit(['O1', 'Q0'], 'hinge', 60, 'hinge-sample.3mf');
await writeKit(['C0'], 'hinge', 20, undefined, 'cone');
await writeKit(['O1', 'Q0'], 'hinge', 34, 'hinge-snap-cone-single-latch-sample.3mf', 'cone');
// Keep previously shared sample links usable after updating its geometry.
for (const previous of ['hinge-snap-cone-integral-sample.3mf', 'hinge-snap-cone-integral-sample.zip',
  'hinge-snap-cone-compact-sample.3mf', 'hinge-snap-cone-compact-sample.zip',
  'hinge-snap-cone-sample.3mf', 'hinge-cone-sample.3mf', 'hinge-snap-cone-sample.zip']) {
  const ext = previous.split('.').pop();
  await cp(join(models, 'hinge-snap-cone-single-latch-sample.' + ext), join(models, previous));
}
await writeKit(['C0', 'T0', 'Q0', 'P0', 'O0'], 'hinge', 60, undefined, 'cone', true);
await writeKit(['O1', 'Q0'], 'hinge', 30, 'hinge-filament-sample.3mf', 'filament');
await writeKit(['C0', 'T0', 'Q0', 'P0', 'O0'], 'hinge', 55, undefined, 'filament');
await writeKit(['C0', 'Q0', 'P1', 'O1'], 'hinge', 60);
await writeKit(['C0', 'T0', 'Q0', 'P1', 'O1'], 'tape', 60);
await writeKit(['C0', 'T0', 'Q0', 'P1', 'O1'], 'hinge', 150);
await writeKit(['C0', 'T0', 'Q0', 'P0', 'O0'], 'hinge', 72.1);
await writeKit(['C0', 'T1', 'P0', 'O0'], 'hinge', 86.6, 'hinge-sample-low.3mf');
// Standard 66 mm 4-shape cone-hinge + snap-seam kit (plus 75 mm link compatibility).
await writeKit(['C0', 'T1', 'P1m', 'O0m'], 'hinge', 66, 'hinge-rpin-sample.3mf', 'rpin');
await writeKit(['C0', 'T1', 'P1m', 'O0m'], 'hinge', 75, undefined, 'rpin');
await writeFile(join(output, '.nojekyll'), '');
console.log('Built static site in dist/');
