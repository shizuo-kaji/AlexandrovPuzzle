// The sprung-cheek kit as a hinge style: separate rigid panels joined at every
// crease and seam by the narrow press-in joint of sprung-cheek-hinge.js, in
// the result format of hinge-kit.js.
import { binarySTL } from './fabrication.js';
import { containsPoint, next } from './geometry/polygons.js';
import { foldedFrameAt } from './folded-print.js';
import { measurePrintGroups } from './print-bed.js';
import { NARROW_JOINT, sprungCheekCoupon } from './sprung-cheek-hinge.js';
import { createSprungKit, seamJoint, sprungKitLayout, sprungSizeBounds } from './sprung-kit.js';

// The joint printed and tested on the P2S in PLA.
export const SPRUNG_JOINT = NARROW_JOINT;

function kitOptions(model, options) {
  const { edgeMm = 40, selected } = options;
  const ids = new Set(selected ?? model.creases.map((c) => c.id));
  const completeTargets = options.completeTargets ?? (
    !options.targets && model.panels && model.creases.every((c) => ids.has(c.id)) ? [model] : []
  );
  return { edgeMm, selected, completeTargets, joint: SPRUNG_JOINT, scan: options.scan };
}

export const sprungHingeSizeBounds = (model) => sprungSizeBounds(model, SPRUNG_JOINT);

// Only the planner runs: no solid is built.
export function sprungHingeFits(model, options) {
  try {
    sprungKitLayout(model, kitOptions(model, options));
    return true;
  } catch (error) {
    if (error instanceof RangeError) return false;
    throw error;
  }
}

const escape = (text) => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;');
function pointSegment(p, a, b) {
  const d = [b[0] - a[0], b[1] - a[1]], r = [p[0] - a[0], p[1] - a[1]];
  const t = Math.max(0, Math.min(1, (r[0] * d[0] + r[1] * d[1]) / (d[0] * d[0] + d[1] * d[1] || 1)));
  return Math.hypot(r[0] - t * d[0], r[1] - t * d[1]);
}
// Room around p: distance to the outline and to the drawn marks.
const room = (p, loop, marks) => Math.min(
  ...loop.map((a, i) => pointSegment(p, a, next(loop, i))),
  ...marks.map(([q, r]) => Math.hypot(p[0] - q[0], p[1] - q[1]) - r),
);
// The roomiest point of a panel on a fine grid, and its room.
function clearSpot(loop, marks) {
  const lo = [0, 1].map((k) => Math.min(...loop.map((p) => p[k])));
  const hi = [0, 1].map((k) => Math.max(...loop.map((p) => p[k])));
  const step = Math.max(hi[0] - lo[0], hi[1] - lo[1]) / 40;
  let best = [loop[0], -Infinity];
  for (let x = lo[0] + step / 2; x < hi[0]; x += step) for (let y = lo[1] + step / 2; y < hi[1]; y += step) {
    if (!containsPoint(loop, [x, y])) continue;
    const r = room([x, y], loop, marks);
    if (r > best[1]) best = [[x, y], r];
  }
  return best;
}

// The panel that stays on the table while a target folds: the lowest
// numbered panel of its root face.
const fixedPanel = (kit, target) => kit.panels.filter((p) => p.steps.get(target) === -1)
  .reduce((a, b) => (b.number < a.number ? b : a)).name;
const stepLine = (kit, target, steps, ja) => `${target.id}${ja ? '（' + fixedPanel(kit, target) + 'を置く）：' : ' (' + fixedPanel(kit, target) + ' stays): '}` +
  steps.map((step) => `${step.crease} (${step.panel})`).join(ja ? '、' : ', ');

// The flat net seen from the inner side, which faces up on the bed: panel
// numbers, hubs, fork boxes, room cut for leaves met in other targets, seam
// letters (one target) or edge numbers (several), and crease names.
export function sprungPlacementSVG(kit, model, lang = 'en') {
  const ja = lang === 'ja', several = kit.targets.length > 1;
  const panels = [...kit.panels].sort((a, b) => a.number - b.number);
  const points = panels.flatMap((p) => p.loop);
  const lo = [0, 1].map((k) => Math.min(...points.map((p) => p[k])));
  const hi = [0, 1].map((k) => Math.max(...points.map((p) => p[k])));
  const legend = [
    ...(several ? kit.targets.map((target, i) => (i ? '' : ja ? '折る順番　' : 'Folding order · ') + stepLine(kit, target, kit.stepsByTarget[i], ja))
      : kit.steps.length ? [(ja ? '折る順番：' : 'Folding order: ') + kit.steps.map((step) => `${step.crease} (${step.panel})`).join(ja ? '、' : ', ')] : []),
    ja ? `${model.id}、一辺 ${kit.mm} mm、内側の面を上にした図。` : `${model.id}, ${kit.mm} mm edge, inner side up.`,
    ja ? '黒丸：ハブ（A）。点線の枠：フォークとばね頬（B）。' + (several ? '灰色の枠：別の形で向かい合う継手の逃げ。' : '')
      : 'Black dot: hub (A). Dashed box: forks and sprung cheeks (B).' + (several ? ' Grey box: room for a leaf met in another target.' : ''),
    several ? (ja ? '赤い数字：外周の辺の番号。青い文字：折り線。' : 'Red numbers: perimeter edges. Blue labels: creases.')
      : (ja ? '赤い文字：外周の辺。青い文字：折り線。' : 'Red letters: seams. Blue labels: creases.'),
  ];
  const steps = several ? kit.targets.length : kit.steps.length ? 1 : 0;
  const s = 3, m = several ? 30 : 18, W = Math.ceil((hi[0] - lo[0]) * s + 2 * m), H = Math.ceil((hi[1] - lo[1]) * s + 2 * m + 17 * legend.length);
  const X = (p) => (m + (p[0] - lo[0]) * s).toFixed(1), Y = (p) => (m + (hi[1] - p[1]) * s).toFixed(1);
  const local = (f, u, v) => [f.o[0] + u * f.x[0] + v * f.y[0], f.o[1] + u * f.x[1] + v * f.y[1]];
  const polygon = (ring, style) => `<polygon points="${ring.map((q) => X(q) + ',' + Y(q)).join(' ')}" ${style}/>`;
  const label = (p, text, style) =>
    `<text x="${X(p)}" y="${Y(p)}" text-anchor="middle" dominant-baseline="middle" ${style}>${escape(text)}</text>`;
  const out = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Helvetica, Arial, sans-serif">`,
    `<title>${escape(ja ? model.id + ' ばね頬継手の配置図' : model.id + ' sprung-cheek joint map')}</title>`,
    '<rect width="100%" height="100%" fill="white"/>',
  ];
  for (const p of panels) out.push(polygon(p.loop, 'fill="#e8eef7" stroke="#333" stroke-width="1.2"'));
  const marks = [];
  const hub = (f, L) => {
    const at = local(f, 0, -L.pocketA / 2);
    out.push(`<circle cx="${X(at)}" cy="${Y(at)}" r="5" fill="#222"/>`);
    marks.push([at, 5 / s + 1]);
  };
  const forks = (f, L) => {
    const box = [[-L.xOuter, 0], [L.xOuter, 0], [L.xOuter, L.legEnd], [-L.xOuter, L.legEnd]].map(([u, v]) => local(f, u, v));
    out.push(polygon(box, 'fill="none" stroke="#555" stroke-width="0.8" stroke-dasharray="3 2"'));
  };
  for (const p of kit.placed) {
    const L = kit.kinds[p.kind].L;
    if (p.kind === 'crease') { forks(p.B.frame, L); hub(p.A.frame, L); continue; }
    for (const room of p.rooms) out.push(polygon(room.rect, 'fill="#ccc" stroke="#888" stroke-width="0.6"'));
    for (const leaf of p.stations) (leaf.role === 'A' ? hub : forks)(leaf.frame, L);
    if (!several) for (const j of p.joints) for (const side of ['A', 'B']) {
      const at = local(j[side].frame, 0, side === 'A' ? -7 : 8);
      out.push(label(at, j.task.label, 'font-size="15" font-weight="bold" fill="#b00"'));
      marks.push([at, 8 / s + 1]);
    }
  }
  if (several) kit.targets[0].seams.forEach((seam, k) => {
    // The number of each perimeter edge, just outside the sheet.
    const [a, b] = [seam.a, seam.b].map((q) => q.map((v) => v * kit.mm)), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const d = Math.hypot(b[0] - a[0], b[1] - a[1]), n = [-(b[1] - a[1]) / d, (b[0] - a[0]) / d];
    const inside = panels.some((p) => containsPoint(p.loop, [mid[0] + n[0], mid[1] + n[1]]));
    const at = [mid[0] + (inside ? -1 : 1) * n[0] * 6, mid[1] + (inside ? -1 : 1) * n[1] * 6];
    out.push(label(at, k + 1, 'font-size="15" font-weight="bold" fill="#b00"'));
  });
  const across = (u, v) => u[0] * v[1] - u[1] * v[0];
  for (const t of kit.tasks.filter((t) => t.kind === 'crease')) {
    const mid = [(t.a[0] + t.b[0]) / 2, (t.a[1] + t.b[1]) / 2];
    const crease = model.creases.find((c) => {
      const a = c.a.map((v) => v * kit.mm), d = [c.b[0] * kit.mm - a[0], c.b[1] * kit.mm - a[1]], r = [mid[0] - a[0], mid[1] - a[1]];
      const along = (r[0] * d[0] + r[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]);
      return Math.abs(across(r, d)) < 1e-6 * Math.hypot(...d) && along > 0 && along < 1;
    });
    if (!crease) continue;
    // Slide the name along its crease, away from the hubs and letters.
    const spots = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8].map((u) => [t.a[0] + u * (t.b[0] - t.a[0]), t.a[1] + u * (t.b[1] - t.a[1])]);
    const clear = (p) => Math.min(...marks.map(([q, r]) => Math.hypot(p[0] - q[0], p[1] - q[1]) - r));
    const at = spots.find((p) => clear(p) > 3) ?? spots.reduce((p, q) => clear(q) > clear(p) ? q : p);
    out.push(label(at, crease.id, 'font-size="13" fill="#036" stroke="white" stroke-width="3" paint-order="stroke"'));
    marks.push([at, 4]);
  }
  // Each panel number goes where it has most room, in a size that fits.
  for (const p of panels) {
    const [at, r] = clearSpot(p.loop, marks);
    const size = Math.max(11, Math.min(30, 1.4 * r * s));
    out.push(label(at, p.name, `font-size="${size.toFixed(0)}" font-weight="bold" fill="#222"`));
  }
  legend.forEach((line, i) => out.push(
    `<text x="${m}" y="${H - 8 - 17 * (legend.length - 1 - i)}" font-size="12" fill="${i < steps ? '#036' : '#444'}">${escape(line)}</text>`));
  out.push('</svg>');
  return out.join('\n');
}

export function createSprungHingeKit(model, options = {}, foldedTarget) {
  const kit = createSprungKit(model, kitOptions(model, options));
  if (foldedTarget && !kit.targets.includes(foldedTarget)) throw new RangeError('Sprung-cheek kit: the target is not served');
  // Panel k of the STL and the 3MF is panel k of the map and the dimples.
  const panels = [...kit.panels].sort((a, b) => a.number - b.number);
  let faces = panels.map((p) => p.placed);
  if (foldedTarget) {
    const at = foldedFrameAt(foldedTarget, kit.mm, 1);
    faces = panels.map((p) => {
      const frame = at(p.interior);
      return p.tris.map((t) => t.map(([x, y, z]) => frame([x, y], z - kit.L.plate)));
    });
  }
  const crease = kit.placed.filter((p) => p.kind === 'crease').length;
  const listed = (steps) => steps.map(({ crease: id, panel, closes }) => ({ crease: id, panel, closes }));
  const result = {
    panels: binarySTL(faces.flat(), model.id + ' sprung-cheek kit'),
    triangleCounts: faces.map((f) => f.length),
    panelNames: panels.map((p) => p.name),
    panelCode: kit.code,
    panelCount: panels.length,
    hingeCount: crease,
    seamJointCount: kit.joints.length - crease,
    foldSteps: listed(kit.steps),
  };
  if (kit.target) result.fixedPanel = fixedPanel(kit, kit.target);
  if (kit.targets.length > 1) {
    result.foldStepsByTarget = kit.targets.map((target, i) =>
      ({ target: target.id, fixed: fixedPanel(kit, target), steps: listed(kit.stepsByTarget[i]) }));
  }
  if (!foldedTarget) result.assemblySVG = sprungPlacementSVG(kit, model, options.lang);
  if (options.measureSize) {
    const { width, depth, height } = measurePrintGroups([faces.flat(2).map((p) => p.map(Math.fround))], true);
    result.sizeMm = [width, depth, height];
  }
  return result;
}

// One crease joint and one seam joint, each with its two leaves.
export function createSprungHingeCoupon() {
  const parts = sprungCheekCoupon([
    { label: 'crease', options: SPRUNG_JOINT },
    { label: 'seam', options: seamJoint(SPRUNG_JOINT) },
  ]);
  return {
    panels: binarySTL(parts.flatMap((p) => p.placed), 'Sprung-cheek joint sample'),
    triangleCounts: parts.map((p) => p.placed.length),
    panelCount: parts.length,
    hingeCount: 1,
    seamJointCount: 1,
  };
}
