import { convexHull } from './print-bed.js';
import { area, next } from './geometry/polygons.js';

// Rotate around the print axis only. The STL and both views of the placement
// diagram share this same transform; the underside always stays on the bed.
export function bedPoint({ cos, sin, dx, dy }, [x, y]) {
  return [cos * x - sin * y + dx, sin * x + cos * y + dy];
}

// Bound the whole padded hull in each column, including the bits between
// grid lines. Two hulls can then share columns without touching any hardware.
function footprint(hull, angle, step, clearance) {
  const cos = Math.cos(angle), sin = Math.sin(angle);
  const points = hull.map(([x, y]) => [cos * x - sin * y, sin * x + cos * y]);
  const pad = clearance / 2;
  const expanded = convexHull(points.flatMap(([x, y]) =>
    [[x - pad, y - pad], [x + pad, y - pad], [x + pad, y + pad], [x - pad, y + pad]]));
  const minX = Math.min(...expanded.map((p) => p[0])), minY = Math.min(...expanded.map((p) => p[1]));
  const width = Math.max(...expanded.map((p) => p[0])) - minX;
  const height = Math.max(...expanded.map((p) => p[1])) - minY;
  const columns = Math.max(1, Math.ceil(width / step));
  const low = new Float64Array(columns).fill(Infinity), high = new Float64Array(columns).fill(-Infinity);
  for (const [i, point] of expanded.entries()) {
    let [a, b] = [point, next(expanded, i)];
    if (a[0] > b[0]) [a, b] = [b, a];
    const left = a[0] - minX, right = b[0] - minX;
    const first = Math.min(columns - 1, Math.floor(left / step));
    const last = Math.min(columns - 1, Math.floor(right / step));
    const slope = right > left ? (b[1] - a[1]) / (right - left) : 0;
    for (let k = first; k <= last; k++) {
      const y1 = a[1] - minY + slope * (Math.max(left, k * step) - left);
      const y2 = right === left ? b[1] - minY : a[1] - minY + slope * (Math.min(right, (k + 1) * step) - left);
      low[k] = Math.min(low[k], y1, y2);
      high[k] = Math.max(high[k], y1, y2);
    }
  }
  return { cos, sin, minX, minY, low, high, columns, height };
}

function orientations(hull) {
  const edges = hull.map((a, i) => {
    const b = next(hull, i), x = b[0] - a[0], y = b[1] - a[1];
    return { angle: -Math.atan2(y, x), length: Math.hypot(x, y) };
  }).sort((a, b) => b.length - a.length);
  const angles = new Map();
  for (const base of [0, ...edges.slice(0, 2).map((e) => e.angle)]) {
    for (let q = 0; q < 4; q++) {
      const angle = base + q * Math.PI / 2;
      angles.set([Math.cos(angle).toFixed(6), Math.sin(angle).toFixed(6)].join(','), angle);
    }
  }
  return [...angles.values()];
}

function placeInStrip(parts, columns, step) {
  const skyline = new Float64Array(columns), placements = [];
  let usedColumns = 0, top = 0;
  for (const { index, shapes } of parts) {
    let bestScore = Infinity, best;
    for (const shape of shapes) {
      const { low, high } = shape;
      for (let start = 0; start <= columns - shape.columns; start++) {
        let y = 0, oldHeight = 0, newHeight = 0;
        for (let k = 0; k < shape.columns; k++) {
          y = Math.max(y, skyline[start + k] - low[k]);
          oldHeight += skyline[start + k];
          newHeight += high[k];
        }
        // Prefer low placements. Penalize empty space which would be trapped
        // below an overhanging panel and inaccessible to later placements.
        const score = y + shape.height + 0.6 * (y + (newHeight - oldHeight) / shape.columns);
        if (score < bestScore - 1e-8) { bestScore = score; best = { shape, start, y }; }
      }
    }
    if (!best) return;
    const { shape, start, y } = best;
    for (let k = 0; k < shape.columns; k++) skyline[start + k] = y + shape.high[k];
    usedColumns = Math.max(usedColumns, start + shape.columns);
    top = Math.max(top, y + shape.height);
    placements[index] = { cos: shape.cos, sin: shape.sin, dx: start * step - shape.minX, dy: y - shape.minY };
  }
  return { placements, span: Math.max(usedColumns * step, top) };
}

export function packPanelHulls(hulls, clearance = 6) {
  const areas = hulls.map((hull) => Math.abs(area(hull)));
  const totalArea = areas.reduce((a, b) => a + b, 0);
  const step = Math.max(1, Math.sqrt(totalArea) / 120);
  const parts = hulls.map((hull, index) => ({
    index, shapes: orientations(hull).map((angle) => footprint(hull, angle, step, clearance)),
  })).sort((a, b) => areas[b.index] - areas[a.index]);
  const widest = Math.max(...parts.map((part) => Math.min(...part.shapes.map((shape) => shape.columns))));
  // Try several strip widths because a narrower row can produce a better
  // nearly-square plate. Include a width large enough for every single hull.
  let best;
  for (const factor of [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.65]) {
    const columns = Math.max(widest, Math.ceil((Math.sqrt(totalArea) * factor + clearance) / step));
    const trial = placeInStrip(parts, columns, step);
    if (!best || trial.span < best.span) best = trial;
  }
  return best.placements;
}
