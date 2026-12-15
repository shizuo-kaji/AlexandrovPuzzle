const quarter = Math.PI / 2;
const turn = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);

export function convexHull(points) {
  const sorted = Array.from(points).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const unique = sorted.filter((p, i) => !i || p[0] !== sorted[i - 1][0] || p[1] !== sorted[i - 1][1]);
  if (unique.length <= 2) return unique;
  const half = (ordered) => {
    const side = [];
    for (const p of ordered) {
      while (side.length >= 2 && turn(side.at(-2), side.at(-1), p) <= 0) side.pop();
      side.push(p);
    }
    side.pop();
    return side;
  };
  return half(unique).concat(half(unique.reverse()));
}

function bounds(hull, angle) {
  const cos = Math.cos(angle), sin = Math.sin(angle);
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  let left, right, bottom, top;
  for (const p of hull) {
    const x = p[0] * cos - p[1] * sin, y = p[0] * sin + p[1] * cos;
    if (x < minX) { minX = x; left = p; }
    if (x > maxX) { maxX = x; right = p; }
    if (y < minY) { minY = y; bottom = p; }
    if (y > maxY) { maxY = y; top = p; }
  }
  return { angle, cos, sin, minX, minY, width: maxX - minX, depth: maxY - minY, left, right, bottom, top };
}

// A quarter turn just exchanges width and depth. Between hull-edge
// alignments each span is a fixed sinusoid, concave since its value is
// nonnegative. The larger span attains its minimum at an interval endpoint
// or where width and depth cross. Test both, with no angular sampling.
export function squareBedPlacement(points) {
  const hull = convexHull(points);
  if (!hull.length) throw new RangeError('A bed layout needs a mesh vertex.');
  const events = new Set([0, quarter]);
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    const angle = -Math.atan2(b[1] - a[1], b[0] - a[0]);
    events.add(((angle % quarter) + quarter) % quarter);
  }
  const angles = [...events].sort((a, b) => a - b);
  let best = bounds(hull, 0);
  function consider(angle) {
    const box = bounds(hull, angle);
    if (Math.max(box.width, box.depth) < Math.max(best.width, best.depth) - 1e-10) best = box;
  }
  for (let i = 1; i < angles.length; i++) {
    const lo = angles[i - 1], hi = angles[i];
    const { left, right, bottom, top } = bounds(hull, (lo + hi) / 2);
    const x = (right[0] - left[0]) - (top[1] - bottom[1]);
    const y = (right[1] - left[1]) + (top[0] - bottom[0]);
    const equal = (Math.atan2(x, y) + Math.PI) % Math.PI;
    if (equal > lo && equal < hi) consider(equal);
    consider(hi);
  }
  const { angle, cos, sin, minX, minY, width, depth } = best;
  return { angle, cos, sin, minX, minY, width, depth };
}

// The minimum-size search and 3MF export must count separately printed pins
// in the same position. Leave 5 mm between consecutive part groups.
export function measurePrintGroups(vertexGroups, keepOrientation = false) {
  const points = [], offsets = [];
  let right = 0, height = 0;
  for (const vertices of vertexGroups) {
    const left = vertices.reduce((x, p) => Math.min(x, p[0]), Infinity);
    const dx = offsets.length ? right + 5 - left : 0;
    offsets.push(dx);
    right = -Infinity;
    for (const [x, y, z] of vertices) {
      points.push([x + dx, y]);
      right = Math.max(right, x + dx);
      height = Math.max(height, z);
    }
  }
  const placement = keepOrientation ? bounds(points, 0) : squareBedPlacement(points);
  return { ...placement, height, offsets };
}
