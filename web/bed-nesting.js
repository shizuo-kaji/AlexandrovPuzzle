// Nest convex panel outlines on a rectangular bed, turning them about the
// vertical only. Of the places where a panel keeps `pitch` from every panel
// already placed, `rim` from the edge of the bed and clear of the keep-out
// boxes, it takes the one that keeps the box around all placed panels
// smallest in area, then in its longer side, then lowest and leftmost. The
// places are the corners of the free region left by the no-fit polygons, so
// triangles can sit point to base, which a skyline cannot do.
//
// A shape is held as its support function in N fixed directions, which
// replaces it by the circumscribed polygon with edges in those directions:
// never smaller, and at most 0.5% of an edge's length larger. Growing a shape
// by r adds r in every direction, and the no-fit polygon of two shapes is the
// sum of one support and the other's in the opposite direction.
const N = 360;
const DIRS = Array.from({ length: N }, (_, k) => [Math.cos(2 * Math.PI * k / N), Math.sin(2 * Math.PI * k / N)]);
const SIN = Math.sin(2 * Math.PI / N), EPS = 1e-7;
const support = (points) => DIRS.map(([c, s]) => Math.max(...points.map(([x, y]) => c * x + s * y)));
const back = (h, k) => h[(k + N / 2) % N];

// The polygon of the half-planes d_k . p <= h_k (counter-clockwise), from
// consecutive tangent lines, with repeated vertices dropped.
function polygonOf(h) {
  const pts = [];
  for (let k = 0; k < N; k++) {
    const j = (k + 1) % N, [c0, s0] = DIRS[k], [c1, s1] = DIRS[j];
    const p = [(h[k] * s1 - h[j] * s0) / SIN, (c0 * h[j] - c1 * h[k]) / SIN];
    const last = pts[pts.length - 1];
    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > 1e-6) pts.push(p);
  }
  if (pts.length > 1 && Math.hypot(pts[0][0] - pts.at(-1)[0], pts[0][1] - pts.at(-1)[1]) <= 1e-6) pts.pop();
  return box(pts);
}
function box(pts) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  return { pts, lo: [Math.min(...xs), Math.min(...ys)], hi: [Math.max(...xs), Math.max(...ys)] };
}
// More than 1e-6 mm inside a counter-clockwise convex polygon. The fan from
// its first vertex is searched by halving for the one edge that decides.
const left = (a, b, x, y) => (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) > 1e-6 * Math.hypot(b[0] - a[0], b[1] - a[1]);
function inside(poly, [x, y]) {
  if (x <= poly.lo[0] + EPS || x >= poly.hi[0] - EPS || y <= poly.lo[1] + EPS || y >= poly.hi[1] - EPS) return false;
  const pts = poly.pts, m = pts.length, o = pts[0];
  if (m < 3 || !left(o, pts[1], x, y) || !left(pts[m - 1], o, x, y)) return false;
  let lo = 1, hi = m - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1, p = pts[mid];
    if ((p[0] - o[0]) * (y - o[1]) - (p[1] - o[1]) * (x - o[0]) >= 0) lo = mid;
    else hi = mid;
  }
  return left(pts[lo], pts[lo + 1], x, y);
}
// Points where the edges of P cross those of Q.
function crossings(P, Q, out) {
  if (P.hi[0] < Q.lo[0] || Q.hi[0] < P.lo[0] || P.hi[1] < Q.lo[1] || Q.hi[1] < P.lo[1]) return;
  const p = P.pts, q = Q.pts;
  for (let i = 0; i < p.length; i++) {
    const a = p[i], b = p[(i + 1) % p.length];
    const ex = b[0] - a[0], ey = b[1] - a[1];
    const lx = Math.min(a[0], b[0]), hx = Math.max(a[0], b[0]), ly = Math.min(a[1], b[1]), hy = Math.max(a[1], b[1]);
    if (hx < Q.lo[0] || lx > Q.hi[0] || hy < Q.lo[1] || ly > Q.hi[1]) continue;
    for (let j = 0; j < q.length; j++) {
      const c = q[j], d = q[(j + 1) % q.length];
      if (Math.max(c[0], d[0]) < lx || Math.min(c[0], d[0]) > hx || Math.max(c[1], d[1]) < ly || Math.min(c[1], d[1]) > hy) continue;
      const fx = d[0] - c[0], fy = d[1] - c[1], den = ex * fy - ey * fx;
      if (Math.abs(den) < 1e-12) continue;
      const t = ((c[0] - a[0]) * fy - (c[1] - a[1]) * fx) / den, u = ((c[0] - a[0]) * ey - (c[1] - a[1]) * ex) / den;
      if (t >= -1e-9 && t <= 1 + 1e-9 && u >= -1e-9 && u <= 1 + 1e-9) out.push([a[0] + t * ex, a[1] + t * ey]);
    }
  }
}

// Turns worth trying: each of the four longest sides along either axis. Hubs
// break a side of the hull into several edges in nearly one direction, which
// count together as one side.
function orientations(hull) {
  const sides = [];
  hull.forEach((a, i) => {
    const b = hull[(i + 1) % hull.length], length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const angle = -Math.atan2(b[1] - a[1], b[0] - a[0]);
    const near = sides.find((s) => Math.abs(Math.atan2(Math.sin(s.angle - angle), Math.cos(s.angle - angle))) < 0.05);
    if (!near) sides.push({ angle, length });
    else if (length > near.longest) Object.assign(near, { angle, length: near.length + length, longest: length });
    else near.length += length;
    if (!near) sides.at(-1).longest = length;
  });
  const edges = sides.filter((e) => e.length > 4).sort((a, b) => b.length - a.length).slice(0, 4);
  if (!edges.length) edges.push({ angle: 0 });
  const angles = new Map();
  for (const { angle } of edges) for (let q = 0; q < 4; q++) {
    const a = angle + q * Math.PI / 2, key = [Math.cos(a).toFixed(4), Math.sin(a).toFixed(4)].join();
    if (!angles.has(key)) angles.set(key, a);
  }
  return [...angles.values()];
}

// Each turn of each panel keeps the places still open to its origin: the
// corners of the region inside the rim, and the vertices and crossings of
// the no-fit polygons that lie outside all of them. Placing a panel adds one
// polygon to every other panel's list, so earlier work is kept.
function opening(shape, { width, depth, rim }) {
  const h = shape.h;
  // Directions 0, N/4, N/2 and 3N/4 are +x, +y, -x and -y.
  const lo = [rim + h[N / 2], rim + h[3 * N / 4]], hi = [width - rim - h[0], depth - rim - h[N / 4]];
  if (lo[0] > hi[0] + 1e-9 || lo[1] > hi[1] + 1e-9) return null;
  const corners = [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]];
  return { shape, lo, hi, frame: box(corners), nfps: [], open: corners };
}
function block(state, poly) {
  state.open = state.open.filter((p) => !inside(poly, p));
  const fresh = [...poly.pts];
  crossings(poly, state.frame, fresh);
  for (const other of state.nfps) crossings(poly, other, fresh);
  state.nfps.push(poly);
  const { lo, hi } = state;
  for (const [x, y] of fresh) {
    if (x < lo[0] - 1e-6 || x > hi[0] + 1e-6 || y < lo[1] - 1e-6 || y > hi[1] + 1e-6) continue;
    const p = [Math.min(Math.max(x, lo[0]), hi[0]), Math.min(Math.max(y, lo[1]), hi[1])];
    if (!state.nfps.some((q) => inside(q, p))) state.open.push(p);
  }
}

function fill(parts, order, bed) {
  const boxes = bed.keepOut.map(([[x0, y0], [x1, y1]]) => support([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]));
  const states = parts.map((shapes) => shapes.map((shape) => {
    const state = opening(shape, bed);
    if (state) for (const b of boxes) block(state, polygonOf(b.map((v, k) => v + back(shape.h, k))));
    return state;
  }));
  const poses = [], waiting = new Set(order);
  let reach = [0, 0];
  const better = (a, b) => {
    for (let i = 0; i < a.length; i++) if (Math.abs(a[i] - b[i]) > 1e-6) return a[i] < b[i];
    return false;
  };
  for (const index of order) {
    waiting.delete(index);
    let best = null;
    for (const state of states[index]) {
      if (!state) continue;
      const h = state.shape.h;
      for (const p of state.open) {
        const right = Math.max(reach[0], p[0] + h[0]), top = Math.max(reach[1], p[1] + h[N / 4]);
        const key = [right * top, Math.max(right, top), p[1] - h[3 * N / 4], p[0] - h[N / 2]];
        if (!best || better(key, best.key)) best = { shape: state.shape, at: p, key };
      }
    }
    if (!best) return null;
    const { shape, at } = best;
    reach = [Math.max(reach[0], at[0] + shape.h[0]), Math.max(reach[1], at[1] + shape.h[N / 4])];
    poses[index] = { cos: Math.cos(shape.angle), sin: Math.sin(shape.angle), dx: at[0], dy: at[1] };
    const h = shape.h.map((v, k) => v + DIRS[k][0] * at[0] + DIRS[k][1] * at[1] + bed.pitch);
    for (const other of waiting) for (const state of states[other]) {
      if (state) block(state, polygonOf(h.map((v, k) => v + back(state.shape.h, k))));
    }
  }
  return poses;
}

// Poses { cos, sin, dx, dy } that put every hull on the bed, or null. Orders
// after the first (largest area first) swap a few neighbours at random,
// from a fixed seed so that a layout is repeatable.
export function nestOnBed(hulls, { width = 256, depth = width, rim = 0, pitch = 6, keepOut = [], trials = 1, seed = 1 } = {}) {
  const parts = hulls.map((hull) => orientations(hull).map((angle) => {
    const c = Math.cos(angle), s = Math.sin(angle);
    return { angle, h: support(hull.map(([x, y]) => [c * x - s * y, s * x + c * y])) };
  }));
  const areas = hulls.map((hull) => Math.abs(hull.reduce((sum, p, i) => {
    const q = hull[(i + 1) % hull.length];
    return sum + p[0] * q[1] - q[0] * p[1];
  }, 0)) / 2);
  const first = hulls.map((_, i) => i).sort((a, b) => areas[b] - areas[a]);
  let random = seed;
  const rand = () => (random = (random * 1103515245 + 12345) % 2147483648) / 2147483648;
  for (let trial = 0; trial < trials; trial++) {
    const order = [...first];
    for (let k = 0; k < (trial ? trial % 7 + 1 : 0); k++) {
      const i = Math.floor(rand() * (order.length - 1));
      [order[i], order[i + 1]] = [order[i + 1], order[i]];
    }
    const poses = fill(parts, order, { width, depth, rim, pitch, keepOut });
    if (poses) return { poses, trial };
  }
  return null;
}

// The smallest square, to within `step` mm and below `limit`, that the hulls
// nest in, found by halving; null if none below `limit`. No square smaller
// than the grown hulls' total area allows is tried.
export function nestInSquare(hulls, pitch, limit, { step = 2, trials = 2 } = {}) {
  const grown = hulls.reduce((sum, hull) => {
    let area = 0, length = 0;
    hull.forEach((p, i) => {
      const q = hull[(i + 1) % hull.length];
      area += p[0] * q[1] - q[0] * p[1];
      length += Math.hypot(q[0] - p[0], q[1] - p[1]);
    });
    return sum + Math.abs(area) / 2 + length * pitch / 2 + Math.PI * pitch * pitch / 4;
  }, 0);
  let lo = Math.sqrt(grown) - pitch, hi = limit, found = null;
  const attempt = (side) => nestOnBed(hulls, { width: side, pitch, trials });
  const first = attempt(hi - step);
  if (!first) return null;
  hi -= step;
  found = { side: hi, poses: first.poses };
  while (hi - lo > step) {
    const side = (lo + hi) / 2, nest = attempt(side);
    if (nest) [hi, found] = [side, { side, poses: nest.poses }];
    else lo = side;
  }
  return found;
}
