// Constructive solid geometry on convex polygons with a BSP tree, after the
// classic csg.js algorithm. Solids are closed polygon soups. toTriangles()
// welds the result, removes T-junctions and returns an edge-manifold mesh.
import earcut from './vendor/earcut.js';

const EPS = 1e-6, WELD = 1e-5;
const COPLANAR = 0, FRONT = 1, BACK = 2, SPANNING = 3;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

// Newell's method tolerates the slightly non-planar output of repeated splits.
function planeOf(vertices) {
  let nx = 0, ny = 0, nz = 0;
  for (let i = 0; i < vertices.length; i++) {
    const a = vertices[i], b = vertices[(i + 1) % vertices.length];
    nx += (a[1] - b[1]) * (a[2] + b[2]);
    ny += (a[2] - b[2]) * (a[0] + b[0]);
    nz += (a[0] - b[0]) * (a[1] + b[1]);
  }
  const length = Math.hypot(nx, ny, nz);
  if (!(length > 1e-14)) return null;
  const n = [nx / length, ny / length, nz / length];
  let w = 0;
  for (const v of vertices) w += dot(n, v);
  return { n, w: w / vertices.length };
}

function polygon(vertices, plane = planeOf(vertices)) {
  return plane ? { vertices, plane } : null;
}

function flip(p) {
  return { vertices: p.vertices.toReversed(), plane: { n: p.plane.n.map((x) => -x), w: -p.plane.w } };
}

function split(plane, p, coplanarFront, coplanarBack, front, back) {
  const { n, w } = plane, types = [];
  let kind = 0;
  for (const v of p.vertices) {
    const t = dot(n, v) - w;
    const type = t < -EPS ? BACK : t > EPS ? FRONT : COPLANAR;
    kind |= type;
    types.push(type);
  }
  if (kind === COPLANAR) (dot(n, p.plane.n) > 0 ? coplanarFront : coplanarBack).push(p);
  else if (kind === FRONT) front.push(p);
  else if (kind === BACK) back.push(p);
  else {
    const f = [], b = [], vs = p.vertices;
    for (let i = 0; i < vs.length; i++) {
      const j = (i + 1) % vs.length, ti = types[i], tj = types[j], vi = vs[i], vj = vs[j];
      if (ti !== BACK) f.push(vi);
      if (ti !== FRONT) b.push(vi);
      if ((ti | tj) === SPANNING) {
        const t = (w - dot(n, vi)) / dot(n, sub(vj, vi));
        const v = lerp(vi, vj, t);
        f.push(v);
        b.push(v);
      }
    }
    if (f.length >= 3) front.push({ vertices: f, plane: p.plane });
    if (b.length >= 3) back.push({ vertices: b, plane: p.plane });
  }
}

// The tree is walked with explicit stacks: a mesh can have thousands of planes.
class Node {
  constructor(polygons) {
    this.plane = null;
    this.front = null;
    this.back = null;
    this.polygons = [];
    if (polygons) this.build(polygons);
  }
  nodes() {
    const out = [], stack = [this];
    while (stack.length) {
      const node = stack.pop();
      out.push(node);
      if (node.front) stack.push(node.front);
      if (node.back) stack.push(node.back);
    }
    return out;
  }
  invert() {
    for (const node of this.nodes()) {
      node.polygons = node.polygons.map(flip);
      if (node.plane) node.plane = { n: node.plane.n.map((x) => -x), w: -node.plane.w };
      [node.front, node.back] = [node.back, node.front];
    }
  }
  clipPolygons(polygons) {
    const out = [], stack = [[this, polygons]];
    while (stack.length) {
      const [node, list] = stack.pop();
      if (!node.plane) {
        for (const p of list) out.push(p);
        continue;
      }
      const front = [], back = [];
      for (const p of list) split(node.plane, p, front, back, front, back);
      if (node.front) stack.push([node.front, front]);
      else for (const p of front) out.push(p);
      if (node.back) stack.push([node.back, back]);
    }
    return out;
  }
  clipTo(tree) {
    for (const node of this.nodes()) node.polygons = tree.clipPolygons(node.polygons);
  }
  allPolygons() {
    const out = [];
    for (const node of this.nodes()) for (const p of node.polygons) out.push(p);
    return out;
  }
  build(polygons) {
    const stack = [[this, polygons]];
    while (stack.length) {
      const [node, list] = stack.pop();
      if (!list.length) continue;
      if (!node.plane) node.plane = list[0].plane;
      const front = [], back = [];
      for (const p of list) split(node.plane, p, node.polygons, node.polygons, front, back);
      if (front.length) stack.push([node.front ??= new Node(), front]);
      if (back.length) stack.push([node.back ??= new Node(), back]);
    }
  }
}

function bounds(polygons) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const p of polygons) for (const v of p.vertices) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], v[k]);
      hi[k] = Math.max(hi[k], v[k]);
    }
  }
  return [lo, hi];
}

const apart = ([alo, ahi], [blo, bhi]) => [0, 1, 2].some((k) => ahi[k] < blo[k] - EPS || bhi[k] < alo[k] - EPS);

export class Solid {
  constructor(polygons = []) {
    this.polygons = polygons;
  }
  get bounds() {
    return bounds(this.polygons);
  }
  union(...others) {
    let result = this;
    for (const other of others) {
      if (!other.polygons.length) continue;
      if (!result.polygons.length || apart(result.bounds, other.bounds)) {
        result = new Solid([...result.polygons, ...other.polygons]);
        continue;
      }
      const a = new Node(result.polygons), b = new Node(other.polygons);
      a.clipTo(b);
      b.clipTo(a);
      b.invert();
      b.clipTo(a);
      b.invert();
      a.build(b.allPolygons());
      result = new Solid(a.allPolygons());
    }
    return result;
  }
  subtract(...others) {
    let result = this;
    for (const other of others) {
      if (!other.polygons.length || !result.polygons.length || apart(result.bounds, other.bounds)) continue;
      const a = new Node(result.polygons), b = new Node(other.polygons);
      a.invert();
      a.clipTo(b);
      b.clipTo(a);
      b.invert();
      b.clipTo(a);
      b.invert();
      a.build(b.allPolygons());
      a.invert();
      result = new Solid(a.allPolygons());
    }
    return result;
  }
  intersect(other) {
    if (!other.polygons.length || !this.polygons.length || apart(this.bounds, other.bounds)) return new Solid();
    const a = new Node(this.polygons), b = new Node(other.polygons);
    a.invert();
    b.clipTo(a);
    b.invert();
    a.clipTo(b);
    b.clipTo(a);
    a.build(b.allPolygons());
    a.invert();
    return new Solid(a.allPolygons());
  }
  // A rigid map keeps every face planar. Mirror maps reverse the winding.
  map(f, mirror = false) {
    const out = [];
    for (const p of this.polygons) {
      const vs = p.vertices.map(f);
      const q = polygon(mirror ? vs.reverse() : vs);
      if (q) out.push(q);
    }
    return new Solid(out);
  }
  translate([dx, dy, dz]) {
    return this.map(([x, y, z]) => [x + dx, y + dy, z + dz]);
  }
  volume() {
    let v = 0;
    for (const { vertices: vs } of this.polygons) {
      for (let i = 1; i + 1 < vs.length; i++) v += dot(vs[0], cross(vs[i], vs[i + 1])) / 6;
    }
    return v;
  }
}

export const unionAll = (solids) => {
  // Combine neighbors pairwise so that no intermediate tree grows lopsided.
  let list = solids.filter((s) => s.polygons.length);
  while (list.length > 1) {
    const next = [];
    for (let i = 0; i < list.length; i += 2) next.push(i + 1 < list.length ? list[i].union(list[i + 1]) : list[i]);
    list = next;
  }
  return list[0] ?? new Solid();
};

const signedArea = (ring) => ring.reduce((s, [u, v], i) => {
  const [u2, v2] = ring[(i + 1) % ring.length];
  return s + u * v2 - u2 * v;
}, 0) / 2;

// The profile (u, v) lies across the axis. The axis, u and v form a
// right-handed frame: x → (y, z), y → (z, x), z → (x, y).
const frames = {
  x: (u, v, w) => [w, u, v],
  y: (u, v, w) => [v, w, u],
  z: (u, v, w) => [u, v, w],
};

export function prism(profile, axis, lo, hi) {
  const ring = signedArea(profile) < 0 ? profile.toReversed() : profile;
  const at = frames[axis], polys = [];
  const ids = earcut(ring.flat());
  for (let i = 0; i < ids.length; i += 3) {
    const [a, b, c] = [ids[i], ids[i + 1], ids[i + 2]].map((k) => ring[k]);
    polys.push(polygon([at(...a, hi), at(...b, hi), at(...c, hi)]));
    polys.push(polygon([at(...c, lo), at(...b, lo), at(...a, lo)]));
  }
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i], b = ring[(i + 1) % ring.length];
    polys.push(polygon([at(...a, lo), at(...b, lo), at(...b, hi), at(...a, hi)]));
  }
  return new Solid(polys.filter(Boolean));
}

export const box = ([x0, y0, z0], [x1, y1, z1]) => prism([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], 'z', z0, z1);

// Join convex sections of equal vertex count at increasing positions on x.
export function loftX(stations) {
  const polys = [];
  const point = (x, [y, z]) => [x, y, z];
  const rings = stations.map(({ ring }) => signedArea(ring) < 0 ? ring.toReversed() : ring);
  const first = rings[0].map((p) => point(stations[0].x, p)).reverse();
  const last = rings.at(-1).map((p) => point(stations.at(-1).x, p));
  polys.push(polygon(first), polygon(last));
  for (let k = 0; k + 1 < stations.length; k++) {
    const a = rings[k], b = rings[k + 1], xa = stations[k].x, xb = stations[k + 1].x;
    for (let i = 0; i < a.length; i++) {
      const j = (i + 1) % a.length;
      polys.push(polygon([point(xa, a[i]), point(xa, a[j]), point(xb, b[j])]));
      polys.push(polygon([point(xa, a[i]), point(xb, b[j]), point(xb, b[i])]));
    }
  }
  return new Solid(polys.filter(Boolean));
}

export function arc(cx, cy, r, from, to, segments) {
  return Array.from({ length: segments + 1 }, (_, i) => {
    const t = from + (to - from) * i / segments;
    return [cx + r * Math.cos(t), cy + r * Math.sin(t)];
  });
}

// ---------------------------------------------------------------------------
// Mesh output: weld, remove T-junctions, triangulate, verify.

class Welder {
  constructor() {
    this.cells = new Map();
    this.points = [];
  }
  key(i, j, k) {
    return i + ',' + j + ',' + k;
  }
  add(p) {
    const c = p.map((x) => Math.floor(x / WELD));
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) {
      for (const q of this.cells.get(this.key(c[0] + i, c[1] + j, c[2] + k)) ?? []) {
        if (Math.abs(q[0] - p[0]) <= WELD && Math.abs(q[1] - p[1]) <= WELD && Math.abs(q[2] - p[2]) <= WELD) return q;
      }
    }
    // Round off float noise so that faces on the bed sit exactly at z = 0.
    const q = p.map((x) => Math.round(x * 1e9) / 1e9 + 0);
    const id = this.key(...c);
    if (!this.cells.has(id)) this.cells.set(id, []);
    this.cells.get(id).push(q);
    this.points.push(q);
    return q;
  }
}

function distanceToLine(p, a, b) {
  const ab = sub(b, a), ap = sub(p, a), len2 = dot(ab, ab);
  const t = dot(ap, ab) / len2;
  const d = sub(ap, ab.map((x) => x * t));
  return { t, d: Math.sqrt(dot(d, d)), len: Math.sqrt(len2) };
}

function degenerate(vs) {
  let a = vs[0], b = vs[0], best = 0;
  for (const p of vs) for (const q of vs) {
    const d = dot(sub(p, q), sub(p, q));
    if (d > best) [best, a, b] = [d, p, q];
  }
  if (best < WELD * WELD) return true;
  return vs.every((p) => distanceToLine(p, a, b).d < WELD);
}

export function toTriangles(solid) {
  const welder = new Welder();
  let polys = [];
  for (const p of solid.polygons) {
    const vs = [];
    for (const v of p.vertices) {
      const q = welder.add(v);
      if (vs.at(-1) !== q) vs.push(q);
    }
    while (vs.length > 1 && vs[0] === vs.at(-1)) vs.pop();
    if (vs.length >= 3 && !degenerate(vs)) polys.push({ vs, n: p.plane.n });
  }
  // Index the welded points on a coarse grid to find those lying on edges.
  const size = 0.5, grid = new Map();
  const cell = (x) => Math.floor(x / size);
  for (const p of welder.points) {
    const id = p.map(cell).join(',');
    if (!grid.has(id)) grid.set(id, []);
    grid.get(id).push(p);
  }
  function between(a, b) {
    const lo = [0, 1, 2].map((k) => cell(Math.min(a[k], b[k]) - WELD));
    const hi = [0, 1, 2].map((k) => cell(Math.max(a[k], b[k]) + WELD));
    const found = [];
    for (let i = lo[0]; i <= hi[0]; i++) for (let j = lo[1]; j <= hi[1]; j++) for (let k = lo[2]; k <= hi[2]; k++) {
      for (const p of grid.get(i + ',' + j + ',' + k) ?? []) {
        if (p === a || p === b) continue;
        const { t, d, len } = distanceToLine(p, a, b);
        if (d < WELD && t * len > WELD && (1 - t) * len > WELD) found.push([t, p]);
      }
    }
    return found.sort((x, y) => x[0] - y[0]).map(([, p]) => p);
  }
  polys = polys.map(({ vs, n }) => {
    const out = [];
    for (let i = 0; i < vs.length; i++) out.push(vs[i], ...between(vs[i], vs[(i + 1) % vs.length]));
    return { vs: out, n };
  });
  const tris = [];
  for (const { vs, n } of polys) {
    const collinear = vs.some((p, i) => {
      const a = vs[(i + vs.length - 1) % vs.length], b = vs[(i + 1) % vs.length];
      return distanceToLine(p, a, b).d < WELD * 4;
    });
    if (vs.length === 3 && !collinear) {
      tris.push(vs);
    } else if (!collinear && isConvex(vs, n)) {
      for (let i = 1; i + 1 < vs.length; i++) tris.push([vs[0], vs[i], vs[i + 1]]);
    } else {
      // A fan from the centroid of a convex face never creates a sliver.
      const c = welder.add(vs.reduce((s, p) => [s[0] + p[0], s[1] + p[1], s[2] + p[2]], [0, 0, 0]).map((x) => x / vs.length));
      for (let i = 0; i < vs.length; i++) tris.push([vs[i], vs[(i + 1) % vs.length], c]);
    }
  }
  return flipCaps(collapseMicro(tris.filter(([a, b, c]) => {
    const n = cross(sub(b, a), sub(c, a));
    return Math.sqrt(dot(n, n)) > 1e-12;
  })));
}

// BSP splits can leave flat facets with near-zero normals, which an STL
// writer refuses. Where a facet has micro edges, a fraction of a micron
// long, merge their ends into one point wherever they are used: the
// neighbouring facets close over it and the shell stays closed. A merged
// point keeps z = 0 if any of its corners lay on the bed. Flat facets
// without a micro edge are left to flipCaps.
const MICRO = 1e-3, TINY_AREA = 1e-7;
function collapseMicro(tris) {
  for (let pass = 0; pass < 4; pass++) {
    const parent = new Map();
    const find = (p) => {
      while (parent.has(p) && parent.get(p) !== p) p = parent.get(p);
      return p;
    };
    let merged = false;
    for (const t of tris) {
      const n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
      if (Math.sqrt(dot(n, n)) > TINY_AREA) continue;
      const lengths = [0, 1, 2].map((k) => Math.sqrt(dot(sub(t[k], t[(k + 1) % 3]), sub(t[k], t[(k + 1) % 3]))));
      // A facet a little longer than MICRO may still have a micro edge:
      // collapsing that edge alone removes the facet and its neighbour.
      let corners = t;
      if (Math.max(...lengths) > MICRO) {
        const k = lengths.indexOf(Math.min(...lengths));
        if (lengths[k] > MICRO) continue;
        corners = [t[k], t[(k + 1) % 3]];
      }
      const [r, ...rest] = corners.map(find);
      if (!parent.has(r)) parent.set(r, r);
      for (const q of rest) if (q !== r) { parent.set(q, r); merged = true; }
    }
    if (!merged) break;
    const clusters = new Map();
    for (const p of parent.keys()) {
      const r = find(p);
      if (!clusters.has(r)) clusters.set(r, []);
      clusters.get(r).push(p);
    }
    const to = new Map();
    for (const members of clusters.values()) {
      const c = members.reduce((s, p) => [s[0] + p[0], s[1] + p[1], s[2] + p[2]], [0, 0, 0]).map((x) => x / members.length);
      if (members.some((p) => p[2] === 0)) c[2] = 0;
      for (const p of members) to.set(p, c);
    }
    tris = tris.map((t) => t.map((p) => to.get(p) ?? p)).filter(([a, b, c]) => a !== b && b !== c && a !== c);
  }
  return tris;
}

// A flat facet whose edges are all longer than MICRO is a cap: one corner
// c lies on the opposite edge ab. Flip ab against the facet across it,
// (b, a, d), into (c, a, d) and (c, d, b): both keep the winding, the cap
// disappears and the shell stays closed.
const flat = ([a, b, c]) => {
  const n = cross(sub(b, a), sub(c, a));
  return Math.sqrt(dot(n, n)) <= TINY_AREA;
};
export function flipCaps(tris) {
  for (let pass = 0; pass < 4 && tris.some(flat); pass++) {
    const owner = new Map(), ids = new Map();
    const id = (p) => {
      if (!ids.has(p)) ids.set(p, ids.size);
      return ids.get(p);
    };
    tris.forEach((t, i) => { for (let k = 0; k < 3; k++) owner.set(id(t[k]) + '>' + id(t[(k + 1) % 3]), i); });
    const done = new Set();
    for (let i = 0; i < tris.length; i++) {
      const t = tris[i];
      if (done.has(i) || !flat(t)) continue;
      const lengths = [0, 1, 2].map((k) => dot(sub(t[(k + 1) % 3], t[(k + 2) % 3]), sub(t[(k + 1) % 3], t[(k + 2) % 3])));
      const k = lengths.indexOf(Math.max(...lengths));
      const c = t[k], a = t[(k + 1) % 3], b = t[(k + 2) % 3];
      const j = owner.get(id(b) + '>' + id(a));
      if (j === undefined || done.has(j)) continue;
      const d = tris[j].find((p) => p !== a && p !== b);
      if (!d || d === c) continue;
      tris[i] = [c, a, d];
      tris[j] = [c, d, b];
      done.add(i).add(j);
    }
    if (!done.size) break;
  }
  return tris;
}

function isConvex(vs, n) {
  for (let i = 0; i < vs.length; i++) {
    const a = vs[i], b = vs[(i + 1) % vs.length], c = vs[(i + 2) % vs.length];
    if (dot(cross(sub(b, a), sub(c, b)), n) <= 0) return false;
  }
  return true;
}

// Each undirected edge must be shared by exactly two oppositely wound facets.
export function manifoldReport(tris) {
  const ids = new Map(), edges = new Map();
  const id = (p) => {
    if (!ids.has(p)) ids.set(p, ids.size);
    return ids.get(p);
  };
  for (const t of tris) {
    for (let k = 0; k < 3; k++) {
      const a = id(t[k]), b = id(t[(k + 1) % 3]);
      const key = a < b ? a + ',' + b : b + ',' + a;
      if (!edges.has(key)) edges.set(key, []);
      edges.get(key).push(a < b ? 1 : -1);
    }
  }
  let open = 0, bad = 0;
  for (const owners of edges.values()) {
    if (owners.length !== 2) open++;
    else if (owners[0] === owners[1]) bad++;
  }
  return { open, inconsistent: bad, vertices: ids.size, edges: edges.size, faces: tris.length };
}
