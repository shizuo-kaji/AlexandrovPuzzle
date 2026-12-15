// Reprint the panels of a kit that failed: find where each one printed, lay
// the chosen ones on a fresh plate away from those places, and keep them
// there when the slicer opens the file. Shared by the app and
// scripts/reprint.mjs.
import { convexHull } from './print-bed.js';
import { isPanelName, parsePanelName } from './panel-names.js';

// A slicer opens a plain 3MF with its objects moved together so that the
// middle of their bounding box is the middle of the plate (Bambu Studio:
// Model::center_instances_around_point when loading a 3MF that is not a
// project). Positions here are therefore measured on a square plate of
// side `bed` with that same rule. Parts keep 10 mm apart, 20 mm in from
// the rim and 15 mm clear of a keep-out zone, as on the trial kits' plates.
export const PRINTERS = Object.freeze({
  p2s: { bed: 256, keepOut: [[153, 235], [216, 256]] },
  bambu: { bed: 256 },
  mini: { bed: 180 },
  custom: { bed: 256 },
});
export const ROOM = Object.freeze({ rim: 20, pitch: 10, clear: 15, away: 10, step: 2 });

// The object that a typed label names among a kit's object names. Panels
// are named as in every kit (KQX14: see panel-names.js), or panel-14 in kits
// made before that: KQX14, kqx14, P14 or 14 name panel 14, the code if
// given having to match. L3 names link-3; any other name stands.
export function objectName(label, names = []) {
  const text = String(label).trim();
  if (names.includes(text)) return text;
  const link = text.match(/^[lL](\d+)$/);
  if (link) return 'link-' + Number(link[1]);
  const wanted = parsePanelName(text);
  if (!wanted) return text;
  const named = names.filter(isPanelName).map((name) => ({ name, ...parsePanelName(name) }));
  const hits = named.filter((p) => p.number === wanted.number && (!wanted.code || p.code === wanted.code));
  if (hits.length > 1) throw new Error(`${text} could be ${hits.map((p) => p.name).join(' or ')}: give the whole name`);
  if (hits.length) return hits[0].name;
  const codes = [...new Set(named.map((p) => p.code))];
  if (wanted.code && codes.length && !codes.includes(wanted.code)) {
    throw new Error(`${text} is not of this kit: its panels are ${codes.map((c) => c + '1, ' + c + '2, …').join('; ')}`);
  }
  return 'panel-' + wanted.number;
}
export function partLabel(name) {
  if (isPanelName(name)) return name;
  const m = name.match(/^(panel|link)-(\d+)$/);
  return m ? (m[1] === 'panel' ? 'P' : 'L') + m[2] : name;
}

export const hullOf = (vertices) => convexHull(vertices.map(([x, y]) => [x, y]));
const box = ([[x0, y0], [x1, y1]]) => [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
const spanOf = (P, [ax, ay]) => P.reduce(([lo, hi], [x, y]) => [Math.min(lo, ax * x + ay * y), Math.max(hi, ax * x + ay * y)], [Infinity, -Infinity]);
const normals = (P) => P.map((p, i) => {
  const q = P[(i + 1) % P.length];
  return [q[1] - p[1], p[0] - q[0]];
});
// Separating axes: whether two convex polygons share interior.
export function overlaps(P, Q) {
  return [...normals(P), ...normals(Q)].every((axis) => {
    const [a0, a1] = spanOf(P, axis), [b0, b1] = spanOf(Q, axis);
    return a1 > b0 && b1 > a0;
  });
}
const pointSegment = (p, a, b) => {
  const d = [b[0] - a[0], b[1] - a[1]], r = [p[0] - a[0], p[1] - a[1]];
  const t = Math.max(0, Math.min(1, (r[0] * d[0] + r[1] * d[1]) / (d[0] * d[0] + d[1] * d[1] || 1)));
  return Math.hypot(r[0] - t * d[0], r[1] - t * d[1]);
};
const reach = (P, Q) => Math.min(...P.map((p) => Math.min(...Q.map((a, i) => pointSegment(p, a, Q[(i + 1) % Q.length])))));
// The distance between two convex polygons, 0 if they overlap.
export const gap = (P, Q) => (overlaps(P, Q) ? 0 : Math.min(reach(P, Q), reach(Q, P)));

export const extent = (P) => [0, 1].map((k) => {
  let lo = Infinity, hi = -Infinity;
  for (const p of P) {
    lo = Math.min(lo, p[k]);
    hi = Math.max(hi, p[k]);
  }
  return [lo, hi];
});
// A quarter turn q about the centre c of the hull's box, then a shift that
// brings c to `to`: the same map for the hull and the mesh.
export function poseFor(hull, q, to) {
  const [[x0, x1], [y0, y1]] = extent(hull), c = [(x0 + x1) / 2, (y0 + y1) / 2];
  const cos = [1, 0, -1, 0][q], sin = [0, 1, 0, -1][q];
  return { q, cos, sin, dx: to[0] - cos * c[0] + sin * c[1], dy: to[1] - sin * c[0] - cos * c[1] };
}
export const apply = ({ cos, sin, dx, dy }, [x, y, ...rest]) => [cos * x - sin * y + dx, sin * x + cos * y + dy, ...rest];

// Where the slicer puts a file: the shift that brings the middle of all its
// vertices to the middle of the plate, and whether the file fits the plate.
export function slicerShift(vertexLists, bed) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const vertices of vertexLists) for (const [x, y] of vertices) {
    x0 = Math.min(x0, x);
    x1 = Math.max(x1, x);
    y0 = Math.min(y0, y);
    y1 = Math.max(y1, y);
  }
  return { dx: bed / 2 - (x0 + x1) / 2, dy: bed / 2 - (y0 + y1) / 2, fits: x1 - x0 <= bed && y1 - y0 <= bed };
}

// Separate shells of an indexed mesh, in the order they first appear.
export function shellsOf({ vertices, triangles }) {
  const parent = Int32Array.from(vertices, (_, i) => i);
  const find = (i) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (let t = 0; t < triangles.length; t += 3) {
    const a = find(triangles[t]);
    parent[find(triangles[t + 1])] = a;
    parent[find(triangles[t + 2])] = a;
  }
  const order = new Map();
  for (let t = 0; t < triangles.length; t += 3) {
    const root = find(triangles[t]);
    if (!order.has(root)) order.set(root, []);
    order.get(root).push(t);
  }
  return [...order.values()].map((starts) => {
    const index = new Map(), local = [], list = new Uint32Array(starts.length * 3);
    starts.forEach((t, k) => {
      for (let j = 0; j < 3; j++) {
        const v = triangles[t + j];
        if (!index.has(v)) {
          index.set(v, local.length);
          local.push(vertices[v]);
        }
        list[3 * k + j] = index.get(v);
      }
    });
    return { vertices: local, triangles: list };
  });
}

// The panels of one exported kit file, as { name, label, vertices,
// triangles }: objects named panel-N as they are, and an object holding all
// the panels (panels, panels-rigid, panels-magnet and so on) split into its
// shells P1, P2, ... in the order they were written. Links, pins and samples
// are not offered.
export function panelsOf(objects) {
  const named = objects.filter((o) => isPanelName(o.name) || /^panel-\d+$/.test(o.name));
  if (named.length) return named.map((o) => ({ ...o, label: partLabel(o.name) }));
  const sheet = objects.find((o) => /^panels(-|$)/.test(o.name));
  if (!sheet) return [];
  return shellsOf(sheet).map((shell, i) => ({ ...shell, name: 'panel-' + (i + 1), label: 'P' + (i + 1) }));
}

// Lay out parts { label, hull } (their hulls where they failed, on the
// plate) on as few fresh plates as they need. Largest first, each part goes
// to a spot that keeps the rim, the keep-out zone and the other new parts'
// distance. Among those it prefers, in order: keeping `away` mm from where
// it failed; with `others`, keeping as far from where the other named parts
// failed; its old heading; the spot nearest the middle of the plate. Leave
// `others` off when most of a plate failed: the place then says little, and
// avoiding every old place would only drive the parts to the rim; leave
// `own` off too when the old places are unknown. Returns plates of
// { ...part, pose, hull, score: [own, others, turned, distance] }.
export function placeReprints(parts, {
  bed = 256, keepOut = null, rim = ROOM.rim, pitch = ROOM.pitch, clear = ROOM.clear,
  away = ROOM.away, step = ROOM.step, others: avoid = true, own: leave = true,
} = {}) {
  const keep = keepOut && box([[keepOut[0][0] - clear, keepOut[0][1] - clear], [keepOut[1][0] + clear, keepOut[1][1] + clear]]);
  const sizeOf = (hull) => Math.abs(hull.reduce((s, p, k) => {
    const q = hull[(k + 1) % hull.length];
    return s + p[0] * q[1] - q[0] * p[1];
  }, 0));
  const order = parts.map((part, i) => ({ part, i, area: sizeOf(part.hull) })).sort((a, b) => b.area - a.area || a.i - b.i);
  const plates = [];
  // Bounding boxes first: most spots are far from everything.
  const bounds = (P) => extent(P).flat();
  const near = (P, Q, d) => {
    const [a0, a1, b0, b1] = bounds(P), [c0, c1, e0, e1] = bounds(Q);
    if (Math.max(c0 - a1, a0 - c1, 0) ** 2 + Math.max(e0 - b1, b0 - e1, 0) ** 2 >= d * d) return false;
    return gap(P, Q) < d;
  };
  const less = (a, b) => {
    for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return a[k] < b[k];
    return false;
  };
  const middle = bed / 2, reachOf = ([x, y]) => Math.hypot(x - middle, y - middle);
  const fits = (hull) => {
    const [[x0, x1], [y0, y1]] = extent(hull);
    return x0 >= rim - 1e-9 && y0 >= rim - 1e-9 && x1 <= bed - rim + 1e-9 && y1 <= bed - rim + 1e-9 && !(keep && near(hull, keep, 1e-9));
  };
  const misses = (part, hull) => [leave && near(hull, part.hull, away) ? 1 : 0,
    avoid ? parts.filter((other) => other !== part && near(hull, other.hull, away)).length : 0];
  const best = (part, placed) => {
    let choice = null;
    for (let q = 0; q < 4 && !(choice && choice.score[0] + choice.score[1] + choice.score[2] === 0); q++) {
      const turned = part.hull.map((p) => apply(poseFor(part.hull, q, [0, 0]), p));
      const [[x0, x1], [y0, y1]] = extent(turned), half = [(x1 - x0) / 2, (y1 - y0) / 2];
      const spots = [[middle, middle]];
      for (let x = rim + half[0]; x <= bed - rim - half[0] + 1e-9; x += step) {
        for (let y = rim + half[1]; y <= bed - rim - half[1] + 1e-9; y += step) spots.push([x, y]);
      }
      spots.sort((a, b) => reachOf(a) - reachOf(b));
      for (const to of spots) {
        const pose = poseFor(part.hull, q, to), hull = part.hull.map((p) => apply(pose, p));
        if (!fits(hull) || placed.some((other) => near(hull, other.hull, pitch))) continue;
        const [own, others] = misses(part, hull);
        const score = [own, others, q ? 1 : 0, reachOf(to)];
        if (!choice || less(score, choice.score)) choice = { score, pose, hull };
        // Spots come nearest the middle first: past a spot clear of every
        // old place, none in this heading does better.
        if (own + others === 0) break;
      }
    }
    return choice;
  };
  for (const { part } of order) {
    let choice = null, plate;
    for (plate of plates) if ((choice = best(part, plate))) break;
    if (!choice) {
      plates.push(plate = []);
      choice = best(part, plate);
      if (!choice) throw new RangeError(`${part.label} does not fit the plate ${rim} mm in from its rim`);
    }
    plate.push({ ...part, pose: choice.pose, hull: choice.hull, score: choice.score });
  }
  // Move each plate as a whole so that its box is centred, as the slicer
  // will, unless that breaks a rule or brings a part nearer an old place.
  return plates.map((plate) => {
    const [[x0, x1], [y0, y1]] = extent(plate.flatMap((p) => p.hull));
    const dx = middle - (x0 + x1) / 2, dy = middle - (y0 + y1) / 2;
    const moved = plate.map((p) => ({ ...p, pose: { ...p.pose, dx: p.pose.dx + dx, dy: p.pose.dy + dy }, hull: p.hull.map(([x, y]) => [x + dx, y + dy]) }));
    const worse = moved.some((p) => {
      const [own, others] = misses(p, p.hull);
      return !fits(p.hull) || own > p.score[0] || others > p.score[1];
    });
    return worse ? plate : moved.map((p) => ({ ...p, score: [...misses(p, p.hull), p.score[2], reachOf(shapeMiddle(p.hull))] }));
  });
}
const shapeMiddle = (hull) => extent(hull).map(([lo, hi]) => (lo + hi) / 2);

// A plate's parts only stay where they were put if the middle of their
// bounding box is the middle of the plate. When it is not, two small dots
// at opposite corners make the box the plate's own: they may be deleted
// once the file is open. Returns the dots as meshes (none if not needed).
export function alignmentDots(hulls, bed, name = (k) => `align-dot-${k} (delete after opening)`) {
  const [[x0, x1], [y0, y1]] = extent(hulls.flat());
  if (Math.abs((x0 + x1) / 2 - bed / 2) < 0.25 && Math.abs((y0 + y1) / 2 - bed / 2) < 0.25) return [];
  const side = 5, height = 0.6, inset = Math.max(0, Math.min(8, x0 - side, y0 - side, bed - x1 - side, bed - y1 - side));
  const dot = (x, y, k) => {
    const v = [];
    for (const z of [0, height]) for (const [p, q] of [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]) v.push([p, q, z]);
    const f = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7];
    return { name: name(k), vertices: v, triangles: Uint32Array.from(f), hull: box([[x, y], [x + side, y + side]]) };
  };
  return [dot(inset, inset, 1), dot(bed - inset - side, bed - inset - side, 2)];
}

// The new meshes of one plate: each part's vertices moved from where they
// were exported (`shift` brings them onto the plate) to its new place.
export function placedParts(plate, shift = { dx: 0, dy: 0 }) {
  return plate.map((part) => ({
    name: part.name,
    triangles: part.triangles,
    vertices: part.vertices.map(([x, y, z]) => apply(part.pose, [x + shift.dx, y + shift.dy, z]).map(Math.fround)),
  }));
}
