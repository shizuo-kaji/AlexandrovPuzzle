// A kit of separate rigid panels joined at every crease and every seam by the
// press-in sprung-cheek joint of sprung-cheek-hinge.js. Each joint has a hub
// side A and a fork side B. On a crease either panel may carry B. A seam
// closes when the last crease on the tree path between its two panels is
// folded. If that crease is a side of one of the two panels, that panel
// turns about an axis in its own plane, so its forks arrive square onto the
// hubs of the other: it carries B. The planner chooses B for every seam and
// a folding order of the creases in which each such crease comes last on its
// path, keeping close to the order of the target's tree.
import { partitionCross } from './geometry.js';
import { panelNaming } from './panel-names.js';
import { edgeLength } from './dimensions.js';
import { inset, simplified } from './fabrication.js';
import { add, center, containsPoint, cross, dot, next, norm, onSegment, scale, sub, triangulate, unit } from './geometry/polygons.js';
import { foldedFrameAt } from './folded-print.js';
import { prism, toTriangles, unionAll } from './csg.js';
import { ghostCut, jointFootprint, jointStages, sprungCheekLayout } from './sprung-cheek-hinge.js';
import { convexHull, squareBedPlacement } from './print-bed.js';
import { bedPoint, packPanelHulls } from './panel-packing.js';
import { nestInSquare } from './bed-nesting.js';

const WALL = 1.2; // plate kept round every cut and between two joints
const PITCH = 6; // gap between panels on the bed
// A seam closes while its fork panel turns about its own crease, so the hub
// arrives on an arc. Near that crease the arc carries the hub along its axis
// and the nearer pin pushes its cheek further than the set engagement:
// about k h^2 / r mm, h being the height of the cheek above the inner face
// and r the distance of that pin from the crease (k fitted to swept CSG
// checks). Seam joints get extra cheek travel for it. A station is used
// while the extra push leaves the cheek STOP_CLEAR short of its stop, less
// FIT_SLACK for the fit, which swept checks exceed by up to 4%.
// Placement search nodes before the planner gives up on a size: one target,
// or several sharing their seam joints, which need a deeper search.
// A size scan asks for SCAN_LIMIT steps on a shared sheet: the search is
// depth first, so what it finds the full search finds too.
const SEARCH_LIMIT = 600, SHARED_SEARCH_LIMIT = 6000, SCAN_LIMIT = 2000;
const SWING = 0.487, SEAM_EXTRA = 0.2, SEAM_SIDEWAYS = 0.25, STOP_CLEAR = 0.15, FIT_SLACK = 0.02;
const swingConstant = (L) => SWING * (L.cheekTop - L.plate) ** 2;
const swingLimit = (L) => L.travel - L.engagement - STOP_CLEAR - FIT_SLACK;
const failure = (why) => new RangeError('Sprung-cheek kit: ' + why);
const lerp = (a, b, t) => add(a, scale(sub(b, a), t));
const across = (a, b) => a[0] * b[1] - a[1] * b[0];

// Parameters along an edge, best first. A long edge starts off-centre so a
// second joint can take the mirrored station.
const COARSE = {
  centred: [0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7, 0.25, 0.75, 0.2, 0.8, 0.15, 0.85],
  twinned: [0.3, 0.7, 0.28, 0.72, 0.32, 0.68, 0.25, 0.75, 0.35, 0.65, 0.22, 0.78, 0.4, 0.6, 0.5, 0.45, 0.55, 0.2, 0.8, 0.15, 0.85],
};
// A second try on a shared sheet, from the centre out in steps of 0.025. The
// depth-first search is sensitive to the order of its choices: a crowded
// sheet that defeats one order often yields at once to another.
const fine = Array.from({ length: 37 }, (_, i) => 0.05 + 0.025 * i).sort((a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5));
const FINE = { centred: fine, twinned: fine };

// ---------------------------------------------------------------- 2D helpers
function inward(loop, a, b) {
  const u = unit(sub(b, a)), n = [-u[1], u[0]], mid = lerp(a, b, 0.5);
  return containsPoint(loop, add(mid, scale(n, 1e-3))) ? n : scale(n, -1);
}
const frameAt = (o, y) => ({ o, y, x: [y[1], -y[0]] });
const toPanel = ({ o, x, y }) => ([u, v]) => [o[0] + u * x[0] + v * y[0], o[1] + u * x[1] + v * y[1]];

function pointSegment(p, a, b) {
  const d = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), d) / dot(d, d)));
  return norm(sub(p, lerp(a, b, t)));
}
function segmentsCross(a, b, c, d) {
  const s = (p, q, r) => Math.sign(across(sub(q, p), sub(r, p)));
  return s(a, b, c) * s(a, b, d) < 0 && s(c, d, a) * s(c, d, b) < 0;
}
// Distance between two convex polygons (or a segment and a polygon).
function polygonDistance(P, Q) {
  const edges = (R) => R.length === 2 ? [[R[0], R[1]]] : R.map((p, i) => [p, next(R, i)]);
  for (const [a, b] of edges(P)) for (const [c, d] of edges(Q)) if (segmentsCross(a, b, c, d)) return 0;
  if (Q.length > 2 && P.some((p) => containsPoint(Q, p))) return 0;
  if (P.length > 2 && Q.some((q) => containsPoint(P, q))) return 0;
  let m = Infinity;
  for (const p of P) for (const [c, d] of edges(Q)) m = Math.min(m, pointSegment(p, c, d));
  for (const q of Q) for (const [a, b] of edges(P)) m = Math.min(m, pointSegment(q, a, b));
  return m;
}

// The plate region a joint side cuts, as a polygon in panel coordinates.
function footprint(frame, side, F) {
  const { half, depth } = F[side], sign = side === 'A' ? -1 : 1, map = toPanel(frame);
  return [[-half, 0], [half, 0], [half, sign * depth], [-half, sign * depth]].map(map);
}

function fitsPanel(panel, frame, rect) {
  const onLine = (p) => Math.abs(dot(sub(p, frame.o), frame.y)) < 1e-6;
  if (!containsPoint(panel.loop, center(rect))) return false;
  return panel.loop.every((p, i) => {
    const q = next(panel.loop, i);
    return (onLine(p) && onLine(q)) || polygonDistance([p, q], rect) >= WALL;
  });
}

// ---------------------------------------------------------------- 3D helpers
// Separating-axis test for two convex bodies given by vertices, face normals
// and edge directions. Touching within the tolerance does not count.
function overlap3(P, Q, tolerance = 0.05) {
  const axes = [...P.normals, ...Q.normals];
  for (const e of P.edges) for (const f of Q.edges) {
    const c = cross(e, f);
    if (norm(c) > 1e-6) axes.push(unit(c));
  }
  for (const axis of axes) {
    const span = (R) => {
      let lo = Infinity, hi = -Infinity;
      for (const p of R.points) { const d = dot(p, axis); lo = Math.min(lo, d); hi = Math.max(hi, d); }
      return [lo, hi];
    };
    const [a0, a1] = span(P), [b0, b1] = span(Q);
    if (a1 < b0 + tolerance || b1 < a0 + tolerance) return false;
  }
  return true;
}
function boxBody(points) {
  // points: the 8 corners of an image of [x0,x1]x[y0,y1]x[z0,z1], ordered by
  // (i, j, k) bits, so the three edge directions are corners 1, 2 and 4 minus 0.
  const dirs = [1, 2, 4].map((k) => unit(sub(points[k], points[0])));
  return { points, normals: dirs, edges: dirs };
}
function prismBody(tri, frame, T) {
  const up = unit(sub(frame(tri[0], 1), frame(tri[0], 0)));
  const points = tri.flatMap((p) => [frame(p, 0), frame(p, -T)]);
  const base = tri.map((p) => frame(p, 0));
  const edges = [0, 1, 2].map((i) => unit(sub(base[(i + 1) % 3], base[i])));
  return { points, normals: [up, ...edges.map((e) => unit(cross(e, up)))], edges: [...edges, up] };
}

// ---------------------------------------------------------------- layout
function buildPanels(cells, mm, L) {
  return cells.map((cell, index) => {
    const loop = simplified(cell.map((p) => scale(p, mm)));
    const ear = triangulate(cell)[0].map((i) => cell[i]);
    return { index, cell, loop, outline: inset(loop, L.setback), interior: center(ear), joints: [], ghosts: [],
      faces: new Map(), steps: new Map() };
  });
}

function creaseTasks(panels) {
  const tasks = [];
  for (const [i, P] of panels.entries()) for (const Q of panels.slice(i + 1)) {
    P.loop.forEach((p, k) => {
      const q = next(P.loop, k), u = unit(sub(q, p)), len = norm(sub(q, p));
      Q.loop.forEach((r, m) => {
        const s = next(Q.loop, m);
        if (Math.abs(across(sub(r, p), u)) > 1e-6 || Math.abs(across(sub(s, p), u)) > 1e-6) return;
        const lo = Math.max(0, Math.min(dot(sub(r, p), u), dot(sub(s, p), u)));
        const hi = Math.min(len, Math.max(dot(sub(r, p), u), dot(sub(s, p), u)));
        if (hi - lo < 1e-6) return;
        tasks.push({ kind: 'crease', panels: [P, Q], a: add(p, scale(u, lo)), b: add(p, scale(u, hi)), length: hi - lo,
          normals: [inward(P.loop, p, q), inward(Q.loop, r, s)] });
      });
    });
  }
  return tasks;
}

function seamOwner(panels, point, a, b) {
  const u = unit(sub(b, a));
  for (const panel of panels) {
    for (const [k, p] of panel.loop.entries()) {
      const q = next(panel.loop, k);
      if (Math.abs(across(sub(p, a), u)) > 1e-6 || Math.abs(across(sub(q, a), u)) > 1e-6) continue;
      if (norm(sub(point, p)) < 1e-6 || norm(sub(point, q)) < 1e-6) return null;
      if (onSegment(point, p, q)) return { panel, normal: inward(panel.loop, p, q) };
    }
  }
  return null;
}

// Match the kit panels with the faces of each target; a face may hold several
// panels when other targets add creases. In each target a panel's step is
// the index of the tree crease that attaches its face to the parent face (-1
// for the root). The first target also gives panel.target and panel.step.
function mapTargets(targets, panels) {
  for (const target of targets) {
    const step = new Map(target.tree.map(({ child }, i) => [child, i]));
    target.partner = target.seams.map(({ label }, edge) => target.seams.findIndex((s, k) => k !== edge && s.label === label));
    for (const panel of panels) {
      const face = target.panels.findIndex((ring) => containsPoint(ring, panel.interior));
      if (face < 0) throw failure('panels do not match the target');
      panel.faces.set(target, face);
      panel.steps.set(target, step.get(face) ?? -1);
    }
  }
  for (const panel of panels) {
    panel.target = panel.faces.get(targets[0]);
    panel.step = panel.steps.get(targets[0]);
  }
}

// Tree creases (indices into target.tree) on the path from one target panel
// to another, in order.
function treePath(target, from, to) {
  const up = (k) => {
    const chain = [];
    for (let i = target.tree.findIndex((e) => e.child === k); i >= 0; i = target.tree.findIndex((e) => e.child === target.tree[i].parent)) chain.push(i);
    return chain;
  };
  const a = up(from), b = up(to), common = new Set(a.filter((i) => b.includes(i)));
  return [...a.filter((i) => !common.has(i)), ...b.filter((i) => !common.has(i)).reverse()];
}

// One task for each pair of perimeter edges that some target glues. Targets
// that glue the same pair share its joints. One target names a seam by its
// own letter; several name it by the numbers of its two edges round the
// outline, counted from 1.
function seamTasks(targets) {
  const tasks = new Map();
  for (const target of targets) {
    target.seams.forEach((seam, edge) => {
      const other = target.partner[edge];
      if (other < 0) throw failure('unpaired perimeter edges');
      if (other < edge) return;
      if (edge % 2 === other % 2) throw failure('a seam joins two edges of the same parity');
      const key = edge + '-' + other;
      if (!tasks.has(key)) tasks.set(key, { kind: 'seam', key, edges: [edge, other], targets: [], labels: new Map(), chosen: [] });
      tasks.get(key).targets.push(target);
      tasks.get(key).labels.set(target, seam.label);
    });
  }
  for (const task of tasks.values()) {
    task.label = targets.length > 1 ? task.edges.map((e) => e + 1).join('-') : task.labels.get(targets[0]);
  }
  return [...tasks.values()];
}

// Candidate placements of one crease joint, best first.
function placements(task, F, { centred, twinned }) {
  const list = [], half = Math.max(F.A.half, F.B.half);
  const long = task.length >= 4 * half + 2 * WALL + 6;
  for (const t of long ? twinned : centred) {
    const along = t * task.length;
    if (along < half || task.length - along < half) continue;
    const o = lerp(task.a, task.b, t);
    // Prefer the forks on the larger panel, where the legs have room.
    const order = Math.abs(polygonArea(task.panels[1].loop)) >= Math.abs(polygonArea(task.panels[0].loop)) ? [0, 1] : [1, 0];
    for (const a of order) {
      const b = 1 - a, frame = frameAt(o, task.normals[b]);
      list.push({ task, t, A: { panel: task.panels[a], frame }, B: { panel: task.panels[b], frame } });
    }
  }
  for (const p of list) {
    p.rects = { A: footprint(p.A.frame, 'A', F), B: footprint(p.B.frame, 'B', F) };
    p.parts = [{ panel: p.A.panel, rect: p.rects.A }, { panel: p.B.panel, rect: p.rects.B }];
    p.station = p.t * task.length;
  }
  return list.filter((p) => fitsPanel(p.A.panel, p.A.frame, p.rects.A) && fitsPanel(p.B.panel, p.B.frame, p.rects.B));
}

// Extra cheek push (along the joint axis) and sideways offset at the fork
// mouth while the fork panel swings shut about one of its creases.
function swingShift(B, axis, L, mm) {
  const [a, b] = axis.map((p) => scale(p, mm)), k = unit(sub(b, a));
  const v = sub(B.frame.o, a), rho = sub(v, scale(k, dot(v, k))), r = norm(rho);
  const dir = scale(rho, 1 / r), along = Math.abs(dot(dir, B.frame.x)), side = Math.abs(dot(dir, B.frame.y));
  const c = swingConstant(L);
  return { radius: r, along: c * along / Math.max(1e-6, r - L.pinTip * along), across: c * side / r };
}
const polygonArea = (ring) => ring.reduce((s, p, i) => s + across(p, next(ring, i)), 0) / 2;

// ---------------------------------------------------------------- 3D checks
// The box a joint's knuckles sweep, seen from one leaf, in a folded target.
function knuckleBox(leaf, fold, F, L) {
  const [lo, hi] = F.envelope, map = toPanel(leaf.frame), points = [];
  for (let k = 0; k < 8; k++) {
    const x = k & 1 ? hi[0] : lo[0], y = k & 2 ? hi[1] : lo[1], z = k & 4 ? hi[2] : lo[2];
    points.push(fold.get(leaf.panel)(map([x, y]), z - L.plate));
  }
  return boxBody(points);
}
const hitsPanels = (body, fold, own) => fold.slabs.some(({ panel, body: slab }) => !own.includes(panel) && overlap3(body, slab));
// Pins of both leaves meet on one axis in the folded target.
function onAxis(A, B, fold) {
  const axis = (leaf) => [-1, 1].map((x) => fold.get(leaf.panel)(toPanel(leaf.frame)([x * 5, 0]), 0));
  const [a, b] = [axis(A), axis(B)];
  return norm(sub(a[0], b[0])) < 1e-4 && norm(sub(a[1], b[1])) < 1e-4;
}

// In every target, the box each crease joint's knuckles sweep must stay
// clear of the panels other than its own.
function attachEnvelopes(list, folds, F, L) {
  if (!folds) return list;
  return list.filter((p) => {
    p.boxes = new Map();
    for (const [target, fold] of folds) {
      if (!onAxis(p.A, p.B, fold)) throw failure('a joint does not close on its axis');
      const body = knuckleBox(p.B, fold, F, L);
      if (hitsPanels(body, fold, [p.A.panel, p.B.panel])) return false;
      p.boxes.set(target, [body]);
    }
    return true;
  });
}

// ---------------------------------------------------------------- seam groups
// In the patterns every gluing joins an odd edge to an even one (numbered
// round the outline from 1) and reverses it: the point at u on one edge
// meets the point at 1 - u on the other. Stations at u on the odd edges and
// at 1 - u on the even ones therefore face each other however the edges are
// glued. A group of such stations on a connected set of edges carries forks
// on the edges of one parity and hubs on the others. It serves every pair of
// its edges that some target glues, provided the forks are on the side that
// turns last there. Where a target glues a member to an edge outside the
// group, that edge leaves room for the leaf it faces. One glued pair alone
// is the smallest group; a hub shared by two pairs saves a leaf and a cut.

// A station: a hub (A), forks (B), or room for a hub or forks ('hub',
// 'fork') at u on an edge. Null where it does not fit.
function stationMaker(targets, panels, mm, F) {
  const edges = targets[0].seams.map((seam) => [seam.a, seam.b].map((q) => scale(q, mm)));
  const cache = new Map();
  return (edge, u, role) => {
    const key = `${edge}:${u.toFixed(4)}:${role}`;
    if (!cache.has(key)) {
      const [a, b] = edges[edge], point = lerp(a, b, u), owner = seamOwner(panels, point, a, b);
      let found = null;
      if (owner) {
        const frame = frameAt(point, role === 'B' || role === 'hub' ? owner.normal : scale(owner.normal, -1));
        const rect = role === 'hub' ? footprint(frame, 'B', { B: F.ghost }) : footprint(frame, role === 'B' ? 'B' : 'A', F);
        const ghost = role === 'hub' || role === 'fork';
        if (fitsPanel(owner.panel, frame, rect)) found = { edge, t: u, role, panel: owner.panel, frame, rect, ghost };
      }
      cache.set(key, found);
    }
    return cache.get(key);
  };
}

// The group on the given edges at s, with the forks on the edges of parity
// `forks`, or null if a station does not fit or a seam cannot close.
function groupOption(members, forks, s, ctx) {
  const { station, neighbours, tasks, folds, F, L, mm } = ctx;
  const at = (v) => v % 2 ? 1 - s : s;
  const inside = new Set(members), stations = new Map(), rooms = new Map();
  for (const v of members) {
    const leaf = station(v, at(v), v % 2 === forks ? 'B' : 'A');
    if (!leaf) return null;
    stations.set(v, leaf);
  }
  for (const v of members) for (const w of neighbours.get(v)) {
    if (inside.has(w) || rooms.has(w)) continue;
    const room = station(w, at(w), stations.get(v).role === 'A' ? 'hub' : 'fork');
    if (!room) return null;
    rooms.set(w, room);
  }
  const parts = [...stations.values(), ...rooms.values()];
  for (const [i, p] of parts.entries()) for (const q of parts.slice(i + 1)) {
    if (p.panel === q.panel && !(p.ghost && q.ghost) && polygonDistance(p.rect, q.rect) < WALL) return null;
  }
  const joints = [];
  for (const task of tasks) {
    if (!task.edges.every((e) => inside.has(e))) continue;
    const [B, A] = task.edges.map((e) => stations.get(e)).sort((p) => (p.role === 'B' ? -1 : 1));
    const joint = { kind: 'seam', task, A, B, closing: [] };
    // The crease on the tree path next to the fork panel folds last.
    for (const target of task.targets) {
      const path = treePath(target, B.panel.faces.get(target), A.panel.faces.get(target));
      if (!path.length) return null;
      const last = path[0], entry = target.tree[last], axis = [entry.a, entry.b];
      const swing = swingShift(B, axis, L, mm);
      if (swing.along > swingLimit(L) || swing.across > SEAM_SIDEWAYS) return null;
      joint.closing.push({ target, last, axis, swing, before: path.slice(1), label: task.label });
    }
    joints.push(Object.assign(joint, joint.closing[0]));
  }
  if (!joints.length) return null;
  const option = {
    kind: 'seam', members, forks, s, parts, joints, stations: [...stations.values()], rooms: [...rooms.values()],
    closing: joints.flatMap((j) => j.closing), covers: new Set(joints.map((j) => j.task.key)),
  };
  if (folds) {
    // Mated leaves sweep one box; a leaf that faces a room sweeps its own.
    option.boxes = new Map();
    for (const [target, fold] of folds) {
      const boxes = [];
      for (const v of members) {
        const leaf = stations.get(v), w = target.partner[v], mate = stations.get(w);
        if (mate && leaf.role === 'A') continue;
        if (mate && !onAxis(mate, leaf, fold)) throw failure('a joint does not close on its axis');
        const body = knuckleBox(leaf, fold, F, L);
        if (hitsPanels(body, fold, [leaf.panel, (mate ?? rooms.get(w)).panel])) return null;
        boxes.push(body);
      }
      option.boxes.set(target, boxes);
    }
  }
  return option;
}

// Candidate groups for the seam tasks, best first for each task: as large
// as the stations that fit at one place allow, then stars round one edge,
// then single pairs.
function seamOptions(tasks, ctx) {
  const neighbours = new Map();
  for (const { edges: [v, w] } of tasks) for (const [a, b] of [[v, w], [w, v]]) {
    if (!neighbours.has(a)) neighbours.set(a, new Set());
    neighbours.get(a).add(b);
  }
  Object.assign(ctx, { neighbours, tasks });
  const half = Math.max(ctx.F.A.half, ctx.F.B.half), long = ctx.mm >= 4 * half + 2 * WALL + 6;
  const { centred, twinned } = ctx.order, made = new Map();
  const consider = (members, forks, s, rank) => {
    const key = [...members].sort((a, b) => a - b).join(',') + '|' + forks + '|' + s;
    if (made.has(key)) return;
    const option = groupOption(members, forks, s, ctx);
    if (option) option.rank = rank;
    made.set(key, option);
  };
  (long ? twinned : centred).forEach((s, rank) => {
    for (const forks of [0, 1]) {
      const at = (v) => v % 2 ? 1 - s : s;
      const fits = new Set([...neighbours.keys()].filter((v) => ctx.station(v, at(v), v % 2 === forks ? 'B' : 'A')));
      const seen = new Set();
      for (const v of fits) {
        if (seen.has(v)) continue;
        const part = [v];
        seen.add(v);
        for (let i = 0; i < part.length; i++) for (const w of neighbours.get(part[i])) {
          if (fits.has(w) && !seen.has(w)) { seen.add(w); part.push(w); }
        }
        if (part.length > 2) consider(part, forks, s, rank);
      }
      for (const v of fits) {
        const star = [v, ...[...neighbours.get(v)].filter((w) => fits.has(w))];
        if (star.length > 2) consider(star, forks, s, rank);
      }
      for (const { edges } of tasks) if (edges.every((e) => fits.has(e))) consider(edges, forks, s, rank);
    }
  });
  const options = [...made.values()].filter(Boolean);
  for (const task of tasks) {
    const last = (o) => o.joints.find((j) => j.task === task).last;
    // Fewest stations per pair served, then the preferred place, then the
    // end that the first target's tree folds last.
    task.options = options.filter((o) => o.covers.has(task.key))
      .sort((p, q) => p.parts.length / p.covers.size - q.parts.length / q.covers.size || p.rank - q.rank || last(q) - last(p));
  }
}

function conflict(p, q) {
  for (const a of p.parts) for (const b of q.parts) {
    if (a.panel === b.panel && !(a.ghost && b.ghost) && polygonDistance(a.rect, b.rect) < WALL) return true;
  }
  if (!p.boxes || !q.boxes) return false;
  for (const [target, boxes] of p.boxes) {
    for (const P of boxes) for (const Q of q.boxes.get(target) ?? []) if (overlap3(P, Q)) return true;
  }
  return false;
}

// A long crease gets two joints, far apart, so the panels cannot twist
// about a single joint. Try twin placements first and fall back to single
// ones.
function twins(task, gap) {
  const pairs = [];
  for (const [i, p] of task.options.entries()) for (const q of task.options.slice(i + 1)) {
    if (p.A.panel !== q.A.panel || Math.abs(p.station - q.station) < gap || conflict(p, q)) continue;
    pairs.push([p, q]);
  }
  // Wide and nearly symmetric spacing first.
  const score = ([p, q]) => Math.abs(p.t + q.t - 1) * 2 - Math.abs(p.t - q.t);
  return pairs.sort((a, b) => score(a) - score(b)).slice(0, 24);
}

// In each target, each seam joint it uses asks for its last crease to fold
// after the other creases on its path. The requests must leave the creases
// of every target a consistent order.
function ordered(placed) {
  const requests = new Map();
  for (const p of placed) for (const { target, last, before } of p.closing ?? []) {
    if (!requests.has(target)) requests.set(target, new Map());
    const after = requests.get(target);
    for (const i of before) {
      if (!after.has(i)) after.set(i, new Set());
      after.get(i).add(last);
    }
  }
  for (const after of requests.values()) {
    const state = new Map();
    const cyclic = (i) => {
      if (state.get(i) === 1) return true;
      if (state.get(i) === 2) return false;
      state.set(i, 1);
      for (const k of after.get(i) ?? []) if (cyclic(k)) return true;
      state.set(i, 2);
      return false;
    };
    if ([...after.keys()].some(cyclic)) return false;
  }
  return true;
}

function foldSequence(target, placed) {
  const count = target.tree.length, done = new Set(), order = [];
  const closes = placed.flatMap((p) => p.closing ?? []).filter((c) => c.target === target);
  const waits = (i) => closes.some((c) => c.last === i && c.before.some((k) => !done.has(k)));
  while (order.length < count) {
    const next = [...Array(count).keys()].find((i) => !done.has(i) && !waits(i));
    if (next === undefined) throw failure('no folding order closes every seam squarely');
    done.add(next);
    order.push(next);
  }
  return order;
}

// Choose joints for every crease task and groups that serve every seam task.
// With `firm`, a crease task may also go without a joint (an empty choice)
// while firm.joined says the sheet stays in one piece; firm.held must then
// accept the finished choice.
function assign(tasks, gap, mm, firm, limit = firm ? SHARED_SEARCH_LIMIT : SEARCH_LIMIT) {
  const bad = tasks.find((t) => !t.options.length && !firm);
  if (bad) throw failure(`no room for a joint on ${bad.kind === 'seam' ? 'seam ' + bad.label : 'a crease'}`);
  // Creases try twins in the search: they hold the flat net together before
  // any seam is closed. Seams get a second joint afterwards where room is left.
  // With several targets, crease joints come first, one each; seam groups
  // then find room among them, and second joints follow.
  for (const task of tasks) {
    task.choices = [...(task.kind === 'crease' && !firm ? twins(task, gap) : []), ...task.options.map((p) => [p])];
    if (firm && task.kind === 'crease') task.choices.push([]);
  }
  // The search asks about the same pairs many times; remember the answers.
  const all = [...new Set(tasks.flatMap((t) => t.options))], seen = new Map();
  all.forEach((p, i) => { p.id = i; });
  const clash = (p, q) => {
    const key = Math.min(p.id, q.id) * all.length + Math.max(p.id, q.id);
    let value = seen.get(key);
    if (value === undefined) seen.set(key, value = conflict(p, q));
    return value;
  };
  const placed = [], bare = new Set();
  const covered = (task) => task.kind === 'seam' && placed.some((p) => p.covers?.has(task.key));
  const fits = (choice) => choice.every((p) => placed.every((q) => !clash(p, q))) && ordered([...placed, ...choice]);
  let visited = 0;
  function search(pending) {
    pending = pending.filter((t) => !covered(t));
    if (!pending.length) return !firm || firm.held(placed, bare);
    if (++visited > limit) return false;
    let index = -1, options;
    for (const [i, task] of pending.entries()) {
      const valid = task.choices.filter((c) => c.length ? fits(c) : firm.joined(new Set([...bare, task])));
      if (!valid.length) return false;
      // Fewest twin choices first, then fewest choices of any kind.
      const rank = (list) => (firm && task.kind === 'seam' ? 1e6 : 0) + list.filter((c) => c.length === 2).length * 1000 + list.length;
      if (!options || rank(valid) < rank(options)) { index = i; options = valid; }
    }
    const task = pending[index], rest = pending.filter((_, i) => i !== index);
    for (const choice of options) {
      placed.push(...choice);
      if (!choice.length) bare.add(task);
      if (search(rest)) { task.chosen = choice; return true; }
      placed.length -= choice.length;
      bare.delete(task);
    }
    return false;
  }
  if (!search(tasks)) throw failure('not enough room for every joint');
  const available = fits;
  for (const task of tasks.filter((t) => t.kind === 'crease' && t.chosen.length === 1)) {
    const [first] = task.chosen;
    const twin = task.options
      .filter((p) => p.A.panel === first.A.panel && Math.abs(p.station - first.station) >= gap && available([p]))
      .sort((p, q) => Math.abs(q.station - first.station) - Math.abs(p.station - first.station))[0];
    if (twin) { placed.push(twin); task.chosen.push(twin); }
  }
  // A second group for each seam served once, as far along it as possible.
  const servings = (task) => placed.flatMap((p) => p.joints ?? []).filter((j) => j.task === task);
  for (const task of tasks.filter((t) => t.kind === 'seam')) {
    const [first, ...more] = servings(task);
    if (more.length) continue;
    const spread = (o) => Math.abs(o.joints.find((j) => j.task === task).B.t - first.B.t) * mm;
    const twin = task.options.filter((o) => !placed.includes(o) && spread(o) >= gap && available([o]))
      .sort((p, q) => spread(q) - spread(p))[0];
    if (twin) placed.push(twin);
  }
  for (const task of tasks.filter((t) => t.kind === 'seam')) task.chosen = servings(task);
  return { placed, bare: [...bare] };
}

// ---------------------------------------------------------------- holding
// In a closed target the panels hold each other: the surface is convex, so
// by Alexandrov's theorem it has only the one shape, and joints that fold one
// way only keep it convex. A segment without a joint is safe while each of
// its panels stays hinged along two different sides: a panel hinged along a
// single line would swing in about it like a flap.
function heldInEvery(targets, panels, creases, placed, bare) {
  const sides = new Map(panels.map((panel) => [panel, new Set()]));
  const side = (panel, o) => panel.loop.findIndex((p, k) => pointSegment(o, p, next(panel.loop, k)) < 1e-6);
  for (const task of creases) if (!bare.has(task)) {
    const mid = lerp(task.a, task.b, 0.5);
    for (const panel of task.panels) sides.get(panel).add('c' + side(panel, mid));
  }
  const joints = placed.flatMap((p) => p.joints ?? []);
  return targets.every((target) => panels.every((panel) => {
    const held = new Set(sides.get(panel));
    for (const j of joints) if (j.closing.some((c) => c.target === target)) {
      for (const leaf of [j.A, j.B]) if (leaf.panel === panel) held.add('c' + side(panel, leaf.frame.o));
    }
    return held.size >= 2;
  }));
}

// Seam joints only differ in cheek travel; see SWING.
export const seamJoint = (joint = {}) => ({ ...joint, stopMargin: (joint.stopMargin ?? 0.2) + SEAM_EXTRA });

// A lower bound on the square edge: every crease must be long enough for
// one joint. The planner decides the actual fit.
// No size serves a target folded flat.
// With several targets a segment may stay bare, but the sheet must still
// hang together through segments long enough for a joint: the longest
// segments that connect it set the bound.
export function sprungSizeBounds(model, joint = {}) {
  const cells = partitionCross(model.creases), loops = cells.map((cell) => ({ loop: simplified(cell) }));
  loops.forEach((loop, i) => { loop.index = i; });
  const F = jointFootprint(joint), span = 2 * Math.max(F.A.half, F.B.half);
  const tasks = creaseTasks(loops);
  const targets = model.targets ?? (model.panels ? [model] : []);
  let minimum = Math.max(0, ...tasks.map((t) => span / t.length));
  if (targets.length > 1) {
    const root = loops.map((_, i) => i), find = (i) => (root[i] === i ? i : (root[i] = find(root[i])));
    let joined = 1;
    minimum = 0;
    for (const task of [...tasks].sort((a, b) => b.length - a.length)) {
      const [a, b] = task.panels.map((p) => find(p.index));
      if (a === b) continue;
      root[a] = b;
      minimum = span / task.length;
      if (++joined === loops.length) break;
    }
  }
  if (targets.some(foldedFlat)) minimum = Infinity;
  return { minimum, panelCount: cells.length, hingeCount: tasks.length };
}

// Panels folded face to face leave no room for the cheeks, which stand
// above the inner face.
const foldedFlat = (target) => target.creases.some((c) => Math.abs(c.angle) > Math.PI - 1e-6);

// The kit creases that make up one hinge of a target's tree, by name.
function hingeName(model, entry) {
  const { a, b } = entry.hinge, d = sub(b, a), len2 = dot(d, d);
  const along = (p) => dot(sub(p, a), d) / len2;
  const on = (c) => [c.a, c.b].every((p) => Math.abs(across(sub(p, a), d)) < 1e-7 * Math.sqrt(len2) &&
    along(p) > -1e-7 && along(p) < 1 + 1e-7);
  const parts = model.creases.filter(on).sort((p, q) => along(p.a) + along(p.b) - along(q.a) - along(q.b));
  return parts.length ? parts.map((c) => c.id).join('+') : entry.hinge.id;
}

// Fold the creases of one target in an order that closes each seam squarely,
// the far side of each moving. Each step names the seams it closes and the
// panel next to the crease on the moving side.
function foldSteps(model, target, panels, placed) {
  const joints = placed.flatMap((p) => p.joints ?? []);
  return foldSequence(target, placed).map((i) => {
    const entry = target.tree[i], [a, b] = [entry.a, entry.b];
    const side = panels.filter((p) => p.faces.get(target) === entry.child);
    const touches = (p) => p.cell.some((q, k) => onSegment(q, a, b) && onSegment(next(p.cell, k), a, b));
    const moving = side.filter(touches).sort((p, q) => p.number - q.number)[0] ?? side[0];
    const closes = [...new Set(joints.filter((j) => j.closing.some((c) => c.target === target && c.last === i))
      .map((j) => j.task.label))].sort();
    return { crease: hingeName(model, entry), index: i, panel: moving.name, closes };
  });
}

// Panels joined through the given crease tasks, from the first panel.
function connected(panels, creases) {
  const reached = new Set([panels[0]]);
  for (let grew = true; grew;) {
    grew = false;
    for (const { panels: [P, Q] } of creases) {
      if (reached.has(P) !== reached.has(Q)) { reached.add(P); reached.add(Q); grew = true; }
    }
  }
  return reached.size === panels.length;
}

export function sprungKitLayout(model, options = {}) {
  const { selected, joint = {} } = options;
  const mm = edgeLength(options.edgeMm ?? 60);
  const kinds = { crease: { ...joint }, seam: seamJoint(joint) };
  for (const [kind, o] of Object.entries(kinds)) kinds[kind] = { options: o, L: sprungCheekLayout(o), F: jointFootprint(o) };
  const L = kinds.crease.L;
  const ids = new Set(selected ?? model.creases.map((c) => c.id));
  const complete = model.creases.every((c) => ids.has(c.id));
  const targets = options.completeTargets ?? (complete && model.panels ? [model] : []);
  const flat = targets.find(foldedFlat);
  if (flat) throw failure(`${flat.id} folds panels face to face`);
  const panels = buildPanels(partitionCross(model.creases.filter((c) => ids.has(c.id))), mm, L);
  let folds = null;
  if (targets.length) {
    mapTargets(targets, panels);
    folds = new Map();
    for (const target of targets) {
      const at = foldedFrameAt(target, mm, 1);
      const fold = new Map(panels.map((panel) => [panel, at(panel.interior)]));
      fold.slabs = panels.flatMap((panel) => triangulate(panel.outline).map((tri) =>
        ({ panel, body: prismBody(tri.map((i) => panel.outline[i]), fold.get(panel), L.plate) })));
      folds.set(target, fold);
    }
  }
  const station = targets.length ? stationMaker(targets, panels, mm, kinds.seam.F) : null;
  // Several targets on one sheet cut its creases into short segments. A
  // segment may go without a joint if the sheet stays in one piece and every
  // panel stays hinged along two sides in every target.
  const shared = targets.length > 1;
  const plan = (order) => {
    const creases = creaseTasks(panels);
    for (const task of creases) {
      const { F, L: Lk } = kinds.crease;
      task.options = attachEnvelopes(placements(task, F, order), folds, F, Lk);
      for (const option of task.options) option.kind = 'crease';
    }
    let seams = [];
    if (targets.length) {
      seams = seamTasks(targets);
      const { F, L: Ls } = kinds.seam;
      seamOptions(seams, { station, order, folds, F, L: Ls, mm });
    }
    const firm = shared ? {
      joined: (bare) => connected(panels, creases.filter((t) => !bare.has(t))),
      held: (placed, bare) => heldInEvery(targets, panels, creases, placed, bare),
    } : null;
    const F = kinds.seam.F;
    return { creases, seams, ...assign([...creases, ...seams], 2 * Math.max(F.A.half, F.B.half) + WALL, mm, firm,
      firm && options.scan ? SCAN_LIMIT : undefined) };
  };
  let planned;
  try { planned = plan(COARSE); } catch (error) {
    if (!shared || !(error instanceof RangeError)) throw error;
    planned = plan(FINE);
  }
  const { creases, seams, placed, bare } = planned;
  const seamJoints = placed.flatMap((p) => p.joints ?? []);
  for (const p of placed) {
    if (p.kind === 'crease') for (const side of ['A', 'B']) {
      p[side].panel.joints.push({ side, kind: 'crease', frame: p[side].frame, rect: p.rects[side] });
    }
    for (const st of p.stations ?? []) st.panel.joints.push({ side: st.role, kind: 'seam', frame: st.frame, rect: st.rect });
    // A panel that faces a leaf in place of its partner makes room for it.
    for (const room of p.rooms ?? []) room.panel.ghosts.push({ kind: room.role, frame: room.frame, rect: room.rect });
  }
  // Name the panels as every kit does: the code of the arrangement and the
  // number in reading order on the net.
  const naming = panelNaming(panels.map((p) => p.cell));
  panels.forEach((panel, i) => { panel.number = naming.numbers[i]; panel.name = naming.names[i]; });
  const stepsByTarget = targets.map((target) => foldSteps(model, target, panels, placed));
  const joints = [...placed.filter((p) => p.kind === 'crease'), ...seamJoints];
  const tasks = [...creases, ...seams];
  return { mm, L, kinds, panels, code: naming.code, tasks, joints, placed, bare, targets, stepsByTarget, target: targets[0], steps: stepsByTarget[0] ?? [] };
}

// ---------------------------------------------------------------- solids
// Tally marks on the inner face give the panel number: a long slot counts
// five and a round dimple one, so P24 needs eight marks rather than 24. The
// row keeps clear of the rim and of every joint and room cut in the panel,
// as near the centroid as a clearance of MARK_ROOM allows. A panel crowded
// by its joints, where full-size marks would come within MARK_MIN of a cut,
// gets the first of the MARK_SMALL sizes that keeps clear, searched on a
// finer grid.
const MARK_PITCH = 3.2, MARK_ROOM = 4, MARK_MIN = 1, MARK_SMALL = [0.7, 0.6];
function numberMarks(panel, L) {
  const ring = panel.loop, a = polygonArea(ring);
  const c = [0, 1].map((k) => ring.reduce((s, p, i) => {
    const q = next(ring, i);
    return s + (p[k] + q[k]) * across(p, q);
  }, 0) / (6 * a));
  const n = panel.number, fives = Math.floor(n / 5), count = fives + n % 5;
  const cuts = [...panel.joints, ...panel.ghosts].map((j) => j.rect).filter(Boolean);
  // Each mark as a box: 2 mm across the row, 6 mm along a slot, at size k.
  const boxes = (m, u, k) => Array.from({ length: count }, (_, i) => {
    const t = (i - (count - 1) / 2) * MARK_PITCH * k, h = (i < fives ? 3 : 1) * k, v = [-u[1], u[0]];
    const o = [m[0] + t * u[0], m[1] + t * u[1]];
    return [[-k, -h], [k, -h], [k, h], [-k, h]].map(([s, w]) => [o[0] + s * u[0] + w * v[0], o[1] + s * u[1] + w * v[1]]);
  });
  const room = (m, u, k) => Math.min(...boxes(m, u, k).flatMap((box) => [
    ...box.map((p) => rimDistance(ring, p)), ...cuts.map((rect) => polygonDistance(box, rect)),
  ]));
  const directions = [[1, 0], ...ring.map((p, i) => unit(sub(next(ring, i), p)))];
  const lo = [0, 1].map((k) => Math.min(...ring.map((p) => p[k]))), hi = [0, 1].map((k) => Math.max(...ring.map((p) => p[k])));
  const grid = (step) => {
    const centres = [c];
    for (let x = lo[0]; x <= hi[0]; x += step) for (let y = lo[1]; y <= hi[1]; y += step) {
      if (rimDistance(ring, [x, y]) > 2) centres.push([x, y]);
    }
    return centres;
  };
  const place = (k, centres) => {
    let best;
    search: for (const m of centres) for (const u of directions) {
      const score = Math.min(room(m, u, k), MARK_ROOM), far = norm(sub(m, c));
      if (!best || score > best.score + 1e-9 || (Math.abs(score - best.score) <= 1e-9 && far < best.far - 1e-9)) best = { m, u, k, score, far };
      if (best.score >= MARK_ROOM && best.far === 0) break search;
    }
    return best;
  };
  let best = place(1, grid(2));
  if (best.score < MARK_MIN) {
    const fine = grid(1);
    for (const k of MARK_SMALL) {
      const small = place(k, fine);
      if (small.score > best.score) best = small;
      if (best.score >= MARK_MIN) break;
    }
  }
  const { m, u, k } = best, v = [-u[1], u[0]];
  panel.marks = { at: m, along: u, room: best.score, count, size: k };
  return Array.from({ length: count }, (_, i) => {
    const t = (i - (count - 1) / 2) * MARK_PITCH * k, half = i < fives ? 2 : 0;
    const outline = Array.from({ length: 16 }, (_, j) => {
      const angle = j * Math.PI / 8, w = (Math.sin(angle) + (Math.sin(angle) >= 0 ? half : -half)) * k;
      return [m[0] + (t + Math.cos(angle) * k) * u[0] + w * v[0], m[1] + (t + Math.cos(angle) * k) * u[1] + w * v[1]];
    });
    return prism(outline, 'z', L.plate - 0.6, L.plate + 1);
  });
}

// Distance from p to the rim of ring, negative outside it.
function rimDistance(ring, p) {
  let d = Infinity, inside = false;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i], b = next(ring, i);
    const ab = [b[0] - a[0], b[1] - a[1]], ap = [p[0] - a[0], p[1] - a[1]];
    const t = Math.max(0, Math.min(1, (ap[0] * ab[0] + ap[1] * ab[1]) / (ab[0] ** 2 + ab[1] ** 2)));
    d = Math.min(d, Math.hypot(ap[0] - t * ab[0], ap[1] - t * ab[1]));
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * ab[0] / ab[1]) inside = !inside;
  }
  return inside ? d : -d;
}

export function panelSolid(panel, L, stages, marks = true) {
  let body = prism(panel.outline, 'z', 0, L.plate);
  if (marks && panel.number) body = body.subtract(unionAll(numberMarks(panel, L)));
  const count = Math.max(...['crease', 'seam'].flatMap((kind) => [stages[kind].A.length, stages[kind].B.length]));
  for (let k = 0; k < count; k++) {
    const ops = { subtract: [], union: [] };
    // A panel that faces a leaf in another target takes its ghost cut with
    // the first cuts of its own joints.
    if (k === 0) for (const { kind, frame } of panel.ghosts) {
      const map = toPanel(frame);
      ops.subtract.push(stages.ghost[kind].map(([x, y, z]) => [...map([x, y]), z]));
    }
    for (const { side, kind, frame } of panel.joints) {
      const stage = stages[kind][side][k];
      if (!stage) continue;
      const map = toPanel(frame);
      ops[stage[0]].push(stage[1].map(([x, y, z]) => [...map([x, y]), z]));
    }
    if (ops.subtract.length) body = body.subtract(unionAll(ops.subtract));
    if (ops.union.length) body = body.union(unionAll(ops.union));
  }
  return body;
}

export function createSprungKit(model, options = {}) {
  const layout = sprungKitLayout(model, options);
  const stages = Object.fromEntries(Object.entries(layout.kinds).map(([kind, { options: o }]) =>
    [kind, { A: jointStages('A', o), B: jointStages('B', o) }]));
  // Ghost cuts are made only for seam joints.
  stages.ghost = { hub: ghostCut('hub', layout.kinds.seam.options), fork: ghostCut('fork', layout.kinds.seam.options) };
  for (const panel of layout.panels) {
    panel.solid = panelSolid(panel, layout.L, stages);
    panel.tris = toTriangles(panel.solid);
  }
  // Pack the panels flat, outer face down, then turn the whole sheet to fit
  // a square bed as the other kits do. Nested on no-fit polygons, triangles
  // sit point to base; that layout is used where its square is smaller.
  const hulls = layout.panels.map((panel) => convexHull(panel.tris.flat()));
  const square = (poses) => squareBedPlacement(hulls.flatMap((hull, i) => hull.map((p) => bedPoint(poses[i], p))));
  let placements = packPanelHulls(hulls, PITCH), sheet = square(placements);
  const side = (s) => Math.max(s.width, s.depth);
  const nested = nestInSquare(hulls, PITCH, side(sheet), { step: 4, trials: 1 });
  if (nested) {
    const turned = square(nested.poses);
    if (side(turned) < side(sheet)) [placements, sheet] = [nested.poses, turned];
  }
  for (const [i, panel] of layout.panels.entries()) {
    const { cos, sin, dx, dy } = placements[i];
    panel.printTransform = {
      cos: sheet.cos * cos - sheet.sin * sin, sin: sheet.sin * cos + sheet.cos * sin,
      dx: sheet.cos * dx - sheet.sin * dy - sheet.minX, dy: sheet.sin * dx + sheet.cos * dy - sheet.minY,
    };
    panel.placed = panel.tris.map((t) => t.map((p) => [...bedPoint(panel.printTransform, p), p[2]]));
  }
  return layout;
}
