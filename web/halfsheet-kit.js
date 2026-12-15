// Print-in-place 45-degree cone hinge kit planner and builder:
//   - Any non-Q net (1-4 shapes, mirror variants, or partial crease selections)
//   - Loose, low-friction 45-degree conical internal hinges (zero bridging, zero supports)
//   - Built-in coaxial XY-spring perimeter snap seams (zero external R-pins)
//   - When compact (<= 66 mm) or unsplit, prints flat in +45 deg as ONE cross.
//   - When split into 2 half-sheets at the y = 2*edge waist crease, uses a high-strength
//     symmetric 6-knuckle center-bay barrel hinge joined by 2 opposing flat-printed waist pins
//     (4 pins printed flat on the bed = 2 active + 2 spare).
import { OUTLINE, getPattern, partitionCross } from './geometry.js';
import { panelNaming } from './panel-names.js';
import { combinedNet } from './net.js';
import { foldedFrameAt } from './folded-print.js';
import { inset, simplified } from './fabrication.js';
import {
  add, area, center, containsPoint, cross, dot, next, norm, scale, sub, triangulate, unit,
} from './geometry/polygons.js';
import { prism, toTriangles, unionAll } from './csg.js';
import {
  rpinJointOptions, coneHingeStages, waistStages, waistFootprint, waistPinSolid,
  poseWaistPins, seamStages, snapFootprint,
} from './rpin-hinge.js';

const WALL = 1.05;
const BED = 256;

const lerp = (a, b, t) => add(a, scale(sub(b, a), t));
const across = (a, b) => a[0] * b[1] - a[1] * b[0];
const polygonArea = (ring) => ring.reduce((s, p, i) => s + across(p, next(ring, i)), 0) / 2;
const foldedFlat = (target) => target.creases?.some((c) => Math.abs(c.angle) > Math.PI - 1e-6);

function ptSeg(p, a, b) {
  const d = sub(b, a);
  const len2 = dot(d, d);
  if (len2 < 1e-12) return norm(sub(p, a));
  const t = Math.max(0, Math.min(1, dot(sub(p, a), d) / len2));
  return norm(sub(p, lerp(a, b, t)));
}

function segmentsCross(a, b, c, d) {
  const s = (p, q, r) => Math.sign(across(sub(q, p), sub(r, p)));
  return s(a, b, c) * s(a, b, d) < 0 && s(c, d, a) * s(c, d, b) < 0;
}

function polyDistance(P, Q) {
  const edges = (R) => R.length === 2 ? [[R[0], R[1]]] : R.map((p, i) => [p, next(R, i)]);
  for (const [a, b] of edges(P)) for (const [c, d] of edges(Q)) if (segmentsCross(a, b, c, d)) return 0;
  if (Q.length > 2 && P.some((p) => containsPoint(Q, p))) return 0;
  if (P.length > 2 && Q.some((q) => containsPoint(P, q))) return 0;
  let m = Infinity;
  for (const p of P) for (const [c, d] of edges(Q)) m = Math.min(m, ptSeg(p, c, d));
  for (const q of Q) for (const [a, b] of edges(P)) m = Math.min(m, ptSeg(q, a, b));
  return m;
}

function inwardAt(loop, mid, uVec) {
  const n0 = [-uVec[1], uVec[0]];
  return containsPoint(loop, add(mid, scale(n0, 0.5))) ? n0 : scale(n0, -1);
}

const frameAt = (o, y) => ({ o, y, x: [y[1], -y[0]] });
const toPanel = ({ o, x, y }) => ([u, v]) => [o[0] + u * x[0] + v * y[0], o[1] + u * x[1] + v * y[1]];
const boxAt = (frame, s0, s1, d0, d1) => [
  [s0, d0], [s1, d0], [s1, d1], [s0, d1],
].map(toPanel(frame));

// 3D OBB collision helpers for checking folded clearance of internal hinges & seams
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

function knuckleBox(leaf, fold, s0, s1, L) {
  const lo = [s0, -L.barrelRadius - 0.1, 0];
  const hi = [s1, L.barrelRadius + 0.1, L.plate + L.barrelRadius + 0.1];
  const map = toPanel(leaf.frame);
  const points = [];
  for (let k = 0; k < 8; k++) {
    const x = k & 1 ? hi[0] : lo[0], y = k & 2 ? hi[1] : lo[1], z = k & 4 ? hi[2] : lo[2];
    points.push(fold.get(leaf.panel)(map([x, y]), z - L.plate));
  }
  return boxBody(points);
}

// Connected components of perimeter gluing across all complete targets
function seamComponents(targets) {
  const adj = Array.from({ length: 14 }, () => new Set());
  for (const target of targets) {
    for (let e = 0; e < 14; e++) {
      const other = target.seams.findIndex((s, k) => k !== e && s.label === target.seams[e].label);
      if (other >= 0) adj[e].add(other);
    }
  }
  const seen = new Array(14).fill(false);
  const comps = [];
  for (let e = 0; e < 14; e++) {
    if (seen[e]) continue;
    const comp = [], q = [e];
    seen[e] = true;
    while (q.length) {
      const cur = q.shift();
      comp.push(cur);
      for (const nxt of adj[cur]) if (!seen[nxt]) { seen[nxt] = true; q.push(nxt); }
    }
    comps.push(comp);
  }
  return comps;
}

// Trim needle-sharp corners (< 30 deg) to a 0.8 mm flat so nozzle extrudes cleanly
function trimTips(ring, cuts) {
  const n = ring.length;
  const out = [];
  for (let i = 0; i < n; i++) {
    const prev = ring[(i + n - 1) % n];
    const curr = ring[i];
    const nxt = ring[(i + 1) % n];
    const b = unit(sub(prev, curr)), f = unit(sub(nxt, curr));
    if (dot(b, f) <= Math.cos(Math.PI / 6)) {
      out.push(curr);
      continue;
    }
    const trim = 0.8 / norm(sub(b, f));
    const p1 = add(curr, scale(b, trim)), p2 = add(curr, scale(f, trim));
    const safe = trim < norm(sub(prev, curr)) * 0.45 && trim < norm(sub(nxt, curr)) * 0.45 &&
      cuts.every((rect) => ptSeg(p1, rect[0], rect[1]) > 0.6 && ptSeg(p2, rect[0], rect[1]) > 0.6);
    if (safe) out.push(p1, p2);
    else out.push(curr);
  }
  return area(out) >= Math.max(4, area(ring) * 0.92) ? out : ring;
}

// Tally dimple/slot marks on the inner face (z = plate - 0.45 .. plate + 0.5)
function numberMarkSolids(panel, L) {
  const ring = panel.loop, a = polygonArea(ring);
  const c = [0, 1].map((k) => ring.reduce((s, p, i) => {
    const q = next(ring, i);
    return s + (p[k] + q[k]) * across(p, q);
  }, 0) / (6 * a));
  const n = panel.number, fives = Math.floor(n / 5), count = fives + (n % 5);
  const cuts = panel.cuts;
  const PITCH = 3.0, ROOM = 3.5;
  const boxes = (m, u, k) => Array.from({ length: count }, (_, i) => {
    const t = (i - (count - 1) / 2) * PITCH * k;
    const h = (i < fives ? 2.6 : 0.9) * k;
    const v = [-u[1], u[0]];
    const o = [m[0] + t * u[0], m[1] + t * u[1]];
    return [[-0.9 * k, -h], [0.9 * k, -h], [0.9 * k, h], [-0.9 * k, h]]
      .map(([s, w]) => [o[0] + s * u[0] + w * v[0], o[1] + s * u[1] + w * v[1]]);
  });
  const rimDist = (p) => Math.min(...ring.map((q, i) => ptSeg(p, q, next(ring, i))));
  const room = (m, u, k) => Math.min(...boxes(m, u, k).flatMap((b) => [
    ...b.map(rimDist),
    ...cuts.map((r) => polyDistance(b, r)),
  ]));
  const dirs = [[1, 0], ...ring.map((p, i) => unit(sub(next(ring, i), p)))];
  const lo = [0, 1].map((k) => Math.min(...ring.map((p) => p[k])));
  const hi = [0, 1].map((k) => Math.max(...ring.map((p) => p[k])));
  const grid = (step) => {
    const pts = [c];
    for (let x = lo[0]; x <= hi[0]; x += step) {
      for (let y = lo[1]; y <= hi[1]; y += step) {
        if (containsPoint(ring, [x, y]) && rimDist([x, y]) > 1.8) pts.push([x, y]);
      }
    }
    return pts;
  };
  const place = (k, centres) => {
    let best;
    search: for (const m of centres) for (const u of dirs) {
      const score = Math.min(room(m, u, k), ROOM), far = norm(sub(m, c));
      if (!best || score > best.score + 1e-9 || (Math.abs(score - best.score) <= 1e-9 && far < best.far - 1e-9)) {
        best = { m, u, k, score, far };
      }
      if (best.score >= ROOM && best.far === 0) break search;
    }
    return best;
  };
  let best = place(1, grid(2.5));
  if (!best || best.score < 0.9) {
    for (const k of [0.75, 0.65]) {
      const cand = place(k, grid(1.5));
      if (cand && (!best || cand.score > best.score)) best = cand;
      if (best && best.score >= 0.9) break;
    }
  }
  panel.markPlacement = best;
  if (!best || best.score < 0.4) return [];
  return boxes(best.m, best.u, best.k).map((b) => prism(b, 'z', L.plate - 0.45, L.plate + 0.5));
}

function transformSolid2D(solid, deg, dx, dy) {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  return solid.map(([x, y, z]) => [c * x - s * y + dx, s * x + c * y + dy, z]);
}

function transformPoint2D([x, y], deg, dx, dy) {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  return [c * x - s * y + dx, s * x + c * y + dy];
}

function planBedLayout(panels, edgeMm, useWaist, plateLayout = 'single') {
  if (plateLayout === 'two-plate' && useWaist) {
    // Plate 1: Upper T halfsheet rotated -45 deg, centered in 256 mm plate
    const upper = panels.filter((p) => p.half === 'upper');
    const lower = panels.filter((p) => p.half === 'lower');
    const uRot = upper.flatMap((p) => p.loop.map((q) => transformPoint2D(q, -45, 0, 0)));
    const uMinX = Math.min(...uRot.map((p) => p[0])), uMaxX = Math.max(...uRot.map((p) => p[0]));
    const uMinY = Math.min(...uRot.map((p) => p[1])), uMaxY = Math.max(...uRot.map((p) => p[1]));
    const uFits = (uMaxX - uMinX) <= BED - 10 && (uMaxY - uMinY) <= BED - 10;
    const upperPose = {
      deg: -45,
      dx: uFits ? BED / 2 - (uMinX + uMaxX) / 2 : 10 - uMinX,
      dy: uFits ? BED / 2 - (uMinY + uMaxY) / 2 : 10 - uMinY,
    };
    for (const p of upper) { p.pose = upperPose; p.plate = 0; }

    // Plate 2: Lower Domino (x in [a, 2a], y in [2a, 4a]) centered near (128, 128) + 4 waist pins (2 active + 2 spare)
    const p2Fits = edgeMm <= BED - 10 && 2 * edgeMm <= BED - 10;
    const lowerPose = {
      deg: 0,
      dx: p2Fits ? BED / 2 - 1.5 * edgeMm : 10 - edgeMm,
      dy: p2Fits ? BED / 2 - 3 * edgeMm : 10 - 2 * edgeMm,
    };
    for (const p of lower) { p.pose = lowerPose; p.plate = 1; }
    const pinOriginX = lowerPose.dx + 2 * edgeMm + 12;
    const pinMidY = lowerPose.dy + 3 * edgeMm;
    const waistPinPoses = Array.from({ length: 4 }, (_, i) => ({
      deg: 0,
      dx: pinOriginX,
      dy: pinMidY + (i - 1.5) * 8.5,
      plate: 1,
    }));
    return { plateCount: 2, upperPose, lowerPose, waistPinPoses, rPinPoses: [] };
  }

  // Single-plate mode (or 1-piece monolithic cross when waist is not split)
  if (useWaist) {
    const dy1 = (BED - 3 * edgeMm) / 2;
    const leftMargin = (BED - (3 * edgeMm + 12)) / 2;
    const dx1 = leftMargin + 2 * edgeMm;
    const upperPose = { deg: 90, dx: dx1, dy: dy1 };
    const lowerPose = { deg: 0, dx: dx1 + 12 - edgeMm, dy: dy1 - 2 * edgeMm };
    for (const p of panels) { p.pose = p.half === 'upper' ? upperPose : lowerPose; p.plate = 0; }
    // Tuck 4 waist pins (2 active + 2 spare) inside Upper T's bottom-middle empty pocket
    const pinOriginX = leftMargin + 1.5 * edgeMm - 5.3;
    const pinMidY = dy1 + 0.5 * edgeMm;
    const waistPinPoses = Array.from({ length: 4 }, (_, i) => ({
      deg: 0,
      dx: pinOriginX,
      dy: pinMidY + (i - 1.5) * 8.5,
      plate: 0,
    }));
    return { plateCount: 1, upperPose, lowerPose, waistPinPoses, rPinPoses: [] };
  }

  // Monolithic 1-piece cross rotated +45 deg (keeps upper-right corner below P2S wipe zone)
  const rotPts = panels.flatMap((p) => p.loop.map((q) => transformPoint2D(q, 45, 0, 0)));
  const minX = Math.min(...rotPts.map((p) => p[0])), maxX = Math.max(...rotPts.map((p) => p[0]));
  const minY = Math.min(...rotPts.map((p) => p[1])), maxY = Math.max(...rotPts.map((p) => p[1]));
  const fitsP2S = (maxX - minX) <= BED - 10 && (maxY - minY) <= BED - 10;
  const upperPose = {
    deg: 45,
    dx: fitsP2S ? BED / 2 - (minX + maxX) / 2 : 10 - minX,
    dy: fitsP2S ? BED / 2 - (minY + maxY) / 2 : 10 - minY,
  };
  for (const p of panels) { p.pose = upperPose; p.plate = 0; }
  return { plateCount: 1, upperPose, lowerPose: null, waistPinPoses: [], rPinPoses: [] };
}

// ------------------------------------------------------------------
// Fast Geometry & Placement Planner (no CSG solid construction)
// ------------------------------------------------------------------
export function planRPinKit(options = {}) {
  const edgeMm = options.edgeMm ?? 66.0;
  const coneProfile = options.coneProfile === 'standard' ? 'standard' : 'compact';
  const plateLayout = options.plateLayout === 'two-plate' ? 'two-plate' : 'single';
  const L = rpinJointOptions(coneProfile, options.joint);
  const coneHalf = Math.max(Math.abs(L.coneA1[0]), Math.abs(L.coneA2[1])) + 0.30;
  const minCreaseLen = 2 * (coneHalf + 0.50);

  let net, targets, creases;
  if (options.model) {
    const ids = options.selected && new Set(options.selected);
    creases = ids ? options.model.creases.filter((c) => ids.has(c.id)) : options.model.creases;
    targets = options.completeTargets ?? options.model.targets ?? [];
    net = {
      id: options.model.id ?? (targets.map((t) => t.id).join('+') || 'net'),
      creases,
      seams: options.model.seams ?? [],
    };
  } else {
    const patternIds = options.patterns ?? ['C0', 'T1', 'P1m', 'O0m'];
    targets = patternIds.map(getPattern);
    net = combinedNet(targets[0], new Set(targets[0].creases.map((c) => c.id)), targets.slice(1));
    creases = net.creases;
  }

  if (!creases.length) throw new RangeError('No creases selected for R-pin kit');
  if (targets.some(foldedFlat)) {
    throw new RangeError('Flat-folding Q shapes are not supported by the R-pin cone hinge kit');
  }

  const rawCells = partitionCross(creases).map(simplified);
  const panels = rawCells.map((cell, index) => {
    const loop = cell.map((p) => scale(p, edgeMm));
    const outline = inset(loop, L.setback);
    if (outline.length !== loop.length || !(area(outline) > 4)) {
      throw new RangeError(`Panel ${index + 1} is too small at ${edgeMm} mm`);
    }
    for (let i = 0; i < loop.length; i++) {
      if (dot(sub(next(outline, i), outline[i]), sub(next(loop, i), loop[i])) <= 1e-5) {
        throw new RangeError(`Panel ${index + 1} edge collapsed at ${edgeMm} mm`);
      }
    }
    const ear = triangulate(cell)[0].map((i) => cell[i]);
    const interior = center(ear);
    const cy = loop.reduce((s, p) => s + p[1], 0) / loop.length;
    return {
      index, cell, loop, outline, interior, cy,
      half: cy < 2 * edgeMm ? 'upper' : 'lower',
      cuts: [],
    };
  });

  const naming = panelNaming(panels.map((p) => p.cell));
  panels.forEach((p, i) => { p.number = naming.numbers[i]; p.name = naming.names[i]; });
  const ordered = [...panels].sort((a, b) => a.number - b.number);

  // Lazy folded frames & slab bodies for 3D collision verification across targets
  let foldsCache;
  const getFolds = () => {
    if (foldsCache) return foldsCache;
    foldsCache = new Map();
    for (const target of targets) {
      const at = foldedFrameAt(target, edgeMm, 1);
      const map = new Map(panels.map((p) => [p, at(p.interior)]));
      map.slabs = panels.flatMap((p) => triangulate(p.outline).map((tri) => ({
        panel: p,
        body: prismBody(tri.map((i) => p.outline[i]), map.get(p), L.plate),
      })));
      foldsCache.set(target, map);
    }
    return foldsCache;
  };

  const fitsPoly = (panel, ownMid, rect) => {
    if (!rect.every((pt) => containsPoint(panel.loop, pt))) return false;
    for (let k = 0; k < panel.loop.length; k++) {
      const P = panel.loop[k], Q = next(panel.loop, k);
      if (ptSeg(ownMid, P, Q) < 1e-3) continue;
      for (const pt of rect.slice(2)) if (ptSeg(pt, P, Q) < WALL) return false;
    }
    return true;
  };

  // Detect internal shared creases
  const internalAll = [];
  for (let i = 0; i < panels.length; i++) for (let j = i + 1; j < panels.length; j++) {
    const P = panels[i], Q = panels[j];
    P.loop.forEach((p, ki) => {
      const q = next(P.loop, ki), u = unit(sub(q, p)), len = norm(sub(q, p));
      Q.loop.forEach((r, kj) => {
        const s = next(Q.loop, kj);
        if (Math.abs(across(sub(r, p), u)) > 1e-4 || Math.abs(across(sub(s, p), u)) > 1e-4) return;
        const lo = Math.max(0, Math.min(dot(sub(r, p), u), dot(sub(s, p), u)));
        const hi = Math.min(len, Math.max(dot(sub(r, p), u), dot(sub(s, p), u)));
        if (hi - lo < 1e-3) return;
        const p0 = add(p, scale(u, lo)), p1 = add(p, scale(u, hi));
        const isWaist = Math.abs(p0[1] - 2 * edgeMm) < 1e-2 && Math.abs(p1[1] - 2 * edgeMm) < 1e-2;
        internalAll.push({ id: internalAll.length, panels: [P, Q], a: p0, b: p1, u, len: hi - lo, isWaist });
      });
    });
  }

  if (internalAll.some((c) => c.len < minCreaseLen)) {
    throw new RangeError(`Crease shorter than cone hinge minimum at ${edgeMm} mm`);
  }

  // 1) Optional 2-halfsheet waist split using symmetric center-bay insertable twin-pin barrel hinge
  const waistMinEdge = coneProfile === 'compact' ? 58 : 66;
  const wantWaist = options.splitWaist === true || (
    options.splitWaist !== false && (
      plateLayout === 'two-plate' ? edgeMm >= waistMinEdge : (edgeMm > waistMinEdge && edgeMm <= 76)
    )
  );
  let useWaist = false;
  const waistJoints = [];
  const waistBoxes = new Map(targets.map((t) => [t, []]));

  if (wantWaist) {
    const cleanSides = panels.every((p) => Math.abs(p.cy - 2 * edgeMm) > 1e-2) &&
      panels.some((p) => p.half === 'upper') && panels.some((p) => p.half === 'lower');
    const waistCands = internalAll.filter((c) => c.isWaist);
    const otherCrosses = internalAll.some((c) => !c.isWaist && c.panels[0].half !== c.panels[1].half);
    if (cleanSides && waistCands.length === 1 && Math.abs(waistCands[0].len - edgeMm) < 1e-2 && !otherCrosses) {
      const wc = waistCands[0];
      const [wA, wB] = wc.panels[0].half === 'upper' ? [wc.panels[0], wc.panels[1]] : [wc.panels[1], wc.panels[0]];
      const wMid = lerp(wc.a, wc.b, 0.50);
      const wNormalB = inwardAt(wB.loop, wMid, wc.u);
      const wFrame = frameAt(wMid, wNormalB);

      let picked = null;
      for (const waistMode of ['6k', '4k']) {
        const fp = waistFootprint(waistMode, L);
        const cutA = boxAt(wFrame, -fp.halfSpan - 0.05, fp.halfSpan + 0.05, -fp.depth - 0.05, -0.05);
        const cutB = boxAt(wFrame, -fp.halfSpan - 0.05, fp.halfSpan + 0.05, 0.05, fp.depth + 0.05);
        if (!fitsPoly(wA, wMid, cutA) || !fitsPoly(wB, wMid, cutB)) continue;
        const spanHalf = fp.halfSpan + 0.05;
        const boxes = new Map();
        let ok = true;
        for (const [target, fold] of getFolds()) {
          const wb = knuckleBox({ panel: wB, frame: wFrame }, fold, -spanHalf, spanHalf, { ...L, barrelRadius: L.waistBarrelR });
          if (fold.slabs.some(({ panel, body: slab }) => panel !== wA && panel !== wB && overlap3(wb, slab))) {
            ok = false; break;
          }
          boxes.set(target, wb);
        }
        if (ok) {
          picked = { kind: 'waist', crease: wc, t: 0.50, waistMode, A: { panel: wA, frame: wFrame }, B: { panel: wB, frame: wFrame }, cutA, cutB, boxes };
          break;
        }
      }
      if (picked) {
        useWaist = true;
        waistJoints.push(picked);
        wA.cuts.push(picked.cutA);
        wB.cuts.push(picked.cutB);
        for (const [target, wb] of picked.boxes) waistBoxes.get(target).push(wb);
      }
    }
    if (!useWaist && options.splitWaist === true) {
      throw new RangeError('Waist split cannot be placed on this net at ' + edgeMm + ' mm');
    }
  }

  // 2) Perimeter seams (built-in coaxial XY-spring snaps, zero external R-pins)
  const seamStations = [];
  const seamPairsByTarget = [];
  const seamBoxes = new Map(targets.map((t) => [t, []]));
  const sOdd = snapFootprint('seam', 'odd', L);
  const sEven = snapFootprint('seam', 'even', L);

  if (targets.length > 0) {
    const stationsByEdge = new Array(14);
    const comps = seamComponents(targets);
    const uCands = options.uOdd != null
      ? [options.uOdd]
      : [0.74, 0.72, 0.76, 0.78, 0.50, 0.26, 0.28, 0.24, 0.22, 0.68, 0.32, 0.64, 0.36, 0.60, 0.40, 0.55, 0.45];

    for (const comp of comps) {
      let chosen = null;
      searchComp: for (const oddParity of [0, 1]) {
        for (const uOdd of uCands) {
          const trial = new Map();
          let ok = true;
          for (const e of comp) {
            const A = scale(OUTLINE[e], edgeMm), B = scale(OUTLINE[(e + 1) % 14], edgeMm);
            const uVec = unit(sub(B, A));
            const isOddRole = (e % 2) === oddParity;
            const u0 = isOddRole ? uOdd : 1 - uOdd;
            const mid = add(A, scale(uVec, u0 * edgeMm));
            const nIn = [-uVec[1], uVec[0]];
            const owner = panels.find((p) => containsPoint(p.loop, add(mid, scale(nIn, 0.5))));
            if (!owner) { ok = false; break; }
            const role = isOddRole ? 'odd' : 'even';
            const yDir = role === 'odd' ? scale(nIn, -1) : nIn;
            const frame = frameAt(mid, yDir);
            const cuts = role === 'odd'
              ? [boxAt(frame, -sOdd.halfSpan - 0.05, sOdd.halfSpan + 0.05, -sOdd.depth - 0.05, -0.05)]
              : [
                boxAt(frame, -sEven.halfSpan - 0.05, -sEven.hubHalf, 0.05, sEven.pocketDepth),
                boxAt(frame, sEven.hubHalf, sEven.halfSpan + 0.05, 0.05, sEven.pocketDepth),
              ];
            const roots = role === 'odd'
              ? cuts
              : [boxAt(frame, -sEven.hubHalf, sEven.hubHalf, 0.05, sEven.rootDepth)];
            if (![...cuts, ...roots].every((r) => fitsPoly(owner, mid, r))) { ok = false; break; }
            if (cuts.some((r) => owner.cuts.some((o) => polyDistance(r, o) < WALL))) { ok = false; break; }
            for (const other of trial.values()) {
              if (other.panel === owner && cuts.some((r) => other.cuts.some((o) => polyDistance(r, o) < WALL))) {
                ok = false; break;
              }
            }
            if (!ok) break;
            trial.set(e, { kind: 'seam', edge: e + 1, role, u: u0, panel: owner, frame, cuts });
          }
          if (!ok) continue;

          // Check 3D folded clearance of each coaxial snap inside this component
          const folds = getFolds();
          const trialBoxes = new Map(targets.map((t) => [t, []]));
          const sSpanHalf = Math.max(sOdd.halfSpan, sEven.halfSpan) + 0.05;
          for (const target of targets) {
            const fold = folds.get(target);
            const wbs = waistBoxes.get(target);
            const existing = seamBoxes.get(target);
            for (const e of comp) {
              const other = target.seams.findIndex((s, k) => k !== e && s.label === target.seams[e].label);
              if (other < e) continue;
              const stA = trial.get(e), stB = trial.get(other);
              if (!stA || !stB) { ok = false; break; }
              const oddSt = stA.role === 'odd' ? stA : stB;
              const evenSt = stA.role === 'even' ? stA : stB;
              const sb = knuckleBox(oddSt, fold, -sSpanHalf, sSpanHalf, { ...L, barrelRadius: L.seamBarrelR });
              if (fold.slabs.some(({ panel, body: slab }) => panel !== oddSt.panel && panel !== evenSt.panel && overlap3(sb, slab))) {
                ok = false; break;
              }
              if (wbs.some((wb) => overlap3(sb, wb))) { ok = false; break; }
              if (existing.some((eb) => overlap3(sb, eb))) { ok = false; break; }
              if (trialBoxes.get(target).some((tb) => overlap3(sb, tb))) { ok = false; break; }
              trialBoxes.get(target).push(sb);
            }
            if (!ok) break;
          }
          if (ok) {
            chosen = { trial, trialBoxes };
            break searchComp;
          }
        }
      }
      if (!chosen) throw new RangeError(`Perimeter seams cannot fit at ${edgeMm} mm`);
      for (const [e, st] of chosen.trial) {
        st.panel.cuts.push(...st.cuts);
        stationsByEdge[e] = st;
      }
      for (const target of targets) seamBoxes.get(target).push(...chosen.trialBoxes.get(target));
    }

    seamStations.push(...stationsByEdge);
    for (const target of targets) {
      const pairs = [];
      for (let e = 0; e < 14; e++) {
        const other = target.seams.findIndex((s, k) => k !== e && s.label === target.seams[e].label);
        if (other < e) continue;
        const stE = seamStations[e], stO = seamStations[other];
        const oddSt = stE.role === 'odd' ? stE : stO;
        const evenSt = stE.role === 'even' ? stE : stO;
        pairs.push({
          label: target.seams[e].label,
          oddEdge: oddSt.edge,
          evenEdge: evenSt.edge,
          odd: oddSt,
          even: evenSt,
        });
      }
      seamPairsByTarget.push({ target, pairs });
    }
  }

  // 3) Plan internal 45-deg cone hinges with 2D wall clearance + 3D folded clearance
  const internal = internalAll.filter((c) => !useWaist || !c.isWaist);
  const tsShort = [0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7, 0.25, 0.75, 0.42, 0.58, 0.38, 0.62, 0.32, 0.68, 0.22, 0.78];
  const tsLong = [0.25, 0.75, 0.28, 0.72, 0.22, 0.78, 0.30, 0.70, 0.35, 0.65, 0.40, 0.60, 0.50, 0.45, 0.55, 0.32, 0.68, 0.20, 0.80];
  const makeOption = (c, t, flip) => {
    const along = t * c.len;
    if (along < coneHalf + 0.5 || c.len - along < coneHalf + 0.5) return null;
    const mid = add(c.a, scale(c.u, along));
    const [pA, pB] = flip ? [c.panels[1], c.panels[0]] : [c.panels[0], c.panels[1]];
    const nB = inwardAt(pB.loop, mid, c.u);
    const frame = frameAt(mid, nB);
    const cutsA = [boxAt(frame, L.coneB[0] - 0.18, L.coneB[1] + 0.18, -L.pocketDepth, -0.05)];
    const rootsA = [
      boxAt(frame, L.coneA1[0], L.coneA1[1], -L.rootDepth, -0.05),
      boxAt(frame, L.coneA2[0], L.coneA2[1], -L.rootDepth, -0.05),
    ];
    const cutsB = [
      boxAt(frame, L.coneA1[0] - 0.18, L.coneB[0], 0.05, L.pocketDepth),
      boxAt(frame, L.coneB[1], L.coneA2[1] + 0.18, 0.05, L.pocketDepth),
    ];
    const rootsB = [boxAt(frame, L.coneB[0], L.coneB[1], 0.05, L.rootDepth)];
    if (![...cutsA, ...rootsA].every((r) => fitsPoly(pA, mid, r))) return null;
    if (![...cutsB, ...rootsB].every((r) => fitsPoly(pB, mid, r))) return null;
    if (cutsA.some((r) => pA.cuts.some((o) => polyDistance(r, o) < WALL))) return null;
    if (cutsB.some((r) => pB.cuts.some((o) => polyDistance(r, o) < WALL))) return null;

    const boxes = new Map();
    for (const [target, fold] of getFolds()) {
      const body = knuckleBox({ panel: pB, frame }, fold, L.coneA1[0], L.coneA2[1], L);
      if (fold.slabs.some(({ panel, body: slab }) => panel !== pA && panel !== pB && overlap3(body, slab))) {
        return null;
      }
      const wbs = waistBoxes.get(target);
      if (wbs.some((wb) => overlap3(body, wb))) return null;
      if (seamBoxes.get(target).some((sb) => overlap3(body, sb))) return null;
      boxes.set(target, body);
    }
    return { kind: 'cone', crease: c, t, A: { panel: pA, frame }, B: { panel: pB, frame }, cutsA, cutsB, boxes };
  };

  for (const c of internal) {
    c.opts = [];
    const stations = c.len >= 34 ? tsLong : tsShort;
    for (const t of stations) {
      for (const flip of [false, true]) {
        const opt = makeOption(c, t, flip);
        if (opt) c.opts.push(opt);
      }
    }
    if (!c.opts.length) throw new RangeError(`No valid cone hinge option on ${c.panels[0].name}-${c.panels[1].name}`);
  }
  internal.sort((a, b) => a.opts.length - b.opts.length);

  const placedCones = [];
  const boxClashes = (opt) => placedCones.some((other) => {
    for (const target of targets) {
      if (overlap3(opt.boxes.get(target), other.boxes.get(target))) return true;
    }
    return false;
  });

  let nodes = 0;
  const nodeLimit = options.scan ? 3000 : 12000;
  function solve(idx) {
    if (idx === internal.length) return true;
    if (++nodes > nodeLimit) return false;
    const c = internal[idx];
    for (const opt of c.opts) {
      if (opt.cutsA.some((r) => opt.A.panel.cuts.some((o) => polyDistance(r, o) < WALL))) continue;
      if (opt.cutsB.some((r) => opt.B.panel.cuts.some((o) => polyDistance(r, o) < WALL))) continue;
      if (boxClashes(opt)) continue;
      opt.A.panel.cuts.push(...opt.cutsA);
      opt.B.panel.cuts.push(...opt.cutsB);
      placedCones.push(opt);
      c.chosen = [opt];
      if (solve(idx + 1)) return true;
      placedCones.pop();
      opt.A.panel.cuts.length -= opt.cutsA.length;
      opt.B.panel.cuts.length -= opt.cutsB.length;
    }
    return false;
  }
  if (!solve(0)) throw new RangeError('Failed to place all internal cone hinges simultaneously');

  // Add symmetric twin cone hinges on long creases (>= 34 mm) and optional 3rd center hinge on very long creases (>= 68 mm)
  const addExtraCone = (c, candidates) => {
    const first = c.chosen[0];
    for (const t of candidates) {
      if (c.chosen.some((ch) => Math.abs(t - ch.t) * c.len < 13.5)) continue;
      const opt = makeOption(c, t, first.A.panel !== c.panels[0]);
      if (!opt) continue;
      if (opt.cutsA.some((r) => opt.A.panel.cuts.some((o) => polyDistance(r, o) < WALL))) continue;
      if (opt.cutsB.some((r) => opt.B.panel.cuts.some((o) => polyDistance(r, o) < WALL))) continue;
      if (boxClashes(opt)) continue;
      opt.A.panel.cuts.push(...opt.cutsA);
      opt.B.panel.cuts.push(...opt.cutsB);
      placedCones.push(opt);
      c.chosen.push(opt);
      return true;
    }
    return false;
  };
  for (const c of internal) {
    if (c.len < 34) continue;
    const mirrorT = 1 - c.chosen[0].t;
    const twinPool = [0.25, 0.75, 0.28, 0.72, 0.22, 0.78, 0.30, 0.70, 0.32, 0.68, 0.20, 0.80]
      .sort((a, b) => Math.abs(a - mirrorT) - Math.abs(b - mirrorT));
    if (addExtraCone(c, twinPool) && c.len >= 68) {
      addExtraCone(c, [0.50, 0.46, 0.54]);
    }
  }

  // 4) Plan bed placement (2-plate vs 1-plate, zero loose pins)
  const layout = planBedLayout(panels, edgeMm, useWaist, plateLayout);

  return {
    edgeMm,
    coneProfile,
    plateLayout,
    L,
    targets,
    net,
    panels: ordered,
    code: naming.code,
    useWaist,
    placedCones,
    waistJoints,
    waistJoint: waistJoints[0] ?? null,
    seamStations,
    seamPairsByTarget,
    ...layout,
  };
}

// Add 1-layer (0.20 mm) Ø 6.4 mm breakaway mouse-ear discs at outer corners & acute outer tips
function attachMouseEars(panels, { edgeMm, useWaist, seamStations, waistJoints, placedCones, waistPins = [] }) {
  const outlineSegs = OUTLINE.map((a, i) => {
    const P = scale(a, edgeMm), Q = scale(OUTLINE[(i + 1) % 14], edgeMm);
    return { P, Q, u: unit(sub(Q, P)), len: norm(sub(Q, P)) };
  });
  const sheetCorners = OUTLINE.map((p) => scale(p, edgeMm));
  if (useWaist) sheetCorners.push([edgeMm, 2 * edgeMm], [2 * edgeMm, 2 * edgeMm]);
  const isSheetCorner = (v) => sheetCorners.some((c) => norm(sub(v, c)) < 1e-2);
  const onBoundary = (a, b) => {
    if (useWaist && Math.abs(a[1] - 2 * edgeMm) < 1e-2 && Math.abs(b[1] - 2 * edgeMm) < 1e-2) return true;
    return outlineSegs.some(({ P, Q, u, len }) =>
      Math.abs(across(sub(a, P), u)) < 1e-3 &&
      Math.abs(across(sub(b, P), u)) < 1e-3 &&
      Math.min(dot(sub(a, P), u), dot(sub(b, P), u)) >= -1e-3 &&
      Math.max(dot(sub(a, P), u), dot(sub(b, P), u)) <= len + 1e-3,
    );
  };
  const cornerAngle = (ring, idx) => {
    const prev = ring[(idx + ring.length - 1) % ring.length], cur = ring[idx], nxt = next(ring, idx);
    return Math.acos(Math.max(-1, Math.min(1, dot(unit(sub(prev, cur)), unit(sub(nxt, cur)))))) * 180 / Math.PI;
  };

  const plateIds = [...new Set(panels.map((p) => p.plate ?? 0))];
  for (const plateIdx of plateIds) {
    const platePanels = panels.filter((p) => (p.plate ?? 0) === plateIdx);
    const placedLoops = platePanels.map((p) => ({
      panel: p,
      ring: p.loop.map((q) => transformPoint2D(q, p.pose.deg, p.pose.dx, p.pose.dy)),
    }));
    const fitsBed = placedLoops.every(({ ring }) => ring.every(([x, y]) => x >= 0 && x <= BED && y >= 0 && y <= BED));

    const barrelCenters = [];
    for (const s of seamStations) {
      if ((s.panel.plate ?? 0) === plateIdx) barrelCenters.push({ pt: transformPoint2D(s.frame.o, s.panel.pose.deg, s.panel.pose.dx, s.panel.pose.dy), minD: 5.8 });
    }
    for (const wj of waistJoints) {
      for (const leaf of [wj.A, wj.B]) {
        if ((leaf.panel.plate ?? 0) === plateIdx) barrelCenters.push({ pt: transformPoint2D(leaf.frame.o, leaf.panel.pose.deg, leaf.panel.pose.dx, leaf.panel.pose.dy), minD: 5.2 });
      }
    }
    for (const h of placedCones) {
      for (const leaf of [h.A, h.B]) {
        if ((leaf.panel.plate ?? 0) === plateIdx) barrelCenters.push({ pt: transformPoint2D(leaf.frame.o, leaf.panel.pose.deg, leaf.panel.pose.dx, leaf.panel.pose.dy), minD: 5.2 });
      }
    }
    const pinRects = waistPins
      .filter((wp) => (wp.plate ?? 0) === plateIdx)
      .map((wp) => {
        const [[x0, y0], [x1, y1]] = wp.solid.bounds;
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
      });

    const placedEars = [];
    for (const { panel, ring } of placedLoops) {
      const myEars = [];
      for (let i = 0; i < panel.loop.length; i++) {
        const A = panel.loop[i], B = next(panel.loop, i);
        if (!onBoundary(A, B)) continue;
        const pA = ring[i], pB = next(ring, i);
        const len = norm(sub(pB, pA));
        if (len < 4.5) continue;
        const uAB = unit(sub(pB, pA));
        const nOut = scale(inwardAt(ring, lerp(pA, pB, 0.5), uAB), -1);
        const endpoints = [
          { orig: A, pt: pA, along: uAB, idx: i },
          { orig: B, pt: pB, along: scale(uAB, -1), idx: (i + 1) % panel.loop.length },
        ];
        for (const ep of endpoints) {
          const ang = cornerAngle(panel.loop, ep.idx);
          if (ang >= 45 && !isSheetCorner(ep.orig)) continue;
          const cx = add(ep.pt, add(scale(ep.along, 1.8), scale(nOut, 2.0)));
          const disc = Array.from({ length: 12 }, (_, k) => {
            const a = (2 * Math.PI * k) / 12;
            return [cx[0] + 3.2 * Math.cos(a), cx[1] + 3.2 * Math.sin(a)];
          });
          if (fitsBed && disc.some(([x, y]) => x < 4.0 || x > BED - 4.0 || y < 4.0 || y > BED - 4.0)) continue;
          if (fitsBed && disc.some(([x, y]) => x >= 150 && x <= 219 && y >= 232)) continue;
          if (placedEars.some((ec) => norm(sub(cx, ec)) < 6.8)) continue;
          if (barrelCenters.some(({ pt, minD }) => norm(sub(cx, pt)) < minD)) continue;
          if (placedLoops.some((other) => other.panel !== panel && polyDistance(disc, other.ring) < 1.0)) continue;
          if (pinRects.some((pr) => polyDistance(disc, pr) < 1.8)) continue;
          placedEars.push(cx);
          myEars.push(prism(disc, 'z', 0, 0.20));
        }
      }
      if (myEars.length) {
        panel.placedSolid = panel.placedSolid.union(unionAll(myEars));
        panel.placed = toTriangles(panel.placedSolid);
      }
    }
  }
}

// ------------------------------------------------------------------
// Full CSG Kit Builder
// ------------------------------------------------------------------
export function createHalfSheetKit(options = {}) {
  const plan = planRPinKit(options);
  const {
    edgeMm, coneProfile, plateLayout, plateCount, L, targets, net, panels, code, useWaist,
    placedCones, waistJoints, waistJoint, seamStations, seamPairsByTarget,
    upperPose, lowerPose, waistPinPoses,
  } = plan;

  // Build panel CSG Solids (ordered: subtract pockets -> union barrels/cones -> subtract bore/marks)
  const panelStages = new Map(panels.map((p) => [p, []]));
  const pushJointStages = (panel, frame, stages) => {
    const map = toPanel(frame);
    const list = panelStages.get(panel);
    stages.forEach(([op, solid], idx) => {
      const transformed = solid.map(([lx, ly, lz]) => [...map([lx, ly]), lz]);
      list.push({ stage: idx, op, solid: transformed });
    });
  };
  for (const h of placedCones) {
    pushJointStages(h.A.panel, h.A.frame, coneHingeStages('A', L));
    pushJointStages(h.B.panel, h.B.frame, coneHingeStages('B', L));
  }
  for (const wj of waistJoints) {
    pushJointStages(wj.A.panel, wj.A.frame, waistStages('A', { ...L, waistMode: wj.waistMode }));
    pushJointStages(wj.B.panel, wj.B.frame, waistStages('B', { ...L, waistMode: wj.waistMode }));
  }
  for (const s of seamStations) {
    pushJointStages(s.panel, s.frame, seamStages(s.role, L));
  }

  for (const p of panels) {
    const rim = trimTips(p.outline, p.cuts);
    let body = prism(rim, 'z', 0, L.plate);
    const stages = panelStages.get(p);
    const maxStage = Math.max(-1, ...stages.map((s) => s.stage));
    for (let st = 0; st <= maxStage; st++) {
      const subs = stages.filter((s) => s.stage === st && s.op === 'subtract').map((s) => s.solid);
      const adds = stages.filter((s) => s.stage === st && s.op === 'union').map((s) => s.solid);
      if (subs.length) body = body.subtract(unionAll(subs));
      if (adds.length) body = body.union(unionAll(adds));
    }
    const marks = numberMarkSolids(p, L);
    if (marks.length) body = body.subtract(unionAll(marks));
    p.solid = body;
    p.tris = toTriangles(body);
    p.placedSolid = transformSolid2D(body, p.pose.deg, p.pose.dx, p.pose.dy);
    p.placed = toTriangles(p.placedSolid);
  }

  const baseWaistPin = useWaist && waistJoint ? waistPinSolid({ ...L, waistMode: waistJoint.waistMode }) : null;
  const waistPins = baseWaistPin
    ? waistPinPoses.map((pose, i) => {
      const placed = transformSolid2D(baseWaistPin, pose.deg, pose.dx, pose.dy);
      return { name: `waist-pin-${i + 1}`, plate: pose.plate ?? 0, solid: placed, tris: toTriangles(placed) };
    })
    : [];

  const mouseEars = options.mouseEars === true || options.mouseEars === 'on';
  if (mouseEars) {
    attachMouseEars(panels, { edgeMm, useWaist, seamStations, waistJoints, placedCones, waistPins });
  }

  const plates = Array.from({ length: plateCount }, (_, index) => ({
    index,
    panels: panels.filter((p) => (p.plate ?? 0) === index),
    waistPins: waistPins.filter((wp) => (wp.plate ?? 0) === index),
    rPins: [],
  }));

  return {
    edgeMm,
    coneProfile,
    plateLayout,
    mouseEars,
    plates,
    L,
    targets,
    net,
    panels,
    code,
    useWaist,
    placedCones,
    waistJoints,
    waistJoint,
    waistPins,
    seamStations,
    seamPairsByTarget,
    rPins: [],
    upperPose,
    lowerPose,
  };
}

// Return 3D folded triangles (all panels + seated opposing twin waist pins) for a given target shape
export function foldedHalfSheetAssembly(kit, targetId) {
  const target = kit.targets.find((t) => t.id === targetId);
  if (!target) throw new RangeError(`Unknown target ${targetId}`);
  const at = foldedFrameAt(target, kit.edgeMm, 1);
  const frameOf = new Map(kit.panels.map((p) => [p, at(p.interior)]));
  const { L } = kit;

  const panelTris = kit.panels.map((p) => {
    const f = frameOf.get(p);
    return {
      panel: p,
      tris: p.tris.map((t) => t.map(([x, y, z]) => f([x, y], z - L.plate))),
    };
  });

  const waistPinMeshes = [];
  if (kit.useWaist && kit.waistJoint) {
    const wj = kit.waistJoint;
    const wOpts = { ...L, waistMode: wj.waistMode };
    const basePin = waistPinSolid(wOpts);
    const posed = poseWaistPins(basePin, wOpts);
    const map2D = toPanel(wj.B.frame);
    const foldFn = frameOf.get(wj.B.panel);
    posed.forEach((pinInJoint, idx) => {
      const solid = pinInJoint.map(([lx, ly, lz]) => foldFn(map2D([lx, ly]), lz - L.plate));
      waistPinMeshes.push({ name: `waist-pin-${idx + 1}`, solid, tris: toTriangles(solid) });
    });
  }
  const waistPinTris = waistPinMeshes.flatMap((m) => m.tris);

  return { target, panelTris, waistPinMeshes, waistPinSolid: waistPinMeshes[0]?.solid ?? null, waistPinTris, rPinMeshes: [], frameOf };
}

// Flat placement diagram & R-pin seam matching table SVG (inner face up)
export function halfSheetPlacementSVG(kit, lang = 'ja') {
  const ja = lang === 'ja';
  const a = kit.edgeMm;
  const s = Math.max(2.2, Math.min(4.0, 200 / a)), pad = 38;
  const W = Math.ceil(3 * a * s + 2 * pad);
  const rowH = 20;
  const hasTable = kit.seamPairsByTarget.length > 0;
  const legH = hasTable ? 70 + kit.seamPairsByTarget.length * rowH : 46;
  const H = Math.ceil(4 * a * s + 2 * pad + legH);
  const X = (x) => (pad + x * s).toFixed(1);
  const Y = (y) => (pad + (4 * a - y) * s).toFixed(1);
  const esc = (t) => String(t).replaceAll('&', '&amp;').replaceAll('<', '&lt;');

  const out = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Helvetica, Arial, sans-serif">`,
    '<rect width="100%" height="100%" fill="white"/>',
  ];

  // Panels (upper vs lower tinted differently when split at waist)
  for (const p of kit.panels) {
    const fill = kit.useWaist ? (p.half === 'upper' ? '#e6eef8' : '#f7ecdf') : '#e6eef8';
    const pts = p.loop.map(([x, y]) => `${X(x)},${Y(y)}`).join(' ');
    out.push(`<polygon points="${pts}" fill="${fill}" stroke="#333" stroke-width="1.1"/>`);
  }

  if (kit.useWaist) {
    out.push(`<line x1="${X(a)}" y1="${Y(2 * a)}" x2="${X(2 * a)}" y2="${Y(2 * a)}" stroke="#c0392b" stroke-width="3" stroke-dasharray="6 3"/>`);
    const yW = Number(Y(2 * a));
    const bayH = 9.0;
    const bayHalf = (kit.waistJoint?.waistMode === '4k' ? 7.6 : 9.2) * s;
    const bankOuter = (kit.waistJoint?.waistMode === '4k' ? 17.5 : 21.2) * s;
    const cx = Number(X(1.5 * a));
    // Left and right barrel banks + open center drop-in bay
    out.push(`<rect x="${(cx - bankOuter).toFixed(1)}" y="${(yW - bayH / 2).toFixed(1)}" width="${(bankOuter - bayHalf).toFixed(1)}" height="${bayH}" rx="2.5" fill="#c0392b"/>`);
    out.push(`<rect x="${(cx + bayHalf).toFixed(1)}" y="${(yW - bayH / 2).toFixed(1)}" width="${(bankOuter - bayHalf).toFixed(1)}" height="${bayH}" rx="2.5" fill="#c0392b"/>`);
    out.push(`<rect x="${(cx - bayHalf).toFixed(1)}" y="${(yW - bayH / 2).toFixed(1)}" width="${(2 * bayHalf).toFixed(1)}" height="${bayH}" rx="2" fill="white" stroke="#c0392b" stroke-width="1.5" stroke-dasharray="3 2"/>`);
    out.push(`<text x="${X(1.5 * a)}" y="${(yW - 12).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#c0392b">${ja ? '腰ヒンジ（中央の窓から腰ピン2本を左右へスライド挿入）' : 'Waist hinge (drop 2 waist pins in center bay &amp; slide left/right)'}</text>`);
  }

  // Internal 45-deg cone hinges
  for (const h of kit.placedCones) {
    const o = h.B.frame.o;
    out.push(`<circle cx="${X(o[0])}" cy="${Y(o[1])}" r="3.2" fill="#2c5f8a"/>`);
  }

  // Perimeter seam stations (1..14)
  for (const st of kit.seamStations) {
    const o = st.frame.o;
    const isOdd = st.role === 'odd';
    out.push(`<circle cx="${X(o[0])}" cy="${Y(o[1])}" r="4.5" fill="${isOdd ? '#d35400' : '#2980b9'}"/>`);
    const outDir = st.role === 'odd' ? st.frame.y : scale(st.frame.y, -1);
    const lbl = add(o, scale(outDir, 8.5));
    out.push(`<text x="${X(lbl[0])}" y="${Y(lbl[1])}" text-anchor="middle" dominant-baseline="middle" font-size="13" font-weight="bold" fill="${isOdd ? '#b03a00' : '#1b5a8a'}">${st.edge}</text>`);
  }

  // Panel names at interior
  for (const p of kit.panels) {
    const c = p.markPlacement?.m ?? p.loop.reduce((acc, q) => [acc[0] + q[0] / p.loop.length, acc[1] + q[1] / p.loop.length], [0, 0]);
    out.push(`<text x="${X(c[0])}" y="${Y(c[1])}" text-anchor="middle" dominant-baseline="middle" font-size="11" font-weight="bold" fill="#222">${p.name}</text>`);
  }

  // Legend & perimeter R-pin matching table
  const y0 = 4 * a * s + 2 * pad + 6;
  const targetDesc = kit.targets.length
    ? kit.targets.map((t) => t.id).join(' + ')
    : (ja ? '部分折り線' : 'Partial creases');
  const modeDesc = kit.useWaist
    ? (ja ? '2分割ハーフシート' : '2-Halfsheet')
    : (ja ? '1体印刷' : '1-Piece');
  out.push(`<text x="${pad}" y="${y0}" font-size="14" font-weight="bold" fill="#222">${esc(ja ? `${targetDesc}（${modeDesc}・一辺 ${a} mm・内側の面が上）` : `${targetDesc} (${modeDesc}, ${a} mm edge, inner side up)`)}</text>`);
  if (hasTable) {
    out.push(`<text x="${pad}" y="${y0 + 18}" font-size="11.5" fill="#444">${esc(ja ? '橙丸：外周ばね受け側 ／ 青丸：外周突起側（押し込んで仮止め・指で開いて解除）。外周14辺＝7組に対応します。' : 'Orange dot: XY-spring catch. Blue dot: cone hub (press shut, pull apart to reopen). Pairs all 14 edges into 7 joints.')}</text>`);
    const colStart = pad + 70, colW = (W - colStart - pad) / 7;
    for (let j = 0; j < 7; j++) {
      out.push(`<text x="${(colStart + colW * (j + 0.5)).toFixed(1)}" y="${y0 + 40}" text-anchor="middle" font-size="12" font-weight="bold" fill="#222">${String.fromCharCode(65 + j)}</text>`);
    }
    kit.seamPairsByTarget.forEach(({ target, pairs }, idx) => {
      const ry = y0 + 60 + idx * rowH;
      out.push(`<text x="${pad}" y="${ry}" font-size="12.5" font-weight="bold" fill="#036">${target.id}</text>`);
      for (const pair of pairs) {
        const col = pair.label.charCodeAt(0) - 65;
        out.push(`<text x="${(colStart + colW * (col + 0.5)).toFixed(1)}" y="${ry}" text-anchor="middle" font-size="12" fill="#222">${pair.oddEdge}–${pair.evenEdge}</text>`);
      }
    });
  }
  out.push('</svg>');
  return out.join('\n');
}
