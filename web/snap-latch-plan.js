// A fixed set of projecting catches should always have a mate. For each catch
// collect the matching through-notches it needs across all complete targets.
// An unused cutout leaves its mating panel free of projecting hardware.
import { OUTLINE } from './geometry.js';
import { foldedFrameAt } from './folded-print.js';
import { add, dot, next, norm, scale, sub, unit } from './geometry/polygons.js';

const stations = [50, 40, 60, 30, 70, 45, 55, 35, 65, 25, 75, 20, 80, 15, 85];
const tolerance = 1e-5;

function pairing(target) {
  const byLabel = new Map(), partners = [];
  target.seams.forEach(({ label }, edge) => {
    if (!byLabel.has(label)) byLabel.set(label, edge);
    else {
      const other = byLabel.get(label);
      partners[edge] = { other, label };
      partners[other] = { other: edge, label };
    }
  });
  return partners;
}

export function* latchPlans(targets, edgeMm, siteFits, minimumPitch = 8, fine = false) {
  const empty = { sites: [], latches: [] };
  if (!targets.length) { yield empty; return; }
  const poses = targets.map((target) => ({
    target: target.id, partners: pairing(target), at: foldedFrameAt(target, edgeMm, 1), points: new Map(),
    approach: [0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99].map((step) =>
      ({ at: foldedFrameAt(target, edgeMm, step), points: new Map() })),
  }));
  const sites = new Map();
  function site(edge, percent, role) {
    const key = edge + '/' + percent + '/' + role;
    if (!sites.has(key)) {
      const t = percent / 100;
      sites.set(key, siteFits(edge, t, role) ? { edge, t, role } : null);
    }
    return sites.get(key);
  }
  function stationInPose(pose, edge, percent) {
    const key = edge * 100 + percent;
    if (!pose.points.has(key)) {
      const a = OUTLINE[edge], delta = sub(next(OUTLINE, edge), a);
      const p = add(a, scale(delta, percent / 100));
      const d = unit(delta), normal = [-d[1], d[0]];
      const map = pose.at(add(p, scale(normal, 1e-6))), origin = scale(p, edgeMm);
      pose.points.set(key, { center: map(origin), axis: unit(sub(map(add(origin, d)), map(origin))) });
    }
    return pose.points.get(key);
  }

  // A narrow target panel can have a viable landing between the standard
  // stations once both the detent and its spring root need clearance.
  const percentages = fine ? [...new Set([...stations, ...Array.from({ length: 35 }, (_, i) => 16 + 2 * i)])] : stations;
  const choices = OUTLINE.map((_, edge) => {
    const list = [];
    for (const s of percentages) {
      const male = site(edge, s, 'male');
      if (!male) continue;
      const latches = [], positions = [];
      for (const pose of poses) {
        const { other, label } = pose.partners[edge];
        const female = site(other, 100 - s, 'female');
        if (!female) break;
        const a = stationInPose(pose, edge, s), b = stationInPose(pose, other, 100 - s);
        if (norm(sub(a.center, b.center)) > tolerance || dot(a.axis, b.axis) > -1 + tolerance) break;
        // A catch must approach across the joint. An almost tangential
        // approach drives the tip into the solid sheet alongside its slot.
        const slidesPast = pose.approach.some((frame) => {
          const p = stationInPose(frame, edge, s), q = stationInPose(frame, other, 100 - s);
          const delta = sub(q.center, p.center), axial = dot(delta, p.axis);
          return Math.abs(axial) > 1.2 && norm(sub(delta, scale(p.axis, axial))) < 2.5;
        });
        if (slidesPast) break;
        latches.push({ target: pose.target, label, male, female });
        positions.push(a.center);
      }
      if (latches.length === targets.length) list.push({ male, percent: s, latches, positions });
    }
    return list;
  });

  function plan(selected) {
    const active = new Set(selected.map((o) => o.male));
    const latches = poses.flatMap((_, i) => selected.map((o) => o.latches[i]));
    for (const { female } of latches) active.add(female);
    const all = [...active];
    for (const [i, a] of all.entries()) {
      if (all.slice(i + 1).some((b) => a.edge === b.edge && Math.abs(a.t - b.t) * edgeMm < minimumPitch)) return;
    }
    let separation = 0;
    if (selected.length === 2) {
      const [a, b] = selected;
      if (poses.some((_, i) => a.latches[i].label === b.latches[i].label)) return;
      separation = Math.min(...a.positions.map((p, i) => norm(sub(p, b.positions[i])))) / edgeMm;
      if (separation < 0.45) return;
    }
    const offset = selected.reduce((total, o) => total + Math.abs(50 - o.percent) / 100, 0);
    // Prefer fewer permanent features, then well separated catches away from corners.
    return { sites: all, latches, score: 7 * all.length - separation + offset };
  }

  // Matching a station on both catches allows them to share notches when a
  // different shape pairs the edges differently. Try independent stations
  // too for panels subdivided near the middle of their perimeter edge.
  for (const sameStation of (targets.length > 2 ? [] : [true, false])) {
    const candidates = [];
    for (const [i, group] of choices.entries()) for (const others of choices.slice(i + 1)) {
      for (const a of group) for (const b of others) {
        if ((a.percent === b.percent) !== sameStation) continue;
        const candidate = plan([a, b]);
        if (candidate) candidates.push(candidate);
      }
    }
    yield* candidates.sort((a, b) => a.score - b.score);
  }
  const single = choices.flat().map((o) => plan([o])).filter(Boolean);
  yield* single.sort((a, b) => a.score - b.score);
  yield empty;
}
