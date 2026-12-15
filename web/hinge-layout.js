import { foldedFrameAt } from './folded-print.js';
import { add, cross, dot, next, norm, scale, sub, unit } from './geometry/polygons.js';

// The two layers of a closed Q target occupy the same plane. A hinge for
// another target can end up directly opposite a hinge from the other layer.
function foldedChart(target, mm, progress) {
  const frameAt = foldedFrameAt(target, mm, progress);
  return ({ a, b }) => {
    const t = unit(sub(b, a));
    const p = add(scale(add(a, b), 0.5 / mm), scale([-t[1], t[0]], 1e-5));
    return frameAt(p);
  };
}

// Test the swept polygon of each knuckle when enclosing cylinders touch.
// Include the pin in the sleeve's envelope across its two short end gaps.
function knuckleEnvelope(map, joint, center, owner, lo, hi, profile, axisZ) {
  const t = unit(sub(owner.b, owner.a)), inward = [-t[1], t[0]];
  const ring = profile.roof.map(([u, z]) => map(add(center, scale(inward, u)), z - axisZ));
  const axis = unit(sub(map(add(center, joint.direction)), map(center)));
  const spans = [lo, hi].flatMap((s) => ring.map((p) => add(p, scale(axis, s))));
  const axes = [axis, ...ring.map((p, i) => unit(cross(axis, sub(next(ring, i), p))))];
  return { spans, axes };
}

function envelopesClear(a, b) {
  return [...a.axes, ...b.axes].some((v) => {
    const x = a.spans.map((p) => dot(p, v)), y = b.spans.map((p) => dot(p, v));
    return Math.max(...x) + 0.3 < Math.min(...y) || Math.max(...y) + 0.3 < Math.min(...x);
  });
}

function flatFootprint(a, b, halfLength, halfWidth) {
  const axis = unit(sub(b, a).slice(0, 2)), normal = [-axis[1], axis[0]];
  return {
    center: scale(add(a, b).slice(0, 2), 0.5), axes: [axis, normal],
    halfSize: (v) => Math.abs(dot(v, axis)) * (halfLength + 0.2) + Math.abs(dot(v, normal)) * (halfWidth + 0.2),
  };
}

// On a solid target the two leaves can rotate into different planes. Both
// stay inside a cylinder around their common pin. Its projected half-width
// along a unit direction is the sum of the axial and radial projections.
function solidFootprint(a, b, halfLength, radius) {
  const axis = unit(sub(b, a));
  return {
    center: scale(add(a, b), 0.5), axes: [axis],
    halfSize(v) {
      const t = Math.min(1, Math.abs(dot(axis, v)));
      return t * halfLength + Math.sqrt(1 - t * t) * radius + 0.2;
    },
  };
}

// Separating axes for the two rectangular footprints, including their end
// faces. Collinear hinges can sit end to end with only the running clearance.
function separated(a, b) {
  const delta = sub(a.center, b.center);
  const axes = [...a.axes, ...b.axes];
  if (delta.length === 3) {
    for (const v of [delta, cross(a.axes[0], b.axes[0])]) {
      if (norm(v) > 1e-8) axes.push(unit(v));
    }
  }
  if (axes.some((v) => Math.abs(dot(delta, v)) >= a.halfSize(v) + b.halfSize(v))) return true;
  return a.parts && a.parts().every((x) => b.parts().every((y) => envelopesClear(x, y)));
}

export function placeFoldedHinges(joints, targets, mm, halfWidth, profile, axisZ) {
  const radius = Math.hypot(halfWidth, axisZ);
  // An edited net can have no complete target. Its fully extended bearings
  // must still fit beside one another in the supplied print orientation.
  const endpoints = targets.length ? targets : [null];
  const charts = endpoints.map((q) => q ? foldedChart(q, mm, 1) : () => (p, z = 0) => [...p, z]);
  const flatEnd = (q) => !q || q.id.startsWith('Q');
  function footprint(joint, station, map, sleeveMap, flat) {
    const half = joint.hingeEnd;
    const center = add(joint.a, scale(joint.direction, station));
    const a = map(sub(center, scale(joint.direction, half)));
    const b = map(add(center, scale(joint.direction, half)));
    if (flat) return flatFootprint(a, b, half, halfWidth);
    const bounds = solidFootprint(a, b, half, radius);
    const part = (frame, owner, lo, hi) => knuckleEnvelope(frame, joint, center, owner, lo, hi, profile, axisZ);
    let parts;
    bounds.parts = () => parts ??= profile.continuous ? [
      part(map, joint.first, -half, half), part(sleeveMap, joint.second, -half, half),
    ] : [
      part(map, joint.first, -half, -joint.pinEnd),
      part(sleeveMap, joint.second, -joint.pinEnd, joint.pinEnd),
      part(map, joint.first, joint.pinEnd, half),
    ];
    return bounds;
  }
  // After finding a staggered layout, keep each occupied interval and extend
  // its ends independently. A collision on one side need not cost contact on
  // the other. Reuse the other joints' bounds at all 21 sampled poses.
  function extendBearings() {
    if (!profile.continuous || joints.every((j) => j.hi - j.lo < 0.05)) return;
    const poses = [];
    for (const [i, target] of endpoints.entries()) {
      poses.push({ chart: charts[i], flat: flatEnd(target) });
      if (!target) continue;
      for (let step = 0; step < 20; step++) poses.push({ chart: foldedChart(target, mm, step / 20), flat: false });
    }
    const frames = joints.map((j) => poses.map(({ chart }) => [chart(j.first), chart(j.second)]));
    const at = (index, pose, joint) => footprint(joint, joint.station, ...frames[index][pose], poses[pose].flat);
    const occupied = joints.map((j, i) => poses.map((_, k) => at(i, k, j)));
    for (const [index, joint] of joints.entries()) {
      const left = joint.lo - joint.hingeEnd, right = joint.hi + joint.hingeEnd;
      let lo = joint.station - joint.hingeEnd, hi = joint.station + joint.hingeEnd;
      function accept(a, b) {
        const enlarged = { ...joint, station: (a + b) / 2, hingeEnd: (b - a) / 2 };
        const bounds = [];
        for (let k = 0; k < poses.length; k++) {
          const box = at(index, k, enlarged);
          if (occupied.some((other, j) => j !== index && !separated(other[k], box))) return false;
          bounds.push(box);
        }
        joint.station = enlarged.station;
        joint.hingeEnd = enlarged.hingeEnd;
        occupied[index] = bounds;
        lo = a;
        hi = b;
        return true;
      }
      if (right - left - (hi - lo) < 0.05 || accept(left, right)) continue;
      for (const before of [true, false]) {
        const limit = before ? lo - left : right - hi;
        if (limit < 0.05) continue;
        const a = lo, b = hi;
        const extend = (d) => before ? accept(a - d, b) : accept(a, b + d);
        if (extend(limit)) continue;
        let pass = 0, fail = limit;
        while (fail - pass > 0.25) {
          const mid = (pass + fail) / 2;
          if (extend(mid)) pass = mid;
          else fail = mid;
        }
      }
    }
  }
  const slots = joints.map((joint, index) => {
    const project = charts.map((chart) => [chart(joint.first), chart(joint.second)]);
    const fractions = [0.5, 0.25, 0.75, 0, 1, 0.125, 0.875, 0.375, 0.625];
    return (Math.abs(joint.hi - joint.lo) < 1e-8 ? [0.5] : fractions).map((t) => {
      const station = joint.lo + t * (joint.hi - joint.lo);
      if (profile.stationFits && !profile.stationFits(joint, station)) return null;
      const folded = project.map(([map, sleeveMap], i) =>
        footprint(joint, station, map, sleeveMap, flatEnd(endpoints[i])),
      );
      return { index, joint, station, folded, conflicts: new Set() };
    }).filter(Boolean);
  });
  // Two hinges facing one another in a doubled sheet can rule out a size
  // before any of the more costly 3D knuckle envelopes are needed.
  for (const [k, target] of endpoints.entries()) {
    if (!flatEnd(target)) continue;
    for (const [i, options] of slots.entries()) {
      for (const others of slots.slice(i + 1)) {
        if (!options.some((a) => others.some((b) => separated(a.folded[k], b.folded[k])))) return false;
      }
    }
  }
  for (const [i, options] of slots.entries()) {
    for (const others of slots.slice(i + 1)) {
      for (const a of options) {
        for (const b of others) {
          if (a.folded.every((bounds, k) => separated(bounds, b.folded[k]))) continue;
          a.conflicts.add(b);
          b.conflicts.add(a);
        }
      }
    }
  }
  // Discard a position immediately if every position on another fold would
  // collide. This keeps a dense, unprintable design responsive in the studio.
  const viable = slots.map((options) =>
    options.filter((o) => slots.every((other) => other.some((v) => !o.conflicts.has(v)))),
  );
  const chosen = [];
  let remainingAttempts = 2000;
  function place(remaining) {
    if (!remaining.length) return true;
    if (--remainingAttempts <= 0) return false;
    remaining.sort((a, b) => a.length - b.length);
    const [options, ...rest] = remaining;
    for (const candidate of options) {
      const possible = rest.map((choices) => choices.filter((other) => !candidate.conflicts.has(other)));
      if (possible.every((choices) => choices.length) && place(possible)) {
        chosen[candidate.index] = candidate;
        return true;
      }
    }
    return false;
  }
  // A pair can pass on opposite sides before the two layers finish closing.
  // Test the proposed layout along each folding path. A collision at a pose
  // constrains just the two affected hinges when we try the placement again.
  function clearsMotion() {
    for (const target of targets) {
      for (let step = 0; step < 20; step++) {
        const chart = foldedChart(target, mm, step / 20);
        const bounds = new Map();
        const at = (option) => {
          if (!bounds.has(option)) {
            const { joint, station } = option;
            bounds.set(option, footprint(joint, station, chart(joint.first), chart(joint.second), false));
          }
          return bounds.get(option);
        };
        for (let i = 0; i < chosen.length; i++) {
          for (let j = i + 1; j < chosen.length; j++) {
            if (separated(at(chosen[i]), at(chosen[j]))) continue;
            for (const a of viable[i]) {
              for (const b of viable[j]) {
                if (!a.conflicts.has(b) && !separated(at(a), at(b))) {
                  a.conflicts.add(b);
                  b.conflicts.add(a);
                }
              }
            }
            return false;
          }
        }
      }
    }
    return true;
  }
  while (place([...viable])) {
    if (clearsMotion()) {
      for (const option of chosen) option.joint.station = option.station;
      extendBearings();
      return true;
    }
  }
  return false;
}
