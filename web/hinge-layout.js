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
  const charts = targets.map((q) => foldedChart(q, mm, 1));
  function footprint(joint, station, map, sleeveMap, flat) {
    const half = joint.hingeEnd;
    const center = add(joint.a, scale(joint.direction, station));
    const a = map(sub(center, scale(joint.direction, half)));
    const b = map(add(center, scale(joint.direction, half)));
    if (flat) return flatFootprint(a, b, half, halfWidth);
    const bounds = solidFootprint(a, b, half, radius);
    const part = (frame, owner, lo, hi) => knuckleEnvelope(frame, joint, center, owner, lo, hi, profile, axisZ);
    let parts;
    bounds.parts = () => parts ??= [
      part(map, joint.first, -half, -joint.pinEnd),
      part(sleeveMap, joint.second, -joint.pinEnd, joint.pinEnd),
      part(map, joint.first, joint.pinEnd, half),
    ];
    return bounds;
  }
  const slots = joints.map((joint, index) => {
    const project = charts.map((chart) => [chart(joint.first), chart(joint.second)]);
    const fractions = [0.5, 0.25, 0.75, 0, 1, 0.125, 0.875, 0.375, 0.625];
    return fractions.map((t) => {
      const station = joint.lo + t * (joint.hi - joint.lo);
      const folded = project.map(([map, sleeveMap], i) =>
        footprint(joint, station, map, sleeveMap, targets[i].id.startsWith('Q')),
      );
      return { index, joint, station, folded, conflicts: new Set() };
    });
  });
  // Two hinges facing one another in a doubled sheet can rule out a size
  // before any of the more costly 3D knuckle envelopes are needed.
  for (const [k, target] of targets.entries()) {
    if (!target.id.startsWith('Q')) continue;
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
      return true;
    }
  }
  return false;
}
