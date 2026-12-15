// A solid hub carries both outward-pointing cones on one continuous root.
// Two recessed sockets spread over the tips and spring back against their tapers.
import { add, sub, dot, norm, scale, unit, next, turn, containsPoint, triangulate } from './geometry/polygons.js';
import { capFaces } from './snap-edge-rims.js';
import { convexHull, squareBedPlacement } from './print-bed.js';
import { bedPoint, packPanelHulls } from './panel-packing.js';
export const snapPanelSetback = 0.20, snapPlateHeight = 1.0, snapPocketDepth = 1.72;
export const snapAxisHeight = (raised) => raised ? 2.65 : 1.40;
const rootSetback = snapPocketDepth, sheetHeight = snapPlateHeight;
// The raised part starts behind the swept socket. Its top fades into
// uncut sheet. A shorter foot fits tight corners of the multi-shape net.
const fullFoot = { depth: 3.45, flare: 1.55 }, compactFoot = { depth: 2.35, flare: 0 };
const shoulderHeight = 1.75;
const socketSlotDepth = 4.50;
const baseRadius = 1.12, tipRadius = 0.42, coneSlope = Math.tan(54 * Math.PI / 180);
export const snapConeProjection = (baseRadius - tipRadius) / coneSlope;
const faceGap = 0.16, socketWidth = 1.15, endWeb = 0.49;
const slotWidth = 0.72, minWeb = 0.60, moduleGap = 0.72;
const endClearance = 0.28, desiredPitch = 18;
export const minConeLength = 3.20 + 2 * (endWeb + socketWidth + faceGap);
const maxConeLength = minConeLength + 1.60;
export const coneRoofAboveAxis = 1.44;

function ring(radius, z) {
  return Array.from({ length: 32 }, (_, i) => {
    const theta = Math.PI * i / 16;
    return [radius * Math.cos(theta), z + radius * Math.sin(theta)];
  });
}

// Each socket has one port. Both ends of the male body carry a cone.
function addBearing(tris, at, lo, hi, ports, socket, axisZ, offset, foot) {
  const reach = socket ? 1.50 : 1.30, root = rootSetback;
  const section = [
    [-1.00, 0], [root, 0], [root, sheetHeight], socket ? [reach, sheetHeight] : [root, shoulderHeight],
    [reach, axisZ + 0.64], [0.70, axisZ + coneRoofAboveAxis], [-0.70, axisZ + coneRoofAboveAxis],
    [-reach, axisZ + 0.64], [-reach, 0.50],
  ];
  // Recess the leading edge of a socket cheek by 0.36 mm. The cone can
  // start between the ramps before either socket has to spread.
  const endPoint = (s, p) => {
    const lead = socket && ports.includes(s) ? Math.max(0, -p[0] - 0.90) * 0.60 : 0;
    return at(s + (s === lo ? lead : -lead), p);
  };
  function wall(left, right, omit = -1) {
    for (const [i, p] of left.entries()) {
      if (i === omit || (omit === 1 && !socket && i === 2)) continue;
      const q = next(left, i), r = next(right, i), t = right[i];
      tris.push([p, q, r], [p, r, t]);
    }
  }
  wall(section.map((p) => endPoint(lo, p)), section.map((p) => endPoint(hi, p)), 1);
  if (!socket) {
    const low = at(lo, [root, 1]), high = at(hi, [root, 1]);
    const lowTop = at(lo, [root, shoulderHeight]), highTop = at(hi, [root, shoulderHeight]);
    const lowBack = at(lo - foot.flare, [foot.depth, 1]), highBack = at(hi + foot.flare, [foot.depth, 1]);
    tris.push([low, lowTop, lowBack], [highTop, high, highBack],
      [lowTop, highTop, highBack], [lowTop, highBack, lowBack]);
  }
  for (const s of [lo, hi]) {
    const hasPort = ports.includes(s), out = s === lo ? -1 : 1;
    const mouth = socket ? baseRadius - faceGap * coneSlope + offset / 2 : baseRadius;
    const depth = socket ? snapConeProjection - faceGap + 0.10 : snapConeProjection;
    const seat = hasPort ? ring(mouth, axisZ) : [];
    // Leave an annular land at the mouth. The assembly ramp ends outside
    // this ring, so it cannot shave through the socket wall on a diagonal.
    const land = socket && hasPort ? ring(1.24, axisZ) : seat;
    const rim = land.map((p) => at(s, p));
    for (const tri of capFaces(hasPort ? [section, land] : [section])) {
      const face = tri.map((p) => land.includes(p) ? at(s, p) : endPoint(s, p));
      tris.push(out < 0 ? face.reverse() : face);
    }
    if (!hasPort) continue;
    const tip = ring(socket ? mouth - depth * coneSlope : tipRadius, axisZ);
    const base = seat.map((p) => at(s, p)), end = tip.map((p) => at(s + out * (socket ? -depth : depth), p));
    if (socket) {
      if (out > 0) wall(rim, base);
      else wall(base, rim);
    }
    if (out > 0) wall(base, end);
    else wall(end, base);
    for (const indices of triangulate(tip)) {
      const face = indices.map((i) => end[i]);
      tris.push(out > 0 ? face : face.reverse());
    }
  }
}

function localFrame(joint, owner) {
  const t = unit(sub(owner.b, owner.a)), inward = [-t[1], t[0]];
  // The longitudinal coordinates for module planning follow the first owner.
  const xy = (s, u) => add(joint.a, add(scale(joint.direction, s), scale(inward, u)));
  return { xy, forward: owner === joint.first };
}

function relief(frame, lo, hi) {
  // Round off the blind end of each relief so the spring root has no
  // square internal corners. The arc is printed in the panel plane.
  const r = (hi - lo) / 2, c = (lo + hi) / 2;
  const arc = Array.from({ length: 9 }, (_, i) => {
    const theta = Math.PI * i / 8;
    return [c - r * Math.cos(theta), socketSlotDepth - r + r * Math.sin(theta)];
  });
  const v = [[lo, rootSetback], ...arc, [hi, rootSetback]];
  if (!frame.forward) v.reverse();
  return v.map(([s, u]) => frame.xy(s, u));
}

function pointDistance(p, a, b) {
  const ab = sub(b, a), ap = sub(p, a);
  const t = Math.max(0, Math.min(1, dot(ab, ap) / dot(ab, ab)));
  return norm(sub(ap, scale(ab, t)));
}

function segmentsNear(a, b, c, d) {
  if (turn(a, b, c) * turn(a, b, d) < 0 && turn(c, d, a) * turn(c, d, b) < 0) return true;
  return Math.min(pointDistance(a, c, d), pointDistance(b, c, d),
    pointDistance(c, a, b), pointDistance(d, a, b)) < minWeb;
}

function clearSlot(slot, owner) {
  if (!slot.slice(1, -1).every((p) => containsPoint(owner.panel.ring, p))) return false;
  const near = (a, b) => slot.some((p, i) => segmentsNear(p, next(slot, i), a, b));
  return !owner.panel.sides.some((s) => s !== owner.side && near(s.start, s.end));
}

function moduleAt(joint, left, right, female, foot) {
  const male = female === joint.first ? joint.second : joint.first;
  const leftCup = left + endWeb, rightCup = right - endWeb;
  const a = leftCup + socketWidth, b = rightCup - socketWidth;
  const loHub = a + faceGap, hiHub = b - faceGap, mid = (loHub + hiHub) / 2;
  const slots = [[leftCup - slotWidth, leftCup], [a, a + slotWidth],
    [b - slotWidth, b], [rightCup, rightCup + slotWidth]];
  function pocket(owner) {
    const f = localFrame(joint, owner), lo = left - endClearance, hi = right + endClearance;
    const vertices = [[lo, snapPanelSetback], [lo, rootSetback]];
    vertices.push([hi, rootSetback], [hi, snapPanelSetback]);
    if (!f.forward) vertices.reverse();
    return vertices.map(([s, u]) => f.xy(s, u));
  }
  return {
    female, male, left, right, hub: [loHub, hiHub], foot,
    support: [[loHub, rootSetback], [loHub - foot.flare, foot.depth],
      [hiHub + foot.flare, foot.depth], [hiHub, rootSetback]]
      .map(([s, u]) => localFrame(joint, male).xy(s, u)),
    slots: slots.map(([lo, hi]) => relief(localFrame(joint, female), lo, hi)),
    pockets: [[female, [pocket(female)]], [male, [pocket(male)]]],
    // Describe each projecting cone to the collision planner. Both bounding
    // intervals on the male side belong to the same continuous solid.
    ears: [[male, loHub, mid, loHub, false], [male, mid, hiHub, hiHub, false],
      [female, leftCup, a, a, true], [female, b, rightCup, b, true]],
  };
}

// On a convex panel, each other side is a half-plane. Translating a unit
// along its crease changes every slot vertex's signed distance linearly.
// Intersect the intervals to find where the roots have intact surrounding
// material. The point/segment checks below also handle concave edited nets.
const landingCache = new WeakMap();
function landingInterval(joint, female, width, foot) {
  let cache = landingCache.get(joint);
  if (!cache) { cache = new Map(); landingCache.set(joint, cache); }
  const key = (female === joint.first ? 'A' : 'B') + width + '/' + foot.depth;
  if (cache.has(key)) return cache.get(key);
  let lo = -Infinity, hi = Infinity;
  const m = moduleAt(joint, 0, width, female, foot);
  for (const [owner, pockets] of m.pockets) {
    const { sides } = owner.panel;
    if (!sides.every((s, i) => turn(s.start, s.end, next(sides, i).end) >= -1e-8)) continue;
    const points = (owner === female ? [...pockets, ...m.slots] : [...pockets, m.support]).flat();
    for (const side of sides) {
      if (side === owner.side) continue;
      const v = unit(sub(side.end, side.start)), n = [-v[1], v[0]];
      const slope = dot(joint.direction, n);
      const need = minWeb - Math.min(...points.map((p) => dot(sub(p, side.start), n)));
      if (slope > 1e-8) lo = Math.max(lo, need / slope);
      else if (slope < -1e-8) hi = Math.min(hi, need / slope);
      else if (need > 1e-8) { lo = Infinity; break; }
    }
  }
  const range = [lo, hi];
  cache.set(key, range);
  return range;
}

export function snapStationFits(joint, station) {
  return [joint.first, joint.second].some((female) => {
    const [lo, hi] = landingInterval(joint, female, minConeLength, compactFoot);
    return Math.max(lo, station - joint.hingeEnd) <= Math.min(hi, station + joint.hingeEnd - minConeLength) + 1e-8;
  });
}

// A small panel may have room for fingers on only one side of a crease.
// Reserve one pair per crease before allocating the optional additional pairs
// along a long edge. No two hinges may cut through the same spring root.
export function planSnapCones(stations) {
  function options(joint, left, right, width) {
    const out = [];
    for (const foot of [fullFoot, compactFoot]) for (const female of [joint.second, joint.first]) {
      const [low, high] = landingInterval(joint, female, width, foot);
      const a = Math.max(left, low), b = Math.min(right - width, high);
      if (b < a - 1e-8) continue;
      const mid = (a + b) / 2;
      for (const x of b - a < 0.05 ? [mid] : [mid, a, b, (a + mid) / 2, (b + mid) / 2]) {
        const m = moduleAt(joint, x, x + width, female, foot);
        const features = m.pockets.map(([owner, pockets]) => ({
          owner, pockets: owner === m.male ? [...pockets, m.support] : pockets, slots: owner === female ? m.slots : [],
        }));
        if (!features.every(({ owner, slots, pockets }) => [...pockets, ...slots].every((p) => clearSlot(p, owner)))) continue;
        out.push({ joint, module: m, features, compatibleWith: new Map() });
      }
    }
    return out;
  }
  function compatible(a, b) {
    if (a.compatibleWith.has(b)) return a.compatibleWith.get(b);
    let ok = true;
    for (const x of a.features) for (const y of b.features) {
      if (x.owner.panel !== y.owner.panel) continue;
      const parallel = x.owner.side === y.owner.side;
      const left = parallel ? x.slots : [...x.slots, ...x.pockets];
      const right = parallel ? y.slots : [...y.slots, ...y.pockets];
      if (left.some((p) => right.some((q) => {
        // A bounding-box rejection avoids polygon tests on distant creases.
        if ([0, 1].some((k) => Math.max(...p.map((v) => v[k])) + minWeb < Math.min(...q.map((v) => v[k])) ||
          Math.max(...q.map((v) => v[k])) + minWeb < Math.min(...p.map((v) => v[k])))) return false;
        return p.some((v, i) => q.some((w, j) => segmentsNear(v, next(p, i), w, next(q, j)))) ||
          containsPoint(p, q[1]) || containsPoint(q, p[1]);
      }))) ok = false;
    }
    a.compatibleWith.set(b, ok);
    return ok;
  }
  const byJoint = [], extra = [];
  for (const joint of stations) {
    const length = 2 * joint.hingeEnd, start = joint.station - joint.hingeEnd;
    const count = Math.max(1, Math.round((length + moduleGap) / desiredPitch));
    const cell = (length - (count - 1) * moduleGap) / count;
    const choices = [];
    for (let k = 0; k < count; k++) {
      const l = start + k * (cell + moduleGap), r = l + cell;
      const candidates = options(joint, l, r, Math.min(cell, maxConeLength));
      if (cell - minConeLength > 0.05) candidates.push(...options(joint, l, r, minConeLength));
      choices.push(...candidates);
      extra.push(candidates);
    }
    if (count > 1) choices.push(...options(joint, start, start + length, minConeLength));
    if (!choices.length) return null;
    byJoint.push(choices);
  }
  const all = [];
  let attempts = 1500;
  // Give the joint with the fewest remaining legal landings first choice.
  // Reconsider neighboring tongues if a later pocket needs the same web.
  function reserve(remaining) {
    if (!remaining.length) return true;
    if (--attempts <= 0) return false;
    remaining.sort((a, b) => a.length - b.length);
    const [options, ...rest] = remaining;
    for (const candidate of options) {
      const available = rest.map((choices) => choices.filter((c) => compatible(c, candidate)));
      if (available.every((choices) => choices.length) && reserve(available)) {
        all.push(candidate);
        return true;
      }
    }
    return false;
  }
  if (!reserve(byJoint)) return null;
  for (const choices of extra) {
    const next = choices.find((c) => all.every((other) => {
      if (c.joint === other.joint && c.module.left < other.module.right + moduleGap - 1e-7 &&
          other.module.left < c.module.right + moduleGap - 1e-7) return false;
      return compatible(c, other);
    }));
    if (next) all.push(next);
  }
  return all.map(({ joint, module }) => ({ joint, module }));
}

export function addSnapCones(modules, settings, axisZ) {
  const joints = [];
  for (const { joint, module: m } of modules) {
    m.female.side.slots.push(...m.slots);
    for (const [owner, pockets] of m.pockets) owner.side.pockets.push(...pockets);
    joints.push({ start: add(joint.a, scale(joint.direction, m.left)), end: add(joint.a, scale(joint.direction, m.right)) });
    function bearing(owner, lo, hi, ports, socket) {
      const { xy, forward } = localFrame(joint, owner), direction = forward ? 1 : -1;
      const [s, t] = forward ? [lo, hi] : [-hi, -lo];
      const root = [xy(direction * s, rootSetback), xy(direction * t, rootSetback)];
      owner.side.roots.push(root);
      if (!socket) {
        const back = [xy(direction * (s - m.foot.flare), m.foot.depth), xy(direction * (t + m.foot.flare), m.foot.depth)];
        (owner.panel.hubFeet ??= new Map()).set(root[0], back);
        (owner.side.hubFootprints ??= []).push(m.support);
      }
      const at = (along, [u, z]) => owner.panel.place([...xy(direction * along, u), z]);
      addBearing(owner.panel.tris, at, s, t, ports.map((port) => direction * port), socket, axisZ, settings.boreOffset, m.foot);
    }
    bearing(m.male, ...m.hub, m.hub, false);
    for (const [owner, lo, hi, port, socket] of m.ears) {
      if (socket) bearing(owner, lo, hi, [port], true);
    }
  }
  return joints;
}

export function packSnapPanels(panels) {
  const hulls = panels.map((panel) => convexHull(panel.tris.flat()));
  const placements = packPanelHulls(hulls);
  // Apply the best whole-sheet rotation here as well so the STL, assembly
  // diagram, 3MF and preview all show the same print orientation.
  const sheet = squareBedPlacement(hulls.flatMap((hull, i) => hull.map((p) => bedPoint(placements[i], p))));
  panels.forEach((panel, i) => {
    const { cos, sin, dx, dy } = placements[i];
    panel.printTransform = {
      cos: sheet.cos * cos - sheet.sin * sin, sin: sheet.sin * cos + sheet.cos * sin,
      dx: sheet.cos * dx - sheet.sin * dy - sheet.minX, dy: sheet.sin * dx + sheet.cos * dy - sheet.minY,
    };
  });
}
