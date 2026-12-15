// Open bearings can be printed on the panel bed without a trapped shaft.
// Their lips flex around a separately printed straight pin.
import { add, scale, sub, triangulate, unit } from './geometry/polygons.js';

export const holdingPlateHeight = 1.2;
export const holdingSetback = 2.1;
export const holdingAxisHeight = (raised) => raised ? 3.0 : 1.8;
const endMargin = 0.45, axialGap = 0.35, minimumLength = 3.55;
export const minimumHoldingSpan = (length = minimumLength) => length + 2 * endMargin;
const radians = (degrees) => degrees * Math.PI / 180;

export function holdingStation(span, fraction, minimum = minimumLength) {
  const usable = span.end - span.start - 2 * endMargin;
  if (usable < minimum - 1e-8) throw new RangeError('A friction hinge needs more room along a shared edge.');
  const length = minimum + fraction * (usable - minimum);
  const hingeEnd = length / 2, lo = span.start + endMargin + hingeEnd, hi = span.end - endMargin - hingeEnd;
  return { ...span, hingeEnd, lo, hi, station: (lo + hi) / 2 };
}

export function holdingEnvelope(axisZ, height = 1.06, halfWidth = holdingSetback) {
  // Enclose both open lips, the installed pin and the web back to the panel.
  return { continuous: true, roof: [
    [-halfWidth, 0], [halfWidth, 0], [halfWidth, axisZ + height],
    [-halfWidth, axisZ + height],
  ] };
}

function bearingSection(radius, axisZ) {
  // A 230-degree seat leaves a narrow snap-through mouth. The chord at
  // either side of the mouth is rounded into a short lead-in chamfer.
  const polar = (degrees) => [radius * Math.cos(radians(degrees)), axisZ + radius * Math.sin(radians(degrees))];
  const lip = polar(25);
  const seat = [lip, ...Array.from({ length: 15 }, (_, i) => polar(15 - i * 15)), polar(-205)];
  return [
    [-1.35, 0], [holdingSetback, 0], [holdingSetback, holdingPlateHeight], [1.82, holdingPlateHeight],
    [1.82, axisZ + 0.24], [lip[0] + 0.44, lip[1] + 0.40], ...seat,
    [-lip[0] - 0.44, lip[1] + 0.40], [-1.82, axisZ + 0.24], [-1.82, 0.47],
  ];
}

function loft(tris, left, right, place, lo, hi, weld = -1) {
  const ends = [left.map((p) => place(lo, p)), right.map((p) => place(hi, p))];
  for (const [k, section] of [left, right].entries()) {
    for (const ids of triangulate(section)) {
      const face = ids.map((id) => ends[k][id]);
      tris.push(k ? face : face.reverse());
    }
  }
  for (let i = 0; i < left.length; i++) {
    if (i === weld) continue;
    const j = (i + 1) % left.length;
    tris.push([ends[0][i], ends[0][j], ends[1][j]], [ends[0][i], ends[1][j], ends[1][i]]);
  }
}

const pinAxisAboveBed = 0.52;
function shaftSection(radius) {
  // A longitudinal flat gives the printed pin a continuous first layer.
  const angles = Array.from({ length: 13 }, (_, i) => i * Math.PI / 12);
  const cut = Math.asin(pinAxisAboveBed / radius);
  angles.unshift(-cut, -cut / 2);
  angles.push(Math.PI + cut / 2, Math.PI + cut);
  return angles.map((a, i) => [
    radius * Math.cos(a),
    i === 0 || i === angles.length - 1 ? -pinAxisAboveBed : radius * Math.sin(a),
  ]);
}

export function addHoldingHinges(tris, stations, settings, axisZ, folded) {
  const pinTris = [], pinPlacements = [];
  const groups = stations.map((joint) => ({
    joint,
    start: add(joint.a, scale(joint.direction, joint.station - joint.hingeEnd)),
    end: add(joint.a, scale(joint.direction, joint.station + joint.hingeEnd)),
    lengthMm: 2 * joint.hingeEnd,
  }));
  // Straight pins span a whole joint. Size the spacing between columns for
  // the longest pin so neighboring columns stay separate on the bed.
  const longest = groups.reduce((max, p) => Math.max(max, p.lengthMm), 0);
  const columnPitch = longest + 3, rowPitch = 3.5;
  const rows = Math.ceil(Math.sqrt(groups.length * columnPitch / rowPitch));
  const minY = groups.reduce((min, p) => Math.min(min, p.start[1], p.end[1]), Infinity);
  for (const [i, { joint, start, end, lengthMm }] of groups.entries()) {
    const count = Math.max(2, Math.round(lengthMm / 3.2));
    const toothLength = (lengthMm - (count - 1) * axialGap) / count;
    const radius = 0.875;
    const section = bearingSection(radius + settings.boreOffset / 2, axisZ);
    const axisPoint = (s) => add(start, scale(joint.direction, s));
    const location = { start, end, lengthMm };
    pinPlacements.push(location);
    for (let k = 0; k < count; k++) {
      const forward = k % 2 === 0, owner = forward ? joint.first : joint.second;
      // Each panel's own edge runs counterclockwise.
      const t = unit(sub(owner.b, owner.a)), n = [-t[1], t[0]];
      const lo = k * (toothLength + axialGap), hi = lo + toothLength;
      const worldXY = (s, u) => add(axisPoint(forward ? s : -s), scale(n, u));
      const toWorld = (s, [u, z]) => owner.panel.place([...worldXY(s, u), z]);
      const [from, to] = forward ? [lo, hi] : [-hi, -lo];
      owner.side.roots.push([worldXY(from, holdingSetback), worldXY(to, holdingSetback)]);
      loft(tris, section, section, toWorld, from, to, 1);
    }
    const x = Math.floor(i / rows) * columnPitch, y = minY + (i % rows) * rowPitch;
    const n = [-joint.direction[1], joint.direction[0]];
    let place;
    if (folded) {
      place = (s, [u, z]) => joint.first.panel.place([...add(axisPoint(s), scale(n, u)), axisZ + z]);
    } else {
      location.printStart = [x, y];
      location.printEnd = [x + lengthMm, y];
      place = (s, [u, z]) => [x + s, y + u, pinAxisAboveBed + z];
    }
    loft(pinTris, shaftSection(radius), shaftSection(radius), place, 0, lengthMm);
  }
  return { pinTris, pinPlacements };
}
