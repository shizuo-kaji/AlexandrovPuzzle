import { foldedFrameAt } from './folded-print.js';
import { add, dot, next, scale, sub } from './geometry/polygons.js';
import { snapPanelSetback, snapPlateHeight } from './snap-cones.js';
import { tabSections, tabDimple, padDepth, padHeight, guideTip, slotHalfWidth, slotLead } from './snap-edge-key.js';

function clipPlane(points, distance) {
  const result = [];
  for (const [i, p] of points.entries()) {
    const q = next(points, i), a = distance(p), b = distance(q);
    if (a >= 0) result.push(p);
    if (a * b < 0) result.push(add(p, scale(sub(q, p), a / (a - b))));
  }
  return result;
}

function clip(points, axis, limit, sign) {
  return clipPlane(points, (p) => sign * (p[axis] - limit));
}

// The rigid guide is a low truncated pyramid on the side opposite the
// spring. Make sure a passing tab clears its ramps before the spring seats.
function touchesGuide(ring) {
  let poly = clip(ring, 0, -guideTip + 0.04, -1);
  if (!poly.length) return false;
  const height = (s) => (s + slotHalfWidth - 0.04) / (slotHalfWidth - guideTip);
  for (const plane of [
    ([s, u]) => u - 0.55 - height(s) * (0.77 - 0.55),
    ([s, u]) => 1.50 - u - height(s) * (1.50 - 0.97),
    ([s, , z]) => z - height(s) * 0.42,
    ([s, , z]) => 1 - z - height(s) * (1 - 0.62),
  ]) {
    poly = clipPlane(poly, plane);
    if (!poly.length) return false;
  }
  return true;
}

export function tabSweep(targets, mm, axisHeight, flatTab) {
  const frames = new Map(), cache = new Map(), sections = tabSections(axisHeight, flatTab);
  return (target, tab, receiver) => {
    const key = [target, tab.edge, tab.t].join('/');
    if (cache.has(key)) return cache.get(key);
    if (!frames.has(target)) {
      const model = targets.find((t) => t.id === target);
      const steps = [...Array.from({ length: 48 }, (_, i) => i / 50),
        ...Array.from({ length: 51 }, (_, i) => 0.95 + i / 1000)];
      frames.set(target, steps.map((step) => foldedFrameAt(model, mm, step)));
    }
    const inside = (m) => scale(m.xy(0, 0.001), 1 / mm);
    const tangent = (p) => dot(sub(p, receiver.mouth), receiver.v);
    const limits = [tangent(receiver.side.start), tangent(receiver.side.end)];
    const footprint = receiver.panel.ring.map((p) => [tangent(p), dot(sub(p, receiver.mouth), receiver.n)]);
    const tabFaces = sections.map(([s, ring]) => ring.map(([u, z]) => [tab.xy(s, u), z - axisHeight]));
    const contact = [0, 0];
    const result = { depth: 0, drift: -Infinity, contact: 0, rim: [-slotHalfWidth, slotHalfWidth] };
    for (const [i, at] of frames.get(target).entries()) {
      const tm = at(inside(tab)), fm = at(inside(receiver)), origin = fm(receiver.mouth);
      const axes = [fm(receiver.xy(1, 0)), fm(receiver.xy(0, 1)), fm(receiver.mouth, 1)].map((p) => sub(p, origin));
      if (i === frames.get(target).length - 1) {
        const seat = sub(fm(receiver.xy(0, padDepth), padHeight - axisHeight), tm(tab.mouth));
        const inward = sub(tm(tab.xy(0, 1)), tm(tab.mouth)), up = sub(tm(tab.mouth, 1), tm(tab.mouth));
        result.dimple = tabDimple([dot(seat, inward), axisHeight + dot(seat, up)], axisHeight, flatTab);
      }
      const rings = tabFaces.map((ring) => ring.map(([xy, z]) => {
        const d = sub(tm(xy, z), origin);
        return axes.map((v, j) => dot(d, v) + (j === 2 ? axisHeight : 0));
      }));
      const vertices = rings.flat();
      if (vertices.every((p) => p[1] < 0) || vertices.every((p) => p[2] > axisHeight) ||
        vertices.every((p) => p[2] < 0)) continue;
      const faces = [rings[0], rings.at(-1)];
      for (let k = 1; k < rings.length; k++) {
        const a = rings[k - 1], b = rings[k];
        for (let j = 0; j < a.length; j++) faces.push([a[j], next(a, j), next(b, j), b[j]]);
      }
      for (let k = 0; k < faces.length; k++) {
        let poly = clip(clip(faces[k], 2, 0, 1), 2, axisHeight, -1);
        poly = clip(clip(poly, 0, limits[0], 1), 0, limits[1], -1);
        const atRim = clip(clip(poly, 1, 0, 1), 1, 1.55, -1);
        for (const [s] of atRim) {
          result.rim[0] = Math.min(result.rim[0], s - 0.20);
          result.rim[1] = Math.max(result.rim[1], s + 0.20);
        }
        poly = clip(clip(poly, 2, snapPlateHeight, -1), 1, snapPanelSetback, 1);
        for (const [n, a] of footprint.entries()) {
          const b = next(footprint, n);
          poly = clipPlane(poly, (p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]));
          if (!poly.length) break;
        }
        if (touchesGuide(poly)) result.guideBlocked = true;
        for (const [s, u] of poly) {
          result.depth = Math.max(result.depth, u);
          result.drift = Math.max(result.drift, Math.abs(s) - slotHalfWidth);
        }
        if (k < 2 && i === frames.get(target).length - 1) {
          // Only the straight sidewall beyond the lead-in supplies the
          // specified lateral preload in the final folded pose.
          poly = clip(poly, 1, snapPanelSetback + slotLead, 1);
          let area = 0;
          for (const [j, p] of poly.entries()) {
            const q = next(poly, j);
            area += p[1] * q[2] - q[1] * p[2];
          }
          contact[k] = Math.abs(area) / 2;
        }
      }
    }
    result.contact = Math.min(...contact);
    cache.set(key, result);
    return result;
  };
}
