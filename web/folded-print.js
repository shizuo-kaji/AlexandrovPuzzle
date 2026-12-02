import { foldPanels } from './geometry.js';
import { add, chart, containsPoint, dot, next, normal, onSegment, scale, sub, unit } from './geometry/polygons.js';

// Each face of the target has one rigid frame, including every smaller panel
// into which extra crease patterns divide it. Its local XY is measured in mm.
export function foldedFrameAt(target, mm, progress) {
  const folded = foldPanels(target, progress);
  const frames = target.panels.map((loop, i) => {
    const dest = chart(folded[i].map((p) => scale(p, mm)));
    const origin = scale(loop[0], mm);
    const u = unit(sub(loop[1], loop[0])), v = [-u[1], u[0]];
    const up = normal(folded[i]);
    return (p, z = 0) => {
      const d = sub(p, origin);
      return add(dest.xyz([dot(d, u), dot(d, v)]), scale(up, z));
    };
  });
  return (pointInSquares) => {
    const i = target.panels.findIndex((ring) => containsPoint(ring, pointInSquares) ||
      ring.some((p, j) => onSegment(pointInSquares, p, next(ring, j))));
    if (i < 0) throw new Error('A printed panel lies outside the target net.');
    return frames[i];
  };
}

// Choose the frame once from a point inside the owning panel. Its hardware
// can extend across a crease, but must follow the body to which it is welded.
export function createPanelFolder(target, edgeMm, axisZ, direction = 1) {
  const at = foldedFrameAt(target, edgeMm, 1);
  return (interiorPointMm) => {
    const map = at(scale(interiorPointMm, 1 / edgeMm));
    return ([x, y, z]) => map([x, y], (z - axisZ) * direction);
  };
}
