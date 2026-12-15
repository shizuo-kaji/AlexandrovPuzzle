// A seam can close correctly at its two mating panels while the tab strikes a
// third panel in transit. Test the solid tab against the sheets in each pose.
import { foldedFrameAt } from './folded-print.js';
import { center, containsPoint, dot, next, scale, sub, triangulate, turn } from './geometry/polygons.js';
import { convexHull } from './print-bed.js';
import { snapPlateHeight } from './snap-cones.js';
import { tabSections } from './snap-edge-key.js';

function bounds(points) {
  return [0, 1, 2].map((k) => {
    const values = points.map((p) => p[k]);
    return [Math.min(...values), Math.max(...values)];
  });
}

function polygonsOverlap(a, b) {
  if (a.some((p) => containsPoint(b, p)) || b.some((p) => containsPoint(a, p))) return true;
  return a.some((p, i) => b.some((q, j) => {
    const r = next(a, i), s = next(b, j);
    return turn(p, r, q) * turn(p, r, s) < 0 && turn(q, s, p) * turn(q, s, r) < 0;
  }));
}

// Intersect the tab with the two faces of the sheet before comparing XY
// outlines. This keeps the clearance for a sloping tab near small corners.
function hitsSheet(vertices, edges, sheet) {
  const points = vertices.map((p) => {
    const d = sub(p, sheet.origin);
    return sheet.axes.map((axis) => dot(d, axis));
  });
  const low = -0.015, high = snapPlateHeight + 0.015;
  if (points.every((p) => p[2] < low) || points.every((p) => p[2] > high)) return false;
  const cut = points.filter((p) => p[2] >= low && p[2] <= high).map((p) => p.slice(0, 2));
  for (const [i, j] of edges) {
    const a = points[i], b = points[j];
    for (const z of [low, high]) {
      if ((a[2] - z) * (b[2] - z) >= 0) continue;
      const t = (z - a[2]) / (b[2] - a[2]);
      cut.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
  }
  const hull = convexHull(cut);
  return hull.length >= 3 && polygonsOverlap(hull, sheet.ring);
}

export function foreignTabCollision(targets, panels, mm, axisHeight, flatTab = false) {
  const sections = tabSections(axisHeight, flatTab), sectionSize = sections[0][1].length, edges = [];
  sections.forEach(([, ring], row) => ring.forEach((_, i) => {
    const index = row * sectionSize + i;
    const adjacent = row * sectionSize + (i + 1) % sectionSize;
    edges.push([index, adjacent]);
    if (row) edges.push([index - sectionSize, index], [index - sectionSize, adjacent]);
  }));
  const centers = panels.map(({ loop }) => scale(center(triangulate(loop)[0].map((i) => loop[i])), 1 / mm));
  const poseCache = new Map(), hits = new Map();
  function poses(id) {
    if (poseCache.has(id)) return poseCache.get(id);
    const target = targets.find((p) => p.id === id);
    const steps = [...Array.from({ length: 38 }, (_, i) => i / 40),
      ...Array.from({ length: 21 }, (_, i) => 0.95 + i / 400)];
    const frames = steps.map((step) => {
      const at = foldedFrameAt(target, mm, step);
      return panels.map((panel, i) => {
        const map = at(centers[i]), origin = map([0, 0], -axisHeight);
        const axes = [map([1, 0], -axisHeight), map([0, 1], -axisHeight), map([0, 0], 1 - axisHeight)]
          .map((p) => sub(p, origin));
        const vertices = panel.ring.flatMap((p) => [map(p, -axisHeight), map(p, snapPlateHeight - axisHeight)]);
        return { panel, map, origin, axes, bounds: bounds(vertices), ring: panel.ring };
      });
    });
    poseCache.set(id, frames);
    return frames;
  }
  return (id, tab, receiver) => {
    const key = [id, tab.edge, tab.t].join('/');
    if (hits.has(key)) return hits.get(key);
    const source = panels.indexOf(tab.panel);
    const corners = sections.flatMap(([s, ring]) => ring.map(([u, z]) => [tab.xy(s, u), z - axisHeight]));
    const hit = poses(id).some((sheets) => {
      const vertices = corners.map(([xy, z]) => sheets[source].map(xy, z)), box = bounds(vertices);
      return sheets.some((sheet) => sheet.panel !== tab.panel && sheet.panel !== receiver.panel &&
        box.every(([lo, hi], k) => lo <= sheet.bounds[k][1] + 0.015 && hi >= sheet.bounds[k][0] - 0.015) &&
        hitsSheet(vertices, edges, sheet));
    });
    hits.set(key, hit);
    return hit;
  };
}
