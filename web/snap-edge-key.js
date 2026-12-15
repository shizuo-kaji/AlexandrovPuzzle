// A full-width tab carries a shallow detent pocket on its broad face. The
// sloped back reaches across a right-angle seam, with its base on the bed.
import earcut from './vendor/earcut.js';
import { containsPoint, next } from './geometry/polygons.js';
import { snapPanelSetback, snapPlateHeight } from './snap-cones.js';

export const tabHalfWidth = 1.60, slotHalfWidth = 1.90, slotLead = 0.42;
export const padDepth = 0.87, padHeight = 0.52, padTip = 1.09, guideTip = 1.71, dimpleDepth = 0.30;
export const springRoot = 6.85, springWidth = 1.12, springRelief = 0.80;
const edgeBevel = 0.16;

// Each solid can seat the same tab at a different dihedral angle. Center a
// shallow pocket on the measured pad position at that angle. Shrink its
// footprint near a bevel so the wide tab remains a single closed solid.
export function tabDimple(center, axisHeight, flatTab) {
  const side = tabSections(axisHeight, flatTab)[0][1];
  // Leave a real land around the entire pocket so the cap triangulation
  // stays well-defined after the STL rounds its vertices to float32.
  function insideFace(p) {
    return containsPoint(side, p) && side.every((a, i) => {
      const b = next(side, i), du = b[0] - a[0], dz = b[1] - a[1];
      const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * du + (p[1] - a[1]) * dz) / (du * du + dz * dz)));
      return Math.hypot(p[0] - a[0] - t * du, p[1] - a[1] - t * dz) >= 0.05;
    });
  }
  let best, area = 0;
  for (const ru of [0.68, 0.56, 0.46, 0.36, 0.28, 0.22]) {
    for (const rz of [0.64, 0.53, 0.44, 0.36, 0.28, 0.21]) {
      if (ru * rz <= area) continue;
      const rim = Array.from({ length: 16 }, (_, i) => {
        const a = -i * Math.PI / 8;
        return [center[0] + ru * Math.cos(a), center[1] + rz * Math.sin(a)];
      });
      if (rim.every(insideFace)) {
        best = { center, rim };
        area = ru * rz;
      }
    }
  }
  return best;
}


export function tabSections(axisHeight, flatTab = false) {
  const tip = flatTab ? -1.6 : -axisHeight - 0.16;
  const top = flatTab ? snapPlateHeight : axisHeight + 1.55;
  const shoulder = flatTab ? 0 : -axisHeight + 1.10;
  // Chamfer the nose to guide the tab between the spring and fixed land.
  function profile(bevel) {
    return [[snapPanelSetback, 0], [snapPanelSetback, snapPlateHeight],
      [shoulder - bevel, top - bevel], [tip + bevel + 0.27, top - bevel],
      [tip + bevel, top - bevel - 0.27], [tip + bevel, bevel + 0.20],
      [tip + bevel + 0.20, bevel], [tip + bevel + 0.57, bevel]];
  }
  return [[-tabHalfWidth, profile(edgeBevel)], [-tabHalfWidth + edgeBevel, profile(0)],
    [tabHalfWidth - edgeBevel, profile(0)], [tabHalfWidth, profile(edgeBevel)]];
}

export function printTab(mount, axisHeight, flatTab) {
  const { panel, xy, side } = mount;
  const sections = tabSections(axisHeight, flatTab);
  const at = (s, [u, z]) => panel.place([...xy(s, u), z]);
  const rows = sections.map(([s, profile]) => profile.map((p) => at(s, p)));
  for (let i = 1; i < rows.length; i++) {
    const root = [xy(sections[i - 1][0], snapPanelSetback), xy(sections[i][0], snapPanelSetback)];
    side.roots.push(root);
    (side.keyRoots ??= new Set()).add(root);
    const a = rows[i - 1], b = rows[i];
    // The first section edge welds to the panel along its whole thickness.
    for (let j = 1; j < a.length; j++) {
      panel.tris.push([a[j], next(a, j), next(b, j)], [a[j], next(b, j), b[j]]);
    }
  }
  for (const i of [0, rows.length - 1]) {
    const side = i === 0 ? -1 : 1;
    const dimples = mount.dimples.filter((d) => (d.side ?? -1) === side);
    const sector = sections[i][1], points = [...rows[i]], coords = [...sector], holes = [];
    for (const seat of dimples) {
      const { center } = seat, rim = i === 0 ? seat.rim : seat.rim.toReversed();
      holes.push(coords.length);
      coords.push(...rim);
      const outer = rim.map((p) => at(side * tabHalfWidth, p));
      points.push(...outer);
      const inner = rim.map((p) => at(side * (tabHalfWidth - dimpleDepth), p.map((x, k) => center[k] + 0.52 * (x - center[k]))));
      const bottom = at(side * (tabHalfWidth - dimpleDepth), center);
      for (const [j, a] of outer.entries()) {
        const b = next(outer, j), c = next(inner, j), d = inner[j];
        panel.tris.push([a, b, c], [a, c, d], [d, c, bottom]);
      }
    }
    const ids = earcut(coords.flat(), holes);
    for (let j = 0; j < ids.length; j += 3) {
      const face = ids.slice(j, j + 3).map((n) => points[n]);
      panel.tris.push(i ? face : face.reverse());
    }
  }
}
