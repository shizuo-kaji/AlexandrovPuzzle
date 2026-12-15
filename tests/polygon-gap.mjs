// Distance between two counter-clockwise convex polygons, -1 if they overlap.
const pointSegment = (p, a, b) => {
  const d = [b[0] - a[0], b[1] - a[1]], r = [p[0] - a[0], p[1] - a[1]];
  const t = Math.max(0, Math.min(1, (r[0] * d[0] + r[1] * d[1]) / (d[0] * d[0] + d[1] * d[1])));
  return Math.hypot(r[0] - t * d[0], r[1] - t * d[1]);
};
const within = (P, p) => P.every((a, i) => {
  const b = P[(i + 1) % P.length];
  return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0;
});
const reach = (P, Q) => Math.min(...P.map((p) => Math.min(...Q.map((a, i) => pointSegment(p, a, Q[(i + 1) % Q.length])))));
export const polygonGap = (P, Q) => P.some((p) => within(Q, p)) || Q.some((p) => within(P, p)) ? -1 : Math.min(reach(P, Q), reach(Q, P));
export function smallestGap(polygons) {
  let gap = Infinity;
  for (let i = 0; i < polygons.length; i++) for (let k = i + 1; k < polygons.length; k++) gap = Math.min(gap, polygonGap(polygons[i], polygons[k]));
  return gap;
}
