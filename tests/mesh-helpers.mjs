import assert from 'node:assert/strict';

// Undo the numbered panel's bed rotation and translation on an STL vertex.
export function assemblyPoint({ cos, sin, dx, dy }, [x, y, z]) {
  return [cos * (x - dx) + sin * (y - dy), cos * (y - dy) - sin * (x - dx), z];
}

export async function inspectSTL(blob, { spherical = true } = {}) {
  assert.equal(blob.type, 'model/stl');
  const bytes = new DataView(await blob.arrayBuffer());
  const count = bytes.getUint32(80, true);
  assert.equal(bytes.byteLength, 84 + 50 * count);
  const edges = new Map(),
    parents = new Map(),
    points = new Map();
  const faces = [];
  function root(key) {
    while (parents.get(key) !== key) key = parents.get(key);
    return key;
  }
  for (let i = 0; i < count; i++) {
    const index = 84 + 50 * i;
    const readVector = (offset) => [0, 4, 8].map((k) => bytes.getFloat32(index + offset + k, true));
    const pts = [12, 24, 36].map(readVector);
    const [a, b, c] = pts;
    const u = b.map((x, k) => x - a[k]),
      v = c.map((x, k) => x - a[k]);
    const normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    assert.ok(Math.hypot(...normal) > 1e-7, 'Degenerate triangle');
    assert.ok(Math.abs(Math.hypot(...readVector(0)) - 1) < 1e-5, 'Invalid normal');
    faces.push({ pts, volume: a.reduce((s, x, k) => s + x * normal[k], 0) / 6 });
    const keys = pts.map((p) => p.join(','));
    for (let k = 0; k < 3; k++) {
      points.set(keys[k], pts[k]);
      if (!parents.has(keys[k])) parents.set(keys[k], keys[k]);
    }
    for (let k = 0; k < 3; k++) {
      const start = keys[k],
        end = keys[(k + 1) % 3];
      const id = [start, end].sort().join('|');
      if (!edges.has(id)) edges.set(id, []);
      edges.get(id).push(start);
      parents.set(root(end), root(start));
    }
  }
  for (const owners of edges.values()) {
    assert.equal(owners.length, 2, 'Open or nonmanifold edge');
    assert.notEqual(owners[0], owners[1], 'Inconsistent triangle winding');
  }
  const groups = new Map();
  for (const { pts, volume } of faces) {
    const id = root(pts[0].join(','));
    if (!groups.has(id)) groups.set(id, { faces: [], volume: 0, minZ: Infinity });
    const group = groups.get(id);
    group.faces.push(pts);
    group.volume += volume;
    group.minZ = Math.min(group.minZ, ...pts.map((p) => p[2]));
  }
  const shells = [...groups.values()], components = shells.length;
  for (const shell of shells) {
    assert.ok(shell.volume > 0, 'Inverted or empty shell');
    assert.equal(shell.minZ, 0, 'Shell is not on the build plate');
  }
  if (spherical) assert.equal(points.size - edges.size + count, components * 2, 'Non-spherical shell');
  const coords = [...points.values()];
  const bounds = [0, 1, 2].map((i) => [
    Math.min(...coords.map((p) => p[i])),
    Math.max(...coords.map((p) => p[i])),
  ]);
  return { count, components, bounds, points: coords, shells };
}

// Intersect an axis-aligned line with the triangles in the printed file.
export function crossings(faces, axis, point) {
  const i = (axis + 1) % 3, j = (axis + 2) % 3;
  const hits = [];
  for (const [a, b, c] of faces) {
    const bi = b[i] - a[i], bj = b[j] - a[j], ci = c[i] - a[i], cj = c[j] - a[j];
    const det = bi * cj - bj * ci;
    if (Math.abs(det) < 1e-10) continue;
    const di = point[i] - a[i], dj = point[j] - a[j];
    const u = (di * cj - dj * ci) / det, v = (bi * dj - bj * di) / det;
    if (u >= 0 && v >= 0 && u + v <= 1) hits.push(a[axis] + u * (b[axis] - a[axis]) + v * (c[axis] - a[axis]));
  }
  return hits.sort((a, b) => a - b).filter((v, i, all) => !i || v - all[i - 1] > 1e-5);
}
