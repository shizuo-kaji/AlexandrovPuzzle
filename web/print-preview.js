import { requestGeometryWorker } from './prepare-export.js';

async function assembledMeshes(request, design) {
  if (request.format !== 'kit' || request.couponOnly) throw new Error('An assembled kit needs the full sheet.');
  const { buildAssembledKitParts } = await import('./assembled-kit.js');
  const parts = await buildAssembledKitParts(request.method, design);
  const { indexedMesh } = await import('./three-mf.js');
  const groups = await Promise.all(Object.entries(parts).map(async ([name, stl]) => ({
    name: name.replace(/\.stl$/, ''), ...await indexedMesh(stl),
  })));
  const lower = [Infinity, Infinity, Infinity];
  for (const { vertices } of groups) for (const p of vertices) {
    for (let k = 0; k < 3; k++) lower[k] = Math.min(lower[k], p[k]);
  }
  // One translation for the entire assembly preserves the mated parts.
  for (const { vertices } of groups) for (const p of vertices) {
    for (let k = 0; k < 3; k++) p[k] -= lower[k];
  }
  return groups;
}

async function bedMeshes(request, design) {
  const { placedMeshes } = await import('./three-mf.js');
  if (request.format === 'solid') {
    const { buildSolidPart } = await import('./export-design.js');
    return placedMeshes({ [design.model.id + '-solid.stl']: buildSolidPart(design) });
  }
  if (request.format !== 'kit') throw new RangeError('A print preview requires a kit or a solid.');
  const { buildKitParts } = await import('./kits.js');
  const { parts, panelCounts, panelSplits } = await buildKitParts(request.method, design.net, design.options, request.couponOnly);
  return placedMeshes(parts, panelCounts, panelSplits);
}

// Both placements use the production facets. Pack positions and normals into
// transferable buffers after the selected kit has been laid out or folded.
export async function buildPrintPreviewMesh(request) {
  const { resolvePrintDesign } = await import('./export-design.js');
  const design = resolvePrintDesign(request);
  const meshes = await (request.assembled ? assembledMeshes : bedMeshes)(request, design);
  const dimensions = [0, 0, 0];
  const groups = meshes.map(({ name, vertices, triangles }) => {
    const positions = new Float32Array(3 * vertices.length);
    vertices.forEach((v, i) => {
      positions.set(v, i * 3);
      for (let j = 0; j < 3; j++) dimensions[j] = Math.max(dimensions[j], v[j]);
    });
    const normals = new Float32Array(triangles.length);
    for (let i = 0; i < triangles.length; i += 3) {
      const a = vertices[triangles[i]], b = vertices[triangles[i + 1]], c = vertices[triangles[i + 2]];
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      const length = Math.hypot(x, y, z) || 1;
      normals.set([x / length, y / length, z / length], i);
    }
    return { name, positions, triangles, normals };
  });
  return { dimensions, groups, solid: request.format === 'solid', assembled: Boolean(request.assembled) };
}

export async function createPrintPreview(request, signal = new AbortController().signal) {
  if (signal.aborted) return null;
  const result = await requestGeometryWorker({ operation: 'print-preview', request }, signal);
  if (signal.aborted) return null;
  if (result?.mesh) return result.mesh;
  // Some browsers block module workers or transferable messages. A geometry
  // error from the worker is final; a delivery failure can use the main thread.
  if (result?.error && result.error !== 'TypeError' && result.error !== 'DataCloneError') {
    throw Object.assign(new Error(result.message), { name: result.error });
  }
  const mesh = await buildPrintPreviewMesh(request);
  return signal.aborted ? null : mesh;
}
