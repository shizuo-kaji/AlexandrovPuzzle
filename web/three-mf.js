import { zipFiles } from './archive.js';
import { squareBedPlacement } from './print-bed.js';

const xml = '<?xml version="1.0" encoding="UTF-8"?>';
const contentTypes = xml + `
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>`;
const relationships = xml + `
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model"/>
</Relationships>`;

// Use the exact bed-oriented facets sent to the STL exporter. 3MF shares a
// vertex index between adjacent triangles, including the walls of small bores.
export async function indexedMesh(stl) {
  const data = new DataView(await stl.arrayBuffer());
  const count = data.getUint32(80, true);
  const indices = new Map(),
    vertices = [],
    triangles = new Uint32Array(count * 3);
  let minX = Infinity,
    maxX = -Infinity;
  function vertex(offset) {
    const x = data.getFloat32(offset, true),
      y = data.getFloat32(offset + 4, true),
      z = data.getFloat32(offset + 8, true);
    const key = [x, y, z].join(',');
    const existing = indices.get(key);
    if (existing !== undefined) return existing;
    const index = vertices.length;
    indices.set(key, index);
    vertices.push([x, y, z]);
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    return index;
  }
  for (let i = 0; i < count; i++) {
    const offset = 96 + 50 * i;
    for (let j = 0; j < 3; j++) triangles[3 * i + j] = vertex(offset + 12 * j);
  }
  return {
    vertices,
    triangles,
    minX,
    maxX,
  };
}

// The viewport and 3MF use the same facets, material offsets and bed rotation.
export async function placedMeshes(parts) {
  const groups = [];
  let nextX = 0;
  for (const [name, stl] of Object.entries(parts)) {
    const { vertices, triangles, minX, maxX } = await indexedMesh(stl);
    // Each material group stays selectable and can be printed separately. An
    // offset keeps the TPU link array clear of the panels when imported together.
    const dx = groups.length ? nextX - minX : 0;
    for (const p of vertices) p[0] += dx;
    nextX = maxX + dx + 5;
    groups.push({ name: name.replace(/\.stl$/, ''), vertices, triangles });
  }
  const { cos, sin, minX, minY } = squareBedPlacement(groups.flatMap((g) => g.vertices));
  for (const group of groups) {
    for (const p of group.vertices) {
      const [x, y] = p;
      p[0] = Math.max(0, x * cos - y * sin - minX);
      p[1] = Math.max(0, x * sin + y * cos - minY);
    }
  }
  return groups;
}

export async function create3MF(parts) {
  const groups = await placedMeshes(parts);
  const objects = [], items = [];
  for (const [index, { name, vertices, triangles }] of groups.entries()) {
    const id = index + 1;
    const label = name.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;');
    const coords = vertices.map(([x, y, z]) => `<vertex x="${x}" y="${y}" z="${z}"/>`);
    const facets = [];
    for (let i = 0; i < triangles.length; i += 3) {
      facets.push(`<triangle v1="${triangles[i]}" v2="${triangles[i + 1]}" v3="${triangles[i + 2]}"/>`);
    }
    const mesh = `<mesh><vertices>${coords.join('')}</vertices><triangles>${facets.join('')}</triangles></mesh>`;
    objects.push(`<object id="${id}" type="model" name="${label}">${mesh}</object>`);
    items.push(`<item objectid="${id}"/>`);
  }
  const model = xml + `
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>${objects.join('')}</resources>
  <build>${items.join('')}</build>
</model>`;
  const archive = await zipFiles({
    '[Content_Types].xml': contentTypes,
    '_rels/.rels': relationships,
    '3D/3dmodel.model': model,
  });
  return archive.slice(0, archive.size, 'model/3mf');
}
