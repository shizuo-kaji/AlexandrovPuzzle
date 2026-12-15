import { zipFiles } from './archive.js';
import { measurePrintGroups } from './print-bed.js';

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
  return indexFacets(data, 0, data.getUint32(80, true));
}

function indexFacets(data, first, count) {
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
    const offset = 96 + 50 * (first + i);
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
// panelCounts marks parts packed on the bed by their builder; panelSplits
// gives the panels of a part and their names (see buildKitParts).
export async function placedMeshes(parts, panelCounts, panelSplits) {
  const groups = [], footprints = [];
  for (const [name, stl] of Object.entries(parts)) {
    const split = panelSplits?.[name];
    const counts = split?.counts ?? panelCounts?.[name];
    const meshes = [];
    if (counts) {
      // The STL records complete panels consecutively in the assembly map's
      // order. Keep them independently selectable in a slicer on any bed.
      const data = new DataView(await stl.arrayBuffer());
      let first = 0;
      for (const [i, count] of counts.entries()) {
        meshes.push({ name: split?.names[i] ?? 'panel-' + (i + 1), ...indexFacets(data, first, count) });
        first += count;
      }
      if (first !== data.getUint32(80, true)) throw new Error('Incomplete snap panel mesh.');
    } else {
      meshes.push({ name: name.replace(/\.stl$/, ''), ...await indexedMesh(stl) });
    }
    groups.push(...meshes);
    footprints.push(meshes.length === 1 ? meshes[0].vertices : meshes.flatMap((mesh) => mesh.vertices));
  }
  const [firstName] = Object.keys(parts);
  const prepacked = footprints.length === 1 && Boolean(panelCounts?.[firstName]);
  const { cos, sin, minX, minY, offsets } = measurePrintGroups(footprints, prepacked);
  for (const [index, points] of footprints.entries()) {
    for (const p of points) {
      const x = p[0] + offsets[index], y = p[1];
      p[0] = Math.max(0, x * cos - y * sin - minX);
      p[1] = Math.max(0, x * sin + y * cos - minY);
    }
  }
  return groups;
}

export async function create3MF(parts, panelCounts, panelSplits) {
  return createPlaced3MF(await placedMeshes(parts, panelCounts, panelSplits));
}

// Already arranged objects keep their independent slicer names and coordinates.
export async function createPlaced3MF(groups) {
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
