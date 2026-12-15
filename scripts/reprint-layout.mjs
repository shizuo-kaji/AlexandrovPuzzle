// Read the parts of a printed kit back out of its 3MF files for
// scripts/reprint.mjs. The layout itself lives in web/reprint-plan.js,
// which the app shares.
import { inflateRawSync } from 'node:zlib';
export * from '../web/reprint-plan.js';

// The files of a ZIP archive (a 3MF is one), stored or deflated.
export function readZip(buffer) {
  let end = buffer.length - 22;
  while (end >= 0 && buffer.readUInt32LE(end) !== 0x06054b50) end--;
  if (end < 0) throw new Error('not a ZIP archive');
  const files = new Map(), count = buffer.readUInt16LE(end + 10);
  let at = buffer.readUInt32LE(end + 16);
  for (let i = 0; i < count; i++) {
    if (buffer.readUInt32LE(at) !== 0x02014b50) throw new Error('damaged ZIP directory');
    const method = buffer.readUInt16LE(at + 10), packed = buffer.readUInt32LE(at + 20), size = buffer.readUInt32LE(at + 24);
    const nameLength = buffer.readUInt16LE(at + 28), extra = buffer.readUInt16LE(at + 30), comment = buffer.readUInt16LE(at + 32);
    const local = buffer.readUInt32LE(at + 42), name = buffer.toString('utf8', at + 46, at + 46 + nameLength);
    const start = local + 30 + buffer.readUInt16LE(local + 26) + buffer.readUInt16LE(local + 28);
    const data = buffer.subarray(start, start + packed);
    if (method === 0) files.set(name, data);
    else if (method === 8) files.set(name, inflateRawSync(data));
    else throw new Error(`${name}: ZIP method ${method} is not supported`);
    if (method === 8 && files.get(name).length !== size) throw new Error(`${name}: damaged`);
    at += 46 + nameLength + extra + comment;
  }
  return files;
}

const attributes = (tag) => Object.fromEntries([...tag.matchAll(/([\w:]+)="([^"]*)"/g)].map((m) => [m[1], m[2]]));
const UNITS = { micron: 0.001, millimeter: 1, centimeter: 10, inch: 25.4, foot: 304.8, meter: 1000 };

// The printed objects of a 3MF, each { name, vertices, triangles } with its
// vertices in bed millimetres (any build transform applied).
export function read3MF(buffer) {
  const files = readZip(buffer);
  const rels = files.get('_rels/.rels')?.toString('utf8') ?? '';
  const target = (rels.match(/Target="\/?([^"]+\.model)"/) ?? [])[1] ?? [...files.keys()].find((n) => n.endsWith('.model'));
  if (!target || !files.has(target)) throw new Error('no 3D model in the 3MF');
  const model = files.get(target).toString('utf8');
  const scale = UNITS[attributes(model.match(/<model\b[^>]*>/)?.[0] ?? '').unit ?? 'millimeter'];
  if (!scale) throw new Error('unknown unit in the 3MF');
  const objects = new Map();
  for (const [, head, body] of model.matchAll(/<object\b([^>]*)>([\s\S]*?)<\/object>/g)) {
    const { id, name } = attributes(head);
    if (/<components\b/.test(body)) throw new Error(`object ${name ?? id} is made of components (a slicer project?); use the kit's own 3MF files`);
    const vertices = [...body.matchAll(/<vertex\b([^>]*)\/?>/g)].map(([, a]) => {
      const { x, y, z } = attributes(a);
      return [x, y, z].map((v) => Number(v) * scale);
    });
    const triangles = Uint32Array.from([...body.matchAll(/<triangle\b([^>]*)\/?>/g)].flatMap(([, a]) => {
      const { v1, v2, v3 } = attributes(a);
      return [v1, v2, v3].map(Number);
    }));
    objects.set(id, { name: name ?? `object-${id}`, vertices, triangles });
  }
  return [...model.matchAll(/<item\b([^>]*)\/?>/g)].map(([, a]) => {
    const { objectid, transform } = attributes(a);
    const object = objects.get(objectid);
    if (!object) throw new Error(`build item ${objectid} names no object`);
    if (!transform) return object;
    const m = transform.trim().split(/\s+/).map(Number);
    const vertices = object.vertices.map(([x, y, z]) => [0, 1, 2].map((k) => x * m[k] + y * m[3 + k] + z * m[6 + k] + m[9 + k] * scale));
    return { ...object, vertices };
  });
}

