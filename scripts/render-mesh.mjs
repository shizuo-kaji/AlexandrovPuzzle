// Flat-shaded orthographic PNG renderer for checking generated meshes in Node.
import { deflateSync } from 'node:zlib';

const crcTable = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(bytes) {
  let c = 0xffffffff;
  for (const b of bytes) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  data.copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}
export function encodePNG(width, height, rgb) {
  const raw = Buffer.alloc((3 * width + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (3 * width + 1)] = 0;
    rgb.copy(raw, y * (3 * width + 1) + 1, 3 * width * y, 3 * width * (y + 1));
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = 2;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header),
    chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

// groups: [{ tris, color: [r, g, b] }]; view: azimuth and elevation in degrees.
export function render(groups, { azimuth = -35, elevation = 30, width = 900, height = 650, ss = 3, margin = 0.06 } = {}) {
  const az = azimuth * Math.PI / 180, el = elevation * Math.PI / 180;
  // Camera basis: right, up and towards the viewer.
  const toward = [Math.cos(el) * Math.sin(az), -Math.cos(el) * Math.cos(az), Math.sin(el)];
  const right = [Math.cos(az), Math.sin(az), 0];
  const up = [-Math.sin(el) * Math.sin(az), Math.sin(el) * Math.cos(az), Math.cos(el)];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
  for (const { tris } of groups) for (const t of tris) for (const p of t) {
    const u = dot(p, right), v = dot(p, up);
    lo = [Math.min(lo[0], u), Math.min(lo[1], v)];
    hi = [Math.max(hi[0], u), Math.max(hi[1], v)];
  }
  const W = width * ss, H = height * ss;
  const scale = Math.min(W * (1 - 2 * margin) / (hi[0] - lo[0]), H * (1 - 2 * margin) / (hi[1] - lo[1]));
  const ox = (W - scale * (hi[0] - lo[0])) / 2, oy = (H - scale * (hi[1] - lo[1])) / 2;
  const depth = new Float32Array(W * H).fill(-Infinity), color = new Uint8Array(W * H * 3).fill(250);
  const id = new Int32Array(W * H).fill(-1);
  const light = [0.35, -0.55, 0.76], fill = [-0.6, 0.3, 0.3];
  let face = 0;
  for (const { tris, color: base } of groups) for (const t of tris) {
    face++;
    const n = (() => {
      const a = t[0], b = t[1], c = t[2];
      const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      const m = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      const l = Math.hypot(...m) || 1;
      return m.map((x) => x / l);
    })();
    if (dot(n, toward) <= 0) continue;
    const shade = 0.35 + 0.55 * Math.max(0, dot(n, light) / Math.hypot(...light)) + 0.15 * Math.max(0, dot(n, fill) / Math.hypot(...fill));
    const rgb = base.map((c) => Math.min(255, Math.round(c * shade)));
    const P = t.map((p) => [ox + scale * (dot(p, right) - lo[0]), H - (oy + scale * (dot(p, up) - lo[1])), dot(p, toward)]);
    const [a, b, c] = P;
    const det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(det) < 1e-9) continue;
    const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0]))), x1 = Math.min(W - 1, Math.ceil(Math.max(a[0], b[0], c[0])));
    const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1]))), y1 = Math.min(H - 1, Math.ceil(Math.max(a[1], b[1], c[1])));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const px = x + 0.5, py = y + 0.5;
      const w1 = ((b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)) / det;
      const w2 = ((c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)) / det;
      const w3 = 1 - w1 - w2;
      if (w1 < 0 || w2 < 0 || w3 < 0) continue;
      const z = w1 * a[2] + w2 * b[2] + w3 * c[2], k = y * W + x;
      if (z <= depth[k]) continue;
      depth[k] = z;
      id[k] = face;
      color.set(rgb, 3 * k);
    }
  }
  // Darken silhouette and crease pixels where depth jumps between faces.
  const edge = new Uint8Array(W * H);
  const jump = 0.25 * ss / scale * 4;
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const k = y * W + x;
    const d = depth[k];
    for (const j of [k - 1, k + 1, k - W, k + W]) {
      const e = depth[j];
      if ((d === -Infinity) !== (e === -Infinity) || (d !== -Infinity && Math.abs(d - e) > jump)) { edge[k] = 1; break; }
    }
  }
  for (let k = 0; k < W * H; k++) if (edge[k] && depth[k] !== -Infinity) for (let c = 0; c < 3; c++) color[3 * k + c] *= 0.45;
  const out = Buffer.alloc(width * height * 3);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < 3; c++) {
    let s = 0;
    for (let j = 0; j < ss; j++) for (let i = 0; i < ss; i++) s += color[3 * ((y * ss + j) * W + x * ss + i) + c];
    out[3 * (y * width + x) + c] = Math.round(s / (ss * ss));
  }
  return encodePNG(width, height, out);
}
