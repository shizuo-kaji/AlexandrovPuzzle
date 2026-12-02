// Orthographic depth buffer for the printable meshes. A pin, bore and its
// neighboring panel can overlap in any order. Per-pixel depth keeps the
// internal clearances visible on close inspection, including without WebGL.
function rasterTriangle(image, depth, points, a, b, c, color) {
  const ax = points[a], ay = points[a + 1], az = points[a + 2];
  const bx = points[b], by = points[b + 1], cx = points[c], cy = points[c + 1];
  const dx1 = bx - ax, dy1 = by - ay, dx2 = cx - ax, dy2 = cy - ay;
  const det = dx1 * dy2 - dx2 * dy1;
  if (Math.abs(det) < 1e-6) return;
  const x0 = Math.max(0, Math.ceil(Math.min(ax, bx, cx) - 0.5));
  const x1 = Math.min(image.width - 1, Math.floor(Math.max(ax, bx, cx) - 0.5));
  const y0 = Math.max(0, Math.ceil(Math.min(ay, by, cy) - 0.5));
  const y1 = Math.min(image.height - 1, Math.floor(Math.max(ay, by, cy) - 0.5));
  const ux = dy2 / det, uy = -dx2 / det, vx = -dy1 / det, vy = dx1 / det;
  const dz1 = points[b + 2] - az, dz2 = points[c + 2] - az;
  const [r, g, blue] = color;
  for (let y = y0; y <= y1; y++) {
    let u = (x0 + 0.5 - ax) * ux + (y + 0.5 - ay) * uy;
    let v = (x0 + 0.5 - ax) * vx + (y + 0.5 - ay) * vy;
    let index = y * image.width + x0;
    for (let x = x0; x <= x1; x++, index++, u += ux, v += vx) {
      if (u < -1e-6 || v < -1e-6 || u + v > 1.000001) continue;
      const z = az + u * dz1 + v * dz2;
      if (z <= depth[index]) continue;
      depth[index] = z;
      const offset = index * 4;
      image.data[offset] = r;
      image.data[offset + 1] = g;
      image.data[offset + 2] = blue;
      image.data[offset + 3] = 255;
    }
  }
}

function drawBed(ctx, project, [width, depth]) {
  const long = Math.max(width, depth);
  const margin = long * 0.035;
  const x1 = width + margin, y1 = depth + margin;
  const step = Math.pow(10, Math.floor(Math.log10(long / 8)));
  const spacing = [1, 2, 5, 10].find((n) => long <= 15 * step * n) * step;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(...project(-margin, -margin));
  ctx.lineTo(...project(x1, -margin));
  ctx.lineTo(...project(x1, y1));
  ctx.lineTo(...project(-margin, y1));
  ctx.closePath();
  ctx.fillStyle = 'rgba(218,223,214,0.8)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(100,117,102,0.4)';
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.beginPath();
  for (let x = 0; x <= x1; x += spacing) {
    ctx.moveTo(...project(x, -margin));
    ctx.lineTo(...project(x, y1));
  }
  for (let y = 0; y <= y1; y += spacing) {
    ctx.moveTo(...project(-margin, y));
    ctx.lineTo(...project(x1, y));
  }
  ctx.strokeStyle = 'rgba(100,117,102,0.19)';
  ctx.stroke();
  ctx.restore();
}

export function createPrintRenderer() {
  const surface = document.createElement('canvas'), buffer = surface.getContext('2d');
  const projections = new WeakMap();
  let image, depth;
  return function drawPrint(ctx, mesh, camera, width, height, ratio, zoom, pan) {
    const { right, up, eye } = camera;
    // Supersample small displays and bound fullscreen memory on high-DPI screens.
    const density = Math.min(Math.max(1.5, ratio), 2, 1800 / Math.max(width, height));
    const w = Math.max(1, Math.round(width * density)), h = Math.max(1, Math.round(height * density));
    if (!image || image.width !== w || image.height !== h) {
      surface.width = w;
      surface.height = h;
      image = buffer.createImageData(w, h);
      depth = new Float32Array(w * h);
    }
    image.data.fill(0);
    depth.fill(-Infinity);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const { positions } of mesh.groups) {
      if (!projections.has(positions)) projections.set(positions, new Float32Array(positions.length));
      const p = projections.get(positions);
      for (let i = 0; i < positions.length; i += 3) {
        const x = positions[i], y = positions[i + 1], z = positions[i + 2];
        p[i] = x * right[0] + y * right[1] + z * right[2];
        p[i + 1] = -(x * up[0] + y * up[1] + z * up[2]);
        p[i + 2] = x * eye[0] + y * eye[1] + z * eye[2];
        minX = Math.min(minX, p[i]);
        maxX = Math.max(maxX, p[i]);
        minY = Math.min(minY, p[i + 1]);
        maxY = Math.max(maxY, p[i + 1]);
      }
    }
    const scale = zoom * Math.min(width * 0.80 / Math.max(0.1, maxX - minX),
      height * 0.70 / Math.max(0.1, maxY - minY), Math.max(height, width) / Math.max(...mesh.dimensions));
    const ox = width / 2 + pan[0] - (minX + maxX) * scale / 2;
    const oy = height * 0.49 + pan[1] - (minY + maxY) * scale / 2;
    if (!mesh.assembled && eye[2] > 0.02) {
      drawBed(ctx, (x, y) => [ox + scale * (x * right[0] + y * right[1]),
        oy - scale * (x * up[0] + y * up[1])], mesh.dimensions);
    }
    const light = eye.map((v, i) => 0.48 * v - 0.44 * right[i] + 0.55 * up[i] + (i === 2 ? 0.35 : 0));
    const length = Math.hypot(...light);
    for (const { name, positions, triangles, normals } of mesh.groups) {
      const p = projections.get(positions);
      for (let i = 0; i < p.length; i += 3) {
        p[i] = (ox + p[i] * scale) * w / width;
        p[i + 1] = (oy + p[i + 1] * scale) * h / height;
      }
      const filament = name.includes('TPU') ? [85, 157, 151] : [234, 143, 94];
      const color = [0, 0, 0];
      for (let i = 0; i < triangles.length; i += 3) {
        const nx = normals[i], ny = normals[i + 1], nz = normals[i + 2];
        const facing = nx * eye[0] + ny * eye[1] + nz * eye[2];
        if (facing <= 0) continue;
        const diffuse = Math.max(0, (nx * light[0] + ny * light[1] + nz * light[2]) / length);
        const shade = 0.49 + 0.48 * diffuse + 0.11 * facing;
        for (let j = 0; j < 3; j++) color[j] = filament[j] * shade;
        rasterTriangle(image, depth, p, triangles[i] * 3, triangles[i + 1] * 3, triangles[i + 2] * 3, color);
      }
    }
    buffer.putImageData(image, 0, 0);
    ctx.drawImage(surface, 0, 0, width, height);
  };
}
