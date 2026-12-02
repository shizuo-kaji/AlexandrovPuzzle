import { exportDesign } from './export-design.js';

self.onmessage = async ({ data }) => {
  try {
    if (data.operation === 'print-preview') {
      const { buildPrintPreviewMesh } = await import('./print-preview.js');
      const mesh = await buildPrintPreviewMesh(data.request);
      const buffers = mesh.groups.flatMap((g) => [g.positions.buffer, g.triangles.buffer, g.normals.buffer]);
      self.postMessage({ mesh }, buffers);
    } else self.postMessage(await exportDesign(data));
  } catch (error) {
    self.postMessage({ error: error.name, message: error.message });
  }
};
