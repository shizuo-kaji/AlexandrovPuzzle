import { cp, mkdir, rm, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { getPattern } from '../web/geometry.js';
import { exportDesign } from '../web/export-design.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const output = join(root, 'dist');
await rm(output, { recursive: true, force: true });
await mkdir(output, { recursive: true });
await cp(join(root, 'index.html'), join(output, 'index.html'));
await cp(join(root, 'web'), join(output, 'web'), { recursive: true });
// Static downloads also work when a browser restricts locally generated files.
const models = join(output, 'models');
await mkdir(models);
async function writeKit(patterns, method, edgeMm, sampleFilename) {
  const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  const kit = { format: 'kit', method, target: patterns[0], patterns, selections, edgeMm, lang: 'ja', paper: 'A4' };
  const basename = `${patterns.join('-')}-${method === 'hinge' ? 'hinged' : method}-${edgeMm}mm`;
  const files = [[basename + '.3mf', '3mf', false], [basename + '.zip', 'stl', false]];
  if (sampleFilename) files.push([sampleFilename, '3mf', true]);
  for (const [filename, fileType, couponOnly] of files) {
    const { blob } = await exportDesign({ ...kit, fileType, couponOnly });
    await writeFile(join(models, filename), new Uint8Array(await blob.arrayBuffer()));
  }
}
await writeKit(['O1', 'Q0'], 'hinge', 60, 'hinge-sample.3mf');
await writeKit(['C0', 'Q0', 'P1', 'O1'], 'hinge', 60);
await writeKit(['C0', 'T0', 'Q0', 'P1', 'O1'], 'tape', 60);
await writeKit(['C0', 'T0', 'Q0', 'P1', 'O1'], 'hinge', 150);
await writeKit(['C0', 'T0', 'Q0', 'P0', 'O0'], 'hinge', 72.1);
await writeKit(['C0', 'T1', 'P0', 'O0'], 'hinge', 86.6, 'hinge-sample-low.3mf');
await writeFile(join(output, '.nojekyll'), '');
console.log('Built static site in dist/');
