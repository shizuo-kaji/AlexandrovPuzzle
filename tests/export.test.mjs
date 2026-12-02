import assert from 'node:assert/strict';
import test from 'node:test';
import { getPattern } from '../web/geometry.js';
import { exportDesign } from '../web/export-design.js';
import { unpack } from './archive-helpers.mjs';

const patterns = ['O1', 'Q0'];
const selections = Object.fromEntries(patterns.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
const request = { format: 'kit', target: 'O1', patterns, selections, edgeMm: 60, lang: 'ja', paper: 'A4' };
const decoder = new TextDecoder();

for (const method of ['tape', 'magnet', 'snap']) {
  test(method + ' ships a complete kit for the initial two-target design', async () => {
    const { blob } = await exportDesign({ ...request, method });
    const files = await unpack(blob);
    assert.match(decoder.decode(files['template.pdf']), /\/Count 3\b/);
    assert.match(decoder.decode(files['BUILD-ja.txt']), /60 mm/);
    assert.match(decoder.decode(files['BUILD-en.txt']), /O1, Q0/);
    for (const [name, bytes] of Object.entries(files).filter(([name]) => name.endsWith('.stl'))) {
      const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      assert.equal(data.byteLength, 84 + 50 * data.getUint32(80, true), name);
    }
    if (method !== 'tape') {
      assert.ok(files[method + '-placement.svg']);
      assert.ok(Object.keys(files).some((name) => name.startsWith('sample-')));
    }
  });
}
test('a blank outline and incomplete targets can be exported as paper', async () => {
  const empty = await exportDesign({ ...request, patterns: [], selections: {}, format: 'pdf' });
  assert.match(empty.filename, /blank/);
  assert.match(await empty.blob.text(), /\/Count 1\b/);
  const partial = { ...request, format: 'solid', selections: { ...selections, O1: [] } };
  await assert.rejects(exportDesign(partial), /Incomplete/);
  assert.match(await (await exportDesign({ ...partial, format: 'pdf' })).blob.text(), /\/Count 3\b/);
});

test('switching preview targets or reloading mirrors preserves the printable hinge layout', async () => {
  const ids = ['C0', 'Q0m', 'O1'];
  const selected = Object.fromEntries(ids.map((id) => [id, getPattern(id).creases.map((c) => c.id)]));
  const sheet = { ...request, method: 'hinge', patterns: ids, selections: selected, edgeMm: 80 };
  const exportMesh = async (design) => (await unpack((await exportDesign(design)).blob))['panels-hinged.stl'];
  const expected = await exportMesh({ ...sheet, target: 'C0' });
  assert.deepEqual(await exportMesh({ ...sheet, target: 'O1', patterns: ['O1', 'C0', 'Q0m'] }), expected);
});

test('the kit 3MF keeps identical hardware when a different assembly target leads the shared design', async () => {
  const otherTarget = { target: 'Q0', patterns: ['Q0', 'O1'] };
  for (const method of ['tape', 'magnet', 'snap']) {
    const model = async (overrides) => {
      const { blob } = await exportDesign({ ...request, method, fileType: '3mf', ...overrides });
      return (await unpack(blob))['3D/3dmodel.model'];
    };
    assert.deepEqual(await model(otherTarget), await model({}), method);
  }
});
