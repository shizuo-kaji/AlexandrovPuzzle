import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareExport } from '../web/prepare-export.js';

const request = {
  format: 'kit', method: 'tape', target: 'C0', patterns: ['C0'],
  selections: { C0: [] }, edgeMm: 40, lang: 'en', paper: 'A4',
};

test('a blocked module worker still produces a kit ZIP', async () => {
  class BlockedWorker {
    postMessage() {
      queueMicrotask(() => this.onerror(new Event('error', { cancelable: true })));
    }
    terminate() {}
  }
  const original = globalThis.Worker;
  globalThis.Worker = BlockedWorker;
  try {
    const { blob, filename } = await prepareExport(request, new AbortController().signal);
    assert.match(filename, /\.zip$/);
    assert.equal(blob.type, 'application/zip');
    assert.equal(await blob.slice(0, 4).text(), 'PK\x03\x04');
  } finally {
    globalThis.Worker = original;
  }
});

test('closing the dialog during generation terminates its worker and discards the download', async () => {
  let terminated = false;
  class PendingWorker {
    postMessage() {}
    terminate() { terminated = true; }
  }
  const original = globalThis.Worker;
  globalThis.Worker = PendingWorker;
  try {
    const controller = new AbortController();
    const output = prepareExport(request, controller.signal);
    controller.abort();
    assert.equal(await output, null);
    assert.equal(terminated, true);
  } finally {
    globalThis.Worker = original;
  }
});
