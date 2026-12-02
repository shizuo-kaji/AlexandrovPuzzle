import assert from 'node:assert/strict';

export async function unpack(blob) {
  const bytes = new Uint8Array(await blob.arrayBuffer()),
    data = new DataView(bytes.buffer),
    decoder = new TextDecoder(),
    files = {};
  let offset = 0;
  while (data.getUint32(offset, true) === 0x04034b50) {
    const length = data.getUint32(offset + 18, true),
      nameLength = data.getUint16(offset + 26, true);
    const start = offset + 30 + nameLength;
    files[decoder.decode(bytes.subarray(offset + 30, start))] = bytes.subarray(start, start + length);
    offset = start + length;
  }
  assert.equal(data.getUint32(offset, true), 0x02014b50);
  assert.equal(data.getUint32(bytes.length - 22, true), 0x06054b50);
  return files;
}
