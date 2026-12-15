// Every kit names its panels alike: a three-letter code for the arrangement
// of panels on the net, then the panel's number in reading order on the net
// as the app draws it (rows of squares from the top; left to right within a
// row). KQX12 is panel 12 of arrangement KQX.
//
// The code is a hash of the panel outlines in square units, so the same
// panels get the same code whatever patterns and creases cut them, at any
// edge length. Two different arrangements share a code with probability
// 1/13824; the full pattern list stays in the file names.

// Letters only, so that the number starts where the code ends; no I or O,
// which read as 1 and 0.
export const CODE_LETTERS = 'ABCDEFGHJKLMNPQRSTUVWXYZ';
export const CODE_LENGTH = 3;

// Coordinates in millionths of a square: equal for the same point however
// it was computed.
const fix = (v) => Math.round(v * 1e6) || 0;

function signedArea(loop) {
  let s = 0;
  loop.forEach(([x, y], i) => {
    const [u, v] = loop[(i + 1) % loop.length];
    s += x * v - u * y;
  });
  return s / 2;
}

function centroid(loop) {
  let a = 0, cx = 0, cy = 0;
  loop.forEach(([x, y], i) => {
    const [u, v] = loop[(i + 1) % loop.length], w = x * v - u * y;
    a += w;
    cx += (x + u) * w;
    cy += (y + v) * w;
  });
  return [cx / (3 * a), cy / (3 * a)];
}

// The corners of a panel only: no repeated points, none in the middle of a
// side. A crease that ends on a side leaves such a point in one partition
// and not in another.
function corners(loop) {
  let ring = loop.map(([x, y]) => [fix(x), fix(y)]);
  for (let changed = true; changed && ring.length > 3;) {
    changed = false;
    for (let i = 0; i < ring.length; i++) {
      const p = ring[(i + ring.length - 1) % ring.length], q = ring[i], r = ring[(i + 1) % ring.length];
      const same = q[0] === p[0] && q[1] === p[1];
      const d1 = [q[0] - p[0], q[1] - p[1]], d2 = [r[0] - q[0], r[1] - q[1]];
      const cross = d1[0] * d2[1] - d1[1] * d2[0], dot = d1[0] * d2[0] + d1[1] * d2[1];
      // Points are within a millionth of a square, so allow that much.
      if (same || (Math.abs(cross) <= 2 * Math.hypot(...d1, ...d2) && dot > 0)) {
        ring.splice(i, 1);
        changed = true;
        break;
      }
    }
  }
  if (signedArea(ring) < 0) ring.reverse();
  const first = ring.reduce((best, p, i) => (p[0] < ring[best][0] || (p[0] === ring[best][0] && p[1] < ring[best][1]) ? i : best), 0);
  return [...ring.slice(first), ...ring.slice(0, first)];
}

// FNV-1a with a final mix, over a string.
function hash(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

export function arrangementCode(cells) {
  const key = cells.map((loop) => corners(loop).map((p) => p.join(',')).join(' ')).sort().join(';');
  let h = hash(key), code = '';
  for (let i = 0; i < CODE_LENGTH; i++) {
    code += CODE_LETTERS[h % CODE_LETTERS.length];
    h = Math.floor(h / CODE_LETTERS.length);
  }
  return code;
}

// Reading order: the row of squares holding the centroid, then left to right.
export function panelNumbers(cells) {
  const keys = cells.map((loop) => {
    const [x, y] = centroid(loop).map(fix);
    return [Math.floor(y / 1e6), x, y];
  });
  const order = cells.map((_, i) => i).sort((i, j) =>
    keys[i][0] - keys[j][0] || keys[i][1] - keys[j][1] || keys[i][2] - keys[j][2]);
  const numbers = [];
  order.forEach((cell, k) => { numbers[cell] = k + 1; });
  return numbers;
}

export const panelName = (code, number) => code + number;

// The name of each cell, in the order given: cells are the panels of the
// net in square units, as partitionCross returns them.
export function panelNaming(cells) {
  const code = arrangementCode(cells), numbers = panelNumbers(cells);
  return { code, numbers, names: numbers.map((n) => panelName(code, n)) };
}

const NAME = new RegExp(`^([${CODE_LETTERS}]{${CODE_LENGTH}})(\\d+)$`);
export const isPanelName = (text) => NAME.test(text);

// A panel as a person types it: KQX12, kqx12, P12, 12 or panel-12. The code
// is null when none was given.
export function parsePanelName(text) {
  const t = String(text).trim().toUpperCase();
  const full = t.match(NAME);
  if (full) return { code: full[1], number: Number(full[2]) };
  const bare = t.match(/^(?:P|PANEL-?)?(\d+)$/);
  return bare ? { code: null, number: Number(bare[1]) } : null;
}
