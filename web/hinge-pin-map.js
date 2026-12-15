import { norm, sub, turn } from './geometry/polygons.js';
import earcut from './vendor/earcut.js';

function view(points, top) {
  const left = Math.min(...points.map(([x]) => x));
  const right = Math.max(...points.map(([x]) => x));
  const low = Math.min(...points.map(([, y]) => y));
  const high = Math.max(...points.map(([, y]) => y));
  return {
    width: right - left, bottom: top + high - low,
    point: ([x, y]) => [5 + x - left, top + high - y],
  };
}

// A top view of the two STL files, using the actual axes and panel outlines.
// Number the seated pins and the loose pins in the same order, even when two
// pins happen to have the same length.
export function hingePinMap(placements, outlines, lang) {
  const ja = lang === 'ja';
  const panels = outlines.flat();
  const sheet = view(panels, 20);
  const loose = view(placements.flatMap((p) => [p.printStart, p.printEnd]), sheet.bottom + 13);
  const width = Math.max(110, sheet.width + 10, loose.width + 10);
  const tableY = loose.bottom + 12;
  const columns = Math.floor((width - 10) / 24);
  const height = tableY + 5 + 4 * Math.ceil(placements.length / columns);
  const parts = [];
  function label(x, y, value, size = 3) {
    parts.push(`<text x="${x}" y="${y}" font-size="${size}">${value}</text>`);
  }
  label(5, 7, ja ? 'ヒンジ軸の配置（上面・原寸）' : 'Hinge pin placement · top view, actual size', 4.2);
  label(5, 13, ja ? '同じ番号の折り線に、印刷した円筒ピンを取り付けます。' : 'Fit each printed straight pin to the joint with the same number.');
  for (const ring of outlines) {
    parts.push(`<polygon points="${ring.map((p) => sheet.point(p).join(',')).join(' ')}" fill="#f5eee4" stroke="#857b70" stroke-width=".25"/>`);
  }
  function pin(view, start, end, n) {
    const [x1, y1] = view.point(start), [x2, y2] = view.point(end);
    parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#34786c" stroke-width=".9"/>`);
    parts.push(`<text x="${(x1+x2)/2}" y="${(y1+y2)/2 + .8}" text-anchor="middle" font-size="2.4" stroke="white" stroke-width=".7" paint-order="stroke">${n}</text>`);
  }
  label(5, sheet.bottom + 8, ja ? '別刷りの円筒ピン' : 'Loose straight pins');
  placements.forEach(({ start, end, printStart, printEnd }, i) => {
    pin(sheet, start, end, i + 1);
    pin(loose, printStart, printEnd, i + 1);
  });
  label(5, tableY, ja ? '軸番号 ／ 長さ (mm)' : 'Pin number / length (mm)');
  placements.forEach(({ lengthMm }, i) => {
    label(5 + 24 * (i % columns), tableY + 5 + 4 * Math.floor(i / columns), `#${i + 1}  /  ${lengthMm.toFixed(1)}`, 2.7);
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}mm" height="${height}mm" viewBox="0 0 ${width} ${height}" font-family="sans-serif" fill="#252823"><rect width="100%" height="100%" fill="white"/>${parts.join('')}</svg>`;
}

// The snap pivots are part of the leaves. Keep the panel numbers in both
// views so a maker can transfer each loose leaf from the bed to the net.
function numberPosition(outline) {
  // The widest triangle's incircle leaves clear space around the number,
  // even when a deep flexure slot reaches near the middle of the panel.
  const ids = earcut(outline.flat());
  let bestRadius = -1, position;
  for (let i = 0; i < ids.length; i += 3) {
    const [a, b, c] = ids.slice(i, i + 3).map((id) => outline[id]);
    const ab = norm(sub(a, b)), bc = norm(sub(b, c)), ca = norm(sub(c, a));
    const perimeter = ab + bc + ca;
    const radius = Math.abs(turn(a, b, c)) / perimeter;
    if (radius > bestRadius) {
      bestRadius = radius;
      position = a.map((x, k) => (bc * x + ca * b[k] + ab * c[k]) / perimeter);
    }
  }
  return position;
}

export function snapConeMap({ panels, joints, latches = [] }, lang) {
  const ja = lang === 'ja';
  const bed = view(panels.flatMap((p) => p.printOutline), 21);
  const net = view(panels.flatMap((p) => p.outline), bed.bottom + 14);
  const width = Math.max(115, bed.width + 10, net.width + 10);
  const height = net.bottom + (latches.length ? 20 + 5 * latches.length : 5);
  const parts = [];
  function text(x, y, words, size) {
    parts.push(`<text x="${x}" y="${y}" font-size="${size}">${words}</text>`);
  }
  text(5, 7, ja ? '両端円錐ヒンジの組立図' : 'Double-cone hinge assembly', 4.2);
  text(5, 16, ja ? '印刷配置（上面）' : 'As printed · top view', 3.2);
  text(5, bed.bottom + 10, ja ? '組立配置（上面）　緑の線が回転軸です。' : 'Assembled net · green lines mark the pivot axes', 3.2);
  function panel(ring, chart, name, middle) {
    const points = ring.map(chart.point);
    parts.push(`<polygon points="${points.map((p) => p.join(',')).join(' ')}" fill="#f5eee4" stroke="#857b70" stroke-width=".25"/>`);
    parts.push(`<text x="${middle[0]}" y="${middle[1] + .8}" text-anchor="middle" font-size="${String(name).length > 3 ? 2.2 : 2.6}">${name}</text>`);
  }
  // Panels carry the names every kit gives them (see panel-names.js).
  panels.forEach(({ outline, printOutline, name }, i) => {
    const label = numberPosition(outline);
    const printLabel = numberPosition(printOutline);
    panel(printOutline, bed, name ?? i + 1, bed.point(printLabel));
    panel(outline, net, name ?? i + 1, net.point(label));
  });
  for (const { start, end } of joints) {
    const [x1, y1] = net.point(start), [x2, y2] = net.point(end);
    parts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#34786c" stroke-width=".65"/>`);
  }
  if (latches.length) {
    const numbers = new Map();
    function mark({ mouth, panel, role }) {
      const key = panel + '/' + mouth.map((v) => v.toFixed(4)).join(',');
      if (!numbers.has(key)) {
        const number = 'L' + (numbers.size + 1);
        numbers.set(key, number);
        const [x, y] = net.point(mouth);
        const socket = role === 'female';
        parts.push(`<circle cx="${x}" cy="${y}" r="2.15" fill="${socket ? 'white' : '#985723'}" stroke="#985723" stroke-width=".35"/>`);
        parts.push(`<text x="${x}" y="${y + .68}" text-anchor="middle" font-size="2" fill="${socket ? '#78421a' : 'white'}">${number}</text>`);
      }
      return numbers.get(key);
    }
    text(5, net.bottom + 7, ja ? '外周の一体留め具' : 'Integral perimeter latches', 3.8);
    text(5, net.bottom + 13, ja ? '完成形・辺の文字 ／ 突起（塗り丸）と切り欠き（白丸）' :
      'Shape and seam / tab (solid circle) and notch (open circle)', 3);
    latches.forEach(({ target, label, mounts }, i) => {
      const locations = mounts.map((m) => (ja ? 'パネル' : 'panel ') + m.panel +
        (ja ? ' の ' : ' at ') + mark(m));
      text(5, net.bottom + 18 + 5 * i, target + ' · ' + label + '　　' + locations.join(' ＋ '), 2.9);
    });
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}mm" height="${height}mm" viewBox="0 0 ${width} ${height}" font-family="sans-serif" fill="#252823"><rect width="100%" height="100%" fill="white"/>${parts.join('')}</svg>`;
}
