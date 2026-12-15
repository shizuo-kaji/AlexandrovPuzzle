// A plate seen from above, front at the bottom, as an SVG string: the
// panels where they printed (to pick from, or dashed for comparison) and
// where a reprint puts them. Shared by the app and scripts/reprint.mjs.

const esc = (text) => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const f = (x) => Number(x.toFixed(2));
let maps = 0;
export const PALETTE = [[110, 150, 215], [232, 158, 88], [120, 190, 130], [210, 120, 150], [170, 140, 210], [220, 200, 100]];

// Area, perimeter and centroid of a convex hull: the centroid lies inside
// even a sliver, where the middle of its box may fall on a neighbour.
export function shapeOf(hull) {
  let a = 0, x = 0, y = 0, rim = 0;
  hull.forEach((p, i) => {
    const q = hull[(i + 1) % hull.length], c = p[0] * q[1] - q[0] * p[1];
    a += c / 2;
    x += (p[0] + q[0]) * c / 6;
    y += (p[1] + q[1]) * c / 6;
    rim += Math.hypot(q[0] - p[0], q[1] - p[1]);
  });
  return { area: Math.abs(a), rim, centre: a ? [x / a, y / a] : hull[0] };
}

// options:
//   bed: plate side in mm, or null to frame the parts alone;
//   keepOut: [[x0, y0], [x1, y1]] shaded as the wipe zone;
//   parts: [{ label, hull }] where they printed;
//   faint: [{ hull }] other objects of the file, drawn pale;
//   selected: set of labels picked (pick mode);
//   placed: [{ label, hull, from }] new places (comparison mode), `from`
//     being the hull where the part printed, or null if that is unknown;
//     parts (where they printed) are then drawn dashed;
//   extra: [{ hull }] alignment dots;
//   pick: true to make each part a focusable checkbox (data-part);
//   lang, title, legend, mm: a printable size in millimetres.
export function plateSVG({ bed = 256, keepOut = null, parts = [], faint = [], selected = new Set(), placed = null, extra = [],
  pick = false, lang = 'ja', title = '', legend = '', mm = false, partNames = {} }) {
  const ja = lang === 'ja';
  const all = [...parts, ...faint, ...(placed ?? []), ...extra].flatMap((p) => p.hull);
  let x0 = 0, y0 = 0, x1 = bed, y1 = bed;
  if (!bed) {
    x0 = Math.min(...all.map((p) => p[0])) - 8;
    x1 = Math.max(...all.map((p) => p[0])) + 8;
    y0 = Math.min(...all.map((p) => p[1])) - 8;
    y1 = Math.max(...all.map((p) => p[1])) + 8;
  }
  const s = mm ? 0.8 : 1, pad = mm ? 12 : 4, top = title || legend ? 16 : 0, foot = 7;
  const w = (x1 - x0) * s + 2 * pad, h = (y1 - y0) * s + 2 * pad + top + foot;
  const flip = ([x, y]) => [pad + (x - x0) * s, pad + top + (y1 - y) * s];
  const points = (hull) => hull.map(flip).map((p) => p.map(f).join(',')).join(' ');
  // Letters about a third of the part's width, 1.6 to 5 (mm on paper).
  const size = (hull) => {
    const { area, rim } = shapeOf(hull);
    return Math.max(1.6, Math.min(mm ? 5 : 7, 0.6 * s * 2 * area / rim)) * (mm ? 1 : 1.25);
  };
  const label = (hull, text, style = '') => {
    const c = flip(shapeOf(hull).centre), k = size(hull);
    return `<text x="${f(c[0])}" y="${f(c[1] + k * 0.36)}" font-size="${f(k)}" text-anchor="middle" ${style}>${esc(text)}</text>`;
  };
  const tip = 'tip-' + ++maps;
  const svg = [`<svg xmlns="http://www.w3.org/2000/svg" ${mm ? `width="${f(w)}mm" height="${f(h)}mm" ` : ''}viewBox="0 0 ${f(w)} ${f(h)}" font-family="sans-serif" fill="#242b29" class="plate-map">`,
    `<defs><marker id="${tip}" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#777"/></marker></defs>`];
  if (mm) svg.push('<rect width="100%" height="100%" fill="white"/>');
  if (title) svg.push(`<text x="${pad}" y="${pad + 2}" font-size="4.2" font-weight="bold">${esc(title)}</text>`);
  if (legend) svg.push(`<text x="${pad}" y="${pad + 8}" font-size="3">${esc(legend)}</text>`);
  if (bed) {
    svg.push(`<rect x="${pad}" y="${pad + top}" width="${f(bed * s)}" height="${f(bed * s)}" rx="${mm ? 0 : 3}" fill="#f2f1ec" stroke="#8a877f" stroke-width="0.4"/>`);
    if (keepOut) {
      const [a, b] = [flip([keepOut[0][0], keepOut[1][1]]), flip([keepOut[1][0], keepOut[0][1]])];
      svg.push(`<rect x="${f(a[0])}" y="${f(a[1])}" width="${f(b[0] - a[0])}" height="${f(b[1] - a[1])}" fill="#e3d9d0"/>`);
      svg.push(`<text x="${f((a[0] + b[0]) / 2)}" y="${f(b[1] - 3)}" font-size="${mm ? 2.6 : 4.5}" text-anchor="middle" fill="#8a6d55">${ja ? 'ノズル拭き取り域' : 'nozzle wipe zone'}</text>`);
    }
  }
  svg.push(`<text x="${f(pad + (x1 - x0) * s / 2)}" y="${f(h - 2)}" font-size="${mm ? 3 : 5}" text-anchor="middle" fill="#68655f">${ja ? '手前' : 'front'}</text>`);
  for (const { hull } of faint) svg.push(`<polygon points="${points(hull)}" fill="#dcd8cd" stroke="#b9b4a8" stroke-width="0.3"/>`);
  if (!placed) {
    for (const part of parts) {
      const on = selected.has(part.label);
      const fill = on ? 'fill="#b74326" fill-opacity="0.55" stroke="#8c2f17"' : 'fill="#ffffff" stroke="#6b675f"';
      const shape = `<polygon points="${points(part.hull)}" ${fill} stroke-width="${on ? 0.9 : 0.45}"/>` +
        label(part.hull, part.label, `font-weight="bold"${on ? ' fill="#ffffff"' : ''}`);
      svg.push(pick
        ? `<g class="plate-part" data-part="${esc(part.label)}" role="checkbox" tabindex="0" aria-checked="${on}" aria-label="${esc(partNames[part.label] ?? part.label)}">${shape}</g>`
        : shape);
    }
  } else {
    for (const part of parts) {
      svg.push(`<polygon points="${points(part.hull)}" fill="none" stroke="#b5523b" stroke-width="${mm ? 0.4 : 0.6}" stroke-dasharray="${mm ? '1.6 1.2' : '3 2'}"/>`);
      svg.push(label(part.hull, part.label, 'fill="#b5523b"'));
    }
    placed.forEach((part, i) => {
      svg.push(`<polygon points="${points(part.hull)}" fill="rgb(${PALETTE[i % PALETTE.length]})" fill-opacity="0.55" stroke="#45443c" stroke-width="0.45"/>`);
      if (part.from) {
        const c = flip(shapeOf(part.hull).centre), was = flip(shapeOf(part.from).centre);
        svg.push(`<line x1="${f(was[0])}" y1="${f(was[1])}" x2="${f(c[0])}" y2="${f(c[1])}" stroke="#777" stroke-width="${mm ? 0.35 : 0.6}" marker-end="url(#${tip})"/>`);
      }
      svg.push(label(part.hull, part.label, 'font-weight="bold"'));
    });
  }
  for (const { hull } of extra) svg.push(`<polygon points="${points(hull)}" fill="#242b29"/>`);
  svg.push('</svg>');
  return svg.join('\n');
}
