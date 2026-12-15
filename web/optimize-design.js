import { ALL_PATTERNS, SHAPE_FAMILIES } from './geometry.js';
import { MIN_EDGE_MM, MAX_EDGE_MM } from './dimensions.js';
import { combinedNet, selectedNet } from './net.js';
import { createHingeKit, hingeKitFits, hingeSizeBounds } from './hinge-kit.js';

// The edge field accepts tenths of a millimeter. Integer ticks avoid
// floating-point drift, including at the last supported size.
const ticksPerMm = 10;
const firstTick = MIN_EDGE_MM * ticksPerMm, lastTick = MAX_EDGE_MM * ticksPerMm;
// The sprung-cheek planner can take seconds to rule out a size near its
// smallest, and its size bound is loose. Its scan steps through multiples of
// 5 mm and asks the planner for a shorter search; a layout that this search
// finds is the one the full search builds.
const strideFor = (hingeSettings) => {
  if (hingeSettings?.style === 'sprung') return 5 * ticksPerMm;
  if (hingeSettings?.style === 'rpin') return 1 * ticksPerMm;
  return 1;
};

// Ticks from start, on multiples of the stride, up to the first that passes.
function* scanTicks(start, stride, passes) {
  for (let tick = Math.ceil(start / stride) * stride; ; tick += stride) {
    const at = Math.min(tick, lastTick);
    if (yield* passes(at)) return at;
    if (at === lastTick) return null;
  }
}

function earliestHingeTick(minimum) {
  // Round toward feasibility at an exact tick. The real fit is checked below.
  return Math.max(firstTick, Math.ceil(minimum * ticksPerMm - 1e-7));
}

function tryHingeKit(net, options) {
  try {
    return createHingeKit(net, options);
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return null;
  }
}

// Sizes from the start up to the largest, each about 15% above the last,
// on multiples of the stride.
export function sizeLadder(start, stride = 1) {
  const ticks = [];
  for (let tick = start; ; tick = Math.ceil(tick * 1.15)) {
    const at = Math.min(lastTick, Math.ceil(tick / stride) * stride);
    if (!ticks.includes(at)) ticks.push(at);
    if (at === lastTick) return ticks;
  }
}

// The first tick from start, on the stride, at which fits(tick) holds.
// A plain scan can take hours: double-cone perimeter latches, for one, fit
// C0 + T1 + P1m + O0m only from 278.1 mm to about 295 mm, and each failed
// size below costs seconds.
// So first climb a ladder of sizes, each about 15% above the last: small
// builds are cheap, and the ladder reaches the largest size in some twenty
// steps. If no rung fits, report no size. This can miss a kit that fits
// only at a few sizes between the rungs, but such a kit is rare and fits
// only at sizes too large to use. Otherwise yield the rung that fitted, as
// a size known to work, and scan from the start up to it.
export function* searchTicks(start, stride, fits) {
  const first = Math.ceil(start / stride) * stride;
  if (first > lastTick) return null;
  const results = new Map(), ladder = sizeLadder(first, stride);
  let checked = 0, total = ladder.length;
  function* fitsAt(at) {
    if (!results.has(at)) {
      yield { phase: 'fit', checked: checked++, total, edgeMm: at / ticksPerMm };
      results.set(at, fits(at));
    }
    return results.get(at);
  }
  let bound = null;
  for (const at of ladder) {
    if (yield* fitsAt(at)) { bound = at; break; }
  }
  if (bound === null) return null;
  if (bound === first) return first;
  for (let at = first; at < bound; at += stride) if (!results.has(at)) total++;
  total -= ladder.length - checked;
  yield { phase: 'bound', checked, total, edgeMm: bound / ticksPerMm };
  return yield* scanTicks(first, stride, fitsAt);
}

export function* minimumHingeEdgeSearch({ patterns, selections, hingeSettings }) {
  if (!patterns.length) return null;
  const { net, selected, targets, completeTargets } = selectedNet(patterns, selections);
  const creases = selected ? net.creases.filter((c) => selected.has(c.id)) : net.creases;
  const { minimum } = hingeSizeBounds({ creases, targets: completeTargets }, hingeSettings);
  const start = earliestHingeTick(minimum);
  if (start > lastTick) return null;
  const tick = yield* searchTicks(start, strideFor(hingeSettings), (at) =>
    hingeKitFits(net, { edgeMm: at / ticksPerMm, selected, targets, completeTargets, hingeSettings, scan: true }));
  return tick === null ? null : tick / ticksPerMm;
}

export function optimizationSteps(request) {
  return request.design ? minimumHingeEdgeSearch(request.design) : hingeDesignSearch(request.families, request.hingeSettings);
}

export function* hingeDesignSearch(families, hingeSettings) {
  const requested = new Set(families);
  if (!requested.size) return null;
  if ([...requested].some((name) => !SHAPE_FAMILIES.includes(name))) throw new RangeError('Unknown shape family');
  let combinations = [[]];
  for (const family of SHAPE_FAMILIES.filter((name) => requested.has(name))) {
    const variants = ALL_PATTERNS.filter((p) => p.id.startsWith(family));
    combinations = combinations.flatMap((prefix) => variants.map((p) => [...prefix, p]));
  }

  const candidates = [];
  let excluded = 0;
  yield { phase: 'bounds', checked: 0, total: combinations.length };
  for (const [order, targets] of combinations.entries()) {
    const [base, ...extras] = targets;
    const model = combinedNet(base, new Set(base.creases.map((c) => c.id)), extras);
    const { minimum, panelCount, hingeCount } = hingeSizeBounds(model, hingeSettings);
    const start = earliestHingeTick(minimum);
    excluded += Math.min(start, lastTick + 1) - firstTick;
    if (start <= lastTick) candidates.push({ model, targets, start, panelCount, hingeCount, order });
    if ((order + 1) % 8 === 0 || order + 1 === combinations.length) {
      yield { phase: 'bounds', checked: order + 1, total: combinations.length };
    }
  }
  // At the same size, prefer fewer panels, then fewer hinges, then the
  // catalog order (original patterns before mirrors within each family).
  candidates.sort((a, b) => a.panelCount - b.panelCount || a.hingeCount - b.hingeCount || a.order - b.order);
  let checked = excluded;
  const total = combinations.length * (lastTick - firstTick + 1);
  if (!candidates.length) return null;
  const earliest = Math.min(...candidates.map((c) => c.start));
  const sprung = strideFor(hingeSettings) > 1;
  let found;
  const tick = yield* scanTicks(earliest, strideFor(hingeSettings), function* (at) {
    const edgeMm = at / ticksPerMm;
    for (const candidate of candidates) {
      if (at < candidate.start) continue;
      yield { phase: 'fit', checked, total, edgeMm };
      checked++;
      const { model, targets } = candidate;
      // A discrete placement search can fail at a larger size where an
      // earlier size worked. Only an actual production success ends the scan.
      const options = { edgeMm, completeTargets: targets, measureSize: true, hingeSettings };
      // A sprung-cheek kit is built once, at the size the scan settles on.
      const kit = sprung ? hingeKitFits(model, { ...options, scan: true }) : tryHingeKit(model, options);
      if (kit) {
        found = { model, targets, options, kit };
        return true;
      }
    }
    return false;
  });
  if (tick === null) return null;
  const { model, targets, options } = found;
  const { panelCount, hingeCount, sizeMm } = sprung ? createHingeKit(model, options) : found.kit;
  return { patterns: targets.map((p) => p.id), edgeMm: options.edgeMm, panelCount, hingeCount, sizeMm };
}

export function findBestHingeDesign(families, onProgress, hingeSettings) {
  const search = hingeDesignSearch(families, hingeSettings);
  let step = search.next();
  while (!step.done) {
    onProgress?.(step.value);
    step = search.next();
  }
  return step.value;
}
