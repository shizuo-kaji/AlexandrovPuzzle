import { ALL_PATTERNS, SHAPE_FAMILIES } from './geometry.js';
import { MIN_EDGE_MM, MAX_EDGE_MM } from './dimensions.js';
import { combinedNet, selectedNet } from './net.js';
import { createHingeKit, hingeSizeBounds } from './hinge-kit.js';

// The edge field accepts tenths of a millimeter. Integer ticks avoid
// floating-point drift, including at the last supported size.
const ticksPerMm = 10;
const firstTick = MIN_EDGE_MM * ticksPerMm, lastTick = MAX_EDGE_MM * ticksPerMm;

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

export function* minimumHingeEdgeSearch({ patterns, selections, hingeSettings }) {
  if (!patterns.length) return null;
  const { net, selected, targets, completeTargets } = selectedNet(patterns, selections);
  const creases = selected ? net.creases.filter((c) => selected.has(c.id)) : net.creases;
  const { minimum } = hingeSizeBounds({ creases }, hingeSettings);
  const start = earliestHingeTick(minimum);
  for (let tick = start; tick <= lastTick; tick++) {
    const edgeMm = tick / ticksPerMm;
    yield { phase: 'fit', checked: tick - start, total: lastTick - start + 1, edgeMm };
    if (tryHingeKit(net, { edgeMm, selected, targets, completeTargets, hingeSettings })) return edgeMm;
  }
  return null;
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
  const earliest = Math.min(...candidates.map((c) => c.start));
  for (let tick = earliest; tick <= lastTick; tick++) {
    const edgeMm = tick / ticksPerMm;
    for (const candidate of candidates) {
      if (tick < candidate.start) continue;
      yield { phase: 'fit', checked, total, edgeMm };
      checked++;
      const { model, targets } = candidate;
      // A discrete placement search can fail at a larger size where an
      // earlier size worked. Only an actual production success ends the scan.
      const kit = tryHingeKit(model, { edgeMm, completeTargets: targets, measureSize: true, hingeSettings });
      if (kit) {
        const { panelCount, hingeCount, sizeMm } = kit;
        return { patterns: targets.map((p) => p.id), edgeMm, panelCount, hingeCount, sizeMm };
      }
    }
  }
  return null;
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
