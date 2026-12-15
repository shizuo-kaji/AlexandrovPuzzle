// Generalized 45-degree cone hinge + exterior R-pin kit as a Web App hinge
// style: works for any non-Q pattern combination or partial crease selection.
// Supports selectable 1-plate vs 2-plate centered layouts, standard vs compact
// cone hinge profile, and optional 0.20 mm corner mouse-ears.
import { binarySTL } from './fabrication.js';
import { partitionCross } from './geometry.js';
import { simplified } from './fabrication.js';
import { dot, next, norm, sub, unit } from './geometry/polygons.js';
import { measurePrintGroups } from './print-bed.js';
import { normalizeHingeSettings } from './hinge-settings.js';
import {
  createHalfSheetKit, foldedHalfSheetAssembly, halfSheetPlacementSVG, planRPinKit,
} from './halfsheet-kit.js';
import { createRPinCoupon, rpinJointOptions } from './rpin-hinge.js';

const across = (a, b) => a[0] * b[1] - a[1] * b[0];
const foldedFlat = (target) => target.creases?.some((c) => Math.abs(c.angle) > Math.PI - 1e-6);

function rpinOptions(options = {}) {
  const hs = options.hingeSettings?.style === 'rpin'
    ? normalizeHingeSettings(options.hingeSettings)
    : normalizeHingeSettings({ style: 'rpin', ...options.hingeSettings });
  return {
    plateLayout: hs.plateLayout,
    coneProfile: hs.coneProfile,
    mouseEars: hs.mouseEars === 'on',
  };
}

// Lower bound on square edge from the shortest internal shared crease and perimeter seams.
export function rpinSizeBounds(model, settings) {
  const creases = model?.creases ?? [];
  const targets = model?.targets ?? (model?.panels ? [model] : []);
  if (!creases.length || targets.some(foldedFlat)) {
    return { minimum: Infinity, panelCount: 0, hingeCount: 0 };
  }
  const L = rpinJointOptions(settings?.coneProfile);
  const cells = partitionCross(creases).map(simplified);
  const minConeSpan = (L.coneA2[1] - L.coneA1[0]) + 1.2;
  let sharedCount = 0;
  let minimum = targets.length > 0 ? 17 : 0;
  for (let i = 0; i < cells.length; i++) {
    for (let j = i + 1; j < cells.length; j++) {
      const P = cells[i], Q = cells[j];
      P.forEach((p, ki) => {
        const q = next(P, ki), u = unit(sub(q, p)), len = norm(sub(q, p));
        Q.forEach((r, kj) => {
          const s = next(Q, kj);
          if (Math.abs(across(sub(r, p), u)) > 1e-5 || Math.abs(across(sub(s, p), u)) > 1e-5) return;
          const lo = Math.max(0, Math.min(dot(sub(r, p), u), dot(sub(s, p), u)));
          const hi = Math.min(len, Math.max(dot(sub(r, p), u), dot(sub(s, p), u)));
          if (hi - lo > 1e-4) {
            sharedCount++;
            minimum = Math.max(minimum, minConeSpan / (hi - lo));
          }
        });
      });
    }
  }
  return { minimum, panelCount: cells.length, hingeCount: sharedCount };
}

export function rpinKitFits(model, options = {}) {
  const { plateLayout, coneProfile, mouseEars } = rpinOptions(options);
  try {
    planRPinKit({
      model,
      selected: options.selected,
      completeTargets: options.completeTargets,
      edgeMm: options.edgeMm ?? 66,
      splitWaist: options.splitWaist,
      plateLayout,
      coneProfile,
      mouseEars,
      scan: options.scan,
    });
    return true;
  } catch (error) {
    if (error instanceof RangeError) return false;
    throw error;
  }
}

const kitCache = new Map();
function cachedKit(model, options, completeTargets) {
  const { plateLayout, coneProfile, mouseEars } = rpinOptions(options);
  const ids = options.selected && new Set(options.selected);
  const creases = ids ? model.creases.filter((c) => ids.has(c.id)) : model.creases;
  const edgeMm = options.edgeMm ?? 66;
  const targetIds = completeTargets.map((t) => t.id).sort().join(',');
  const creaseKey = creases
    .map((c) => [...c.a, ...c.b].map((n) => Math.round(n * 1e6)).join(','))
    .sort()
    .join(';');
  const key = `${edgeMm.toFixed(2)}|${plateLayout}|${coneProfile}|${mouseEars}|${targetIds}|${options.splitWaist ?? ''}|${creaseKey}`;
  if (!kitCache.has(key)) {
    if (kitCache.size >= 4) kitCache.delete(kitCache.keys().next().value);
    kitCache.set(key, createHalfSheetKit({
      model,
      selected: options.selected,
      completeTargets,
      edgeMm,
      splitWaist: options.splitWaist,
      plateLayout,
      coneProfile,
      mouseEars,
    }));
  }
  return kitCache.get(key);
}

const shiftTrisX = (tris, dx) => dx === 0 ? tris : tris.map((t) => t.map(([x, y, z]) => [x + dx, y, z]));
const xSpanOf = (trisList) => {
  let lo = Infinity, hi = -Infinity;
  for (const tris of trisList) for (const t of tris) for (const [x] of t) {
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return [lo, hi];
};

export function createRPinHingeKit(model, options = {}, foldedTarget) {
  const edgeMm = options.edgeMm ?? 66;
  const completeTargets = options.completeTargets ?? model.targets ?? (foldedTarget ? [foldedTarget] : (model.panels ? [model] : []));
  const kit = cachedKit(model, { ...options, edgeMm }, completeTargets);

  let faces, names, plateExports;
  if (foldedTarget) {
    const assembly = foldedHalfSheetAssembly(kit, foldedTarget.id);
    const byPanel = new Map(assembly.panelTris.map(({ panel, tris }) => [panel, tris]));
    const waistPins = assembly.waistPinMeshes?.length
      ? assembly.waistPinMeshes
      : (assembly.waistPinTris.length ? [{ name: 'waist-pin-1', tris: assembly.waistPinTris }] : []);
    faces = [
      ...kit.panels.map((p) => byPanel.get(p)),
      ...waistPins.map((w) => w.tris),
      ...assembly.rPinMeshes.map((r) => r.tris),
    ];
    names = [
      ...kit.panels.map((p) => p.name),
      ...waistPins.map((w) => w.name),
      ...assembly.rPinMeshes.map((_, i) => `r-pin-${i + 1}`),
    ];
  } else if (kit.plates.length > 1) {
    plateExports = kit.plates.map((pl) => {
      const pFaces = [
        ...pl.panels.map((p) => p.placed),
        ...pl.waistPins.map((w) => w.tris),
        ...pl.rPins.map((r) => r.tris),
      ];
      const pNames = [
        ...pl.panels.map((p) => p.name),
        ...pl.waistPins.map((w) => w.name),
        ...pl.rPins.map((r) => r.name),
      ];
      return {
        name: `plate-${pl.index + 1}`,
        panels: binarySTL(pFaces.flat(), `${kit.code} plate-${pl.index + 1}`),
        triangleCounts: pFaces.map((f) => f.length),
        panelNames: pNames,
      };
    });

    // Combine plates side-by-side (+X) for the 3D print preview viewport
    faces = [];
    names = [];
    let cursorX = 0;
    for (const pl of kit.plates) {
      const pFaces = [
        ...pl.panels.map((p) => p.placed),
        ...pl.waistPins.map((w) => w.tris),
        ...pl.rPins.map((r) => r.tris),
      ];
      const pNames = [
        ...pl.panels.map((p) => p.name),
        ...pl.waistPins.map((w) => w.name),
        ...pl.rPins.map((r) => r.name),
      ];
      const [loX, hiX] = xSpanOf(pFaces);
      const shiftX = faces.length ? cursorX - loX : 0;
      for (const f of pFaces) faces.push(shiftTrisX(f, shiftX));
      names.push(...pNames);
      cursorX = hiX + shiftX + 24;
    }
  } else {
    faces = [
      ...kit.panels.map((p) => p.placed),
      ...kit.waistPins.map((w) => w.tris),
      ...kit.rPins.map((r) => r.tris),
    ];
    names = [
      ...kit.panels.map((p) => p.name),
      ...kit.waistPins.map((w) => w.name),
      ...kit.rPins.map((r) => r.name),
    ];
  }

  const result = {
    panels: binarySTL(faces.flat(), `${kit.code} cone-hinge snap kit`),
    triangleCounts: faces.map((f) => f.length),
    panelNames: names,
    panelCode: kit.code,
    panelCount: kit.panels.length,
    hingeCount: kit.placedCones.length + (kit.waistJoints?.length ?? (kit.waistJoint ? 1 : 0)),
    plateCount: kit.plates.length,
    plateLayout: kit.plateLayout,
    coneProfile: kit.coneProfile,
    mouseEars: kit.mouseEars,
  };
  if (plateExports) result.plateExports = plateExports;
  if (kit.seamStations.length > 0) {
    result.seamJointCount = kit.seamStations.length / 2;
    result.seamPairsByTarget = kit.seamPairsByTarget.map(({ target, pairs }) => ({
      target: target.id,
      pairs: [...pairs].sort((a, b) => a.label.localeCompare(b.label)).map((p) => `${p.label} (${p.oddEdge}-${p.evenEdge})`),
    }));
  }
  if (kit.waistJoints?.length || kit.waistJoint) {
    const wj = kit.waistJoint ?? kit.waistJoints[0];
    result.waistPinCount = kit.waistPins.length;
    result.waistPair = `${wj.A.panel.name}-${wj.B.panel.name}`;
  }
  if (!foldedTarget) result.assemblySVG = halfSheetPlacementSVG(kit, options.lang === 'en' ? 'en' : 'ja');
  if (options.measureSize) {
    const { width, depth, height } = measurePrintGroups([faces.flat(2).map((p) => p.map(Math.fround))], true);
    result.sizeMm = [width, depth, height];
  }
  return result;
}

// Three panels on a 45-degree cone hinge, built-in waist snap, and perimeter
// snap seam, plus two small pairs comparing cone friction. Zero loose pins.
export function createRPinHingeCoupon(options = {}) {
  const { coneProfile, mouseEars } = rpinOptions(options);
  const parts = createRPinCoupon({ coneProfile, mouseEars });
  return {
    panels: binarySTL(parts.flatMap((p) => p.tris), '45-degree cone + snap sample'),
    triangleCounts: parts.map((p) => p.tris.length),
    panelNames: parts.map((p) => p.name),
    panelCount: 3,
  };
}
