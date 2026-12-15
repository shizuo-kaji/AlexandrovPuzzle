import { createNetPDF, createKitSTL } from './fabrication.js';
import { zipFiles } from './archive.js';
import { instructionsText } from './build-guide.js';
import { hingePinMap, snapConeMap } from './hinge-pin-map.js';

function hingePlacement({ pinPlacements, panelOutlines, snapLayout }, lang) {
  if (snapLayout && (snapLayout.joints.length || snapLayout.latches?.length)) return snapConeMap(snapLayout, lang);
  if (pinPlacements?.length) return hingePinMap(pinPlacements, panelOutlines, lang);
}

// panelCounts: the triangles of each panel, for parts the builder packed on
// the bed itself. panelSplits: the triangles and name of each panel, for
// every part whose panels the builder can tell apart.
export async function buildKitParts(method, model, options, couponOnly = false, includeExtras = false) {
  const parts = {},
    files = {}, panelCounts = {}, panelSplits = {};
  const details = {
    pattern: model.id,
    patterns: options.targets?.map((p) => p.id) || [model.id],
    edgeMm: options.edgeMm,
    paper: options.paper,
    coupon: couponOnly,
    completeTargets: options.completeTargets,
    hingeSettings: options.hingeSettings,
  };
  let plateExports;
  if (method === 'tape') {
    const kit = createKitSTL(model, options, undefined, true);
    parts['panels.stl'] = kit.panels;
    panelSplits['panels.stl'] = { counts: kit.splitCounts, names: kit.panelNames };
    details.panelCode = kit.panelCode;
  } else {
    let createKit, createSample, panelName, sampleName;
    let geometryOptions = options;
    if (method === 'magnet') {
      ({ createMagnetKit: createKit, createMagnetCoupon: createSample } = await import('./magnet-kit.js'));
      panelName = 'panels-magnet.stl';
      sampleName = 'sample-magnet.stl';
      geometryOptions = { ...options, targets: options.completeTargets };
    } else if (method === 'hinge') {
      ({ createHingeKit: createKit, createHingeCoupon: createSample } = await import('./hinge-kit.js'));
      panelName = 'panels-hinged.stl';
      sampleName = 'sample-hinge.stl';
    } else {
      ({ createSnapKit: createKit, createSnapCoupon: createSample } = await import('./snap-kit.js'));
      panelName = 'panels-rigid.stl';
      sampleName = 'sample-rigid.stl';
      geometryOptions = { ...options, seamPatterns: options.completeTargets };
    }
    if (!couponOnly) {
      const { panels, pins, links, assemblySVG, pinPlacements, panelOutlines, snapLayout, triangleCounts, splitCounts, panelNames, plateExports: multiPlates, ...counts } = createKit(model, geometryOptions);
      plateExports = multiPlates;
      parts[panelName] = panels;
      if (snapLayout) details.seamLatches = snapLayout.latches;
      // Counts of panels the builder packed itself; splitCounts are those
      // of panels left where the net puts them.
      const packed = snapLayout?.panels.map((panel) => panel.triangleCount) ?? triangleCounts;
      if (packed) panelCounts[panelName] = packed;
      const split = packed ?? splitCounts;
      if (split && panelNames) panelSplits[panelName] = { counts: split, names: panelNames };
      if (pins) parts['pins.stl'] = pins;
      if (links?.size > 84) parts['links-TPU.stl'] = links;
      if (includeExtras) {
        const map = assemblySVG ?? hingePlacement({ pinPlacements, panelOutlines, snapLayout }, options.lang);
        if (map) files[method + '-placement.svg'] = map;
      }
      Object.assign(details, counts);
    }
    if (couponOnly || includeExtras) {
      const sample = createSample(options);
      parts[sampleName] = sample.panels;
      const sampleTriangles = sample.snapLayout?.panels.map((panel) => panel.triangleCount) ?? sample.triangleCounts;
      if (sampleTriangles) panelCounts[sampleName] = sampleTriangles;
      if (sampleTriangles && sample.panelNames) panelSplits[sampleName] = { counts: sampleTriangles, names: sample.panelNames };
      if (sample.pins) parts['sample-pins.stl'] = sample.pins;
      if (includeExtras) {
        const map = hingePlacement(sample, options.lang);
        if (map) files['sample-hinge-placement.svg'] = map;
      }
      if (sample.links) parts['sample-TPU.stl'] = sample.links;
    }
  }
  return { parts, files, details, panelCounts, panelSplits, plateExports };
}

export async function makeKit(method, model, options, couponOnly = false, guideTargets = options.targets) {
  const as3MF = options.fileType === '3mf';
  const { parts, files, details, panelCounts, panelSplits, plateExports } = await buildKitParts(method, model, options, couponOnly, !as3MF);
  if (plateExports?.length > 1) {
    const { create3MF } = await import('./three-mf.js');
    const plate3MFs = {};
    for (const pl of plateExports) {
      const stlName = `${pl.name}.stl`;
      plate3MFs[`${pl.name}.3mf`] = await create3MF(
        { [stlName]: pl.panels },
        { [stlName]: pl.triangleCounts },
        { [stlName]: { counts: pl.triangleCounts, names: pl.panelNames } },
      );
    }
    if (as3MF) return zipFiles(plate3MFs);
    delete parts['panels-hinged.stl'];
    for (const pl of plateExports) files[`${pl.name}.stl`] = pl.panels;
    Object.assign(files, plate3MFs);
  }
  if (as3MF) {
    const { create3MF } = await import('./three-mf.js');
    return create3MF(parts, panelCounts, panelSplits);
  }
  if (panelCounts['sample-hinge.stl']) {
    const { create3MF } = await import('./three-mf.js');
    files['sample-hinge.3mf'] = await create3MF({ 'sample-hinge.stl': parts['sample-hinge.stl'] }, panelCounts, panelSplits);
  }
  Object.assign(files, parts);
  if (guideTargets) {
    details.patterns = guideTargets.map((target) => target.id);
    details.completeTargets = guideTargets.filter((target) => options.completeTargets?.includes(target));
  }
  if (!couponOnly) files['template.pdf'] = createNetPDF(model, { ...options, targets: guideTargets });
  details.files = Object.keys(files);
  for (const lang of ['ja', 'en']) {
    const instructions = instructionsText(method, lang, details);
    files['BUILD-' + lang + '.txt'] = instructions;
  }
  return zipFiles(files);
}
