import { createNetPDF, createKitSTL } from './fabrication.js';
import { zipFiles } from './archive.js';
import { instructionsText } from './build-guide.js';

export async function buildKitParts(method, model, options, couponOnly = false, includeExtras = false) {
  const parts = {},
    files = {};
  const details = {
    pattern: model.id,
    patterns: options.targets?.map((p) => p.id) || [model.id],
    edgeMm: options.edgeMm,
    paper: options.paper,
    coupon: couponOnly,
    completeTargets: options.completeTargets,
    hingeSettings: options.hingeSettings,
  };
  if (method === 'tape') {
    parts['panels.stl'] = createKitSTL(model, options);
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
      const { panels, links, assemblySVG, ...counts } = createKit(model, geometryOptions);
      parts[panelName] = panels;
      if (links?.size > 84) parts['links-TPU.stl'] = links;
      if (includeExtras && assemblySVG) files[method + '-placement.svg'] = assemblySVG;
      Object.assign(details, counts);
    }
    if (couponOnly || includeExtras) {
      const sample = createSample(options);
      parts[sampleName] = sample.panels;
      if (sample.links) parts['sample-TPU.stl'] = sample.links;
    }
  }
  return { parts, files, details };
}

export async function makeKit(method, model, options, couponOnly = false, guideTargets = options.targets) {
  const as3MF = options.fileType === '3mf';
  const { parts, files, details } = await buildKitParts(method, model, options, couponOnly, !as3MF);
  if (as3MF) {
    const { create3MF } = await import('./three-mf.js');
    return create3MF(parts);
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
