import { getPattern } from './geometry.js';
import { selectedNet } from './net.js';
import { createNetPDF, createSolidSTL } from './fabrication.js';

export function resolvePrintDesign(request) {
  const { format, edgeMm, lang, paper, selections } = request;
  const model = getPattern(request.target);
  // Changing a kit's assembly target must reuse its panel cuts and hardware locations.
  const { net, extras, selected, targets, completeTargets } = selectedNet(request.patterns, selections,
    format === 'kit' ? undefined : model);
  const options = {
    edgeMm,
    lang,
    paper,
    fileType: request.fileType,
    selected, targets,
    selections,
    completeTargets,
    hingeSettings: request.hingeSettings,
  };
  return { model, net, extras, options };
}

export function buildSolidPart({ model, extras, options }) {
  if (!options.completeTargets.includes(model)) throw new Error('Incomplete target');
  return createSolidSTL(model, { edgeMm: options.edgeMm, extraCreases: extras.flatMap((p) => p.creases) });
}

export function kitFileLabel(method, style) {
  if (method !== 'hinge' || !style || style === 'standard') return method;
  if (style === 'cone') return 'hinge-snap-cone-single-latch';
  return 'hinge-' + style;
}

export async function exportDesign(request) {
  const { format, method, edgeMm, couponOnly } = request;
  const design = resolvePrintDesign(request);
  const { net, options, model } = design;
  let blob;
  if (format === 'pdf') blob = createNetPDF(net, options);
  else if (format === 'solid') {
    blob = buildSolidPart(design);
    if (request.fileType === '3mf') {
      const { create3MF } = await import('./three-mf.js');
      blob = await create3MF({ [model.id + '-solid.stl']: blob });
    }
  } else {
    const { makeKit } = await import('./kits.js');
    // Present the paper guides in the user's selection order.
    const guideTargets = options.targets && request.patterns.map(getPattern);
    blob = await makeKit(method, net, options, couponOnly, guideTargets);
  }
  const extension = {
    'application/pdf': 'pdf',
    'application/zip': 'zip',
    'model/stl': 'stl',
    'model/3mf': '3mf',
  }[blob.type];
  const kitName = kitFileLabel(method, options.hingeSettings?.style);
  const label = couponOnly
    ? 'sample-' + kitName
    : net.id + '-' + (format === 'kit' ? kitName : format) + '-' + edgeMm + 'mm';
  return { blob, filename: 'AlexandrovPuzzle-' + label + '.' + extension };
}
