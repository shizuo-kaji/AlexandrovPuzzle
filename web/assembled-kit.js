import { createPanelFolder } from './folded-print.js';
import { createKitSTL } from './fabrication.js';

export async function buildAssembledKitParts(method, { model, net, options }) {
  if (!options.completeTargets.includes(model)) throw new Error('Incomplete target');
  if (method === 'hinge') {
    const { createHingeKit } = await import('./hinge-kit.js');
    const { panels, pins } = createHingeKit(net, options, model);
    return { 'panels-hinged.stl': panels, ...(pins && { 'pins.stl': pins }) };
  }
  if (method === 'tape') {
    // The smooth bed face on the tape kit is its exterior. The chamfered
    // inside surfaces meet at the target plane on a doubly covered sheet.
    const foldPanel = createPanelFolder(model, options.edgeMm ?? 40, 1.2);
    return { 'panels.stl': createKitSTL(net, options, foldPanel) };
  }
  // Sockets and studs face outwards on the assembled sheet.
  const foldPanel = createPanelFolder(model, options.edgeMm ?? 40, 0, -1);
  if (method === 'magnet') {
    const { assembledMagnetPanels } = await import('./magnet-kit.js');
    return { 'panels-magnet.stl': assembledMagnetPanels(net, { ...options, targets: options.completeTargets }, foldPanel) };
  }
  if (method === 'snap') {
    const { assembledSnapParts } = await import('./snap-kit.js');
    return assembledSnapParts(net, { ...options, seamPatterns: options.completeTargets }, foldPanel, model.id);
  }
  throw new RangeError('Unknown assembly method: ' + method);
}
