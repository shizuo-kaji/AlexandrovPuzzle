// The reprint dialog: pick the panels that failed on a map of the plate as
// the slicer laid out this kit's 3MF, see where a fresh plate puts them,
// and download that plate.
import { createPrintPreview } from './print-preview.js';
import { createPlaced3MF } from './three-mf.js';
import { zipFiles } from './archive.js';
import { PRINTERS, ROOM, alignmentDots, hullOf, panelsOf, placeReprints, placedParts, slicerShift } from './reprint-plan.js';
import { plateSVG } from './reprint-map.js';

const storageKey = 'alexandrov-reprint';
function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) ?? '{}');
    return {
      printer: PRINTERS[saved.printer] ? saved.printer : 'p2s',
      bed: Number.isFinite(saved.bed) ? saved.bed : 256,
      avoid: saved.avoid !== false,
    };
  } catch {
    return { printer: 'p2s', bed: 256, avoid: true };
  }
}
function saveSettings(settings) {
  try {
    localStorage.setItem(storageKey, JSON.stringify(settings));
  } catch {
    /* Storage is optional. */
  }
}
const byNumber = (a, b) => a.localeCompare(b, 'en', { numeric: true });
const list = (labels, lang) => [...labels].sort(byNumber).join(lang === 'ja' ? '、' : ', ');

// options: dialog and content elements; request (a kit fabrication
// request); t, icon and dialogHead from the app; summary of the design and
// the base of the file name.
export async function openReprint({ dialog, content, request, lang, t, icon, dialogHead, summary, fileBase }) {
  const controller = new AbortController();
  dialog.addEventListener('close', () => controller.abort(), { once: true });
  content.innerHTML = dialogHead('reprint-title', t('reprintTitle')) +
    `<div class="subhead">${summary}</div><p class="hint" role="status">${t('reprintLoading')}</p>`;
  dialog.showModal();
  let mesh;
  try {
    mesh = await createPrintPreview({ ...request, assembled: false }, controller.signal);
  } catch {
    mesh = undefined;
  }
  if (controller.signal.aborted) return;
  if (!mesh) {
    content.querySelector('[role=status]').textContent = t('reprintError');
    return;
  }
  // The objects of the kit's 3MF, at the coordinates it was written with.
  const objects = mesh.groups.map(({ name, positions, triangles }) => {
    const vertices = [];
    for (let i = 0; i < positions.length; i += 3) vertices.push([positions[i], positions[i + 1], positions[i + 2]]);
    return { name, vertices, triangles };
  });
  const panels = panelsOf(objects), taken = new Set(panels.map((p) => p.name));
  const rest = objects.filter((o) => !taken.has(o.name) && !/^panels(-|$)/.test(o.name));
  if (!panels.length) {
    content.querySelector('[role=status]').textContent = t('reprintNoPanels');
    return;
  }
  const settings = loadSettings();
  const selected = new Set();
  let plates = [], plate, shift;

  // The plate the kit printed on, as the slicer lays it out.
  function setPlate() {
    const printer = PRINTERS[settings.printer];
    const bed = settings.printer === 'custom' ? settings.bed : printer.bed;
    shift = slicerShift(objects.map((o) => o.vertices), bed);
    const onPlate = (vertices) => hullOf(vertices.map(([x, y]) => [x + shift.dx, y + shift.dy]));
    plate = {
      bed, keepOut: printer.keepOut ?? null,
      parts: panels.map((p) => ({ ...p, hull: onPlate(p.vertices) })),
      faint: rest.map((o) => ({ hull: onPlate(o.vertices) })),
    };
  }

  content.innerHTML = dialogHead('reprint-title', t('reprintTitle')) +
    `<div class="subhead">${summary}</div><p class="hint">${t('reprintCheck')}</p>` +
    '<div class="reprint-grid"><section class="reprint-step">' +
    `<h3>${t('reprintStep1')}</h3><p class="hint" id="reprint-pick-hint"></p>` +
    `<div class="reprint-map" id="reprint-pick" role="group" aria-label="${t('reprintStep1')}"></div>` +
    `<div class="reprint-picked"><span id="reprint-picked" role="status"></span><button class="text-btn" id="reprint-clear">${t('reprintClear')}</button></div>` +
    '</section><section class="reprint-step">' +
    `<h3>${t('reprintStep2')}</h3><p class="hint" id="reprint-legend"></p>` +
    '<div class="reprint-map" id="reprint-result"></div><p class="hint" id="reprint-summary" role="status"></p>' +
    '</section></div><div class="form-unit">' +
    `<div class="field-row"><label for="reprint-printer">${t('reprintPrinter')}</label><select id="reprint-printer">` +
    Object.keys(PRINTERS).map((key) => `<option value="${key}"${key === settings.printer ? ' selected' : ''}>${t('reprintPrinter_' + key)}</option>`).join('') +
    '</select></div>' +
    `<div class="field-row" id="reprint-bed-row"><label for="reprint-bed">${t('reprintBed')}</label>` +
    `<div><input type="number" id="reprint-bed" min="100" max="500" step="1" required value="${settings.bed}"><span class="unit">mm</span></div></div>` +
    `<label class="reprint-check"><input type="checkbox" id="reprint-avoid"${settings.avoid ? ' checked' : ''}> <span>${t('reprintAvoid')}</span></label>` +
    '</div><p id="reprint-error" class="hint error" role="alert"></p><p id="reprint-done" class="hint" role="status"></p>' +
    `<div class="bottom-action"><button class="btn primary" id="reprint-download" disabled>${icon('download')}<span></span></button></div>`;
  const $ = (id) => content.querySelector('#' + id);
  const names = Object.fromEntries(panels.map((p) => [p.label, t('reprintPanel').replace('{label}', p.label)]));

  function drawPick(focus) {
    $('reprint-pick-hint').textContent = t(shift.fits ? 'reprintPickHint' : 'reprintPickTooBig');
    $('reprint-pick').innerHTML = plateSVG({ bed: shift.fits ? plate.bed : null, keepOut: shift.fits ? plate.keepOut : null,
      parts: plate.parts, faint: plate.faint, selected, pick: true, lang, partNames: names });
    const chosen = panels.filter((p) => selected.has(p.label)).map((p) => p.label);
    $('reprint-picked').textContent = chosen.length ? t('reprintSelected').replace('{list}', list(chosen, lang)) : t('reprintNone');
    $('reprint-clear').hidden = !chosen.length;
    if (focus) $('reprint-pick').querySelector(`[data-part="${focus}"]`)?.focus({ preventScroll: true });
  }
  let timer;
  function drawResult() {
    clearTimeout(timer);
    $('reprint-error').textContent = '';
    $('reprint-done').textContent = '';
    const chosen = plate.parts.filter((p) => selected.has(p.label));
    const button = $('reprint-download');
    if (!chosen.length) {
      plates = [];
      $('reprint-result').innerHTML = `<p class="reprint-empty">${t('reprintEmpty')}</p>`;
      $('reprint-summary').textContent = '';
      button.disabled = true;
      button.querySelector('span').textContent = t('reprintDownload').replace('{file}', '3MF');
      return;
    }
    $('reprint-summary').textContent = t('reprintWorking');
    button.disabled = true;
    // Let the status paint before the placement search.
    timer = setTimeout(() => {
      const known = shift.fits && settings.avoid;
      const others = known && chosen.length <= panels.length / 2;
      try {
        plates = placeReprints(chosen, { bed: plate.bed, keepOut: plate.keepOut, others, own: known })
          .map((laid) => laid.sort((a, b) => byNumber(a.label, b.label)));
      } catch {
        plates = [];
        $('reprint-result').innerHTML = '';
        $('reprint-summary').textContent = '';
        $('reprint-error').textContent = t('reprintTooLarge');
        return;
      }
      // Where the panels printed is shown only if it is known.
      $('reprint-result').innerHTML = plates.map((laid) => plateSVG({ bed: plate.bed, keepOut: plate.keepOut, lang,
        parts: shift.fits ? chosen.filter((p) => laid.some((q) => q.label === p.label)) : [],
        placed: laid.map((p) => ({ label: p.label, hull: p.hull, from: shift.fits ? chosen.find((c) => c.label === p.label).hull : null })),
        extra: alignmentDots(laid.map((p) => p.hull), plate.bed) })).join('');
      const laid = plates.flat(), labels = (rule) => laid.filter(rule).map((p) => p.label);
      const lines = [known
        ? t(others ? 'reprintSummaryOthers' : 'reprintSummaryOwn').replace('{list}', list(laid.map((p) => p.label), lang)).replace('{away}', ROOM.away)
        : t(shift.fits ? 'reprintSummaryFree' : 'reprintSummaryUnknown').replace('{list}', list(laid.map((p) => p.label), lang))];
      const stuck = labels((p) => known && p.score[0]), turned = labels((p) => p.score[2]);
      if (stuck.length) lines.push(t('reprintStuck').replace('{list}', list(stuck, lang)).replace('{away}', ROOM.away));
      if (turned.length) lines.push(t(known ? 'reprintTurned' : 'reprintTurnedFit').replace('{list}', list(turned, lang)));
      if (plates.length > 1) lines.push(t('reprintPlates').replace('{n}', plates.length));
      if (plates.some((p) => alignmentDots(p.map((q) => q.hull), plate.bed).length)) lines.push(t('reprintDots'));
      $('reprint-summary').textContent = lines.join(' ');
      button.disabled = false;
      button.querySelector('span').textContent = t('reprintDownload').replace('{file}', plates.length > 1 ? 'ZIP' : '3MF');
    }, 30);
  }
  function redraw(focus) {
    $('reprint-bed-row').hidden = settings.printer !== 'custom';
    setPlate();
    $('reprint-avoid').disabled = !shift.fits;
    $('reprint-legend').textContent = t(shift.fits ? 'reprintLegend' : 'reprintLegendNew');
    drawPick(focus);
    drawResult();
  }

  function toggle(target) {
    const part = target.closest?.('[data-part]');
    if (!part) return;
    const label = part.dataset.part;
    if (selected.has(label)) selected.delete(label);
    else selected.add(label);
    drawPick(label);
    drawResult();
  }
  $('reprint-pick').addEventListener('click', (e) => toggle(e.target));
  $('reprint-pick').addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    toggle(e.target);
  });
  $('reprint-clear').onclick = () => {
    selected.clear();
    drawPick();
    drawResult();
    $('reprint-pick').querySelector('[data-part]')?.focus({ preventScroll: true });
  };
  $('reprint-printer').onchange = (e) => {
    settings.printer = e.target.value;
    saveSettings(settings);
    redraw();
  };
  $('reprint-bed').oninput = (e) => {
    if (!e.target.validity.valid) return;
    settings.bed = Number(e.target.value);
    saveSettings(settings);
    redraw();
  };
  $('reprint-avoid').onchange = (e) => {
    settings.avoid = e.target.checked;
    saveSettings(settings);
    drawResult();
  };
  $('reprint-download').onclick = async () => {
    if (!plates.length) return;
    const tag = plates.flat().map((p) => p.label).sort(byNumber);
    const name = `${fileBase}-reprint-${tag.length <= 6 ? tag.join('-') : tag.length + '-panels'}`;
    const files = await Promise.all(plates.map((laid) => createPlaced3MF([...placedParts(laid, shift),
      ...alignmentDots(laid.map((p) => p.hull), plate.bed, (k) => t('reprintDotName').replace('{n}', k))])));
    const blob = files.length > 1
      ? await zipFiles(Object.fromEntries(files.map((file, k) => [`${name}-plate-${k + 1}.3mf`, file])))
      : files[0];
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = name + (files.length > 1 ? '.zip' : '.3mf');
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    $('reprint-done').textContent = t('reprintStarted');
  };
  redraw();
  $('reprint-pick').querySelector('[data-part]')?.focus({ preventScroll: true });
}
