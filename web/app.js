import { ALL_PATTERNS, getPattern } from './geometry.js';
import { createViewport, renderThumbnail } from './viewport.js';
import { icon, applyIcons } from './icons.js';
import { strings } from './strings.js';
import { DEFAULT_EDGE_MM, MAX_EDGE_MM, MIN_EDGE_MM } from './dimensions.js';
import { searchHingeDesign, searchMinimumHingeEdge } from './optimize-client.js';
import { state, full, linesFor, overlayLayers, togglePattern, applyHingeDesign, designURL, persist, libraryPatterns, setPatternMirror,
  resolveMinimumEdge, setManualEdge, useMinimumEdge, setViewMode, isKitView, setKitPose, hasFitSample, fabricationRequest } from './design.js';
import { hingeSettingFields, normalizeHingeSettings } from './hinge-settings.js';
import { fillHingeStyles, initStudioControls, showHingeSettings } from './studio-controls.js';
import { analyzeNet } from './metrics.js';
import { drawNet, highlightCrease, markMeasurement } from './net.js';
import { prepareExport } from './prepare-export.js';

const byId = (id) => document.getElementById(id);
const t = (key) => strings[state.lang][key];
const $all = (query, root = document) => [...root.querySelectorAll(query)];
const code = (id) => id[0] + '<sub>' + id[1] + '</sub>' + (id.endsWith('m') ? '<sup>m</sup>' : '');
const family = (p, extended = false) => t(extended && p.id[0] === 'Q' ? 'Qfull' : p.id[0]);
function tooltip(el, label) {
  el.setAttribute('aria-label', label);
  el.title = label;
}
const viewport = createViewport(byId('model-canvas'));
let animation = 0,
  noticeTimer,
  guide = false;
function toast(message) {
  clearTimeout(noticeTimer);
  byId('notice').textContent = message;
  noticeTimer = setTimeout(() => (byId('notice').textContent = ''), 2600);
}
function languageUI() {
  document.documentElement.lang = state.lang;
  $all('[data-i]').forEach((el) => (el.textContent = t(el.dataset.i)));
  $all('[data-tip]').forEach((el) => tooltip(el, t(el.dataset.tip)));
  for (const lang of ['ja', 'en'])
    byId('lang-' + lang).setAttribute('aria-pressed', String(lang === state.lang));
  tooltip(byId('model-canvas'), t('canvasHelp'));
  byId('model-canvas').setAttribute('role', 'img');
  drawPlay();
}
function drawPlay() {
  byId('play').innerHTML = icon(animation ? 'pause' : 'play');
  tooltip(byId('play'), t(animation ? 'pause' : 'play'));
}
function setProgress(value) {
  state.progress = Math.max(0, Math.min(100, Math.round(value)));
  byId('progress').value = state.progress;
  byId('progress-value').textContent = state.progress + '%';
  byId('progress').style.setProperty('--progress', state.progress + '%');
  viewport.setProgress(state.progress / 100);
}
function stop() {
  cancelAnimationFrame(animation);
  animation = 0;
  drawPlay();
}
function play() {
  if (animation) {
    stop();
    persist();
    return;
  }
  if (state.progress >= 100) setProgress(0);
  const start = performance.now(),
    initial = state.progress;
  function advance(time) {
    const percentage = initial + (time - start) / 38;
    if (Math.round(percentage) !== state.progress) setProgress(percentage);
    if (percentage >= 100) {
      stop();
      persist();
    } else animation = requestAnimationFrame(advance);
  }
  animation = requestAnimationFrame(advance);
  drawPlay();
}
function drawPatternList() {
  const list = byId('pattern-list');
  list.replaceChildren(
    ...libraryPatterns().map((p) => {
      const active = state.patterns.includes(p);
      const base = p.id.replace(/m$/, ''), mirrored = p.id !== base;
      const other = getPattern(mirrored ? base : base + 'm');
      const card = document.createElement('div');
      card.className = 'pattern-entry' + (active ? ' is-selected' : '');
      const btn = document.createElement('button');
      btn.className = 'pattern-card';
      btn.dataset.pattern = p.id;
      btn.setAttribute('aria-pressed', String(active));
      tooltip(btn, p.id + ' · ' + family(p, true));
      btn.innerHTML =
        '<svg aria-hidden="true" class="sample"></svg><span class="math-code">' +
        code(p.id) +
        '</span><span class="family">' +
        family(p) +
        '</span>' +
        (active ? '<span class="selected-mark">' + icon('check') + '</span>' : '');
      renderThumbnail(btn.querySelector('svg'), p, active);
      btn.onclick = () => {
        togglePattern(p);
        refreshDesign();
        const next = list.querySelector('[data-pattern=' + p.id + ']') ||
          list.querySelector('[data-pattern=' + other?.id + ']');
        next?.focus({ preventScroll: true });
      };
      card.append(btn);
      const options = document.createElement('div');
      options.className = 'pattern-orientation';
      card.append(options);
      if (!other) {
        options.textContent = t('symmetricPattern');
        return card;
      }
      const label = document.createElement('label'), check = document.createElement('input');
      check.type = 'checkbox';
      check.checked = mirrored;
      check.dataset.mirrorFor = p.id;
      const both = active && state.patterns.includes(other);
      tooltip(check, (both ? p.id : base) + ' · ' + t('mirrorPattern'));
      label.append(check, t('mirrorPattern'));
      options.append(label);
      check.onchange = () => {
        setPatternMirror(p, check.checked);
        if (active) refreshDesign();
        else {
          drawPatternList();
          persist();
        }
        list.querySelector('[data-mirror-for=' + other.id + ']')?.focus({ preventScroll: true });
      };
      if (active && !both) {
        const addBoth = document.createElement('button');
        addBoth.className = 'add-counterpart';
        addBoth.textContent = '+';
        tooltip(addBoth, t('addCounterpart').replace('{id}', other.id));
        addBoth.onclick = () => {
          togglePattern(other);
          refreshDesign();
          list.querySelector('[data-pattern=' + other.id + ']').focus();
        };
        options.append(addBoth);
      }
      return card;
    }),
  );
}
function keepPatternVisible() {
  const list = byId('pattern-list'),
    item = list.querySelector('[data-pattern=' + state.model.id + ']');
  if (!item || !list.clientWidth) return;
  const bounds = list.getBoundingClientRect(),
    rect = item.getBoundingClientRect();
  if (rect.right > bounds.right || rect.left < bounds.left)
    list.scrollLeft += rect.left - bounds.left - (bounds.width - rect.width) / 2;
}
function refreshDesign() {
  stop();
  syncModel();
  persist();
}
function chooseTarget(id) {
  const p = getPattern(id);
  if (!state.patterns.includes(p)) return;
  state.model = p;
  refreshDesign();
}
let metricKey = null;
function stats() {
  const lines = state.patterns.flatMap(linesFor);
  const metrics = analyzeNet(lines, state.edge);
  const locale = state.lang === 'ja' ? 'ja-JP' : 'en-US';
  const fmt = (n, precision = 1) => n.toLocaleString(locale, { maximumFractionDigits: precision });
  byId('selected-count').textContent =
    state.patterns.length + ' ' + (state.lang === 'ja' ? '選択中' : 'selected');
  byId('panel-count').textContent = metrics.panelCount + ' ' + t('panels');
  const specs = [
    ['angle', metrics.minAngleDeg, '°'],
    ['area', metrics.minAreaMm2, ' mm²'],
    ['spacing', metrics.minSpacingMm, ' mm'],
  ];
  byId('metric-values').innerHTML = specs
    .map(
      ([key, value, unit]) =>
        '<button class="metric ' +
        (metrics.warnings.includes(key) ? 'warn' : '') +
        '" data-metric="' +
        key +
        '" aria-pressed="' +
        (metricKey === key) +
        '"><span>' +
        t(key) +
        '</span><strong>' +
        fmt(value, 2) +
        '<small>' +
        unit +
        '</small></strong></button>',
    )
    .join('');
  markMeasurement(byId('net-preview'), metricKey, metrics);
  const limits = metrics.limits;
  byId('metric-note').textContent = metrics.warnings.length
    ? t('featureWarning') +
      metrics.warnings
        .map(
          (k) =>
            t(k) +
            ' < ' +
            (k === 'angle'
              ? limits.angleDeg + '°'
              : k === 'area'
                ? limits.areaMm2 + ' mm²'
                : limits.spacingMm + ' mm'),
        )
        .join(' · ')
    : '';
  byId('metric-note').hidden = !metrics.warnings.length;
  drawEdgeGuidance();
  byId('pattern-clear').textContent = t(state.patterns.length ? 'clear' : 'all');
}
function drawTargets() {
  const select = byId('target-select');
  select.innerHTML = state.patterns.length
    ? state.patterns
        .map(
          (p) =>
            '<option value="' +
            p.id +
            '" ' +
            (p === state.model ? 'selected' : '') +
            '>' +
            p.id +
            ' · ' +
            family(p, true) +
            '</option>',
        )
        .join('')
    : '<option>' + t('blank') + '</option>';
  select.disabled = state.patterns.length < 2;
  tooltip(select, t('target'));
  byId('edit-open').disabled = !state.patterns.length;
  byId('play').disabled = !state.selected.size;
  byId('progress').disabled = !state.selected.size;
}
let printKey, previewController, printDimensions, printMessage, lastPrintMode;
function drawViewLabels() {
  const mode = state.viewMode, folding = mode === 'fold';
  const hasTarget = folding || mode === 'solid' || state.kitPose === 'assembled';
  byId('sim-card').dataset.view = mode;
  tooltip(byId('model-canvas'), t(folding ? 'canvasHelp' : 'printCanvasHelp'));
  byId('viewport-mode').value = mode;
  byId('fold-controls').hidden = !folding;
  byId('target-row').hidden = !hasTarget;
  byId('kit-pose-row').hidden = !isKitView(mode);
  byId('viewport-sample-row').hidden = !hasFitSample(mode);
  for (const option of $all('input[name="kit-pose"]')) option.checked = option.value === state.kitPose;
  const status = byId('viewport-status');
  status.hidden = folding || !printMessage;
  status.textContent = status.hidden ? '' : t(printMessage);
  byId('model-canvas').setAttribute('aria-busy', String(!folding && printMessage === 'printPreviewLoading'));
  const showCode = state.patterns.length > 0 && hasTarget;
  byId('model-code').hidden = !showCode;
  byId('model-code').nextElementSibling.hidden = !showCode;
  if (showCode) byId('model-code').innerHTML = code(state.model.id);
  if (folding) {
    byId('model-name').textContent = !state.patterns.length ? t('blank') : full() ? family(state.model, true) : t('partial');
  } else {
    byId('model-name').textContent = printDimensions
      ? printDimensions.map((mm) => mm.toLocaleString(state.lang, { maximumFractionDigits: 2 })).join(' × ') + ' mm'
      : '';
  }
  byId('model-name').title = folding ? '' : t('printPreviewSize');
}
function updateViewport() {
  if (state.viewMode === 'fold') {
    if (printKey !== undefined) {
      previewController?.abort();
      printKey = lastPrintMode = undefined;
      viewport.showFolding();
    }
    drawViewLabels();
    return;
  }
  const { lang, paper, fileType, ...request } = fabricationRequest(state.viewSample);
  const assembled = state.kitPose === 'assembled';
  request.assembled = assembled;
  const awaitingSize = !state.viewSample && state.edgeMode === 'auto' && minimumStatus === 'checking';
  const key = JSON.stringify([request, awaitingSize]);
  if (key === printKey) {
    drawViewLabels();
    return;
  }
  printKey = key;
  previewController?.abort();
  const controller = new AbortController();
  previewController = controller;
  const mode = state.viewMode + '-' + state.kitPose;
  const resetCamera = mode !== lastPrintMode;
  lastPrintMode = mode;
  printDimensions = undefined;
  viewport.setPrintPreview(null, resetCamera);
  if ((state.viewMode === 'solid' || assembled) && !full()) {
    printMessage = 'printPreviewIncomplete';
    drawViewLabels();
    return;
  }
  printMessage = 'printPreviewLoading';
  drawViewLabels();
  if (awaitingSize) return;
  import('./print-preview.js')
    .then(({ createPrintPreview }) => controller.signal.aborted ? null : createPrintPreview(request, controller.signal))
    .then((mesh) => {
      if (controller.signal.aborted || !mesh) return;
      viewport.setPrintPreview(mesh, resetCamera);
      printDimensions = mesh.dimensions;
      printMessage = undefined;
      drawViewLabels();
    })
    .catch((error) => {
      if (controller.signal.aborted) return;
      printMessage = error.name === 'RangeError' ? 'printPreviewFit' : 'printPreviewError';
      drawViewLabels();
    });
}
function chooseView(mode, sample = false) {
  stop();
  setViewMode(mode, sample);
  updateViewport();
  persist();
}
function drawPreview() {
  const { model, selected, overlays, edge, lang } = state;
  drawNet(byId('net-preview'), model, selected, overlayLayers(), edge, lang);
  const legend = byId('net-preview').closest('.net-card').querySelector('.legend');
  legend.innerHTML =
    '<span><b class="cut-line"></b>' +
    t('cut') +
    '</span><span><b class="crease-line"></b>' +
    t('crease') +
    '</span>' +
    (overlays.length ? '<span><b class="overlay-line"></b>' + t('extra') + '</span>' : '');
  updateViewport();
  drawTargets();
  stats();
  document.querySelector('.range-ends span:last-child').textContent = t(full() ? 'folded' : 'partial');
}
function syncModel() {
  updateMinimumForDesign();
  viewport.setModel(state.model, state.progress / 100, state.selected);
  viewport.setOverlays(overlayLayers().flatMap((p) => p.creases));
  setProgress(state.progress);
  drawPreview();
  drawPatternList();
}
function dialogHead(id, title) {
  return (
    '<div class="dialog-heading"><h2 id="' +
    id +
    '">' +
    title +
    '</h2><button class="icon-btn" data-close aria-label="' +
    t('close') +
    '">' +
    icon('close') +
    '</button></div>'
  );
}
function showDialog(el) {
  stop();
  el.showModal();
}
let showSeams = false;
function drawEditor() {
  const content = byId('editor-content'),
    model = state.model,
    active = state.selected;
  const focused = document.activeElement?.dataset;
  const previous =
    focused &&
    (focused.crease
      ? '[data-crease="' + focused.crease + '"]'
      : focused.overlay
        ? '[data-overlay="' + focused.overlay + '"]'
        : focused.action
          ? '[data-action="' + focused.action + '"]'
          : null);
  content.innerHTML =
    dialogHead('editor-title', t('edit')) +
    '<div class="editor-layout"><div class="editor-sheet"><svg id="editor-net"></svg></div><div class="editor-options">' +
    '<div class="form-unit"><label class="subhead" for="edit-target">' +
    t('editLayer') +
    '</label><select id="edit-target">' +
    state.patterns
      .map(
        (p) =>
          '<option value="' +
          p.id +
          '" ' +
          (p === model ? 'selected' : '') +
          '>' +
          p.id +
          ' · ' +
          family(p, true) +
          '</option>',
      )
      .join('') +
    '</select></div>' +
    '<div class="form-unit"><div class="subhead"><span>' +
    t('choose') +
    '</span><button class="text-btn" data-action="toggle-all">' +
    t(full() ? 'clear' : 'all') +
    '</button></div>' +
    '<p class="hint">' +
    t('chooseHint') +
    '</p><div class="chip-row">' +
    model.creases
      .map(
        (c) =>
          '<button class="chip" data-crease="' +
          c.id +
          '" aria-pressed="' +
          active.has(c.id) +
          '">' +
          c.id +
          '</button>',
      )
      .join('') +
    '</div></div>' +
    '<label class="seam-switch"><input id="show-seams" type="checkbox" ' +
    (showSeams ? 'checked' : '') +
    '>' +
    t('showSeams') +
    '</label></div></div><div class="bottom-action"><button class="btn primary" data-close>' +
    t('done') +
    '</button></div>';
  byId('edit-target').onchange = (e) => {
    chooseTarget(e.target.value);
    drawEditor();
    byId('edit-target').focus();
  };
  byId('show-seams').onchange = (e) => {
    showSeams = e.target.checked;
    drawEditor();
    byId('show-seams').focus();
  };
  drawNet(
    byId('editor-net'),
    model,
    active,
    overlayLayers(),
    state.edge,
    state.lang,
    toggleCrease,
    showSeams,
  );
  const highlight = (id) =>
    highlightCrease(
      byId('editor-net'),
      model.creases.find((c) => c.id === id),
    );
  for (const chip of content.querySelectorAll('[data-crease]')) {
    chip.onmouseenter = chip.onfocus = () => highlight(chip.dataset.crease);
    chip.onmouseleave = chip.onblur = () => highlight(null);
  }
  if (previous) content.querySelector(previous)?.focus({ preventScroll: true });
}
function changedFolds() {
  updateMinimumForDesign();
  viewport.setCreases(state.selected);
  if (!state.selected.size) setProgress(0);
  drawPreview();
  drawEditor();
  persist();
}
function toggleCrease(id) {
  if (state.selected.has(id)) state.selected.delete(id);
  else state.selected.add(id);
  changedFolds();
}
byId('editor-content').addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (!btn) return;
  if (btn.dataset.crease) toggleCrease(btn.dataset.crease);
  if (btn.dataset.action === 'toggle-all') {
    state.selected = full() ? new Set() : new Set(state.model.creases.map((c) => c.id));
    changedFolds();
  }
});
const formats = [
  ['pdf', 'paper'],
  ['solid', 'cube'],
  ['kit', 'layers'],
];
function configureEdgeInput(input) {
  input.min = MIN_EDGE_MM;
  input.max = MAX_EDGE_MM;
}
// 'refining' means minimumEdge is a size known to fit while the search looks
// for a smaller one, up to minimumChecked.
let minimumKey, minimumController, minimumEdge, minimumChecked, minimumStatus = 'empty';
const minimumKnown = () => minimumStatus === 'ready' || minimumStatus === 'refining';
const isHingeExport = () => state.format === 'kit' && state.method === 'hinge';
function drawEdgeGuidance() {
  const messages = { empty: 'noHingeFolds', checking: 'checkingMinimum', none: 'noHingeSize', error: 'minimumError' };
  const text = minimumStatus === 'ready' ? t('hingeMinimum').replace('{size}', minimumEdge)
    : minimumStatus === 'refining' ? t('hingeRefining').replace('{size}', minimumEdge).replace('{at}', minimumChecked)
    : t(messages[minimumStatus]);
  const waitingForAuto = minimumStatus === 'checking' && state.edgeMode === 'auto';
  for (const [field, context] of [['design-size', 'design'], ['edge-mm', 'export']]) {
    const input = byId(field);
    if (!input) continue;
    const hint = byId(context + '-minimum');
    if (hint.textContent !== text) hint.textContent = text;
    input.min = context === 'export' && isHingeExport() && minimumKnown() ? minimumEdge : MIN_EDGE_MM;
    if (!input.matches(':focus') || !input.dataset.editing) input.value = waitingForAuto ? '' : state.edge;
    input.placeholder = waitingForAuto ? '…' : '';
    byId(context + '-use-minimum').hidden = !minimumKnown() ||
      (state.edgeMode === 'auto' && Number(input.value) === minimumEdge);
  }
  const download = byId('download-file');
  if (download && !pendingExport) {
    const hingeBlocked = isHingeExport() && (minimumStatus === 'checking' || minimumStatus === 'none' ||
      (minimumKnown() && Number(byId('edge-mm').value) < minimumEdge));
    download.disabled = waitingForAuto || hingeBlocked || (state.format === 'solid' && !full());
  }
  const footprint = byId('panel-footprint');
  if (footprint) {
    const input = byId('edge-mm');
    footprint.textContent = input.value && input.validity.valid ? panelFootprint(Number(input.value)) : '—';
  }
}
async function updateMinimumForDesign() {
  const patterns = ALL_PATTERNS.filter((p) => state.patterns.includes(p));
  const selections = Object.fromEntries(patterns.map((p) => [p.id, linesFor(p).map((c) => c.id)]));
  const hingeSettings = state.hingeSettings;
  const key = JSON.stringify([selections, hingeSettings]);
  if (key === minimumKey) return;
  minimumKey = key;
  minimumController?.abort();
  minimumEdge = undefined;
  if (!Object.values(selections).some((folds) => folds.length)) {
    minimumStatus = 'empty';
    return;
  }
  minimumStatus = 'checking';
  const controller = new AbortController();
  minimumController = controller;
  // A size that fits can arrive long before the smallest one does. Use it
  // at once, and show how far the search for a smaller size has got.
  const onProgress = ({ phase, edgeMm }) => {
    if (controller.signal.aborted) return;
    if (phase === 'bound') {
      minimumEdge = minimumChecked = edgeMm;
      minimumStatus = 'refining';
      resolveMinimumEdge(edgeMm);
      drawPreview();
      if (byId('editor-dialog').open) drawEditor();
    } else if (phase === 'fit' && minimumStatus === 'refining') {
      minimumChecked = edgeMm;
      drawEdgeGuidance();
    }
  };
  try {
    const result = await searchMinimumHingeEdge({ patterns: patterns.map((p) => p.id), selections, hingeSettings },
      { signal: controller.signal, onProgress });
    if (controller.signal.aborted) return;
    minimumEdge = result;
    minimumStatus = result === null ? 'none' : 'ready';
    if (result !== null) resolveMinimumEdge(result);
  } catch {
    if (controller.signal.aborted) return;
    minimumStatus = 'error';
  }
  minimumController = undefined;
  drawPreview();
  if (byId('editor-dialog').open) drawEditor();
  persist();
}
function restoreMinimum() {
  if (!minimumKnown()) return;
  useMinimumEdge(minimumEdge);
  clearReadyDownload();
  drawPreview();
  persist();
}
function panelFootprint(edge) {
  const dimension = (squares) => (squares * edge).toLocaleString(state.lang, { maximumFractionDigits: 1 });
  return dimension(3) + ' × ' + dimension(4) + ' mm';
}
const searchDialog = byId('search-dialog');
let searchController, searchResult;

function chosenShapes() {
  return $all('#search-shapes input:checked').map((box) => box.value);
}
function updateSearchControls(message = '') {
  const busy = Boolean(searchController), hasShapes = chosenShapes().length > 0;
  byId('search-shapes').disabled = busy;
  byId('search-progress').hidden = !busy;
  byId('search-count').hidden = !busy;
  byId('search-cancel').hidden = !busy;
  byId('search-run').hidden = busy || Boolean(searchResult);
  byId('search-run').disabled = !hasShapes;
  byId('search-apply').hidden = !searchResult;
  byId('search-result').hidden = !searchResult;
  byId('search-status').textContent = hasShapes ? message : t('searchChoose');
}
function resetSearch(message) {
  searchController?.abort();
  searchController = undefined;
  searchResult = undefined;
  updateSearchControls(message);
}
byId('search-open').onclick = () => {
  resetSearch();
  showDialog(searchDialog);
};
searchDialog.addEventListener('close', () => resetSearch());
byId('search-shapes').addEventListener('change', () => resetSearch());
byId('search-cancel').onclick = () => {
  resetSearch(t('searchCancelled'));
  byId('search-run').focus();
};
byId('search-run').onclick = async () => {
  const families = chosenShapes();
  if (!families.length || searchController) return;
  const controller = new AbortController();
  searchController = controller;
  const progress = byId('search-progress');
  progress.removeAttribute('value');
  byId('search-count').textContent = '';
  updateSearchControls(t('searching'));
  byId('search-cancel').focus();
  try {
    const result = await searchHingeDesign(families, {
      hingeSettings: state.hingeSettings,
      signal: controller.signal,
      onProgress({ checked, total, phase, edgeMm }) {
        if (controller.signal.aborted) return;
        if (phase === 'fit') {
          progress.removeAttribute('value');
          byId('search-count').textContent = Number.isFinite(edgeMm) ? edgeMm + ' mm' : '';
          byId('search-status').textContent = t('searchFit');
        } else {
          progress.max = total;
          progress.value = checked;
          byId('search-count').textContent = t('searchCount').replace('{checked}', checked).replace('{total}', total);
        }
      },
    });
    if (controller.signal.aborted) return;
    searchResult = result;
    if (result) {
      byId('winning-patterns').textContent = result.patterns.join(' + ');
      byId('winning-edge').textContent = result.edgeMm + ' mm';
      byId('winning-size').textContent = result.sizeMm
        .map((mm) => mm.toLocaleString(state.lang, { maximumFractionDigits: 2 }))
        .join(' × ') + ' mm';
      byId('winning-parts').textContent = t('searchPartCounts')
        .replace('{panels}', result.panelCount).replace('{hinges}', result.hingeCount);
    }
    searchController = undefined;
    updateSearchControls(t(result ? 'searchFound' : 'searchNone'));
    byId(result ? 'search-apply' : 'search-run').focus();
  } catch {
    if (controller.signal.aborted) return;
    resetSearch(t('searchError'));
    byId('search-run').focus();
  }
};
byId('search-apply').onclick = () => {
  if (!searchResult) return;
  applyHingeDesign(searchResult);
  searchDialog.close();
  refreshDesign();
  keepPatternVisible();
  toast(t('searchApplied'));
};
function exportNote() {
  if (state.format === 'solid')
    return !full()
      ? t('solidIncomplete')
      : t('solidNote') + (state.model.id.startsWith('Q') ? ' ' + t('qNote') : '');
  if (state.format === 'kit')
    return (state.kitPose === 'assembled' ? t('kitExportsFlat') + ' ' : '') +
      t(state.method === 'hinge' ? 'hingeHint_' + state.hingeSettings.style : state.method + 'Note') +
      ' ' + t(state.fileType === '3mf' ? 'kit3mfNote' : 'kitZipNote');
  if (!state.patterns.length)
    return state.lang === 'ja'
      ? '折り線を入れず、十字形の外周を原寸で出力します。'
      : 'Export the uncreased outline at actual size.';
  return t(state.overlays.length ? 'compositePDF' : full() ? 'pdfNote' : 'partialPDF');
}
function drawExport() {
  clearReadyDownload();
  const disabled = state.format === 'solid' && !full();
  const stlPackage = state.format === 'kit' ? 'ZIP' : 'STL';
  const rpinTwoPlate = state.format === 'kit' && state.method === 'hinge' &&
    state.hingeSettings.style === 'rpin' && state.hingeSettings.plateLayout === 'two-plate';
  const fileLabel = state.format === 'pdf' ? 'PDF' : rpinTwoPlate && !state.viewSample ? 'ZIP' : state.fileType === '3mf' ? '3MF' : stlPackage;
  const modelIds = state.patterns.length ? state.patterns.map((p) => p.id).join(' + ') : t('blank');
  const hasSample = state.format === 'kit' && hasFitSample(state.method);
  const sampleFirst = hasSample && state.viewSample;
  // Print-in-place pins join the panels as they print: none can be redone alone.
  // Print-in-place hinges join the panels into one or two pieces.
  const canReprint = state.format === 'kit' && !(state.method === 'hinge' && ['standard', 'rpin'].includes(state.hingeSettings.style));
  function downloadButton(sample, primary) {
    const label = t(sample ? 'coupon' : sampleFirst ? 'downloadFullKit' : 'downloadFile').replace('{file}', fileLabel);
    return '<button id="' + (sample ? 'coupon-download' : 'download-file') + '" class="' +
      (primary ? 'btn primary' : 'text-btn coupon') + '"' + (!sample && disabled ? ' disabled' : '') + '>' +
      (primary ? icon('download') : '') + label + '</button>';
  }
  byId('export-content').innerHTML =
    dialogHead('export-title', t('design')) +
    '<div class="subhead">' +
    modelIds +
    '</div><div class="format-group">' +
    formats
      .map(
        ([f, i]) =>
          '<button class="format-choice" data-format="' +
          f +
          '" aria-pressed="' +
          (state.format === f) +
          '">' +
          icon(i) +
          '<span><strong>' +
          t(f) +
          '</strong><small>' +
          t(f + 'Sub') +
          '</small></span><span class="radio-dot"></span></button>',
      )
      .join('') +
    '</div>' +
    '<div class="form-unit">' +
    (state.format !== 'pdf'
      ? '<div class="field-row"><label for="file-type">' + t('fileType') +
        '</label><select id="file-type"><option value="stl">' + stlPackage +
        '</option><option value="3mf"' + (state.fileType === '3mf' ? ' selected' : '') +
        '>3MF</option></select></div>'
      : '') +
    '<div class="field-row"><label for="edge-mm">' +
    t('unit') +
    '</label><div><input type="number" step="0.1" id="edge-mm" aria-describedby="export-minimum" required value="' +
    state.edge +
    '"><span class="unit">mm</span></div></div>' +
    '<div class="edge-guidance"><span id="export-minimum" role="status"></span>' +
    '<button class="text-btn" id="export-use-minimum" hidden>' + t('useMinimum') + '</button></div>' +
    (state.format === 'kit'
      ? '<div class="field-row"><label for="panel-footprint">' + t('panelFootprint') +
        '</label><output id="panel-footprint" for="edge-mm">' + panelFootprint(state.edge) +
        '</output></div><div class="field-row"><label for="joint-type">' +
        t('method') +
        '</label><select id="joint-type">' +
        ['hinge', 'tape', 'magnet', 'snap']
          .map(
            (m) =>
              '<option value="' +
              m +
              '" ' +
              (m === state.method ? 'selected' : '') +
              '>' +
              t(m) +
              '</option>',
          )
          .join('') +
        '</select></div>' + (state.method === 'hinge'
          ? '<div class="field-row"><label for="export-hinge-style">' + t('hingeStyle') +
            '</label><select id="export-hinge-style"></select></div>' + (state.hingeSettings.style === 'rpin'
              ? '<div class="field-row"><label for="export-rpin-plates">' + t('plateLayout') +
                '</label><select id="export-rpin-plates">' + hingeSettingFields('rpin').plateLayout.options.map((o) =>
                  '<option value="' + o + '"' + (state.hingeSettings.plateLayout === o ? ' selected' : '') + '>' + t('plateLayout_' + o) + '</option>').join('') +
                '</select></div><div class="field-row"><label for="export-rpin-profile">' + t('coneProfile') +
                '</label><select id="export-rpin-profile">' + hingeSettingFields('rpin').coneProfile.options.map((o) =>
                  '<option value="' + o + '"' + (state.hingeSettings.coneProfile === o ? ' selected' : '') + '>' + t('coneProfile_' + o) + '</option>').join('') +
                '</select></div>'
              : '')
          : '')
      : '') +
    (state.format === 'pdf' || (state.format === 'kit' && state.fileType !== '3mf')
      ? '<div class="field-row"><label for="paper-size">' +
        t('paper') +
        '</label><select id="paper-size"><option>A4</option><option' +
        (state.paper === 'Letter' ? ' selected' : '') +
        '>Letter</option></select></div>'
      : '') +
    '</div>' +
    '<p class="hint">' +
    exportNote() +
    '</p>' +
    (hasSample ? downloadButton(!sampleFirst, false) : '') +
    (canReprint ? '<button class="text-btn reprint-open" id="reprint-open" aria-haspopup="dialog">' + t('reprintOpen') + '</button>' : '') +
    '<p id="export-error" class="hint error" role="alert"></p><div class="bottom-action">' +
    downloadButton(sampleFirst, true) + '</div>';
  byId('file-type')?.addEventListener('change', (e) => {
    state.fileType = e.target.value;
    drawExport();
    byId('file-type').focus();
  });
  const styleSelect = byId('export-hinge-style');
  if (styleSelect) {
    fillHingeStyles(styleSelect, state.hingeSettings.style, state.lang);
    styleSelect.onchange = () => {
      changeHingeStyle(styleSelect.value);
      drawExport();
      byId('export-hinge-style').focus();
    };
  }
  const platesSelect = byId('export-rpin-plates');
  if (platesSelect) {
    platesSelect.onchange = () => {
      applyHingeSettings(normalizeHingeSettings({ ...state.hingeSettings, plateLayout: platesSelect.value }));
      showHingeSettings(state.hingeSettings, state.lang);
      drawExport();
      byId('export-rpin-plates').focus();
    };
  }
  const profileSelect = byId('export-rpin-profile');
  if (profileSelect) {
    profileSelect.onchange = () => {
      applyHingeSettings(normalizeHingeSettings({ ...state.hingeSettings, coneProfile: profileSelect.value }));
      showHingeSettings(state.hingeSettings, state.lang);
      drawExport();
      byId('export-rpin-profile').focus();
    };
  }
  const edgeInput = byId('edge-mm');
  configureEdgeInput(edgeInput);
  byId('export-use-minimum').onclick = restoreMinimum;
  edgeInput.addEventListener('input', (e) => {
    e.target.dataset.editing = '1';
    if (e.target.validity.valid) {
      setManualEdge(Number(e.target.value));
      drawPreview();
      persist();
    } else drawEdgeGuidance();
    byId('export-error').textContent = '';
  });
  byId('paper-size')?.addEventListener('change', (e) => {
    state.paper = e.target.value;
    persist();
  });
  if (byId('joint-type'))
    byId('joint-type').onchange = (e) => {
      chooseView(e.target.value, state.viewSample);
      drawExport();
      byId('joint-type').focus();
    };
  if (byId('coupon-download')) byId('coupon-download').onclick = () => download(true);
  byId('download-file').onclick = () => download(false);
  if (byId('reprint-open')) byId('reprint-open').onclick = openReprintDialog;
  drawEdgeGuidance();
}
// Reprint the panels of this kit that failed, on a fresh plate away from
// where they printed.
async function openReprintDialog() {
  const input = byId('edge-mm');
  if (!input.validity.valid) {
    byId('export-error').textContent = t('invalidSize');
    input.focus();
    return;
  }
  const { lang, paper, fileType, ...request } = fabricationRequest(false);
  const style = state.method === 'hinge' ? state.hingeSettings.style : undefined;
  const { openReprint } = await import('./reprint-view.js');
  const { kitFileLabel } = await import('./export-design.js');
  const ids = state.patterns.map((p) => p.id);
  openReprint({
    dialog: byId('reprint-dialog'),
    content: byId('reprint-content'),
    request, lang: state.lang, t, icon, dialogHead,
    summary: [ids.join(' + ') || t('blank'), state.edge + ' mm', t(state.method) + (style ? '・' + t('hingeStyle_' + style) : '')].join(' · '),
    fileBase: 'AlexandrovPuzzle-' + (ids.join('+') || 'blank') + '-' + kitFileLabel(state.method, style) + '-' + state.edge + 'mm',
  });
}
let pendingExport, readyDownload;
function clearReadyDownload() {
  if (!readyDownload) return;
  const { button, link, hint, url } = readyDownload;
  link.replaceWith(button);
  hint.remove();
  readyDownload = undefined;
  // Give a save already handed to the browser time to open the Blob.
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function offerDownload({ blob, filename }, button) {
  const link = document.createElement('a');
  const url = URL.createObjectURL(blob);
  link.href = url;
  link.download = filename;
  link.className = button.className;
  link.innerHTML = button.innerHTML;
  const hint = document.createElement('p');
  hint.className = 'hint';
  hint.setAttribute('role', 'status');
  hint.textContent = t('downloadReady');
  byId('export-error').after(hint);
  button.replaceWith(link);
  readyDownload = { button, link, hint, url };
  link.focus({ preventScroll: true });
  // Browsers that require another user gesture can use this same visible link.
  link.click();
}
byId('export-content').addEventListener('input', clearReadyDownload);
byId('export-content').addEventListener('change', clearReadyDownload);
byId('export-dialog').addEventListener('close', () => {
  pendingExport?.abort();
  pendingExport = undefined;
  clearReadyDownload();
});
async function download(couponOnly = false) {
  if (pendingExport) return;
  const input = byId('edge-mm');
  if (!couponOnly && !input.validity.valid) {
    byId('export-error').textContent = t('invalidSize');
    input.focus();
    return;
  }
  const request = fabricationRequest(couponOnly);
  const { edgeMm, lang, format, method } = request;
  const controller = new AbortController();
  pendingExport = controller;
  clearReadyDownload();
  const id = couponOnly ? 'coupon-download' : 'download-file';
  byId(id).textContent = lang === 'ja' ? '準備中…' : 'Preparing…';
  byId('export-content')
    .querySelectorAll('input,select,button:not([data-close])')
    .forEach((el) => (el.disabled = true));
  try {
    const file = await prepareExport(request, controller.signal);
    if (controller.signal.aborted || !byId('export-dialog').open) return;
    drawExport();
    offerDownload(file, byId(id));
  } catch (error) {
    if (controller.signal.aborted || !byId('export-dialog').open || readyDownload) return;
    drawExport();
    const message = byId('export-error');
    if (error.name === 'RangeError' && format === 'kit' && method !== 'tape') {
      message.textContent = t(edgeMm < MAX_EDGE_MM ? 'kitFit' : 'kitFitAtMax');
      if (edgeMm < MAX_EDGE_MM) {
        const largerEdge = [DEFAULT_EDGE_MM, 150, MAX_EDGE_MM].find((size) => size > edgeMm);
        const retry = document.createElement('button');
        retry.className = 'text-btn';
        retry.textContent = t('retryLarger').replace('{size}', largerEdge);
        retry.onclick = () => {
          const field = byId('edge-mm');
          field.value = largerEdge;
          field.dispatchEvent(new Event('input', { bubbles: true }));
          download();
        };
        message.append(' ', retry);
      }
    } else {
      message.textContent = t(error.name === 'RangeError' ? 'tooSmall' : 'exportError');
    }
  } finally {
    if (pendingExport === controller) {
      pendingExport = undefined;
      drawEdgeGuidance();
    }
  }
}
let guideMethod = 'paper';
async function guidePage() {
  const { renderGuide } = await import('./guide-view.js');
  renderGuide(
    byId('guide-page'),
    state.lang,
    guideMethod,
    (method) => {
      guideMethod = method;
      guidePage().then(() =>
        byId('guide-page').querySelector('[aria-pressed=true]')?.focus({ preventScroll: true }),
      );
    },
    () => navigate(false),
    state.hingeSettings,
  );
}
function navigate(showGuide) {
  stop();
  guide = showGuide;
  byId('studio').hidden = guide;
  byId('guide-page').hidden = !guide;
  byId('studio-nav').classList.toggle('active', !guide);
  byId('guide-nav').classList.toggle('active', guide);
  byId('studio-nav').setAttribute('aria-current', guide ? 'false' : 'page');
  byId('guide-nav').setAttribute('aria-current', guide ? 'page' : 'false');
  if (guide) guidePage();
  else keepPatternVisible();
  window.scrollTo({ top: 0 });
}
function switchLanguage(lang) {
  if (state.lang === lang) return;
  state.lang = lang;
  languageUI();
  drawPreview();
  drawPatternList();
  if (guide) guidePage();
  persist();
}
async function share() {
  const url = designURL();
  try {
    if (!navigator.clipboard) throw new Error('Clipboard unavailable');
    await navigator.clipboard.writeText(url);
    toast(t('copied'));
  } catch {
    byId('share-content').innerHTML =
      dialogHead('share-title', t('shareTitle')) +
      '<p class="hint">' +
      t('shareHelp') +
      '</p><input class="share-url" id="share-url" readonly aria-label="URL">';
    byId('share-url').value = url;
    showDialog(byId('share-dialog'));
    byId('share-url').focus();
    byId('share-url').select();
  }
}
const largeView = document.createElement('dialog');
largeView.className = 'large-view';
largeView.setAttribute('aria-labelledby', 'sim-title');
document.body.append(largeView);
const card = byId('sim-card'),
  bench = card.parentElement;
function expandView() {
  if (largeView.open) {
    largeView.close();
    return;
  }
  largeView.append(card);
  largeView.showModal();
  byId('expand').innerHTML = icon('collapse');
  tooltip(byId('expand'), t('collapse'));
}
largeView.addEventListener('close', () => {
  bench.prepend(card);
  byId('expand').innerHTML = icon('expand');
  tooltip(byId('expand'), t('expand'));
  byId('expand').focus();
});
byId('metric-values').onclick = (e) => {
  const chip = e.target.closest('[data-metric]');
  if (!chip) return;
  metricKey = metricKey === chip.dataset.metric ? null : chip.dataset.metric;
  stats();
  byId('metric-values')
    .querySelector('[data-metric=' + chip.dataset.metric + ']')
    .focus({ preventScroll: true });
};
byId('target-select').onchange = (e) => chooseTarget(e.target.value);
byId('viewport-mode').onchange = (e) => chooseView(e.target.value);
byId('kit-pose-row').onchange = (e) => {
  if (e.target.name !== 'kit-pose') return;
  setKitPose(e.target.value);
  updateViewport();
  persist();
};
byId('preview-hinge-sample').onclick = () => {
  chooseView('hinge', true);
  byId('model-canvas').focus();
};
const tuningFields = byId('hinge-fields');
function changeHingeStyle(style) {
  applyHingeSettings(normalizeHingeSettings({ style }));
  showHingeSettings(state.hingeSettings, state.lang);
}
byId('hinge-style').onchange = (e) => {
  stop();
  setViewMode('hinge', state.viewSample);
  changeHingeStyle(e.target.value);
};
function applyHingeSettings(settings) {
  state.hingeSettings = settings;
  clearReadyDownload();
  updateMinimumForDesign();
  drawPreview();
  persist();
}
tuningFields.addEventListener('change', (e) => {
  const select = e.target, key = select.dataset.hingeParam;
  if (select.tagName === 'SELECT' && key) {
    applyHingeSettings(normalizeHingeSettings({ ...state.hingeSettings, [key]: select.value }));
  }
});
tuningFields.addEventListener('input', (e) => {
  const input = e.target, key = input.dataset.hingeParam;
  if (!key) return;
  const message = byId('hinge-validation');
  if (!input.validity.valid) {
    const bounds = hingeSettingFields(state.hingeSettings.style)[key];
    message.textContent = t('hingeParamRange').replace('{min}', bounds.min)
      .replace('{max}', bounds.max).replace('{step}', bounds.step);
    message.hidden = false;
    input.setAttribute('aria-invalid', 'true');
    return;
  }
  input.removeAttribute('aria-invalid');
  message.hidden = true;
  if (state.hingeSettings[key] !== input.valueAsNumber) {
    applyHingeSettings(normalizeHingeSettings({ ...state.hingeSettings, [key]: input.valueAsNumber }));
  }
});
tuningFields.addEventListener('focusout', (e) => {
  const input = e.target;
  if (input.dataset.hingeParam && !input.validity.valid) {
    input.value = state.hingeSettings[input.dataset.hingeParam];
    input.removeAttribute('aria-invalid');
    byId('hinge-validation').hidden = true;
  }
});
byId('hinge-reset').onclick = () => {
  changeHingeStyle(state.hingeSettings.style);
};
byId('pattern-clear').onclick = () => {
  if (state.patterns.length) {
    state.patterns = [];
    state.progress = 0;
  } else {
    state.patterns = libraryPatterns();
    if (!state.patterns.includes(state.model)) state.model = state.patterns[0];
    state.progress = 100;
  }
  refreshDesign();
};
configureEdgeInput(byId('design-size'));
byId('design-use-minimum').onclick = restoreMinimum;
byId('design-size').oninput = (e) => {
  e.target.dataset.editing = '1';
  if (e.target.validity.valid) {
    setManualEdge(Number(e.target.value));
    drawPreview();
    persist();
  }
};
byId('design-size').onchange = (e) => {
  delete e.target.dataset.editing;
  if (!e.target.validity.valid) {
    e.target.reportValidity();
    e.target.value = state.edge;
    toast(t('invalidSize'));
  }
};
byId('lang-ja').onclick = () => switchLanguage('ja');
byId('lang-en').onclick = () => switchLanguage('en');
byId('studio-nav').onclick = () => navigate(false);
byId('guide-nav').onclick = () => navigate(true);
byId('brand').onclick = (e) => {
  if (!e.ctrlKey && !e.metaKey) {
    e.preventDefault();
    navigate(false);
  }
};
byId('play').onclick = play;
byId('progress').oninput = (e) => {
  stop();
  setProgress(Number(e.target.value));
};
byId('progress').onchange = persist;
byId('share').onclick = share;
byId('expand').onclick = expandView;
byId('zoom-in').onclick = () => viewport.zoomBy(1.2);
byId('zoom-out').onclick = () => viewport.zoomBy(1 / 1.2);
byId('reset-view').onclick = viewport.resetView;

byId('edit-open').onclick = () => {
  drawEditor();
  showDialog(byId('editor-dialog'));
};
byId('export-open').onclick = () => {
  drawExport();
  showDialog(byId('export-dialog'));
};
byId('export-content').onclick = (e) => {
  const btn = e.target.closest('[data-format]');
  if (btn) {
    const format = btn.dataset.format;
    if (format !== state.format) {
      state.format = format;
      chooseView(format === 'pdf' ? 'fold' : format === 'solid' ? 'solid' : state.method);
    }
    drawExport();
    byId('export-content').querySelector('[aria-pressed=true]').focus();
  }
};
document.addEventListener('click', (e) => {
  const close = e.target.closest('[data-close]');
  if (close) close.closest('dialog').close();
  if (e.target instanceof HTMLDialogElement && e.target.open) {
    const box = e.target.getBoundingClientRect();
    if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom)
      e.target.close();
  }
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden && animation) {
    stop();
    persist();
  }
});
applyIcons();
initStudioControls();
showHingeSettings(state.hingeSettings, state.lang);
languageUI();
syncModel();
keepPatternVisible();
byId('studio-nav').setAttribute('aria-current', 'page');
