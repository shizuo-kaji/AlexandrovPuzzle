import { ALL_PATTERNS, PATTERNS, getPattern } from './geometry.js';
import { DEFAULT_EDGE_MM, isValidEdge } from './dimensions.js';
import {
  DEFAULT_HINGE_SETTINGS, HINGE_STYLES, STUDIO_HINGE_SETTINGS, hingeSettingFields, normalizeHingeSettings,
} from './hinge-settings.js';

const storageKey = 'alexandrov-puzzle.design.v3';
const defaultTarget = getPattern('C0');
const defaultOverlays = ['T1', 'P1m', 'O0m'];
const allIds = (p) => p.creases.map((c) => c.id);
const allFolds = (p) => new Set(allIds(p));
function loadSaved() {
  try {
    return JSON.parse(localStorage.getItem(storageKey)) || {};
  } catch {
    return {};
  }
}
function readEdits(encoded) {
  const result = {};
  for (const item of (encoded || '').split(',')) {
    const [id, folds] = item.split('~');
    if (getPattern(id) && folds !== undefined) result[id] = folds.split('.');
  }
  return result;
}
const viewModes = ['fold', 'solid', 'hinge', 'tape', 'magnet', 'snap'];
export const hasFitSample = (mode) => ['hinge', 'magnet', 'snap'].includes(mode);
export const isKitView = (mode) => ['hinge', 'tape', 'magnet', 'snap'].includes(mode);
function kitPresentation(mode, pose) {
  if (pose === 'assembled' && isKitView(mode)) return 'assembled';
  if (pose === 'sample' && hasFitSample(mode)) return 'sample';
  return 'bed';
}
function restoreHingeSettings(saved, params) {
  const fallbackStyle = params ? DEFAULT_HINGE_SETTINGS.style : STUDIO_HINGE_SETTINGS.style;
  const storedStyle = params ? params.get('style') : saved?.style;
  const style = HINGE_STYLES.includes(storedStyle) ? storedStyle : fallbackStyle;
  const settings = normalizeHingeSettings({ style });
  for (const key of Object.keys(hingeSettingFields(style))) {
    const raw = params ? params.get(key) : saved?.[key];
    if (typeof raw !== 'number' && (typeof raw !== 'string' || !raw.trim())) continue;
    try {
      settings[key] = normalizeHingeSettings({ style, [key]: raw })[key];
    } catch {
      // Keep the default for obsolete or malformed fields in a saved design.
    }
  }
  return settings;
}
function start() {
  const saved = loadSaved(),
    q = new URL(location.href).searchParams,
    shared = q.has('pattern');
  const model = getPattern(shared ? q.get('pattern') : saved.pattern) || defaultTarget;
  const initialOverlays = shared ? (q.get('overlay') || '').split('.') : saved.overlay || defaultOverlays;
  const empty = shared ? q.get('empty') === '1' : saved.empty === true;
  const overlays = Array.isArray(initialOverlays) ? initialOverlays.map(getPattern).filter(Boolean) : [];
  const patterns = empty ? [] : [...new Set([model, ...overlays])];
  const remembered = shared ? (q.get('mirrorCards') || '').split('.') : saved.mirrorCards;
  const mirrorCards = new Set(Array.isArray(remembered) ? remembered.filter((id) => getPattern(id + 'm')) : []);
  for (const p of patterns) if (p.id.endsWith('m')) mirrorCards.add(p.id.slice(0, -1));
  const edits = shared ? readEdits(q.get('edit')) : saved.edits || {};
  if (shared && q.has('folds')) edits[model.id] = q.get('folds').split('.');
  const selections = new Map(
    ALL_PATTERNS.map((p) => [
      p.id,
      Array.isArray(edits[p.id])
        ? new Set(allIds(p).filter((id) => edits[p.id].includes(id)))
        : allFolds(p),
    ]),
  );
  const edge = Number(shared ? q.get('mm') : saved.edge);
  const storedMode = shared ? q.get('size') : saved.edgeMode;
  // Older designs recorded 60 mm even when the user never edited the field.
  const custom = storedMode === 'manual' || (storedMode !== 'auto' && edge !== DEFAULT_EDGE_MM && edge !== 60);
  const edgeMode = isValidEdge(edge) && custom ? 'manual' : 'auto';
  const progress = shared ? (q.has('pose') ? Number(q.get('pose')) : 100) : saved.progress;
  const lang = q.get('lang') || saved.lang || (navigator.language.startsWith('ja') ? 'ja' : 'en');
  const view = shared ? q.get('view') : saved.viewMode;
  const viewMode = viewModes.includes(view) ? view : 'fold';
  const sample = shared ? q.get('sample') === '1' : saved.viewSample;
  const assembled = shared ? q.get('assembled') === '1' : saved.viewAssembled;
  return {
    model,
    patterns,
    mirrorCards,
    selections,
    edge: isValidEdge(edge) ? edge : DEFAULT_EDGE_MM,
    edgeMode,
    progress: empty ? 0 : Number.isFinite(progress) ? Math.max(0, Math.min(100, progress)) : 100,
    lang: lang === 'ja' ? 'ja' : 'en',
    viewMode,
    kitPose: kitPresentation(viewMode, sample ? 'sample' : assembled ? 'assembled' : 'bed'),
    get viewSample() { return this.kitPose === 'sample'; },
    hingeSettings: restoreHingeSettings(saved.hingeSettings, shared ? q : null),
    format: viewMode === 'fold' ? 'pdf' : viewMode === 'solid' ? 'solid' : 'kit',
    fileType: 'stl',
    method: ['fold', 'solid'].includes(viewMode) ? 'hinge' : viewMode,
    paper: (shared ? q.get('paper') : saved.paper) === 'Letter' ? 'Letter' : 'A4',
    get selected() {
      return this.patterns.length ? this.selections.get(this.model.id) : new Set();
    },
    set selected(value) {
      this.selections.set(this.model.id, value);
    },
    get overlays() {
      return this.patterns.filter((p) => p !== this.model);
    },
  };
}
export const state = start();
export function linesFor(p) {
  return p.creases.filter((c) => state.selections.get(p.id).has(c.id));
}
export function overlayLayers() {
  return state.overlays.map((p) => ({ ...p, creases: linesFor(p) }));
}
export function full() {
  return state.patterns.length > 0 && state.selected.size === state.model.creases.length;
}
export function setViewMode(mode, sample = false) {
  if (!viewModes.includes(mode)) return;
  state.viewMode = mode;
  setKitPose(sample ? 'sample' : state.kitPose === 'assembled' ? 'assembled' : 'bed');
  if (mode === 'fold') return;
  state.format = mode === 'solid' ? 'solid' : 'kit';
  if (state.format === 'kit') state.method = mode;
}
export function setKitPose(pose) {
  state.kitPose = kitPresentation(state.viewMode, pose);
}
export function fabricationRequest(couponOnly = false) {
  const { model, patterns, format, method, fileType, edge, lang, paper, hingeSettings } = state;
  return {
    target: model.id,
    patterns: patterns.map((p) => p.id),
    selections: Object.fromEntries(patterns.map((p) => [p.id, linesFor(p).map((c) => c.id)])),
    format, method, fileType, edgeMm: edge, lang, paper, couponOnly,
    ...(format === 'kit' && method === 'hinge' ? { hingeSettings: { ...hingeSettings } } : {}),
  };
}
export function setManualEdge(edge) {
  state.edge = edge;
  state.edgeMode = 'manual';
}
export function useMinimumEdge(minimum) {
  state.edgeMode = 'auto';
  state.edge = minimum;
}
export function resolveMinimumEdge(minimum) {
  if (state.edgeMode === 'auto') state.edge = minimum;
}
export function applyHingeDesign({ patterns, edgeMm }) {
  state.patterns = patterns.map(getPattern);
  state.model = state.patterns[0];
  for (const p of state.patterns) state.selections.set(p.id, allFolds(p));
  for (const p of state.patterns) rememberOrientation(p);
  useMinimumEdge(edgeMm);
  state.progress = 100;
  setViewMode('hinge');
}
function rememberOrientation(p) {
  if (p.id.endsWith('m')) state.mirrorCards.add(p.id.slice(0, -1));
  else state.mirrorCards.delete(p.id);
}
export function libraryPatterns() {
  return PATTERNS.flatMap((original) => {
    const mirror = getPattern(original.id + 'm');
    if (!mirror) return [original];
    const active = [original, mirror].filter((p) => state.patterns.includes(p));
    return active.length ? active : [state.mirrorCards.has(original.id) ? mirror : original];
  });
}
export function setPatternMirror(p, mirrored) {
  const baseId = p.id.replace(/m$/, '');
  const next = getPattern(baseId + (mirrored ? 'm' : ''));
  if (!next || next === p) return;
  rememberOrientation(next);
  const index = state.patterns.indexOf(p);
  if (index < 0) return;
  if (state.patterns.includes(next)) {
    // A sheet can include both hands with different edits on each one.
    state.patterns.splice(index, 1);
  } else {
    state.patterns[index] = next;
    state.selections.set(next.id, new Set(state.selections.get(p.id)));
  }
  if (state.model === p) state.model = next;
}
export function togglePattern(p) {
  rememberOrientation(p);
  if (state.patterns.includes(p)) {
    state.patterns = state.patterns.filter((q) => q !== p);
    if (p === state.model && state.patterns.length) state.model = state.patterns[0];
  } else {
    if (!state.patterns.length) {
      state.model = p;
      state.progress = 100;
    }
    state.patterns.push(p);
  }
  if (!state.patterns.length) state.progress = 0;
}
function editedFolds() {
  return Object.fromEntries(
    state.patterns
      .filter((p) => linesFor(p).length !== p.creases.length)
      .map((p) => [p.id, [...state.selections.get(p.id)]]),
  );
}
export function designURL() {
  const url = new URL(location.href);
  url.hash = '';
  url.search = '';
  const q = url.searchParams;
  q.set('pattern', state.model.id);
  q.set('lang', state.lang);
  q.set('mm', state.edge);
  q.set('size', state.edgeMode);
  if (!state.patterns.length) q.set('empty', '1');
  if (state.overlays.length) q.set('overlay', state.overlays.map((p) => p.id).join('.'));
  const idleMirrors = [...state.mirrorCards].filter((id) =>
    !state.patterns.some((p) => p.id === id || p.id === id + 'm'));
  if (idleMirrors.length) q.set('mirrorCards', idleMirrors.join('.'));
  const edits = Object.entries(editedFolds())
    .map(([id, ids]) => id + '~' + ids.join('.'))
    .join(',');
  if (edits) q.set('edit', edits);
  if (state.progress !== 100) q.set('pose', state.progress);
  if (state.paper !== 'A4') q.set('paper', state.paper);
  if (state.viewMode !== 'fold') q.set('view', state.viewMode);
  if (state.viewSample) q.set('sample', '1');
  if (state.kitPose === 'assembled') q.set('assembled', '1');
  const defaults = normalizeHingeSettings({ style: state.hingeSettings.style });
  if (defaults.style !== DEFAULT_HINGE_SETTINGS.style) q.set('style', defaults.style);
  for (const [key, value] of Object.entries(state.hingeSettings)) {
    if (value !== defaults[key]) q.set(key, value);
  }
  return url.href;
}
export function persist() {
  const data = {
    pattern: state.model.id,
    empty: !state.patterns.length,
    overlay: state.overlays.map((p) => p.id),
    mirrorCards: [...state.mirrorCards],
    edits: editedFolds(),
    edge: state.edge,
    edgeMode: state.edgeMode,
    lang: state.lang,
    paper: state.paper,
    progress: state.progress,
    viewMode: state.viewMode,
    viewSample: state.viewSample,
    viewAssembled: state.kitPose === 'assembled',
    hingeSettings: state.hingeSettings,
  };
  try {
    localStorage.setItem(storageKey, JSON.stringify(data));
  } catch {
    /* Storage is optional. */
  }
  if (new URL(location.href).searchParams.has('pattern')) history.replaceState(null, '', designURL());
}
