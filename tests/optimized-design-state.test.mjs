import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_HINGE_SETTINGS, STUDIO_HINGE_SETTINGS, normalizeHingeSettings } from '../web/hinge-settings.js';
import { getPattern } from '../web/geometry.js';

test('fresh app load defaults to the 66 mm 4-shape R-pin design and round-trips through share links', async () => {
  const stored = new Map();
  globalThis.localStorage = { getItem: (k) => stored.get(k) ?? null, setItem: (k, v) => stored.set(k, v) };
  globalThis.history = { replaceState: (_s, _t, url) => { globalThis.location = new URL(url); } };
  globalThis.location = new URL('https://example.test/');
  const fresh = await import('../web/design.js?fresh-studio');
  assert.equal(fresh.state.model.id, 'C0');
  assert.deepEqual(fresh.state.patterns.map((p) => p.id), ['C0', 'T1', 'P1m', 'O0m']);
  assert.equal(fresh.state.edge, 66);
  assert.equal(fresh.state.edgeMode, 'auto');
  assert.deepEqual(fresh.state.hingeSettings, STUDIO_HINGE_SETTINGS);
  const url = fresh.designURL();
  assert.match(url, /style=rpin/);
  assert.equal(new URL(url).searchParams.get('coneProfile'), null);
  globalThis.location = new URL(url);
  const shared = await import('../web/design.js?fresh-studio-shared');
  assert.deepEqual(shared.state.patterns.map((p) => p.id), ['C0', 'T1', 'P1m', 'O0m']);
  assert.deepEqual(shared.state.hingeSettings, STUDIO_HINGE_SETTINGS);
});

test('each card mirrors its own folds and target, including sheets containing both orientations', async () => {
  globalThis.localStorage = { getItem: () => null, setItem() {} };
  globalThis.location = new URL('https://example.test/?pattern=T1&folds=F1&overlay=Q0m');
  const { state, libraryPatterns, setPatternMirror, togglePattern, designURL, applyHingeDesign } =
    await import('../web/design.js?card-mirrors');
  const ids = () => libraryPatterns().map((p) => p.id);
  const original = getPattern('T1'), mirror = getPattern('T1m');
  assert.ok(ids().includes('Q0m') && !ids().includes('Q0'));
  setPatternMirror(original, true);
  assert.deepEqual(state.patterns.map((p) => p.id), ['T1m', 'Q0m']);
  assert.equal(state.model, mirror);
  assert.deepEqual([...state.selected], ['F1']);
  assert.match(designURL(), /pattern=T1m/);
  setPatternMirror(getPattern('P0'), true);
  assert.ok(ids().includes('P0m'));
  assert.equal(state.patterns.length, 2);
  globalThis.location = new URL(designURL());
  assert.deepEqual((await import('../web/design.js?card-mirror-link')).libraryPatterns().map((p) => p.id), ids());

  togglePattern(original);
  assert.ok(ids().includes('T1') && ids().includes('T1m'));
  globalThis.location = new URL(designURL());
  assert.deepEqual((await import('../web/design.js?both-hands')).libraryPatterns().map((p) => p.id), ids());
  state.selections.set(original.id, new Set(['F2']));
  setPatternMirror(mirror, false);
  assert.equal(state.model, original);
  assert.deepEqual([...state.selected], ['F2']);
  assert.deepEqual(new Set(state.patterns.map((p) => p.id)), new Set(['T1', 'Q0m']));
  applyHingeDesign({ patterns: ['P1', 'O0m'], edgeMm: 39.8 });
  assert.ok(ids().includes('P1') && ids().includes('O0m') && !ids().includes('O0'));
});

test('print view and tuning round-trip through links and saved designs independently of invalid or old fields', async () => {
  const storage = new Map();
  globalThis.localStorage = {
    getItem: (key) => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, value),
  };
  globalThis.history = { replaceState: (_state, _title, url) => { globalThis.location = new URL(url); } };
  globalThis.location = new URL('https://example.test/?pattern=C0&lang=ja&view=hinge&sample=1&radialClearance=0.35&panelGap=6.8&axialGap=xyz');
  const design = await import('../web/design.js?tuning');
  const expected = { ...DEFAULT_HINGE_SETTINGS, radialClearance: 0.35, panelGap: 6.8 };
  assert.deepEqual(design.state.hingeSettings, expected);
  assert.deepEqual(design.fabricationRequest(true).hingeSettings, expected);
  design.persist();
  assert.equal(globalThis.location.searchParams.get('axialGap'), null);
  for (const source of ['shared', 'saved']) {
    if (source === 'saved') globalThis.location = new URL('https://example.test/');
    const reopened = await import('../web/design.js?tuning-' + source);
    assert.equal(reopened.state.viewMode, 'hinge');
    assert.equal(reopened.state.viewSample, true);
    assert.equal(reopened.state.format, 'kit');
    assert.deepEqual(reopened.state.hingeSettings, expected);
  }
  design.setViewMode('tape', true);
  assert.equal(design.state.viewSample, false);
  assert.equal(design.fabricationRequest().hingeSettings, undefined);
  globalThis.location = new URL('https://example.test/?pattern=C0&view=obsolete&sample=1');
  const legacy = await import('../web/design.js?tuning-legacy');
  assert.equal(legacy.state.viewMode, 'fold');
  assert.equal(legacy.state.viewSample, false);
  assert.deepEqual(legacy.state.hingeSettings, DEFAULT_HINGE_SETTINGS);
});

test('a shared assembled view restores its target, keeps fabrication flat, and switches directly to a sample', async () => {
  const saved = new Map();
  globalThis.localStorage = { getItem: (k) => saved.get(k), setItem: (k, v) => saved.set(k, v) };
  globalThis.location = new URL('https://example.test/?pattern=T0m&overlay=C0.Q1&view=hinge&assembled=1&lang=en');
  globalThis.history = { replaceState: (_s, _t, url) => { globalThis.location = new URL(url); } };
  const design = await import('../web/design.js?assembled-share');
  assert.equal(design.state.kitPose, 'assembled');
  assert.equal(design.state.model.id, 'T0m');
  assert.equal(design.fabricationRequest().assembled, undefined);
  design.persist();
  globalThis.location = new URL('https://example.test/');
  assert.equal((await import('../web/design.js?assembled-persist')).state.kitPose, 'assembled');
  design.setKitPose('sample');
  assert.equal(design.state.viewSample, true);
  assert.equal(new URL(design.designURL()).searchParams.has('assembled'), false);
  design.setKitPose('assembled');
  design.setViewMode('tape');
  assert.equal(design.state.kitPose, 'assembled');
  design.setViewMode('fold');
  assert.equal(design.state.kitPose, 'bed');
});

test('sample links and saved designs preserve the selected friction joint and diametral fit', async () => {
  const saved = new Map();
  globalThis.localStorage = { getItem: (k) => saved.get(k), setItem: (k, v) => saved.set(k, v) };
  globalThis.history = { replaceState: (_state, _title, url) => { globalThis.location = new URL(url); } };
  for (const style of ['cone', 'filament']) {
    globalThis.location = new URL('https://example.test/?pattern=C0&view=hinge&sample=1&lang=ja');
    const design = await import('../web/design.js?friction-' + style);
    const settings = normalizeHingeSettings({ style, boreOffset: 0.10 });
    design.state.hingeSettings = settings;
    design.persist();
    const link = design.designURL();
    for (const [index, url] of [link, 'https://example.test/'].entries()) {
      globalThis.location = new URL(url);
      const reopened = await import('../web/design.js?friction-' + style + '-' + index);
      assert.deepEqual(reopened.state.hingeSettings, settings);
      const request = reopened.fabricationRequest(reopened.state.viewSample);
      assert.equal(request.hingeSettings.style, style);
      assert.equal(request.hingeSettings.boreOffset, 0.10);
      assert.equal(request.couponOnly, true);
    }
  }
});

test('applying a search result restores full folds and preserves mixed pattern order in saved and shared designs', async () => {
  const storage = new Map();
  globalThis.localStorage = {
    getItem: (key) => storage.get(key) ?? null,
    setItem: (key, value) => storage.set(key, value),
  };
  globalThis.location = new URL('https://example.test/?pattern=Q0&overlay=T1m&folds=F1&mm=40&lang=en');
  globalThis.history = { replaceState: (_state, _title, url) => { globalThis.location = new URL(url); } };
  const design = await import('../web/design.js?edited');
  assert.equal(design.state.selected.size, 1);
  design.state.method = 'snap';
  const patterns = ['C0', 'T1m', 'Q0'];
  const edgeMm = 72.1;
  design.applyHingeDesign({ patterns, edgeMm });
  assert.equal(design.state.format, 'kit');
  assert.equal(design.state.method, 'hinge');
  function check(state) {
    assert.deepEqual(state.patterns.map((p) => p.id), patterns);
    assert.equal(state.model.id, patterns[0]);
    assert.equal(state.edge, edgeMm);
    for (const p of state.patterns) assert.deepEqual([...state.selections.get(p.id)], p.creases.map((c) => c.id));
  }
  check(design.state);
  design.persist();
  assert.equal(globalThis.location.href, design.designURL());
  check((await import('../web/design.js?shared')).state);
  globalThis.location = new URL('https://example.test/');
  check((await import('../web/design.js?saved')).state);
});

test('automatic dimensions follow the design while custom paper and print sizes survive reloads', async () => {
  const stored = new Map();
  globalThis.localStorage = {
    getItem: (key) => stored.get(key) ?? null,
    setItem: (key, value) => stored.set(key, value),
  };
  globalThis.history = { replaceState: (_state, _title, url) => { globalThis.location = new URL(url); } };
  let attempt = 0;
  async function open(query) {
    globalThis.location = new URL('https://example.test/' + query);
    return import('../web/design.js?edge=' + ++attempt);
  }
  const design = await open('?pattern=C0&overlay=P0.O0.T1&mm=60');
  design.resolveMinimumEdge(86.6);
  assert.equal(design.state.edge, 86.6);
  assert.equal(design.state.edgeMode, 'auto');
  design.resolveMinimumEdge(20);
  assert.equal(design.state.edge, 20);
  design.setManualEdge(25);
  design.resolveMinimumEdge(86.6);
  assert.equal(design.state.edge, 25);
  design.persist();
  const shared = await open(globalThis.location.search);
  const saved = await open('');
  for (const reloaded of [shared, saved]) {
    reloaded.resolveMinimumEdge(86.6);
    assert.equal(reloaded.state.edge, 25);
    assert.equal(reloaded.state.edgeMode, 'manual');
    reloaded.useMinimumEdge(86.6);
    reloaded.resolveMinimumEdge(39.8);
    assert.equal(reloaded.state.edge, 39.8);
  }
  for (const legacyEdge of [40, 150]) {
    const legacy = await open('?pattern=C0&mm=' + legacyEdge);
    legacy.resolveMinimumEdge(86.6);
    assert.equal(legacy.state.edge, legacyEdge);
    assert.equal(legacy.state.edgeMode, 'manual');
  }
});
