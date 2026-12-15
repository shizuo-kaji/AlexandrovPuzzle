import { OUTLINE } from './geometry.js';
import { add, center, containsPoint, dot, next, norm, onSegment, scale, sub, triangulate, turn, unit } from './geometry/polygons.js';
import { foldedFrameAt } from './folded-print.js';
import { latchPlans } from './snap-latch-plan.js';
import { tabSweep } from './snap-latch-sweep.js';
import { foreignTabCollision } from './snap-tab-clearance.js';
import { coneRoofAboveAxis, snapConeProjection, snapPanelSetback, snapPocketDepth } from './snap-cones.js';
import {
  tabHalfWidth, slotHalfWidth, slotLead, tabSections, printTab, tabDimple,
  padDepth, padHeight, padTip, guideTip, springRoot, springWidth, springRelief,
} from './snap-edge-key.js';

const minWeb = 0.80, notchWall = 1.85, maxDepth = 4.30;

function distance(p, a, b) {
  const d = sub(b, a);
  const t = Math.min(1, Math.max(0, dot(sub(p, a), d) / dot(d, d)));
  return norm(sub(p, add(a, scale(d, t))));
}
function tooClose(a, b, c, d, clearance = minWeb) {
  if (turn(a, b, c) * turn(a, b, d) < 0 && turn(c, d, a) * turn(c, d, b) < 0) return true;
  return Math.min(distance(a, c, d), distance(b, c, d), distance(c, a, b), distance(d, a, b)) < clearance;
}
function conflicts(left, right, clearance = minWeb) {
  return containsPoint(left, right[0]) || containsPoint(right, left[0]) ||
    left.some((a, i) => right.some((b, j) => tooClose(a, next(left, i), b, next(right, j), clearance)));
}
function mountAt(panels, a, b, edge, t, role, depth = 1.3, hand = 1) {
  const v = unit(sub(b, a)), n = [-v[1], v[0]], mouth = add(a, scale(sub(b, a), t));
  const xy = (s, u) => add(mouth, add(scale(v, s), scale(n, u)));
  const width = role === 'female' ? slotHalfWidth + slotLead : tabHalfWidth;
  const outerSlit = slotHalfWidth + springWidth + springRelief;
  const outline = role === 'female' ? [[-width, snapPanelSetback], [-width, depth], [slotHalfWidth - springRelief, depth],
    [slotHalfWidth - springRelief, springRoot], [outerSlit, springRoot], [outerSlit, snapPanelSetback]] :
    [[-width, snapPanelSetback], [-width, depth], [width, depth], [width, snapPanelSetback]];
  const cut = outline.map(([s, u]) => xy(hand * s, u));
  const clearance = role === 'female' ? notchWall : minWeb;
  for (const panel of panels) {
    const side = panel.sides.find((s) => onSegment(mouth, s.a, s.b) && dot(sub(s.b, s.a), v) > 0);
    if (!side) continue;
    if (!cut.slice(1, -1).every((p) => containsPoint(panel.ring, p))) continue;
    if (panel.sides.some((s) => (s !== side &&
      cut.some((q, j) => tooClose(q, next(cut, j), s.start, s.end, clearance))) ||
      [...s.slots, ...s.pockets].some((p) => conflicts(cut, p, clearance)) ||
      s.hubFootprints?.some((foot) => conflicts(cut, foot, 0.30)))) continue;
    return { panel, side, edge, t, role, mouth, v, n, xy, depth, cut, clearance, hand,
      ears: role === 'male' ? [[-tabHalfWidth, tabHalfWidth, 0, false]] : [] };
  }
}

// A box follows each physical ear in the same rigid panel frame as the STL.
// Include the tapered tip in the axial envelope and reserve 0.15 mm between
// unrelated fittings; the two active mating faces intentionally engage.
function box(map, origin, v, n, l, r, port, socket, axisZ, tabBounds) {
  const projection = tabBounds ? 0 : snapConeProjection;
  const from = l - (!socket && port === l ? projection : 0), to = r + (!socket && port === r ? projection : 0);
  const o = map(origin), axes = [unit(sub(map(add(origin, v)), o)), unit(sub(map(add(origin, n)), o)), unit(sub(map(origin, 1), o))];
  const lo = [from, tabBounds ? tabBounds.tip : -1.50, -axisZ];
  const hi = [to, tabBounds ? snapPanelSetback : snapPocketDepth, tabBounds ? tabBounds.top : coneRoofAboveAxis];
  const half = lo.map((x, i) => (hi[i] - x) / 2);
  const c = axes.reduce((p, ax, k) => add(p, scale(ax, (lo[k] + hi[k]) / 2)), o);
  return { c, axes, half, radius: norm(half) };
}
function overlap(a, b) {
  const d = sub(b.c, a.c);
  if (dot(d, d) > (a.radius + b.radius + 0.15) ** 2) return false;
  return ![...a.axes, ...b.axes].some((v) => {
    const extent = (o) => o.half.reduce((s, h, k) => s + h * Math.abs(dot(v, o.axes[k])), 0);
    return Math.abs(dot(d, v)) > extent(a) + extent(b) + 0.15;
  });
}

function obstacles(panels, targets, modules, mm, axisZ) {
  const centers = panels.map((p) => scale(center(triangulate(p.loop)[0].map((i) => p.loop[i])), 1 / mm));
  return targets.flatMap((target) => [0, 0.25, 0.5, 0.75, 0.875, 0.95, 0.98, 1].map((step) => {
    const at = foldedFrameAt(target, mm, step);
    const maps = new Map(panels.map((p, i) => [p, at(centers[i])]));
    const internal = modules.flatMap(({ joint, module }) => module.ears.map(([owner, lo, hi, port, socket]) => {
      const v = unit(sub(owner.b, owner.a)), n = [-v[1], v[0]];
      return { ...box(maps.get(owner.panel), joint.a, joint.direction, n, lo, hi, port, socket, axisZ), module };
    }));
    return { target: target.id, step, maps, internal };
  }));
}
function sameSite(a, b) { return a.edge === b.edge && a.t === b.t && a.role === b.role; }

function printMounts(sites, axisHeight, flatTab = false) {
  const modules = [];
  for (const m of sites) {
    if (m.role === 'male') printTab(m, axisHeight, flatTab);
    else {
      const w = slotHalfWidth, outer = w + slotLead, back = m.depth;
      const round = 0.22, end = springRoot, relief = springRelief;
      // The protected strip between the two slots flexes sideways. Its
      // rounded root remains part of the original sheet. Keep the central
      // stock behind the tab as the stop, cutting deeply only near the spring.
      const ordered = (points) => (m.hand === 1 ? points : points.toReversed()).map(([s, u]) => m.xy(m.hand * s, u));
      const pocket = ordered([[-outer, snapPanelSetback], [-w, 0.55], [-w, 1.50], [-w, back], [w - relief, back],
        [w - relief, end - round], [w - relief + round, end], [w - round, end], [w, end - round],
        [w, 1.50], [w, 0.55], [outer, snapPanelSetback]]);
      const near = w + springWidth, far = near + relief;
      const slit = ordered([[near, snapPanelSetback], [near, end - round], [near + round, end],
        [far - round, end], [far, end - round], [far, snapPanelSetback]]);
      m.side.slots.push(pocket, slit);
      (m.side.detentCuts ??= new Set()).add(pocket).add(slit);
      // Guide the tab from either face of the sheet. The opposite, fixed
      // land limits axial play only next to the detent at the seated end.
      function pad(index, tip, reverse) {
        const start = m.hand === 1 ? index : pocket.length - index - 2;
        (m.panel.edgePads ??= new Map()).set(pocket[start], (tris, base) => {
          const lands = [[0.97, 0.42], [0.77, 0.42], [0.77, 0.62], [0.97, 0.62]];
          const top = ((m.hand === 1) === reverse ? [lands[1], lands[0], lands[3], lands[2]] : lands)
            .map(([u, z]) => m.panel.place([...m.xy(m.hand * tip, u), z]));
          for (const [i, a] of base.entries()) {
            const j = (i + 1) % 4;
            tris.push([a, base[j], top[j]], [a, top[j], top[i]]);
          }
          tris.push([top[0], top[1], top[2]], [top[0], top[2], top[3]]);
        });
      }
      pad(1, -guideTip, true);
      pad(9, padTip, false);
      (m.side.rimClearances ??= []).push(m.rim.map((s) => m.xy(s, 0)));
    }
    if (m.ears.length) modules.push({ perimeter: true, joint: { a: m.mouth, direction: m.v },
      module: { ears: m.ears.map((e) => [m, ...e]) } });
  }
  return modules;
}

function describeMount(m, panels) {
  return { edge: m.edge, t: m.t, role: m.role, mouth: m.mouth, panel: panels.indexOf(m.panel) + 1,
    direction: m.v, inward: m.n, slots: [],
    springSide: m.role === 'female' ? m.hand : undefined,
    notchDepth: m.role === 'female' ? m.depth - snapPanelSetback : undefined };
}

// Fold the two tabs over the center panel until their parallel edges meet.
// Both mouths lie beyond its end so either hinge can also turn a full 180°.
export function addCouponLatch(panels, axisHeight) {
  const latchY = Math.max(...panels[1].loop.map(([, y]) => y)) + 3;
  const ends = [[panels[0], 3, 'male'], [panels[2], 1, 'female']];
  const sites = ends.map(([panel, edge, role]) => {
    const { a, b } = panel.sides[edge], t = (latchY - a[1]) / (b[1] - a[1]);
    const m = mountAt([panel], a, b, edge, t, role, 1.3, role === 'female' ? -1 : 1);
    if (!m) throw new RangeError('The sample tab needs more room for its perimeter latch.');
    return m;
  });
  // The two sample leaves meet symmetrically in a triangular section.
  const offset = panels[2].sides[1].a[0] - panels[1].sides[1].a[0];
  const base = panels[1].sides[1].a[0] - panels[1].sides[0].a[0];
  const leafAngle = Math.acos(-base / (2 * offset)), dihedral = 2 * leafAngle - Math.PI;
  // The top of the wedge is its deepest point along the receiving panel.
  const reach = Math.max(...tabSections(axisHeight).flatMap(([, section]) => section.map(([u, z]) =>
    u * Math.cos(dihedral) + (z - axisHeight) * Math.sin(dihedral))));
  const { a, b } = sites[1].side;
  sites[1] = mountAt([sites[1].panel], a, b, sites[1].edge, sites[1].t, 'female', Math.max(1.75, reach + 0.35), -1);
  const u = padDepth * Math.cos(dihedral) + (padHeight - axisHeight) * Math.sin(dihedral);
  const z = axisHeight + padDepth * Math.sin(dihedral) - (padHeight - axisHeight) * Math.cos(dihedral);
  const dimple = tabDimple([u, z], axisHeight, false);
  if (!dimple) throw new RangeError('The coupon detent has no matching seat on its tab.');
  sites[0].dimples = [{ ...dimple, side: 1 }];
  sites[1].rim = [-tabHalfWidth - 0.25, tabHalfWidth + 0.25];
  const latches = [{ target: '△', label: 'A', mounts: sites.map((m) => describeMount(m, panels)) }];
  return { latches, modules: printMounts(sites, axisHeight), omitted: new Set() };
}

export function addPerimeterLatches(panels, targets, edgeMm, axisHeight, essential, extra) {
  if (!targets.length) return { latches: [], modules: [], omitted: new Set() };
  // For nets folding into parallel layers, a plain plate-height tongue
  // reaches the adjoining sheet while clearing the layer above it.
  const flatTab = targets.every((t) => t.creases.every((c) => Math.abs(Math.sin(c.angle)) < 1e-8));
  const profile = tabSections(axisHeight, flatTab).flatMap(([, ring]) => ring);
  const tabBounds = { tip: Math.min(...profile.map(([u]) => u)), top: Math.max(...profile.map(([, z]) => z)) - axisHeight };
  const optional = new Set(extra.map(({ module }) => module));
  const poses = obstacles(panels, targets, [...essential, ...extra], edgeMm, axisHeight), cache = new Map();
  function at(edge, t, role, depth) {
    const key = [edge, t, role, depth].join('/');
    if (cache.has(key)) return cache.get(key);
    let m = mountAt(panels, scale(OUTLINE[edge], edgeMm), scale(next(OUTLINE, edge), edgeMm), edge, t, role, depth);
    if (m) {
      m.excluded = new Set();
      for (const { module } of extra) {
        for (const [owner, pockets] of module.pockets) {
          if (owner.panel !== m.panel) continue;
          const cuts = owner === module.female ? [...pockets, ...module.slots] : pockets;
          // A raised gusset can back the surrounding sheet right up to a
          // notch. Only a cut in the sheet needs the full stock allowance.
          const nearSupport = owner === module.male && module.support && conflicts(m.cut, module.support, 0.30);
          if (nearSupport || cuts.some((q) => conflicts(m.cut, q, m.clearance))) m.excluded.add(module);
        }
      }
      m.bounds = poses.map(({ maps }) => m.ears.map((e) =>
        box(maps.get(m.panel), m.mouth, m.v, m.n, ...e, axisHeight, tabBounds)));
      const blocked = poses.some((p, i) => m.bounds[i].some((a) => p.internal.some((b) => {
        if (m.excluded.has(b.module) || !overlap(a, b)) return false;
        if (!optional.has(b.module)) return true;
        m.excluded.add(b.module);
        return false;
      })));
      if (blocked) m = null;
    }
    cache.set(key, m);
    return m;
  }
  const mount = (s) => at(s.edge, s.t, s.role);
  const sweep = tabSweep(targets, edgeMm, axisHeight, flatTab);
  const crossesPanel = foreignTabCollision(targets, panels, edgeMm, axisHeight, flatTab);
  // Prefer a full pair leaving every hinge intact. Where space is scarce,
  // allow a catch to replace only the supplementary bearings that it crosses.
  function* candidates() {
    const goal = (targets.length > 2 ? 1 : 2) * targets.length;
    const passes = targets.length === 2 ? [false, true] : [false];
    for (const fine of passes) {
      for (const allowOmission of extra.length ? [false, true] : [true]) {
        const fits = (edge, t, role) => {
          const m = at(edge, t, role);
          return m && (allowOmission || !m.excluded.size);
        };
        for (const plan of latchPlans(targets, edgeMm, fits, 2 * (slotHalfWidth + slotLead) + minWeb, fine)) {
          if (plan.latches.length === goal || (allowOmission && fine === passes.at(-1))) yield plan;
        }
      }
    }
  }
  for (const plan of candidates()) {
    if (!plan.latches.length) continue;
    const receivers = new Map(), dimples = new Map();
    let invalid = false;
    for (const { target, male, female } of plan.latches) {
      const f = mount(female), path = sweep(target, mount(male), f);
      if (path.guideBlocked || path.drift > 0.015 || path.contact < 0.24 || !path.dimple || path.depth + 0.35 > maxDepth ||
        crossesPanel(target, mount(male), f)) {
        invalid = true;
        break;
      }
      const seats = dimples.get(mount(male)) ?? [];
      const near = seats.find((d) => norm(sub(d.center, path.dimple.center)) < 1.30);
      if (near && norm(sub(near.center, path.dimple.center)) > 1e-4) { invalid = true; break; }
      if (!near) seats.push(path.dimple);
      dimples.set(mount(male), seats);
      const { depth, rim } = receivers.get(f) ?? { depth: 0, rim: [-tabHalfWidth, tabHalfWidth] };
      receivers.set(f, { depth: Math.max(depth, 1.75, path.depth + 0.35),
        rim: [Math.min(rim[0], path.rim[0]), Math.max(rim[1], path.rim[1])] });
    }
    if (invalid) continue;
    const sites = plan.sites.map((item) => {
      const m = mount(item);
      if (m.role === 'male') return { ...m, dimples: dimples.get(m) };
      const { depth, rim } = receivers.get(m);
      const sized = at(m.edge, m.t, m.role, depth);
      return sized && { ...sized, rim };
    });
    if (sites.some((m) => !m)) continue;
    if (sites.some((a, i) => sites.slice(i + 1).some((b) => {
      if (a.panel === b.panel) return conflicts(a.cut, b.cut, Math.max(a.clearance, b.clearance));
      if (!a.ears.length || !b.ears.length) return false;
      return a.bounds.some((boxes, j) => boxes.some((x) => b.bounds[j].some((y) => overlap(x, y))));
    }))) continue;
    return { latches: plan.latches.map(({ target, label, male, female }) =>
      ({ target, label, mounts: [male, female].map((s) => describeMount(sites.find((m) => sameSite(s, m)), panels)) })),
      modules: printMounts(sites, axisHeight, flatTab),
      omitted: new Set(sites.flatMap((m) => [...m.excluded])) };
  }
  throw new RangeError('The selected panels need more room for their integral perimeter latches.');
}
