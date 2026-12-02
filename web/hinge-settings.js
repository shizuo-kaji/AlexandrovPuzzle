// All distances are in millimeters. The largest bore leaves at least 0.45 mm
// of floor under the low axis, including the extra space for bridge sag.
export const HINGE_SETTINGS = {
  radialClearance: { min: 0.20, max: 0.55, step: 0.05, default: 0.45 },
  axialGap: { min: 0.25, max: 0.80, step: 0.05, default: 0.50 },
  bottomRelief: { min: 0, max: 0.20, step: 0.05, default: 0.15 },
  // The low-axis roof sweeps a radius of 2.87 mm when its neighbor folds.
  panelGap: { min: 6.0, max: 7.2, step: 0.1, default: 6.2 },
};

export const DEFAULT_HINGE_SETTINGS = Object.freeze(Object.fromEntries(
  Object.entries(HINGE_SETTINGS).map(([key, spec]) => [key, spec.default]),
));

export function normalizeHingeSettings(settings = {}) {
  const result = {};
  for (const [key, { min, max, step, default: fallback }] of Object.entries(HINGE_SETTINGS)) {
    const raw = settings[key] === undefined ? fallback : settings[key];
    const value = typeof raw === 'number' || (typeof raw === 'string' && raw.trim()) ? Number(raw) : NaN;
    const ticks = (value - min) / step;
    if (!Number.isFinite(ticks) || value < min || value > max || Math.abs(ticks - Math.round(ticks)) > 1e-7) {
      throw new RangeError(`Invalid hinge setting ${key}: expected ${min}–${max} mm in steps of ${step} mm.`);
    }
    result[key] = Number(value.toFixed(2));
  }
  return result;
}
