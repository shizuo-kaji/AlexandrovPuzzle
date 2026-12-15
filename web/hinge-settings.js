// All distances are in millimeters. The largest bore leaves at least 0.45 mm
// of floor under the low axis, including the extra space for bridge sag.
export const HINGE_SETTINGS = {
  radialClearance: { min: 0.20, max: 0.55, step: 0.05, default: 0.45 },
  axialGap: { min: 0.25, max: 0.80, step: 0.05, default: 0.50 },
  bottomRelief: { min: 0, max: 0.20, step: 0.05, default: 0.15 },
  // The low-axis roof sweeps a radius of 2.87 mm when its neighbor folds.
  panelGap: { min: 6.0, max: 7.2, step: 0.1, default: 6.2 },
};

const straightPinFields = {
  // Diameter correction relative to the pin. Negative values preload the
  // split bearing when the printed pin is fitted.
  boreOffset: { min: -0.10, max: 0.15, step: 0.05, default: -0.05 },
};
const snapConeFields = {
  boreOffset: { ...straightPinFields.boreOffset, min: -0.15, default: -0.10 },
};
const rpinFields = {
  plateLayout: { options: ['single', 'two-plate'], default: 'single' },
  coneProfile: { options: ['compact', 'standard'], default: 'compact' },
  mouseEars: { options: ['on', 'off'], default: 'on' },
};
// Keep the straight pin's original key for saved designs and shared URLs.
export const HINGE_STYLES = Object.freeze(['rpin', 'standard', 'cone', 'filament', 'sprung']);

export function hingeSettingFields(style = 'standard') {
  if (!HINGE_STYLES.includes(style)) throw new RangeError('Unknown hinge style: ' + style);
  if (style === 'cone') return snapConeFields;
  if (style === 'rpin') return rpinFields;
  // The sprung-cheek joint keeps the dimensions tested in print.
  if (style === 'sprung') return {};
  return style === 'standard' ? HINGE_SETTINGS : straightPinFields;
}

export function normalizeHingeSettings(settings = {}) {
  const { style = 'standard' } = settings;
  const result = { style };
  for (const [key, spec] of Object.entries(hingeSettingFields(style))) {
    if (spec.options) {
      const value = settings[key] === undefined ? spec.default : settings[key];
      if (!spec.options.includes(value)) {
        throw new RangeError(`Invalid hinge setting ${key}: expected ${spec.options.join(' or ')}.`);
      }
      result[key] = value;
      continue;
    }
    const { min, max, step, default: fallback } = spec;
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

export const DEFAULT_HINGE_SETTINGS = Object.freeze(normalizeHingeSettings());
export const STUDIO_HINGE_SETTINGS = Object.freeze(normalizeHingeSettings({ style: 'rpin' }));
