import { HINGE_STYLES, hingeSettingFields } from './hinge-settings.js';
import { strings } from './strings.js';

function hingeField(key, bounds, value, lang) {
  const field = document.createElement('div');
  const id = 'hinge-' + key;
  const label = document.createElement('label');
  const hint = document.createElement('p');
  label.htmlFor = id;
  label.dataset.i = key;
  hint.id = id + '-hint';
  hint.dataset.i = key + 'Hint';
  label.textContent = strings[lang][key];
  hint.textContent = strings[lang][key + 'Hint'];

  if (bounds.options) {
    field.className = 'hinge-field hinge-style-field';
    const select = document.createElement('select');
    select.id = id;
    select.dataset.hingeParam = key;
    select.setAttribute('aria-describedby', hint.id);
    for (const opt of bounds.options) {
      const option = document.createElement('option');
      option.value = opt;
      option.dataset.i = key + '_' + opt;
      option.textContent = strings[lang][option.dataset.i];
      select.append(option);
    }
    select.value = value;
    field.append(label, select, hint);
    return field;
  }

  field.className = 'hinge-field';
  const control = document.createElement('div');
  control.className = 'hinge-number';
  const input = document.createElement('input');
  input.type = 'number';
  input.id = id;
  input.required = true;
  input.min = bounds.min;
  input.max = bounds.max;
  input.step = bounds.step;
  input.defaultValue = bounds.default;
  input.value = value;
  input.dataset.hingeParam = key;
  input.setAttribute('aria-describedby', hint.id + ' ' + id + '-unit');
  const unit = document.createElement('span');
  unit.id = id + '-unit';
  unit.textContent = 'mm';
  control.append(input, unit);
  field.append(label, control, hint);
  return field;
}

export function fillHingeStyles(select, style, lang) {
  select.replaceChildren(...HINGE_STYLES.map((id) => {
    const option = document.createElement('option');
    option.value = id;
    option.dataset.i = 'hingeStyle_' + id;
    option.textContent = strings[lang][option.dataset.i];
    return option;
  }));
  select.value = style;
}

export function showHingeSettings(settings, lang) {
  const { style } = settings;
  fillHingeStyles(document.getElementById('hinge-style'), style, lang);
  const hint = document.getElementById('hinge-style-hint');
  hint.dataset.i = 'hingeHint_' + style;
  hint.textContent = strings[lang][hint.dataset.i];
  const fields = document.getElementById('hinge-fields');
  fields.replaceChildren(...Object.entries(hingeSettingFields(style)).map(
    ([key, bounds]) => hingeField(key, bounds, settings[key], lang),
  ));
  document.getElementById('hinge-validation').hidden = true;
}

export function initStudioControls() {
  const tabs = [...document.querySelectorAll('#design-tabs [role="tab"]')];
  function selectTab(selected) {
    for (const tab of tabs) {
      const active = tab === selected;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      document.getElementById(tab.getAttribute('aria-controls')).hidden = !active;
    }
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', (event) => {
      let index;
      switch (event.key) {
        case 'ArrowLeft': index = (i - 1 + tabs.length) % tabs.length; break;
        case 'ArrowRight': index = (i + 1) % tabs.length; break;
        case 'Home': index = 0; break;
        case 'End': index = tabs.length - 1; break;
        default: return;
      }
      event.preventDefault();
      selectTab(tabs[index]);
      tabs[index].focus();
    });
  });
}
