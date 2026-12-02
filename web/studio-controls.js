import { HINGE_SETTINGS } from './hinge-settings.js';
import { strings } from './strings.js';

function hingeField(key, bounds) {
  const field = document.createElement('div');
  field.className = 'hinge-field';
  const label = document.createElement('label');
  const hint = document.createElement('p');
  const id = 'hinge-' + key;
  label.htmlFor = id;
  label.dataset.i = key;
  hint.id = id + '-hint';
  hint.dataset.i = key + 'Hint';
  const language = strings[document.documentElement.lang] || strings.ja;
  label.textContent = language[key];
  hint.textContent = language[key + 'Hint'];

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
  input.dataset.hingeParam = key;
  input.setAttribute('aria-describedby', hint.id + ' ' + id + '-unit');
  const unit = document.createElement('span');
  unit.id = id + '-unit';
  unit.textContent = 'mm';
  control.append(input, unit);
  field.append(label, control, hint);
  return field;
}

export function initStudioControls() {
  const fields = document.getElementById('hinge-fields');
  fields.replaceChildren(...Object.entries(HINGE_SETTINGS).map(([key, bounds]) => hingeField(key, bounds)));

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
