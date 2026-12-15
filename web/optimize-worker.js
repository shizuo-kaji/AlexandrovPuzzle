import { optimizationSteps } from './optimize-design.js';

self.onmessage = ({ data }) => {
  try {
    const search = optimizationSteps(data);
    let step = search.next();
    let lastUpdate = -Infinity;
    while (!step.done) {
      const progress = step.value;
      const now = performance.now();
      // A size known to fit is a result in its own right: never drop it.
      if (now - lastUpdate >= 80 || progress.checked === progress.total || progress.phase === 'bound') {
        self.postMessage({ progress });
        lastUpdate = now;
      }
      step = search.next();
    }
    self.postMessage({ result: step.value });
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
