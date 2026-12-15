// Terminating the worker also interrupts a layout check in progress.
async function runWorker(request, signal, onProgress) {
  const worker = new Worker(new URL('./optimize-worker.js', import.meta.url), { type: 'module' });
  let abort;
  try {
    return await new Promise((resolve, reject) => {
      abort = () => reject(signal.reason);
      signal.addEventListener('abort', abort, { once: true });
      worker.onerror = (event) => {
        event.preventDefault();
        resolve(null);
      };
      worker.onmessageerror = () => resolve(null);
      worker.onmessage = ({ data }) => {
        if (data.progress) onProgress?.(data.progress);
        else if (data.error) reject(new Error(data.error));
        else resolve(data);
      };
      worker.postMessage(request);
    });
  } finally {
    signal.removeEventListener('abort', abort);
    worker.terminate();
  }
}

async function runSearch(request, { signal = new AbortController().signal, onProgress } = {}) {
  signal.throwIfAborted();
  if (typeof Worker !== 'undefined') {
    let reply;
    try {
      reply = await runWorker(request, signal, onProgress);
    } catch (error) {
      signal.throwIfAborted();
      if (error.name !== 'SecurityError' && error.name !== 'NotSupportedError') throw error;
    }
    signal.throwIfAborted();
    if (reply) return reply.result;
  }

  // Some hosts block module workers. Give input and paint time between search steps.
  const { optimizationSteps } = await import('./optimize-design.js');
  const search = optimizationSteps(request);
  let nextPaint = performance.now();
  while (true) {
    signal.throwIfAborted();
    const step = search.next();
    if (step.done) return step.value;
    if (performance.now() >= nextPaint || step.value.checked === step.value.total || step.value.phase === 'bound') {
      onProgress?.(step.value);
      await new Promise((resolve) => setTimeout(resolve, 0));
      nextPaint = performance.now() + 30;
    }
  }
}

export function searchHingeDesign(families, { hingeSettings, ...options } = {}) {
  return runSearch({ families, hingeSettings }, options);
}

export function searchMinimumHingeEdge(design, options) {
  return runSearch({ design }, options);
}
