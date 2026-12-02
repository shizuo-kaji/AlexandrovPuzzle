export async function requestGeometryWorker(request, signal) {
  if (signal.aborted) return null;
  let worker, cancel;
  try {
    worker = new Worker(new URL('./export-worker.js', import.meta.url), { type: 'module' });
    return await new Promise((resolve) => {
      cancel = () => resolve(null);
      signal.addEventListener('abort', cancel);
      worker.onmessage = ({ data }) => resolve(data);
      worker.onmessageerror = cancel;
      worker.onerror = (event) => {
        event.preventDefault();
        cancel();
      };
      worker.postMessage(request);
    });
  } catch {
    // Module workers can be unavailable or blocked by the page's hosting policy.
    return null;
  } finally {
    if (cancel) signal.removeEventListener('abort', cancel);
    worker?.terminate();
  }
}

export async function prepareExport(request, signal) {
  if (signal.aborted) return null;
  const result = await requestGeometryWorker(request, signal);
  if (signal.aborted) return null;
  if (result?.blob) return result;
  // Dynamic imports or Blob delivery can fail specifically inside a worker.
  // Keep geometry errors intact so an unsuitable design is only computed once.
  if (result?.error && result.error !== 'TypeError' && result.error !== 'DataCloneError') {
    throw Object.assign(new Error(result.message), { name: result.error });
  }
  const { exportDesign } = await import('./export-design.js');
  if (signal.aborted) return null;
  return exportDesign(request);
}
