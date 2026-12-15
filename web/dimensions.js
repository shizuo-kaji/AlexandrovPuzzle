export const MIN_EDGE_MM = 20;
export const MAX_EDGE_MM = 300;
export const DEFAULT_EDGE_MM = 66;

export function isValidEdge(value) {
  const mm = Number(value);
  return mm >= MIN_EDGE_MM && mm <= MAX_EDGE_MM;
}

export function edgeLength(value) {
  if (!isValidEdge(value)) throw new RangeError(`Square edge must be between ${MIN_EDGE_MM} and ${MAX_EDGE_MM} mm`);
  return Number(value);
}
