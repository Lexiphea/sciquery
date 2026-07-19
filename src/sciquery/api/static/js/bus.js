// Minimal pub/sub so views can reach each other (e.g. "open this paper in
// the reader") without circular imports.

const handlers = new Map();

export function on(event, fn) {
  if (!handlers.has(event)) handlers.set(event, []);
  handlers.get(event).push(fn);
}

export function emit(event, payload) {
  for (const fn of handlers.get(event) || []) fn(payload);
}
