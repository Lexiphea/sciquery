// Minimal pub/sub so views can reach each other without circular imports.

type Events = {
  "open-reader": string;
  "library-changed": string | null;
  "seed-graph": { paperId: string; title: string };
  "show-ask-grow": undefined;
};

type EventName = keyof Events;
type Handler<K extends EventName> = (payload: Events[K]) => void;
const handlers: { [K in EventName]?: Array<Handler<K>> } = {};

export function on<K extends EventName>(event: K, fn: Handler<K>): void {
  const list = handlers[event] as Array<Handler<K>> | undefined;
  if (list) list.push(fn);
  else handlers[event] = [fn] as (typeof handlers)[K];
}

export function emit<K extends EventName>(
  event: K,
  ...args: Events[K] extends undefined ? [] : [payload: Events[K]]
): void {
  const list = handlers[event] as Array<Handler<K>> | undefined;
  const payload = args[0] as Events[K];
  for (const fn of list ?? []) fn(payload);
}
