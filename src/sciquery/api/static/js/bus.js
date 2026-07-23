// Minimal pub/sub so views can reach each other without circular imports.
const handlers = {};
export function on(event, fn) {
    const list = handlers[event];
    if (list)
        list.push(fn);
    else
        handlers[event] = [fn];
}
export function emit(event, ...args) {
    const list = handlers[event];
    const payload = args[0];
    for (const fn of list ?? [])
        fn(payload);
}
