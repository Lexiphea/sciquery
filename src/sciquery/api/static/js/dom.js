// Small DOM + formatting helpers shared by every view.
export function esc(v) {
    return String(v == null ? "" : v)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
export function el(html) {
    const template = document.createElement("template");
    template.innerHTML = html.trim();
    const node = template.content.firstElementChild;
    if (!(node instanceof HTMLElement))
        throw new Error("Expected HTML to contain an element");
    return node;
}
export function $(id) {
    const node = document.getElementById(id);
    if (!(node instanceof HTMLElement))
        throw new Error(`Missing element #${id}`);
    return node;
}
export function num(v) {
    const n = parseInt(v, 10);
    return Number.isNaN(n) ? null : n;
}
export const fmtScore = (s) => (typeof s === "number" ? s : 0).toFixed(3);
export const fmtMs = (v) => (typeof v === "number" ? (v < 10 ? v.toFixed(1) : Math.round(v)) + " ms" : "—");
export function authorsLine(authors, max = 3) {
    if (!authors || !authors.length)
        return "";
    return authors.slice(0, max).join(", ") + (authors.length > max ? " et al." : "");
}
export function metaLine(m) {
    if (!m)
        return "";
    const parts = [];
    const who = authorsLine(m.authors, 4);
    if (who)
        parts.push(who);
    const tail = [];
    if (m.year)
        tail.push(String(m.year));
    if (m.venue)
        tail.push(m.venue);
    else if (m.source)
        tail.push(m.source);
    if (tail.length)
        parts.push(tail.join(" · "));
    return parts.join("  ·  ");
}
export function debounce(fn, ms) {
    let t = null;
    return (...args) => {
        if (t)
            clearTimeout(t);
        t = setTimeout(() => { t = null; fn(...args); }, ms);
    };
}
let toastTimer = null;
export function toast(msg) {
    const node = $("toast");
    node.textContent = msg;
    node.hidden = false;
    requestAnimationFrame(() => node.classList.add("show"));
    if (toastTimer)
        clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
        node.classList.remove("show");
        setTimeout(() => { node.hidden = true; }, 200);
    }, 3400);
}
// One scrim shared by the drawer and the narrow-width overlays. The most
// recent owner wins; clicking the scrim (or Esc via app.js) closes it.
const scrimStack = [];
export const scrim = {
    push(closeFn) {
        scrimStack.push(closeFn);
        const node = $("scrim");
        node.hidden = false;
        requestAnimationFrame(() => node.classList.add("show"));
    },
    pop() {
        scrimStack.pop();
        if (!scrimStack.length) {
            const node = $("scrim");
            node.classList.remove("show");
            setTimeout(() => { if (!scrimStack.length)
                node.hidden = true; }, 180);
        }
    },
    closeTop() {
        const fn = scrimStack[scrimStack.length - 1];
        if (fn)
            fn(); // owner is responsible for calling scrim.pop()
        return !!fn;
    },
    get depth() { return scrimStack.length; },
};
export function statusLine(node, msg, kind) {
    node.textContent = msg;
    node.className = "status-line" + (kind ? " " + kind : "");
}
