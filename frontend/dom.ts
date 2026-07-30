// Small DOM + formatting helpers shared by every view.

import type { Metadata } from "./types.js";

export function esc(v: unknown): string {
  return String(v == null ? "" : v)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function el<T extends HTMLElement = HTMLElement>(html: string): T {
  const template = document.createElement("template");
  template.innerHTML = html.trim();
  const node = template.content.firstElementChild;
  if (!(node instanceof HTMLElement)) throw new Error("Expected HTML to contain an element");
  return node as T;
}

export function $<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!(node instanceof HTMLElement)) throw new Error(`Missing element #${id}`);
  return node as T;
}

export function num(v: string): number | null {
  const n = parseInt(v, 10);
  return Number.isNaN(n) ? null : n;
}

export const fmtScore = (s: unknown) => (typeof s === "number" ? s : 0).toFixed(3);
export const fmtMs = (v: unknown) => (typeof v === "number" ? (v < 10 ? v.toFixed(1) : Math.round(v)) + " ms" : "—");

export function authorsLine(authors: string[] | null | undefined, max = 3): string {
  if (!authors || !authors.length) return "";
  return authors.slice(0, max).join(", ") + (authors.length > max ? " et al." : "");
}

export function metaLine(m: Metadata | null | undefined): string {
  if (!m) return "";
  const parts: string[] = [];
  const who = authorsLine(m.authors, 4);
  if (who) parts.push(who);
  const tail: string[] = [];
  if (m.year) tail.push(String(m.year));
  if (m.venue) tail.push(m.venue);
  else if (m.source) tail.push(m.source);
  if (tail.length) parts.push(tail.join(" · "));
  return parts.join("  ·  ");
}

export function debounce<TArgs extends unknown[]>(fn: (...args: TArgs) => void, ms: number): (...args: TArgs) => void {
  let t: ReturnType<typeof setTimeout> | null = null;
  return (...args) => {
    if (t) clearTimeout(t);
    t = setTimeout(() => {
      t = null;
      fn(...args);
    }, ms);
  };
}

// A toast may carry one action — the undo affordance that lets a destructive
// gesture skip its confirm dialog. Showing a new toast retires the old one, so
// the action must be idempotent from the caller's side.
export interface ToastAction {
  label: string;
  run: () => void;
}
let toastTimer: ReturnType<typeof setTimeout> | null = null;
export function dismissToast(): void {
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = null;
  const node = $("toast");
  node.classList.remove("show");
  setTimeout(() => {
    if (!node.classList.contains("show")) node.hidden = true;
  }, 200);
}
export function toast(msg: string, action?: ToastAction, ms = 3400): void {
  const node = $("toast");
  node.replaceChildren(el('<span class="toast-msg">' + esc(msg) + "</span>"));
  node.classList.toggle("has-action", !!action);
  if (action) {
    const button = el<HTMLButtonElement>(
      '<button type="button" class="toast-action">' + esc(action.label) + "</button>",
    );
    button.addEventListener("click", () => {
      dismissToast();
      action.run();
    });
    node.appendChild(button);
  }
  node.hidden = false;
  requestAnimationFrame(() => node.classList.add("show"));
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(dismissToast, ms);
}

// One scrim shared by the drawer and the narrow-width overlays. The most
// recent owner wins; clicking the scrim (or Esc via app.js) closes it.
const scrimStack: Array<() => void> = [];
export const scrim = {
  push(closeFn: () => void) {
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
      setTimeout(() => {
        if (!scrimStack.length) node.hidden = true;
      }, 180);
    }
  },
  closeTop() {
    const fn = scrimStack[scrimStack.length - 1];
    if (fn) fn(); // owner is responsible for calling scrim.pop()
    return !!fn;
  },
  get depth() {
    return scrimStack.length;
  },
};

export function statusLine(node: HTMLElement, msg: string, kind?: string): void {
  node.textContent = msg;
  node.className = "status-line" + (kind ? " " + kind : "");
}
