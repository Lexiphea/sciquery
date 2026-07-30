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

// =====================================================================
// Loading idioms — there are exactly two, and no view invents a third.
//
//   skeleton()  for content whose shape we already know: a list of rows, a
//               record, a set of tabs. Grey lines laid out like the real thing,
//               so nothing jumps when it lands. Mark the container aria-busy.
//   busyLine()  for a stage-like wait whose result has no shape yet: a pdf
//               opening, a graph building, a search ranking. One spinner, one
//               verb, understated mono voice.
//
// The chat worklog is deliberately outside this system: it narrates a long
// multi-stage job rather than standing in for pending content.
// =====================================================================

// Widths are CSS lengths, one per line, chosen to echo the real layout.
export function skeleton(widths: string[]): string {
  return (
    '<div class="skeleton-block" aria-hidden="true">' +
    widths.map((w) => '<span class="skeleton-line" style="width:' + w + '"></span>').join("") +
    "</div>"
  );
}

// `trailing` is markup placed after the verb — the Cancel affordance search
// needs, and nothing heavier than that.
export function busyLine(verb: string, trailing = ""): string {
  return '<div class="busy-line"><span class="spinner"></span>' + esc(verb) + trailing + "</div>";
}

// =====================================================================
// Confirmation & error surfaces
//
// Confirmations: nothing uses window.confirm. A reversible gesture just
// happens and offers an undo toast; a cheap one just happens; only a decision
// with a real cost (money, a long job) earns confirmDialog().
//
// Errors: they belong where the action was taken — an inline card in the
// result region, a retry block in the transcript, a status line under the form
// that failed. A toast is only for the outcome of a background or async action
// with no visible home left on screen (archiving a conversation from a menu
// that has since closed, a library that failed to load off-screen). An error
// with a visible home that goes to a toast is a bug, not a style choice.
// =====================================================================

// A toast may carry one action — the undo affordance that lets a destructive
// gesture skip its confirm dialog. Showing a new action toast retires the old
// one, so the action must be idempotent from the caller's side. A plain toast,
// though, is only chatter: it waits its turn rather than taking the undo button
// off screen while the window it belongs to is still open.
export interface ToastAction {
  label: string;
  run: () => void;
}
let toastTimer: ReturnType<typeof setTimeout> | null = null;
let hideTimer: ReturnType<typeof setTimeout> | null = null;
let actionLive = false;
let queuedPlain: { msg: string; ms: number } | null = null;
export function dismissToast(): void {
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = null;
  actionLive = false;
  const node = $("toast");
  node.classList.remove("show");
  if (hideTimer) clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    hideTimer = null;
    if (!node.classList.contains("show")) node.hidden = true;
  }, 200);
  const next = queuedPlain;
  queuedPlain = null;
  if (next) toast(next.msg, undefined, next.ms);
}
export function toast(msg: string, action?: ToastAction, ms = 3400): void {
  if (actionLive && !action) {
    queuedPlain = { msg, ms }; // shown as soon as the action toast retires
    return;
  }
  if (hideTimer) clearTimeout(hideTimer); // never let a retiring toast hide this one
  hideTimer = null;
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
  actionLive = !!action;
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

export interface ConfirmOptions {
  title: string;
  body: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
}
// The single confirmation surface: a native <dialog> wearing the paper-editor's
// chrome. Esc, the backdrop and Cancel all resolve false, so a dismissed dialog
// is never mistaken for consent.
export function confirmDialog(opts: ConfirmOptions): Promise<boolean> {
  const dialog = $<HTMLDialogElement>("confirm-dialog");
  const ok = $<HTMLButtonElement>("confirm-ok");
  const cancel = $<HTMLButtonElement>("confirm-cancel");
  $("confirm-title").textContent = opts.title;
  $("confirm-body").textContent = opts.body;
  ok.textContent = opts.confirmLabel || "Confirm";
  cancel.textContent = opts.cancelLabel || "Cancel";
  ok.className = "btn " + (opts.danger ? "danger" : "primary");
  const returnFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  return new Promise<boolean>((resolve) => {
    let settled = false;
    const finish = (value: boolean) => {
      if (settled) return;
      settled = true;
      ok.removeEventListener("click", onOk);
      cancel.removeEventListener("click", onCancel);
      dialog.removeEventListener("close", onDismiss);
      dialog.removeEventListener("cancel", onDismiss);
      if (typeof dialog.close === "function") dialog.close();
      else dialog.removeAttribute("open");
      returnFocus?.focus();
      resolve(value);
    };
    const onOk = () => finish(true);
    const onCancel = () => finish(false);
    const onDismiss = () => finish(false);
    ok.addEventListener("click", onOk);
    cancel.addEventListener("click", onCancel);
    dialog.addEventListener("close", onDismiss);
    dialog.addEventListener("cancel", onDismiss);
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
    cancel.focus();
  });
}
