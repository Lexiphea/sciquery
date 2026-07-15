// The worklog — SciQuery's signature element. While the assistant works, a
// lab-notebook-style mono line streams what is actually happening; completed
// tool calls collapse into marginalia the user can reopen. When no concrete
// status has arrived for a while, scholarly waiting words fill the silence.

import { el, esc } from "./dom.js";

const WHIMSY = [
  "riffling the stacks…",
  "chasing citations…",
  "cross-referencing…",
  "consulting the bibliography…",
  "dog-earing pages…",
  "untangling footnotes…",
  "weighing the evidence…",
  "collating margins…",
];
const WHIMSY_AFTER_MS = 2500;

export class Worklog {
  constructor(container) {
    this.root = el('<div class="worklog"></div>');
    this.marginalia = el(
      '<details class="marginalia" hidden><summary>§ 0 steps</summary>' +
      '<div class="marginalia-steps"></div></details>'
    );
    this.line = el(
      '<div class="worklog-line">▸ <span class="line-text cursor"></span>' +
      '<span class="elapsed mono"></span></div>'
    );
    this.root.appendChild(this.marginalia);
    this.root.appendChild(this.line);
    container.appendChild(this.root);

    this.stepsEl = this.marginalia.querySelector(".marginalia-steps");
    this.summaryEl = this.marginalia.querySelector("summary");
    this.textEl = this.line.querySelector(".line-text");
    this.elapsedEl = this.line.querySelector(".elapsed");

    this.stepCount = 0;
    this.startedAt = performance.now();
    this.whimsyIdx = Math.floor(Math.random() * WHIMSY.length);
    this.finished = false;

    this._tick = setInterval(() => {
      this.elapsedEl.textContent = this._elapsed();
    }, 150);
    this._armWhimsy();
    this.status("working");
  }

  _elapsed() {
    return ((performance.now() - this.startedAt) / 1000).toFixed(1) + "s";
  }

  _armWhimsy() {
    if (this._whimsy) clearInterval(this._whimsy);
    this._whimsy = setInterval(() => {
      this.textEl.textContent = WHIMSY[this.whimsyIdx % WHIMSY.length].replace(/…$/, "");
      this.whimsyIdx += 1;
    }, WHIMSY_AFTER_MS);
  }

  // A real status event: always preempts the whimsy rotation.
  status(message) {
    if (this.finished) return;
    this.textEl.textContent = String(message || "").replace(/…\s*$/, "");
    this._armWhimsy();
  }

  // A completed unit of work → a marginalia entry. `detail` may be a node
  // (e.g. passage rows or corpus cards) revealed under the entry.
  step(text, detail) {
    if (this.finished) return;
    this.stepCount += 1;
    const item = el('<div class="marginalia-step">▸ ' + esc(text) + "</div>");
    if (detail) {
      const d = el('<span class="step-detail"></span>');
      d.appendChild(detail);
      item.appendChild(d);
    }
    this.stepsEl.appendChild(item);
    this.marginalia.hidden = false;
    this.summaryEl.textContent = "§ " + this.stepCount + " step" + (this.stepCount === 1 ? "" : "s");
  }

  _stopTimers() {
    clearInterval(this._tick);
    clearInterval(this._whimsy);
    this.finished = true;
  }

  // Work completed: the streaming line disappears, the marginalia stays as a
  // quiet, reopenable record of what was done.
  done() {
    this._stopTimers();
    const took = this._elapsed();
    this.line.remove();
    if (this.stepCount > 0) {
      this.summaryEl.textContent =
        "§ " + this.stepCount + " step" + (this.stepCount === 1 ? "" : "s") + " · " + took;
      this.marginalia.open = false;
    } else {
      this.root.remove();
    }
  }

  // Work failed: stop the motion but keep the record.
  fail() {
    this._stopTimers();
    this.line.remove();
    if (this.stepCount === 0) this.root.remove();
  }

  destroy() {
    this._stopTimers();
    this.root.remove();
  }
}
