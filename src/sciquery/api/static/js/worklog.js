// Live work progress display.
import { el, esc } from "./dom.js";
const WHIMSY = [
    "riffling the stacks…", "chasing citations…", "cross-referencing…",
    "consulting the bibliography…", "dog-earing pages…", "untangling footnotes…",
    "weighing the evidence…", "collating margins…",
];
const WHIMSY_AFTER_MS = 2500;
export class Worklog {
    root;
    marginalia;
    line;
    stepsEl;
    summaryEl;
    textEl;
    elapsedEl;
    stepCount = 0;
    startedAt = 0;
    whimsyIdx = 0;
    finished = false;
    tickTimer;
    whimsyTimer = null;
    constructor(container) {
        this.root = el('<div class="worklog"></div>');
        this.marginalia = el('<details class="marginalia" hidden><summary>§ 0 steps</summary><div class="marginalia-steps"></div></details>');
        this.line = el('<div class="worklog-line">▸ <span class="line-text cursor"></span><span class="elapsed mono"></span></div>');
        this.root.append(this.marginalia, this.line);
        container.appendChild(this.root);
        const steps = this.marginalia.querySelector(".marginalia-steps");
        const summary = this.marginalia.querySelector("summary");
        const text = this.line.querySelector(".line-text");
        const elapsed = this.line.querySelector(".elapsed");
        if (!steps || !summary || !text || !elapsed)
            throw new Error("Invalid worklog template");
        this.stepsEl = steps;
        this.summaryEl = summary;
        this.textEl = text;
        this.elapsedEl = elapsed;
        this.startedAt = performance.now();
        this.whimsyIdx = Math.floor(Math.random() * WHIMSY.length);
        this.tickTimer = setInterval(() => { this.elapsedEl.textContent = this.elapsed(); }, 150);
        this.armWhimsy();
        this.status("working");
    }
    elapsed() { return ((performance.now() - this.startedAt) / 1000).toFixed(1) + "s"; }
    armWhimsy() {
        if (this.whimsyTimer)
            clearInterval(this.whimsyTimer);
        this.whimsyTimer = setInterval(() => {
            this.textEl.textContent = WHIMSY[this.whimsyIdx % WHIMSY.length].replace(/…$/, "");
            this.whimsyIdx += 1;
        }, WHIMSY_AFTER_MS);
    }
    status(message) {
        if (this.finished)
            return;
        this.textEl.textContent = message.replace(/…\s*$/, "");
        this.armWhimsy();
    }
    step(text, detail) {
        if (this.finished)
            return;
        this.stepCount += 1;
        const item = el('<div class="marginalia-step">▸ ' + esc(text) + "</div>");
        if (detail) {
            const wrapper = el('<span class="step-detail"></span>');
            wrapper.appendChild(detail);
            item.appendChild(wrapper);
        }
        this.stepsEl.appendChild(item);
        this.marginalia.hidden = false;
        this.summaryEl.textContent = "§ " + this.stepCount + " step" + (this.stepCount === 1 ? "" : "s");
    }
    stopTimers() {
        clearInterval(this.tickTimer);
        if (this.whimsyTimer)
            clearInterval(this.whimsyTimer);
        this.finished = true;
    }
    done() {
        this.stopTimers();
        const took = this.elapsed();
        this.line.remove();
        if (this.stepCount > 0) {
            this.summaryEl.textContent = "§ " + this.stepCount + " step" + (this.stepCount === 1 ? "" : "s") + " · " + took;
            this.marginalia.open = false;
        }
        else
            this.root.remove();
    }
    fail() { this.stopTimers(); this.line.remove(); if (this.stepCount === 0)
        this.root.remove(); }
    destroy() { this.stopTimers(); this.root.remove(); }
}
