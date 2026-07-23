// Live work progress display.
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
  root: HTMLDivElement;
  marginalia: HTMLDetailsElement;
  line: HTMLDivElement;
  stepsEl: HTMLDivElement;
  summaryEl: HTMLElement;
  textEl: HTMLSpanElement;
  elapsedEl: HTMLSpanElement;
  whimEl: HTMLDivElement;
  stepCount = 0;
  startedAt = 0;
  whimsyIdx = 0;
  finished = false;
  private tickTimer: ReturnType<typeof setInterval>;
  private whimsyTimer: ReturnType<typeof setInterval> | null = null;

  constructor(container: HTMLElement) {
    this.root = el<HTMLDivElement>('<div class="worklog"></div>');
    this.marginalia = el<HTMLDetailsElement>(
      '<details class="marginalia" hidden><summary>§ 0 steps</summary><div class="marginalia-steps"></div></details>',
    );
    this.line = el<HTMLDivElement>(
      '<div class="worklog-line">▸ <span class="line-text cursor"></span><span class="elapsed mono"></span></div>',
    );
    // Whimsy lives on its own quieter line: the real stage text and its
    // climbing timer must stay on screen, so a stuck job never reads as a busy
    // one just because the flavour text keeps moving.
    this.whimEl = el<HTMLDivElement>('<div class="worklog-whim" hidden></div>');
    this.root.append(this.marginalia, this.line, this.whimEl);
    container.appendChild(this.root);

    const steps = this.marginalia.querySelector<HTMLDivElement>(".marginalia-steps");
    const summary = this.marginalia.querySelector<HTMLElement>("summary");
    const text = this.line.querySelector<HTMLSpanElement>(".line-text");
    const elapsed = this.line.querySelector<HTMLSpanElement>(".elapsed");
    if (!steps || !summary || !text || !elapsed) throw new Error("Invalid worklog template");
    this.stepsEl = steps;
    this.summaryEl = summary;
    this.textEl = text;
    this.elapsedEl = elapsed;

    this.startedAt = performance.now();
    this.whimsyIdx = Math.floor(Math.random() * WHIMSY.length);
    this.tickTimer = setInterval(() => {
      this.elapsedEl.textContent = this.elapsed();
    }, 150);
    this.armWhimsy();
    this.status("working");
  }

  private elapsed(): string {
    return ((performance.now() - this.startedAt) / 1000).toFixed(1) + "s";
  }

  // Restart the whimsy clock and retire whatever it was saying: a fresh real
  // status is the news, and the aside only earns its line once that goes stale.
  private armWhimsy(): void {
    if (this.whimsyTimer) clearInterval(this.whimsyTimer);
    this.whimEl.hidden = true;
    this.whimEl.textContent = "";
    this.whimsyTimer = setInterval(() => {
      this.whimEl.textContent = WHIMSY[this.whimsyIdx % WHIMSY.length];
      this.whimEl.hidden = false;
      this.whimsyIdx += 1;
    }, WHIMSY_AFTER_MS);
  }

  status(message: string): void {
    if (this.finished) return;
    this.textEl.textContent = message.replace(/…\s*$/, "");
    this.armWhimsy();
  }

  step(text: string, detail?: Node): void {
    if (this.finished) return;
    this.stepCount += 1;
    const item = el<HTMLDivElement>('<div class="marginalia-step">▸ ' + esc(text) + "</div>");
    if (detail) {
      const wrapper = el<HTMLSpanElement>('<span class="step-detail"></span>');
      wrapper.appendChild(detail);
      item.appendChild(wrapper);
    }
    this.stepsEl.appendChild(item);
    this.marginalia.hidden = false;
    this.summaryEl.textContent = "§ " + this.stepCount + " step" + (this.stepCount === 1 ? "" : "s");
  }

  private stopTimers(): void {
    clearInterval(this.tickTimer);
    if (this.whimsyTimer) clearInterval(this.whimsyTimer);
    this.whimEl.remove();
    this.finished = true;
  }

  done(): void {
    this.stopTimers();
    const took = this.elapsed();
    this.line.remove();
    if (this.stepCount > 0) {
      this.summaryEl.textContent = "§ " + this.stepCount + " step" + (this.stepCount === 1 ? "" : "s") + " · " + took;
      this.marginalia.open = false;
    } else this.root.remove();
  }

  fail(): void {
    this.stopTimers();
    this.line.remove();
    if (this.stepCount === 0) this.root.remove();
  }
  destroy(): void {
    this.stopTimers();
    this.root.remove();
  }
}
