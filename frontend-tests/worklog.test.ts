import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Worklog } from "../frontend/worklog.js";

beforeEach(() => {
  vi.useFakeTimers();
  document.body.innerHTML = "";
});
afterEach(() => {
  vi.useRealTimers();
});

function mount(): { wl: Worklog; stage: () => string | null; whim: () => HTMLElement | null } {
  const host = document.createElement("div");
  document.body.appendChild(host);
  const wl = new Worklog(host);
  return {
    wl,
    stage: () => host.querySelector(".worklog-line .line-text")?.textContent ?? null,
    whim: () => host.querySelector<HTMLElement>(".worklog-whim"),
  };
}

it("keeps the real status pinned while whimsy rotates beside it", () => {
  const { wl, stage, whim } = mount();

  wl.status("searching this paper for “ablation”");
  expect(whim()?.hidden).toBe(true);

  vi.advanceTimersByTime(2600);
  const first = whim()?.textContent;
  expect(whim()?.hidden).toBe(false);
  expect(first).toBeTruthy();
  // The stale-but-real stage text — the only thing that tells a stuck job from a
  // busy one — survives the rotation, as does its elapsed timer.
  expect(stage()).toBe("searching this paper for “ablation”");

  vi.advanceTimersByTime(2600);
  expect(whim()?.textContent).not.toBe(first);
  expect(stage()).toBe("searching this paper for “ablation”");
});

it("retires whimsy the moment real news arrives", () => {
  const { wl, stage, whim } = mount();

  wl.status("thinking about your question");
  vi.advanceTimersByTime(2600);
  expect(whim()?.hidden).toBe(false);

  wl.status("drafting an answer");

  expect(stage()).toBe("drafting an answer");
  expect(whim()?.hidden).toBe(true);
  expect(whim()?.textContent).toBe("");
});

it("drops the whimsy line when the log finishes", () => {
  const { wl, whim } = mount();
  wl.step("searched this paper for “ablation” — 4 passages");
  vi.advanceTimersByTime(2600);
  expect(whim()?.hidden).toBe(false);

  wl.done();

  expect(whim()).toBeNull();
  expect(document.querySelector(".worklog-line")).toBeNull();
  expect(document.querySelector("details.marginalia")).not.toBeNull();
});
