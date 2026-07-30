import { readFileSync } from "node:fs";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { confirmDialog } from "../frontend/dom.js";

const shell = readFileSync("src/sciquery/api/static/index.html", "utf8");

function dialog(): HTMLDialogElement {
  const node = document.querySelector<HTMLDialogElement>("#confirm-dialog");
  if (!node) throw new Error("Confirm fixture is incomplete");
  return node;
}
function button(id: string): HTMLButtonElement {
  const node = document.querySelector<HTMLButtonElement>(id);
  if (!node) throw new Error(`Confirm fixture is incomplete: ${id}`);
  return node;
}

describe("confirmDialog", () => {
  beforeEach(() => {
    vi.resetModules();
    document.documentElement.innerHTML = shell;
  });

  it("labels itself from the caller and resolves true when confirmed", async () => {
    const answer = confirmDialog({
      title: "Grow the corpus?",
      body: "This ingests 3 arXiv paper(s).",
      confirmLabel: "Ingest 3",
      cancelLabel: "Not now",
    });

    expect(document.querySelector("#confirm-title")?.textContent).toBe("Grow the corpus?");
    expect(document.querySelector("#confirm-body")?.textContent).toBe("This ingests 3 arXiv paper(s).");
    expect(button("#confirm-ok").textContent).toBe("Ingest 3");
    expect(button("#confirm-cancel").textContent).toBe("Not now");
    expect(button("#confirm-ok").className).toBe("btn primary");

    button("#confirm-ok").click();

    await expect(answer).resolves.toBe(true);
    expect(dialog().open).toBe(false);
  });

  it("resolves false when cancelled", async () => {
    const answer = confirmDialog({ title: "Delete it?", body: "Gone for good.", danger: true });

    expect(button("#confirm-ok").className).toBe("btn danger");
    expect(button("#confirm-ok").textContent).toBe("Confirm");

    button("#confirm-cancel").click();

    await expect(answer).resolves.toBe(false);
    expect(dialog().open).toBe(false);
  });

  // Esc and a backdrop click both land on the dialog's own close, and a
  // dismissed dialog must never be mistaken for consent.
  it("resolves false when the dialog is dismissed rather than answered", async () => {
    const answer = confirmDialog({ title: "Grow the corpus?", body: "This ingests 3 arXiv paper(s)." });

    dialog().dispatchEvent(new Event("cancel"));

    await expect(answer).resolves.toBe(false);
    expect(dialog().open).toBe(false);
  });

  // Listeners are per-call, so a stale confirm cannot answer the next one.
  it("does not let a previous dialog's buttons settle the next one", async () => {
    const first = confirmDialog({ title: "First", body: "one" });
    button("#confirm-cancel").click();
    await expect(first).resolves.toBe(false);

    const second = confirmDialog({ title: "Second", body: "two" });
    button("#confirm-ok").click();
    await expect(second).resolves.toBe(true);
  });
});
