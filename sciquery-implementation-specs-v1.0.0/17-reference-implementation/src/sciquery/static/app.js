(() => {
  "use strict";
  const form = document.querySelector("#search-form");
  const results = document.querySelector("#results");
  const searchStatus = document.querySelector("#search-status");
  const synthButton = document.querySelector("#synthesize");
  const synthStatus = document.querySelector("#synthesis-status");
  const synthResult = document.querySelector("#synthesis-result");
  let latestSearchRunId = null;

  function textElement(tag, text, className) {
    const element = document.createElement(tag);
    element.textContent = text;
    if (className) element.className = className;
    return element;
  }

  function renderResults(data) {
    results.replaceChildren();
    const diagnostic = textElement(
      "p",
      `Completed in ${data.timing_ms.total.toFixed(1)} ms. Degraded components: ${data.diagnostics.degraded_components.join(", ") || "none"}.`,
      "diagnostic"
    );
    results.append(diagnostic);
    for (const item of data.results) {
      const article = document.createElement("article");
      article.className = "result";
      const title = textElement("h3", `${item.rank}. ${item.paper.title}`);
      const link = document.createElement("a");
      link.href = item.paper.links.abstract;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = item.paper.arxiv_id;
      const meta = textElement("p", `${item.paper.authors.join(", ")} · ${item.paper.categories.join(", ")}`, "meta");
      const score = textElement("p", `Score ${item.final_score.toFixed(4)}`, "score");
      const abstract = textElement("p", item.paper.abstract || "No abstract available.");
      const explanation = textElement("p", item.explanation, "diagnostic");
      article.append(title, link, meta, score, abstract, explanation);
      results.append(article);
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    latestSearchRunId = null;
    synthButton.disabled = true;
    searchStatus.textContent = "Searching…";
    results.replaceChildren();
    try {
      const response = await fetch("/v1/search", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          query: document.querySelector("#query").value,
          mode: document.querySelector("#mode").value,
          limit: 10,
          include_passages: true
        })
      });
      if (!response.ok) throw new Error(`Search failed (${response.status})`);
      const data = await response.json();
      latestSearchRunId = data.search_run_id;
      synthButton.disabled = data.results.length === 0;
      searchStatus.textContent = `${data.results.length} results.`;
      renderResults(data);
    } catch (error) {
      searchStatus.textContent = error.message;
      searchStatus.className = "error";
    }
  });

  synthButton.addEventListener("click", async () => {
    if (!latestSearchRunId) return;
    synthStatus.textContent = "Creating synthesis…";
    synthResult.replaceChildren();
    try {
      const response = await fetch("/v1/syntheses", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Idempotency-Key": crypto.randomUUID() + crypto.randomUUID()
        },
        body: JSON.stringify({search_run_id: latestSearchRunId, intent: "overview", max_sources: 10})
      });
      if (!response.ok) throw new Error(`Synthesis failed (${response.status})`);
      const data = await response.json();
      synthStatus.textContent = `Status: ${data.status}`;
      synthResult.append(textElement("p", data.answer || "No answer."));
      if (data.limitations.length) {
        const list = document.createElement("ul");
        for (const limitation of data.limitations) list.append(textElement("li", limitation));
        synthResult.append(textElement("h3", "Limitations"), list);
      }
    } catch (error) {
      synthStatus.textContent = error.message;
      synthStatus.className = "error";
    }
  });
})();
