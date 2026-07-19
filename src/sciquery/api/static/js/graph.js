// Graph — force-directed citation + similarity explorer. Nodes are colored
// by cluster (muted print palette), soft hulls gather each cluster, and a
// plain-words legend explains every mark. Clicking a node opens a detail
// panel (Cites / Cited by / Similar) instead of mystery-expanding.

/* global d3 */

import { api } from "./api.js";
import { $, el, esc, num, debounce, authorsLine, toast } from "./dom.js";
import { openPaperDrawer } from "./drawer.js";
import { on, emit } from "./bus.js";

const G = {
  inited: false,
  loaded: false,
  edgeTypes: "both",
  depth: 1,
  minConf: 0,
  seed: null,
  pendingTitle: null,
  nodes: [],
  links: [],
  byId: new Map(),
  linkIds: new Set(),
  clusters: [],
  selected: null,
  maxDeg: 1,
  labelCut: 1,
  w: 800,
  h: 600,
  svg: null, sim: null, zoomLayer: null, hullG: null, linkG: null, nodeG: null,
  linkSel: null, nodeSel: null,
};

const deg = (d) => (d.in_citations || 0) + (d.out_citations || 0);
const radius = (d) => 6 + (Math.sqrt(deg(d)) / Math.sqrt(G.maxDeg || 1)) * 14;
const clusterOf = (d) => (typeof d.cluster === "number" ? d.cluster : 0);
const clusterClass = (d) => "cl-" + (((clusterOf(d)) % 8) + 8) % 8;

function labelFor(d) {
  const t = d.title || d.paper_id;
  return t.length > 30 ? t.slice(0, 29) + "…" : t;
}

// =====================================================================
// Setup
// =====================================================================

function initGraph() {
  if (G.inited) return;
  if (typeof d3 === "undefined") { toast("The graph library failed to load."); return; }
  G.svg = d3.select("#graph-svg");
  const defs = G.svg.append("defs");
  defs.append("marker")
    .attr("id", "graph-arrow").attr("viewBox", "0 -5 10 10")
    .attr("refX", 8).attr("refY", 0)
    .attr("markerWidth", 7).attr("markerHeight", 7).attr("orient", "auto")
    .append("path").attr("class", "graph-arrowhead").attr("d", "M0,-4L8,0L0,4");
  G.zoomLayer = G.svg.append("g");
  G.hullG = G.zoomLayer.append("g");
  G.linkG = G.zoomLayer.append("g");
  G.nodeG = G.zoomLayer.append("g");
  resize();

  G.sim = d3.forceSimulation()
    .force("link", d3.forceLink().id((d) => d.paper_id).distance(76).strength(0.3))
    .force("charge", d3.forceManyBody().strength(-240))
    .force("center", d3.forceCenter(G.w / 2, G.h / 2))
    .force("collide", d3.forceCollide().radius((d) => (d.__r || 8) + 6))
    .force("cluster", forceCluster(0.06))
    .on("tick", ticked);

  const zoom = d3.zoom().scaleExtent([0.2, 4]).on("zoom", (ev) => {
    G.zoomLayer.attr("transform", ev.transform);
  });
  G.svg.call(zoom).on("dblclick.zoom", null);
  G.inited = true;
}

// Same-cluster attraction: pull each node gently toward its cluster centroid
// so topical papers gather.
function forceCluster(strength) {
  let nodes = [];
  const force = (alpha) => {
    const centroids = new Map();
    for (const n of nodes) {
      const c = clusterOf(n);
      const agg = centroids.get(c) || { x: 0, y: 0, n: 0 };
      agg.x += n.x; agg.y += n.y; agg.n += 1;
      centroids.set(c, agg);
    }
    for (const n of nodes) {
      const agg = centroids.get(clusterOf(n));
      if (!agg || agg.n < 2) continue;
      n.vx += (agg.x / agg.n - n.x) * strength * alpha;
      n.vy += (agg.y / agg.n - n.y) * strength * alpha;
    }
  };
  force.initialize = (ns) => { nodes = ns; };
  return force;
}

function resize() {
  const r = $("graph-stage").getBoundingClientRect();
  if (r.width > 0) { G.w = r.width; G.h = r.height; }
  if (G.sim) G.sim.force("center", d3.forceCenter(G.w / 2, G.h / 2));
}

// =====================================================================
// Data
// =====================================================================

function params(seed) {
  const p = { edge_types: G.edgeTypes, depth: G.depth, min_confidence: G.minConf, limit: 150 };
  if (seed) p.seed = seed;
  return "?" + Object.entries(p).map(([k, v]) => encodeURIComponent(k) + "=" + encodeURIComponent(v)).join("&");
}

function ingest(data, replace) {
  if (replace) {
    G.nodes = []; G.links = [];
    G.byId = new Map(); G.linkIds = new Set();
  }
  for (const raw of data.nodes || []) {
    const ex = G.byId.get(raw.paper_id);
    if (ex) { Object.assign(ex, raw, { x: ex.x, y: ex.y, vx: ex.vx, vy: ex.vy }); continue; }
    const base = G.seed ? G.byId.get(G.seed) : null;
    raw.x = (base ? base.x : G.w / 2) + (Math.random() - 0.5) * 100;
    raw.y = (base ? base.y : G.h / 2) + (Math.random() - 0.5) * 100;
    G.byId.set(raw.paper_id, raw);
    G.nodes.push(raw);
  }
  for (const raw of data.edges || []) {
    const id = raw.source + "|" + raw.target + "|" + raw.type;
    if (G.linkIds.has(id)) continue;
    G.linkIds.add(id);
    G.links.push({ _id: id, type: raw.type, confidence: raw.confidence, source: raw.source, target: raw.target });
  }
  // Tolerate servers without clustering: everything is one unlabeled cluster.
  if (Array.isArray(data.clusters) && data.clusters.length) {
    G.clusters = data.clusters;
  } else {
    G.nodes.forEach((n) => { if (typeof n.cluster !== "number") n.cluster = 0; });
    G.clusters = [{ id: 0, size: G.nodes.length, label: null }];
  }
}

let loadToken = 0; // monotonic; stale /graph/explore responses are discarded

async function loadGraph(opts = {}) {
  const token = ++loadToken;
  // Mark loaded up front so activate()'s deferred overview load cannot
  // clobber a seeded load that started first.
  G.loaded = true;
  const seed = "seed" in opts ? opts.seed : G.seed;
  setStageState('<span class="whimsy">▸ building the graph…</span>');
  let data;
  try {
    data = await api("/graph/explore" + params(seed));
  } catch (e) {
    if (token !== loadToken) return;
    setStageState('<span class="big">The graph is unavailable.</span><p>' + esc(e.message) + "</p>");
    return;
  }
  if (token !== loadToken) return;
  G.seed = seed || null;
  ingest(data, !opts.merge);
  setStageState(null);
  render();
  $("graph-note").hidden = !data.truncated;
  if (data.truncated) {
    $("graph-note").textContent = "showing " + G.nodes.length + " papers — narrow by edges or confidence";
  }
  renderLegend();
  if (!G.nodes.length || !G.links.length) renderEmpty();
}

function setStageState(html) {
  const node = $("graph-state");
  if (html == null) { node.hidden = true; node.innerHTML = ""; return; }
  node.hidden = false;
  node.innerHTML = html;
}

function renderEmpty() {
  const msg = G.edgeTypes === "citation"
    ? "No citation links resolved in this slice. Try semantic links, or grow the corpus so references resolve."
    : "No links to explore here. Loosen the confidence filter, seed from another paper, or grow the corpus.";
  setStageState('<span class="big">Nothing to connect yet.</span><p>' + esc(msg) + '</p><div class="actions"></div>');
  const actions = $("graph-state").querySelector(".actions");
  if (G.edgeTypes !== "semantic") {
    const b = el('<button type="button" class="btn primary">Show semantic links</button>');
    b.addEventListener("click", () => setEdgeTypes("semantic"));
    actions.appendChild(b);
  }
  const grow = el('<button type="button" class="btn ghost">Grow the corpus</button>');
  grow.addEventListener("click", () => emit("show-ask-grow"));
  actions.appendChild(grow);
}

// =====================================================================
// Rendering
// =====================================================================

function render() {
  G.maxDeg = 1;
  for (const d of G.nodes) G.maxDeg = Math.max(G.maxDeg, deg(d));
  const degs = G.nodes.map(deg).sort((a, b) => b - a);
  G.labelCut = degs.length ? Math.max(1, degs[Math.min(degs.length - 1, 11)]) : 1;

  const link = G.linkG.selectAll("line").data(G.links, (d) => d._id);
  link.exit().remove();
  G.linkSel = link.enter().append("line").merge(link)
    .attr("class", (d) => "glink " + d.type)
    .attr("marker-end", (d) => (d.type === "citation" ? "url(#graph-arrow)" : null));

  const node = G.nodeG.selectAll("g.gnode").data(G.nodes, (d) => d.paper_id);
  node.exit().remove();
  const enter = node.enter().append("g").attr("class", "gnode").call(drag());
  enter.append("circle");
  enter.append("title");
  enter.append("text").attr("y", 4);
  enter
    .on("click", (ev, d) => {
      if (d.__dragged) { d.__dragged = false; return; }
      selectNode(d);
    })
    .on("dblclick", (ev, d) => {
      ev.stopPropagation();
      seedFrom(d.paper_id, d.title);
    });
  G.nodeSel = enter.merge(node);
  G.nodeSel.classed("seed", (d) => d.paper_id === G.seed);
  G.nodeSel.classed("selected", (d) => G.selected === d.paper_id);
  G.nodeSel.select("circle")
    .attr("r", (d) => { d.__r = radius(d); return d.__r; })
    .attr("class", (d) => clusterClass(d));
  G.nodeSel.select("title").text((d) =>
    (d.title || d.paper_id) + (d.year ? " (" + d.year + ")" : "") +
    "\n" + (d.in_citations || 0) + " cited-by · " + (d.out_citations || 0) + " references");
  G.nodeSel.select("text")
    .attr("x", (d) => (d.__r || 8) + 4)
    .text(labelFor)
    .attr("display", (d) => (d.paper_id === G.seed || deg(d) >= G.labelCut ? null : "none"));

  G.sim.nodes(G.nodes);
  G.sim.force("link").links(G.links);
  G.sim.alpha(0.9).restart();
}

function drag() {
  return d3.drag()
    .on("start", (ev, d) => { if (!ev.active) G.sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; d.__dragged = false; })
    .on("drag", (ev, d) => { d.fx = ev.x; d.fy = ev.y; d.__dragged = true; })
    .on("end", (ev, d) => { if (!ev.active) G.sim.alphaTarget(0); d.fx = null; d.fy = null; });
}

function trimEnd(d) {
  const dx = d.target.x - d.source.x, dy = d.target.y - d.source.y;
  const dist = Math.sqrt(dx * dx + dy * dy) || 1;
  const pad = (d.target.__r || 8) + (d.type === "citation" ? 7 : 2);
  return { x: d.target.x - (dx / dist) * pad, y: d.target.y - (dy / dist) * pad };
}

const hullLine = () => d3.line().curve(d3.curveCatmullRomClosed.alpha(0.8));

function drawHulls() {
  const groups = new Map();
  for (const n of G.nodes) {
    const c = clusterOf(n);
    if (!groups.has(c)) groups.set(c, []);
    groups.get(c).push(n);
  }
  const hulls = [];
  for (const [c, members] of groups) {
    if (members.length < 3 || groups.size < 2) continue;
    const pad = 26;
    const pts = [];
    for (const m of members) {
      pts.push([m.x - pad, m.y], [m.x + pad, m.y], [m.x, m.y - pad], [m.x, m.y + pad]);
    }
    const hull = d3.polygonHull(pts);
    if (hull) hulls.push({ cluster: c, hull });
  }
  const sel = G.hullG.selectAll("path").data(hulls, (d) => d.cluster);
  sel.exit().remove();
  sel.enter().append("path").merge(sel)
    .attr("class", (d) => "cluster-hull cl-" + ((d.cluster % 8) + 8) % 8)
    .attr("d", (d) => hullLine()(d.hull));
}

function ticked() {
  if (G.linkSel) {
    G.linkSel.each(function (d) {
      const p = trimEnd(d);
      d3.select(this).attr("x1", d.source.x).attr("y1", d.source.y).attr("x2", p.x).attr("y2", p.y);
    });
  }
  if (G.nodeSel) G.nodeSel.attr("transform", (d) => "translate(" + d.x + "," + d.y + ")");
  drawHulls();
}

// =====================================================================
// Legend
// =====================================================================

function renderLegend() {
  const lg = $("graph-legend");
  if (!G.nodes.length) { lg.hidden = true; return; }
  lg.hidden = false;
  lg.innerHTML = "";

  lg.appendChild(el('<div class="lg-head">Links</div>'));
  if (G.links.some((l) => l.type === "citation")) {
    lg.appendChild(el(
      '<div class="lg-row"><svg class="lg-edge" viewBox="0 0 22 8" aria-hidden="true">' +
      '<line x1="0" y1="4" x2="16" y2="4" stroke="currentColor" stroke-width="1.4"></line>' +
      '<path d="M15,1 L21,4 L15,7 z" fill="currentColor"></path></svg>A cites B</div>'
    ));
  }
  if (G.links.some((l) => l.type === "semantic")) {
    lg.appendChild(el(
      '<div class="lg-row"><svg class="lg-edge" viewBox="0 0 22 8" aria-hidden="true">' +
      '<line x1="0" y1="4" x2="22" y2="4" stroke="currentColor" stroke-width="1.4" stroke-dasharray="3 3"></line>' +
      "</svg>semantically similar (embedding cosine)</div>"
    ));
  }

  const clusters = (G.clusters || []).filter((c) => c && typeof c.id === "number");
  if (clusters.length > 1 || (clusters.length === 1 && clusters[0].label)) {
    lg.appendChild(el('<div class="lg-head">Clusters</div>'));
    for (const c of clusters.slice(0, 8)) {
      lg.appendChild(el(
        '<div class="lg-row"><span class="lg-swatch" style="background:var(--cluster-' + (((c.id % 8) + 8) % 8) +
        ')"></span>' + esc(c.label || "cluster " + c.id) +
        '<span class="lg-count">' + esc(c.size != null ? c.size : "") + "</span></div>"
      ));
    }
  }
}

// =====================================================================
// Detail panel
// =====================================================================

function selectNode(d) {
  G.selected = d.paper_id;
  if (G.nodeSel) G.nodeSel.classed("selected", (n) => n.paper_id === G.selected);
  openPanel(d);
}

function closePanel() {
  G.selected = null;
  if (G.nodeSel) G.nodeSel.classed("selected", false);
  $("graph-panel").hidden = true;
  $("view-graph").classList.remove("panel-open");
  resize();
  if (G.sim) G.sim.alpha(0.2).restart();
}

async function openPanel(node) {
  const panel = $("graph-panel");
  panel.hidden = false;
  $("view-graph").classList.add("panel-open");
  resize();

  panel.innerHTML =
    '<div class="gp-head"><div class="gp-top"><h2 class="gp-title">' + esc(node.title || node.paper_id) +
    '</h2><button type="button" class="tool-btn gp-close">Close</button></div>' +
    '<div class="gp-sub mono" style="font-size:11px">fetching the record…</div></div>' +
    '<div class="gp-body"></div>';
  panel.querySelector(".gp-close").addEventListener("click", closePanel);

  const paperId = node.paper_id;
  const [paper, citations, citedBy, neighbors] = await Promise.all([
    api("/papers/" + encodeURIComponent(paperId)).catch(() => null),
    api("/papers/" + encodeURIComponent(paperId) + "/citations").catch(() => []),
    api("/papers/" + encodeURIComponent(paperId) + "/cited-by").catch(() => []),
    api("/papers/" + encodeURIComponent(paperId) + "/neighbors?edge_types=SEMANTICALLY_SIMILAR_TO").catch(() => null),
  ]);
  if (G.selected !== paperId || panel.hidden) return;

  const head = panel.querySelector(".gp-head");
  const sub = head.querySelector(".gp-sub");
  sub.className = "gp-sub";
  const bits = [];
  if (paper) {
    const who = authorsLine(paper.authors, 4);
    if (who) bits.push(esc(who));
  }
  if ((paper && paper.year) || node.year) bits.push(esc((paper && paper.year) || node.year));
  bits.push('<span class="mono">' + (node.in_citations || 0) + " cited-by · " + (node.out_citations || 0) + " refs</span>");
  sub.innerHTML = bits.join(" · ");

  const actions = el('<div class="gp-actions"></div>');
  const readBtn = el('<button type="button" class="btn primary">Open in reader</button>');
  readBtn.addEventListener("click", () => emit("open-reader", paperId));
  const detailBtn = el('<button type="button" class="btn ghost">Full record</button>');
  detailBtn.addEventListener("click", () => openPaperDrawer(paperId));
  actions.appendChild(readBtn);
  actions.appendChild(detailBtn);
  head.appendChild(actions);

  const body = panel.querySelector(".gp-body");
  body.innerHTML = "";

  // Cites: outgoing references (resolved ones link into the corpus).
  body.appendChild(panelSection("Cites", (citations || []).map((c) => ({
    id: c.cited_paper_id,
    title: c.cited_title || c.normalized_title || c.raw_reference,
    year: c.year,
  })), "This paper's references. Unresolved ones are outside the corpus."));

  body.appendChild(panelSection("Cited by", (citedBy || []).map((c) => ({
    id: c.citing_paper_id,
    title: c.citing_title || c.citing_paper_id,
    year: c.year,
  })), "No corpus paper cites this one yet."));

  // Similar: the semantic neighbors endpoint when present, else the semantic
  // edges already in the graph slice.
  let similar = [];
  if (Array.isArray(neighbors) && neighbors.length) {
    similar = neighbors.map((n) => ({
      id: n.paper_id,
      title: (n.metadata && n.metadata.title) || (G.byId.get(n.paper_id) || {}).title || n.paper_id,
      year: n.metadata && n.metadata.year,
    }));
  }
  if (!similar.length) {
    for (const l of G.links) {
      if (l.type !== "semantic") continue;
      const s = typeof l.source === "object" ? l.source.paper_id : l.source;
      const t = typeof l.target === "object" ? l.target.paper_id : l.target;
      const other = s === paperId ? t : (t === paperId ? s : null);
      if (!other) continue;
      const m = G.byId.get(other);
      similar.push({ id: other, title: (m && m.title) || other, year: m && m.year });
    }
  }
  body.appendChild(panelSection("Similar", similar, "No semantic neighbors in this slice."));
}

function panelSection(name, rows, emptyText) {
  const sec = el('<div class="gp-section"><h3>' + esc(name) + "</h3></div>");
  const usable = rows.filter((r) => r.title);
  if (!usable.length) {
    sec.appendChild(el('<div class="gp-none">' + esc(emptyText) + "</div>"));
    return sec;
  }
  for (const r of usable.slice(0, 12)) {
    const inCorpus = !!r.id;
    const row = el(
      '<button type="button" class="gp-row ' + (inCorpus ? "xref" : "plain") + '">' +
      '<span class="gp-row-title">' + esc(r.title) + "</span>" +
      (r.year ? ' <span class="gp-row-sub">' + esc(r.year) + "</span>" : "") +
      "</button>"
    );
    if (inCorpus) row.addEventListener("click", () => seedFrom(r.id, r.title));
    else row.disabled = true;
    sec.appendChild(row);
  }
  if (usable.length > 12) {
    sec.appendChild(el('<div class="gp-none">and ' + (usable.length - 12) + " more…</div>"));
  }
  return sec;
}

// =====================================================================
// Controls
// =====================================================================

function setEdgeTypes(v) {
  G.edgeTypes = v;
  $("graph-edge-seg").querySelectorAll("button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.edges === v));
  });
  loadGraph({});
}

export function seedFrom(paperId, title) {
  G.pendingTitle = title || null;
  $("graph-seed-input").value = title || "";
  closePanel();
  loadGraph({ seed: paperId });
}

function wireTypeahead() {
  const input = $("graph-seed-input");
  const box = $("graph-suggest");
  let searchToken = 0; // discard out-of-order typeahead responses
  const search = debounce(async () => {
    const token = ++searchToken;
    const q = input.value.trim();
    if (!q) { box.hidden = true; box.innerHTML = ""; return; }
    let papers;
    try { papers = await api("/papers?limit=8&query=" + encodeURIComponent(q)); }
    catch { return; }
    if (token !== searchToken) return;
    box.innerHTML = "";
    if (!papers || !papers.length) {
      box.innerHTML = '<div class="sg-empty">No matching papers.</div>';
      box.hidden = false;
      return;
    }
    for (const p of papers) {
      const sub = [authorsLine(p.authors, 1), p.year].filter(Boolean).join(" · ");
      const b = el('<button type="button"><span class="sg-title">' + esc(p.title || p.paper_id) + "</span>" +
        (sub ? '<span class="sg-sub">' + esc(sub) + "</span>" : "") + "</button>");
      b.addEventListener("click", () => {
        box.hidden = true; box.innerHTML = "";
        seedFrom(p.paper_id, p.title);
      });
      box.appendChild(b);
    }
    box.hidden = false;
  }, 220);
  input.addEventListener("input", search);
  document.addEventListener("click", (e) => {
    if (!box.hidden && !box.contains(e.target) && e.target !== input) box.hidden = true;
  });
}

export function suggestOpen() {
  const box = $("graph-suggest");
  if (!box.hidden) { box.hidden = true; return true; }
  return false;
}

export function panelOpen() {
  if (!$("graph-panel").hidden) { closePanel(); return true; }
  return false;
}

// =====================================================================

export function init() {
  $("graph-edge-seg").querySelectorAll("button").forEach((b) => {
    b.addEventListener("click", () => setEdgeTypes(b.dataset.edges));
  });
  $("graph-depth").addEventListener("change", function () {
    G.depth = num(this.value) || 1;
    loadGraph({});
  });
  $("graph-conf").addEventListener("input", function () {
    G.minConf = parseFloat(this.value) || 0;
    $("graph-conf-val").textContent = G.minConf.toFixed(2);
  });
  $("graph-conf").addEventListener("change", () => loadGraph({}));
  $("graph-reset").addEventListener("click", () => {
    $("graph-seed-input").value = "";
    $("graph-suggest").hidden = true;
    G.pendingTitle = null;
    closePanel();
    loadGraph({ seed: null });
  });
  wireTypeahead();
  window.addEventListener("resize", debounce(() => {
    if (!$("view-graph").hidden) { resize(); if (G.sim) G.sim.alpha(0.3).restart(); }
  }, 200));

  on("seed-graph", ({ paperId, title }) => {
    activate();
    seedFrom(paperId, title);
  });
}

export function activate() {
  initGraph();
  requestAnimationFrame(() => {
    resize();
    if (!G.loaded) loadGraph({ seed: null });
  });
}
