import type * as D3 from "d3";
import * as d3 from "d3";
// Graph — force-directed citation + similarity explorer. Nodes are coloured
// by cluster (muted print palette), soft hulls gather each cluster, and the
// view is legible at every altitude: at low zoom the clusters read (labelled
// hulls, only hubs named), at high zoom every paper that fits is named. Single-click a
// node to focus its 1-hop neighbourhood; double-click to travel there.
//
// Edge-type and confidence filtering happen client-side (we always fetch the
// full `both` / min_confidence=0 slice) so toggles, the confidence histogram,
// edge fade-outs and the unconnected tray all react instantly without a
// round-trip. Depth and seed still refetch.
import { api } from "./api.js";
import { emit } from "./bus.js";
import { $, authorsLine, busyLine, debounce, el, esc, num, showElapsed, skeleton, toast } from "./dom.js";
import { openPaperDrawer } from "./drawer.js";
import * as trace from "./trace.js";
import { mountPaperTypeahead } from "./typeahead.js";

interface GraphNode extends D3.SimulationNodeDatum {
  paper_id: string;
  title?: string | null;
  authors?: string[] | null;
  year?: number | null;
  cluster?: number;
  in_citations?: number;
  out_citations?: number;
  __r?: number;
  __labRank?: number;
  __labChars?: number;
  __dragged?: boolean;
}
interface GraphLink extends D3.SimulationLinkDatum<GraphNode> {
  _id: string;
  type: "citation" | "semantic" | string;
  confidence?: number | null;
  source: string | GraphNode;
  target: string | GraphNode;
}
interface GraphCluster {
  id: number;
  size: number;
  label?: string | null;
}
interface GraphExploreResponse {
  nodes?: GraphNode[];
  edges?: Array<{ source: string; target: string; type: string; confidence?: number | null }>;
  clusters?: GraphCluster[];
  truncated?: boolean;
}
interface GraphLoadOptions {
  seed?: string | null;
  merge?: boolean;
}
interface PaintOptions {
  refit?: boolean;
  alpha?: number;
  fade?: boolean;
}
interface HullFrame {
  cluster: number;
  members: GraphNode[];
  hull: [number, number][] | null;
  cx: number;
  cy: number;
  n: number;
}
interface PanelRow {
  id?: string | null;
  title: string;
  year?: number | string | null;
  ctx?: string | null;
  // Only unresolved references carry these: the arXiv id recovered from the
  // reference text, and whether this session is what put the paper in the
  // library (which is what earns the "in library" chip).
  arxivId?: string | null;
  added?: boolean;
}
interface TabDefinition {
  key: string;
  label: string;
  rows: PanelRow[];
  cite?: boolean;
  failed?: boolean; // the fetch behind this tab errored — not "nothing to show"
  empty: string;
}
interface CitationRecord {
  cited_paper_id?: string | null;
  cited_title?: string | null;
  normalized_title?: string | null;
  raw_reference?: string | null;
  year?: number | null;
  context_sentence?: string | null;
  arxiv_id?: string | null;
}
interface IngestedPaper {
  paper_id: string;
  created: boolean;
}
interface CitedByRecord {
  citing_paper_id?: string | null;
  citing_title?: string | null;
  year?: number | null;
}
interface NeighborRecord {
  paper_id: string;
  metadata?: { title?: string | null; year?: number | null } | null;
}
interface PaperDetail {
  authors?: string[] | null;
  year?: number | null;
}
interface GraphState {
  inited: boolean;
  loaded: boolean;
  cites: boolean;
  semantic: boolean;
  depth: number;
  minConf: number;
  seed: string | null;
  pendingTitle: string | null;
  nodes: GraphNode[];
  links: GraphLink[];
  active: GraphNode[];
  activeIds: Set<string>;
  activeLinks: GraphLink[];
  unconnected: GraphNode[];
  byId: Map<string, GraphNode>;
  linkIds: Set<string>;
  clusters: GraphCluster[];
  clusterLabelMap: Map<number, string>;
  activeClusters: Set<number>;
  selected: string | null;
  focusId: string | null;
  neighbors: Set<string>;
  pathChain: string[];
  pathIds: Set<string>;
  pathEdges: Set<string>;
  isolateCluster: number | null;
  hoverCluster: number | null;
  maxDeg: number;
  k: number;
  __lastZoom: number;
  w: number;
  h: number;
  svg: D3.Selection<SVGSVGElement, unknown, HTMLElement, unknown>;
  sim: D3.Simulation<GraphNode, GraphLink>;
  zoomLayer: D3.Selection<SVGGElement, unknown, HTMLElement, unknown>;
  hullG: D3.Selection<SVGGElement, unknown, HTMLElement, unknown>;
  hullLabelG: D3.Selection<SVGGElement, unknown, HTMLElement, unknown>;
  linkG: D3.Selection<SVGGElement, unknown, HTMLElement, unknown>;
  nodeG: D3.Selection<SVGGElement, unknown, HTMLElement, unknown>;
  linkSel: D3.Selection<SVGLineElement, GraphLink, SVGGElement, unknown> | null;
  nodeSel: D3.Selection<SVGGElement, GraphNode, SVGGElement, unknown> | null;
  zoom: D3.ZoomBehavior<SVGSVGElement, unknown>;
  fitPending: boolean;
}
const G: GraphState = {
  inited: false,
  loaded: false,
  cites: true, // citation edges visible
  semantic: true, // semantic edges visible
  depth: 1,
  minConf: 0,
  seed: null,
  pendingTitle: null,
  nodes: [], // every hydrated node from the slice
  links: [], // every edge from the slice (unfiltered)
  active: [], // nodes with >=1 visible edge — these enter the sim
  activeIds: new Set(),
  activeLinks: [], // edges passing the current toggle/threshold filters
  unconnected: [], // nodes with 0 visible edges — the bottom tray
  byId: new Map(),
  linkIds: new Set(),
  clusters: [],
  clusterLabelMap: new Map(),
  activeClusters: new Set(),
  selected: null, // paper shown in the detail panel
  focusId: null, // node whose 1-hop neighbourhood is emphasised
  neighbors: new Set(),
  pathChain: [], // the traced claim chain in full, corpus-wide
  pathIds: new Set(), // the part of it on the current slice
  pathEdges: new Set(), // its consecutive on-slice pairs, keyed order-independently
  isolateCluster: null,
  hoverCluster: null,
  maxDeg: 1,
  k: 1, // current zoom scale
  __lastZoom: 0,
  w: 800,
  h: 600,
  svg: null!,
  sim: null!,
  zoomLayer: null!,
  hullG: null!,
  hullLabelG: null!,
  linkG: null!,
  nodeG: null!,
  linkSel: null,
  nodeSel: null,
  zoom: null!,
  fitPending: false,
};
const SCALE_EXTENT: [number, number] = [0.2, 4];
// Altitude breakpoints on the zoom scale k. Below LOW: clusters lead, only
// hubs named. Between LOW and HIGH: node labels fade in by degree rank. Above
// HIGH: everything that fits named, hull labels shrink to tags.
const K_LOW = 0.75;
const K_HIGH = 1.5;
// Alpha thresholds that gate the tick-path throttles below — keyed off the
// sim's own cooling curve rather than a fixed tick count, so the behaviour
// tracks however long a given layout actually takes to settle.
const ALPHA_SETTLE = 0.08; // below this the layout reads as settled: the label declutter reruns once, hulls recompute every tick
const HULL_ALPHA_HOT = 0.1; // above this hulls are still churning fast: only recompute the polygon every 3rd tick
const HUB_LABELS = 6; // hubs always named at overview altitude
// Mid altitude ramps toward a density-derived label budget, not n — the
// screen-space declutter pass decides what actually fits.
const MID_LABEL_FRAC = 0.3;
// Node-label screen size in px — held constant across k by the --ls
// counter-scale (see updateAltitude / .gnode text in app.css).
const LABEL_FS = 10.5;
const LABEL_EM = 0.58; // avg glyph width in em — cheap width estimate, no getBBox
const deg = (d: GraphNode) => (d.in_citations || 0) + (d.out_citations || 0);
const radius = (d: GraphNode) => 6 + (Math.sqrt(deg(d)) / Math.sqrt(G.maxDeg || 1)) * 14;
const clusterOf = (d: GraphNode) => (typeof d.cluster === "number" ? d.cluster : 0);
const clIdx = (c: number) => ((c % 8) + 8) % 8;
const clusterClass = (d: GraphNode) => "cl-" + clIdx(clusterOf(d));
const srcId = (l: GraphLink) => (typeof l.source === "object" ? l.source.paper_id : l.source);
const tgtId = (l: GraphLink) => (typeof l.target === "object" ? l.target.paper_id : l.target);
const clOf = (id: string) => {
  const m = G.byId.get(id);
  return m ? clusterOf(m) : -1;
};
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function labelFor(d: GraphNode) {
  const t = d.title || d.paper_id;
  return t.length > 30 ? t.slice(0, 29) + "…" : t;
}
// =====================================================================
// Setup
// =====================================================================
// Returns false when the graph cannot start, so callers stop rather than run
// on into a render with no svg.
function initGraph() {
  if (G.inited) return true;
  if (typeof d3 === "undefined") {
    setStageState(
      '<span class="big">The graph could not start.</span>' +
        "<p>The graph library failed to load. Reload the page to try again — the reader and Ask views are unaffected.</p>",
    );
    return false;
  }
  G.svg = d3.select<SVGSVGElement, unknown>("#graph-svg");
  const defs = G.svg.append("defs");
  defs
    .append("marker")
    .attr("id", "graph-arrow")
    .attr("viewBox", "0 -5 10 10")
    .attr("refX", 8)
    .attr("refY", 0)
    .attr("markerWidth", 7)
    .attr("markerHeight", 7)
    .attr("orient", "auto")
    .append("path")
    .attr("class", "graph-arrowhead")
    .attr("d", "M0,-4L8,0L0,4");
  G.zoomLayer = G.svg.append("g");
  G.hullG = G.zoomLayer.append("g");
  G.linkG = G.zoomLayer.append("g");
  G.nodeG = G.zoomLayer.append("g");
  // Hull labels ride above nodes: they carry the overview reading and must
  // not drown under edges and node labels.
  G.hullLabelG = G.zoomLayer.append("g").attr("class", "hull-labels k-mid");
  resize();
  trackToolbarHeight();
  G.sim = d3
    .forceSimulation<GraphNode>()
    .force(
      "link",
      d3
        .forceLink<GraphNode, GraphLink>()
        .id((d: GraphNode) => d.paper_id)
        .distance(76)
        .strength(0.3),
    )
    // distanceMax keeps long-range repulsion from flinging disconnected
    // components to the edges of the stage.
    .force("charge", d3.forceManyBody().strength(-240).distanceMax(360))
    .force("center", d3.forceCenter(G.w / 2, G.h / 2))
    // forceCenter only pins the centroid; x/y tether each node individually so
    // linkless outliers settle near the main mass instead of drifting away.
    .force("x", d3.forceX(G.w / 2).strength(0.05))
    .force("y", d3.forceY(G.h / 2).strength(0.05))
    .force(
      "collide",
      d3.forceCollide<GraphNode>().radius((d) => (d.__r || 8) + 6),
    )
    .force("cluster", forceCluster(0.06))
    .on("tick", ticked)
    // Guarantees the "once at sim end" declutter pass even if a run happens
    // to cool without ever registering a downward crossing in ticked().
    .on("end", () => scheduleAltitude());
  G.zoom = d3
    .zoom<SVGSVGElement, unknown>()
    .scaleExtent(SCALE_EXTENT)
    .on("zoom", (ev: D3.D3ZoomEvent<SVGSVGElement, unknown>) => {
      G.zoomLayer.attr("transform", String(ev.transform));
      G.k = ev.transform.k;
      // Counter-scale synchronously so labels don't shimmer a frame behind the
      // transform; the declutter pass itself is rAF-throttled.
      G.zoomLayer.style("--ls", 1 / G.k);
      if (ev.sourceEvent) G.__lastZoom = Date.now();
      scheduleAltitude(true);
    });
  G.svg.call(G.zoom).on("dblclick.zoom", null);
  // Double-click empty canvas fits; single-click clears focus. Node handlers
  // stopPropagation so these never fire for a node. The clear is deferred and
  // cancelled by dblclick, so a double-click never both closes the panel and fits.
  let clickTimer: ReturnType<typeof setTimeout> | null = null;
  G.svg.on("dblclick", () => {
    if (clickTimer) {
      clearTimeout(clickTimer);
      clickTimer = null;
    }
    zoomToFit();
  });
  G.svg.on("click", (ev: MouseEvent) => {
    if (ev.target instanceof Element && ev.target.closest("g.gnode")) return;
    if (Date.now() - G.__lastZoom < 250) return; // ignore the click that ends a pan
    if (clickTimer) clearTimeout(clickTimer);
    clickTimer = setTimeout(() => {
      clickTimer = null;
      if (G.selected != null || G.focusId != null) closePanel();
    }, 260);
  });
  G.inited = true;
  return true;
}
// Same-cluster attraction: pull each node gently toward its cluster centroid
// so topical papers gather.
function forceCluster(strength: number): D3.Force<GraphNode, GraphLink> {
  let nodes: GraphNode[] = [];
  const force = (alpha: number) => {
    const centroids = new Map<number, { x: number; y: number; n: number }>();
    for (const n of nodes) {
      const c = clusterOf(n);
      const agg = centroids.get(c) || { x: 0, y: 0, n: 0 };
      agg.x += n.x ?? 0;
      agg.y += n.y ?? 0;
      agg.n += 1;
      centroids.set(c, agg);
    }
    for (const n of nodes) {
      const agg = centroids.get(clusterOf(n));
      if (!agg || agg.n < 2) continue;
      n.vx = (n.vx ?? 0) + (agg.x / agg.n - (n.x ?? 0)) * strength * alpha;
      n.vy = (n.vy ?? 0) + (agg.y / agg.n - (n.y ?? 0)) * strength * alpha;
    }
  };
  force.initialize = (ns: GraphNode[]) => {
    nodes = ns;
  };
  return force;
}
// The truncation pill hangs just below the toolbar, which wraps to two or three
// rows on a narrow stage — publish the toolbar's measured height so CSS can
// place the pill under it instead of assuming a single row.
function trackToolbarHeight() {
  const stage = $("graph-stage");
  const bar = document.querySelector<HTMLElement>(".graph-toolbar");
  if (!bar) return;
  const sync = () => {
    stage.style.setProperty("--gt-h", bar.offsetHeight + "px");
  };
  sync();
  if (typeof ResizeObserver === "function") new ResizeObserver(sync).observe(bar);
  else window.addEventListener("resize", debounce(sync, 200));
}
function resize() {
  const r = $("graph-stage").getBoundingClientRect();
  if (r.width > 0) {
    G.w = r.width;
    G.h = r.height;
  }
  if (G.sim) {
    G.sim.force("center", d3.forceCenter(G.w / 2, G.h / 2));
    G.sim.force("x", d3.forceX(G.w / 2).strength(0.05));
    G.sim.force("y", d3.forceY(G.h / 2).strength(0.05));
  }
}
// How far the fit may zoom *in*. A corpus-sized slice stops just above K_LOW
// so the default framing reads as clusters + hubs rather than a wall of
// labels; a small seeded neighbourhood has no wall to avoid, and under that cap
// it sat as a speck in the middle of an empty stage — so sparse layouts are
// allowed to fill the frame and name their nodes.
function fitCap(n: number) {
  if (n <= 12) return 2.2;
  if (n <= 18) return 1.7;
  if (n <= 45) return 1.15;
  return 0.9;
}
// Frame the whole layout inside the (panel-aware) stage. Builds an absolute
// transform from settled node positions — never composes with the current one,
// so repeated reseeds can't drift the view.
function zoomToFit(padding = 48) {
  if (!G.active.length || !G.svg || !G.zoom) return;
  let minX = Infinity,
    minY = Infinity,
    maxX = -Infinity,
    maxY = -Infinity;
  for (const n of G.active) {
    if (n.x == null || n.y == null) continue;
    const r = n.__r || 8;
    minX = Math.min(minX, n.x - r);
    minY = Math.min(minY, n.y - r);
    maxX = Math.max(maxX, n.x + r);
    maxY = Math.max(maxY, n.y + r);
  }
  if (!Number.isFinite(minX)) return;
  const bw = Math.max(1, maxX - minX),
    bh = Math.max(1, maxY - minY);
  const availW = Math.max(1, G.w - padding * 2),
    availH = Math.max(1, G.h - padding * 2);
  let k = Math.min(availW / bw, availH / bh, fitCap(G.active.length));
  k = Math.max(SCALE_EXTENT[0], Math.min(SCALE_EXTENT[1], k));
  const cx = (minX + maxX) / 2,
    cy = (minY + maxY) / 2;
  const t = d3.zoomIdentity
    .translate(G.w / 2, G.h / 2)
    .scale(k)
    .translate(-cx, -cy);
  const sel = reducedMotion() ? G.svg : G.svg.transition().duration(400);
  sel.call(G.zoom.transform, t);
}
// Translate-only pan (scale preserved) that carries a node to the visible
// centre of the panel-aware stage. Never touches k.
function panToNode(d: GraphNode, dur = 350) {
  if (!G.zoom || !G.svg || d.x == null) return;
  const t = d3.zoomTransform(G.svg.node()!);
  const k = t.k;
  const tx = G.w / 2 - k * d.x;
  const ty = G.h / 2 - k * (d.y ?? 0);
  const nt = d3.zoomIdentity.translate(tx, ty).scale(k);
  const sel = reducedMotion() ? G.svg : G.svg.transition().duration(dur);
  sel.call(G.zoom.transform, nt);
}
function zoomBy(factor: number) {
  const sel = reducedMotion() ? G.svg : G.svg.transition().duration(200);
  sel.call(G.zoom.scaleBy, factor);
}
// =====================================================================
// Data
// =====================================================================
function params(seed?: string | null) {
  // Fetch the full slice; edge-type + confidence filtering is client-side.
  const p: Record<string, string | number> = { edge_types: "both", depth: G.depth, min_confidence: 0, limit: 150 };
  if (seed) p.seed = seed;
  return (
    "?" +
    Object.entries(p)
      .map(([k, v]) => encodeURIComponent(k) + "=" + encodeURIComponent(String(v)))
      .join("&")
  );
}
function ingest(data: GraphExploreResponse, replace = false) {
  if (replace) {
    G.nodes = [];
    G.links = [];
    G.byId = new Map();
    G.linkIds = new Set();
  }
  for (const raw of data.nodes || []) {
    const ex = G.byId.get(raw.paper_id);
    if (ex) {
      Object.assign(ex, raw, { x: ex.x, y: ex.y, vx: ex.vx, vy: ex.vy });
      continue;
    }
    const base = G.seed ? G.byId.get(G.seed) : null;
    raw.x = (base?.x ?? G.w / 2) + (Math.random() - 0.5) * 100;
    raw.y = (base?.y ?? G.h / 2) + (Math.random() - 0.5) * 100;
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
    G.nodes.forEach((n: GraphNode) => {
      if (typeof n.cluster !== "number") n.cluster = 0;
    });
    G.clusters = [{ id: 0, size: G.nodes.length, label: null }];
  }
  G.clusterLabelMap = new Map((G.clusters || []).map((c: GraphCluster) => [c.id, c.label || "cluster " + c.id]));
}
let loadToken = 0; // monotonic; stale /graph/explore responses are discarded
async function loadGraph(opts: GraphLoadOptions = {}) {
  const token = ++loadToken;
  // Mark loaded up front so activate()'s deferred overview load cannot
  // clobber a seeded load that started first.
  G.loaded = true;
  const seed = "seed" in opts ? opts.seed : G.seed;
  setStageState(busyLine("building the graph…"));
  let data: GraphExploreResponse;
  try {
    data = await api<GraphExploreResponse>("/graph/explore" + params(seed));
  } catch (e) {
    if (token !== loadToken) return;
    setStageState(
      '<span class="big">The graph is unavailable.</span><p>' +
        esc(e instanceof Error ? e.message : String(e)) +
        "</p>",
    );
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
  if (!G.active.length) renderEmpty();
}
function setStageState(html?: string | null) {
  const node = $("graph-state");
  if (html == null) {
    node.hidden = true;
    node.innerHTML = "";
    return;
  }
  node.hidden = false;
  node.innerHTML = html;
}
function renderEmpty() {
  const msg =
    G.cites && !G.semantic
      ? "No citation links resolved in this slice. Turn on semantic links, or grow the corpus so references resolve."
      : "No links to explore here. Loosen the confidence filter, seed from another paper, or grow the corpus.";
  setStageState('<span class="big">Nothing to connect yet.</span><p>' + esc(msg) + '</p><div class="actions"></div>');
  const actions = $("graph-state").querySelector<HTMLElement>(".actions")!;
  if (!G.semantic) {
    const b = el('<button type="button" class="btn primary">Show semantic links</button>');
    b.addEventListener("click", () => {
      if (!G.semantic) toggleEdge("semantic");
    });
    actions.appendChild(b);
  }
  const grow = el('<button type="button" class="btn ghost">Grow the corpus</button>');
  grow.addEventListener("click", () => emit("show-ask-grow"));
  actions.appendChild(grow);
}
// =====================================================================
// Rendering
// =====================================================================
function linkVisible(l: GraphLink) {
  if (l.type === "citation") return G.cites;
  if (l.type === "semantic") return G.semantic && (l.confidence || 0) >= G.minConf;
  return true;
}
// Split the slice into the connected mass (enters the sim) and the tray of
// papers with no visible edge under the current filters.
function partition() {
  G.activeLinks = G.links.filter(linkVisible);
  const conn = new Set();
  for (const l of G.activeLinks) {
    conn.add(srcId(l));
    conn.add(tgtId(l));
  }
  if (G.seed) conn.add(G.seed);
  G.active = [];
  G.unconnected = [];
  G.activeIds = new Set();
  for (const n of G.nodes) {
    if (conn.has(n.paper_id)) {
      G.active.push(n);
      G.activeIds.add(n.paper_id);
    } else G.unconnected.push(n);
  }
  G.activeClusters = new Set(G.active.map(clusterOf));
  // Keep emphasis anchors consistent with the freshly filtered link set:
  if (G.focusId != null) {
    if (!G.activeIds.has(G.focusId)) {
      G.focusId = null;
      G.neighbors = new Set();
    }
    // A surviving focus must recompute its neighbours from the new links, or
    // node emphasis (stale set) and edge emphasis (live) would disagree.
    else {
      G.neighbors = neighborIds(G.focusId);
    }
  }
  // The chain is corpus-wide and the slice moves under it (filters, depth, a
  // reseed), so re-derive the visible part here and tell the rail when it
  // changed — silently dropping the highlight would leave the rail claiming one.
  if (G.pathChain.length) {
    const was = G.pathIds.size;
    const shown = derivePath();
    if (shown !== was) trace.chainVisibilityChanged(shown);
  }
  // A cluster isolate/hover whose members all dropped to the tray would dim the
  // whole graph with no on-screen chip to undo it — clear it automatically.
  if (G.isolateCluster != null && !G.activeClusters.has(G.isolateCluster)) G.isolateCluster = null;
  if (G.hoverCluster != null && !G.activeClusters.has(G.hoverCluster)) G.hoverCluster = null;
}
// One place that (re)binds selections and steps the sim. `refit` arms the
// settle-time zoomToFit; `fade` animates removed edges out.
function paint({ refit = false, alpha = 0.6, fade = false }: PaintOptions = {}) {
  partition();
  G.maxDeg = 1;
  for (const d of G.active) G.maxDeg = Math.max(G.maxDeg, deg(d));
  // Degree rank drives which labels appear at mid altitude (hubs first).
  [...G.active]
    .sort((a: GraphNode, b: GraphNode) => deg(b) - deg(a))
    .forEach((d: GraphNode, i: number) => {
      d.__labRank = i;
    });
  // Cluster membership is fixed for this paint cycle — regroup once here
  // rather than every tick (see rebuildHullGroups / drawHulls).
  rebuildHullGroups();
  bindLinks(fade);
  bindNodes();
  G.sim.nodes(G.active);
  G.sim.force<D3.ForceLink<GraphNode, GraphLink>>("link")?.links(G.activeLinks);
  if (refit) G.fitPending = true;
  G.sim.alpha(alpha).restart();
  refreshEmphasis();
  updateAltitude();
  renderTray();
}
function render() {
  paint({ refit: true, alpha: 0.9 });
  renderLegend();
  renderHistogram();
  $("graph-depth").hidden = !G.seed;
}
// Filter-only update (toggle / threshold): rebind, gently reheat so nodes that
// gained or lost edges resettle, but never refit the view.
function applyFilters(fade = false) {
  paint({ refit: false, alpha: 0.4, fade });
  renderLegend();
}
function bindLinks(fade = false) {
  const link = G.linkG.selectAll<SVGLineElement, GraphLink>("line").data(G.activeLinks, (d: GraphLink) => d._id);
  const exit = link.exit();
  if (fade && !reducedMotion()) {
    exit.style("pointer-events", "none").transition().duration(220).style("opacity", 0).remove();
  } else {
    exit.remove();
  }
  G.linkSel = link
    .enter()
    .append("line")
    .merge(link)
    // A link that re-enters mid-fade rejoins the update selection while its
    // exit transition (and pending .remove()) is still queued — interrupt it so
    // a now-active line isn't deleted out from under us, and reset its style.
    .interrupt()
    .attr("class", (d: GraphLink) => "glink " + d.type)
    .attr("marker-end", (d: GraphLink) => (d.type === "citation" ? "url(#graph-arrow)" : null))
    .style("opacity", null)
    .style("pointer-events", null);
}
function bindNodes() {
  const node = G.nodeG.selectAll<SVGGElement, GraphNode>("g.gnode").data(G.active, (d: GraphNode) => d.paper_id);
  node.exit().remove();
  const enter = node.enter().append("g").attr("class", "gnode").call(drag());
  enter.append("circle");
  enter.append("title");
  enter.append("text").attr("y", 4);
  enter
    .on("click", (ev: MouseEvent, d: GraphNode) => {
      ev.stopPropagation();
      if (d.__dragged) {
        d.__dragged = false;
        return;
      }
      selectNode(d);
    })
    .on("dblclick", (ev: MouseEvent, d: GraphNode) => {
      ev.stopPropagation();
      reseedAnimated(d.paper_id, d.title);
    });
  G.nodeSel = enter.merge(node);
  G.nodeSel.classed("seed", (d: GraphNode) => d.paper_id === G.seed);
  G.nodeSel
    .select("circle")
    .attr("r", (d: GraphNode) => {
      d.__r = radius(d);
      return d.__r;
    })
    .attr("class", (d: GraphNode) => clusterClass(d));
  G.nodeSel
    .select("title")
    .text(
      (d: GraphNode) =>
        (d.title || d.paper_id) +
        (d.year ? " (" + d.year + ")" : "") +
        "\n" +
        (d.in_citations || 0) +
        " cited-by · " +
        (d.out_citations || 0) +
        " references",
    );
  G.nodeSel
    .select("text")
    .attr("x", (d: GraphNode) => (d.__r || 8) + 4)
    // Cache char count for the declutter width estimate — once per paint,
    // never getBBox in the zoom path.
    .text((d: GraphNode) => {
      const s = labelFor(d);
      d.__labChars = s.length;
      return s;
    });
}
function drag() {
  return d3
    .drag<SVGGElement, GraphNode>()
    .on("start", (ev: D3.D3DragEvent<SVGGElement, GraphNode, GraphNode>, d: GraphNode) => {
      if (!ev.active) G.sim.alphaTarget(0.3).restart();
      d.fx = d.x;
      d.fy = d.y;
      d.__dragged = false;
    })
    .on("drag", (ev: D3.D3DragEvent<SVGGElement, GraphNode, GraphNode>, d: GraphNode) => {
      d.fx = ev.x;
      d.fy = ev.y;
      d.__dragged = true;
    })
    .on("end", (ev: D3.D3DragEvent<SVGGElement, GraphNode, GraphNode>, d: GraphNode) => {
      if (!ev.active) G.sim.alphaTarget(0);
      d.fx = null;
      d.fy = null;
    });
}
function trimEnd(d: GraphLink & { source: GraphNode; target: GraphNode }) {
  const sx = d.source.x ?? 0,
    sy = d.source.y ?? 0;
  const tx = d.target.x ?? 0,
    ty = d.target.y ?? 0;
  const dx = tx - sx,
    dy = ty - sy;
  const dist = Math.sqrt(dx * dx + dy * dy) || 1;
  const pad = (d.target.__r || 8) + (d.type === "citation" ? 7 : 2);
  return { x: tx - (dx / dist) * pad, y: ty - (dy / dist) * pad };
}
const HULL_LINE = d3.line<[number, number]>().curve(d3.curveCatmullRomClosed.alpha(0.8));
// Cluster membership is fixed for the life of a paint() cycle — only member
// positions move between ticks — so group once here and let drawHulls reuse
// it every tick instead of re-partitioning G.active each frame.
let hullFrame: HullFrame[] = []; // [{cluster, members, hull, cx, cy, n}] — one entry per rendered hull
let hullTick = 0;
let hullDirty = true; // forces one full geometry pass the next time drawHulls runs
function rebuildHullGroups() {
  const groups = new Map<number, GraphNode[]>();
  for (const n of G.active) {
    const c = clusterOf(n);
    const members = groups.get(c) ?? [];
    members.push(n);
    groups.set(c, members);
  }
  hullFrame = [];
  for (const [c, members] of groups) {
    if (members.length < 3 || groups.size < 2) continue;
    hullFrame.push({ cluster: c, members, hull: null, cx: 0, cy: 0, n: members.length });
  }
  hullTick = 0;
  hullDirty = true;
}
// Hulls and their labels track the sim every tick, but the two pieces cost
// very differently: the centroid is a cheap sum over members, while the
// polygon (pad four corners per member, then a convex hull) is the expensive
// part profiling flagged. So the centroid — and therefore the label
// transform — updates every tick; the polygon only gets recomputed every 3rd
// tick while the sim is still hot, every tick once it cools below
// HULL_ALPHA_HOT, and always on the first tick after a paint() (hullDirty)
// so a freshly (re)bound hull never renders with stale or missing geometry.
function drawHulls() {
  const alpha = G.sim ? G.sim.alpha() : 1;
  hullTick++;
  const fullGeometry = hullDirty || alpha < HULL_ALPHA_HOT || hullTick % 3 === 0;
  if (fullGeometry) hullDirty = false;
  const pad = 26;
  for (const h of hullFrame) {
    let cx = 0,
      cy = 0;
    for (const m of h.members) {
      cx += m.x ?? 0;
      cy += m.y ?? 0;
    }
    h.cx = cx / h.n;
    h.cy = cy / h.n;
    if (fullGeometry) {
      const pts: [number, number][] = [];
      for (const m of h.members)
        pts.push(
          [(m.x ?? 0) - pad, m.y ?? 0],
          [(m.x ?? 0) + pad, m.y ?? 0],
          [m.x ?? 0, (m.y ?? 0) - pad],
          [m.x ?? 0, (m.y ?? 0) + pad],
        );
      h.hull = d3.polygonHull(pts);
    }
  }
  const hulls = hullFrame.filter((h): h is HullFrame & { hull: [number, number][] } => h.hull !== null);
  const sel = G.hullG.selectAll<SVGPathElement, HullFrame>("path").data(hulls, (d: HullFrame) => d.cluster);
  sel.exit().remove();
  const pathSel = sel
    .enter()
    .append("path")
    .attr("class", (d: HullFrame) => "cluster-hull cl-" + clIdx(d.cluster))
    .merge(sel);
  if (fullGeometry) pathSel.attr("d", (d: HullFrame & { hull: [number, number][] }) => HULL_LINE(d.hull));
  // Hull labels: cluster terms + paper count, rendered near the centroid.
  // Text and dim state are static per hull-set/emphasis-state, so they're only
  // (re)bound on a full-geometry pass — never every tick. They can't be
  // enter-only: the data key is the cluster id, which survives a reseed while
  // its terms and member count change, so an update-selection hull would keep
  // the previous slice's label.
  const lab = G.hullLabelG.selectAll<SVGGElement, HullFrame>("g.hlab").data(hulls, (d: HullFrame) => d.cluster);
  lab.exit().remove();
  const le = lab.enter().append("g").attr("class", "hlab");
  // --hl carries the cluster hue to the label ink (dark mode tints hull labels
  // with it so they read apart from the neutral node labels).
  le.style("--hl", (d: HullFrame) => "var(--cluster-" + clIdx(d.cluster) + ")");
  le.append("text").attr("class", "hull-label terms");
  le.append("text").attr("class", "hull-label count").attr("dy", "1.2em");
  const merged = le.merge(lab);
  merged.attr("transform", (d: HullFrame) => "translate(" + d.cx + "," + d.cy + ")");
  if (fullGeometry) {
    merged.select("text.terms").text((d: HullFrame) => G.clusterLabelMap.get(d.cluster) || "");
    merged.select("text.count").text((d: HullFrame) => d.n + " paper" + (d.n === 1 ? "" : "s"));
    // Keep dim state in sync with the current cluster hover/isolate.
    const hv = G.isolateCluster != null ? G.isolateCluster : G.hoverCluster;
    merged.classed("dim", (d: HullFrame) => hv != null && d.cluster !== hv);
  }
}
function ticked() {
  if (G.linkSel) {
    G.linkSel
      .attr("x1", (d: GraphLink) => (d.source as GraphNode).x ?? 0)
      .attr("y1", (d: GraphLink) => (d.source as GraphNode).y ?? 0)
      .attr("x2", (d: GraphLink) => trimEnd(d as GraphLink & { source: GraphNode; target: GraphNode }).x)
      .attr("y2", (d: GraphLink) => trimEnd(d as GraphLink & { source: GraphNode; target: GraphNode }).y);
  }
  if (G.nodeSel) G.nodeSel.attr("transform", (d: GraphNode) => "translate(" + d.x + "," + d.y + ")");
  drawHulls();
  // Once the layout has cooled, frame it. A drag/panel nudge uses alphaTarget
  // 0.3 without setting fitPending, so it won't retrigger a fit.
  if (G.fitPending && G.sim.alpha() < 0.06) {
    G.fitPending = false;
    zoomToFit();
  }
  // Re-declutter once on the downward crossing into "settled" — not every
  // frame below the threshold, which used to rearm an rAF-throttled pass on
  // every tick through the whole cooling tail. The sim's "end" event covers
  // the final pass if this crossing is ever missed.
  if (G.sim.alpha() < ALPHA_SETTLE) {
    if (!altSettled) {
      altSettled = true;
      scheduleAltitude();
    }
  } else {
    altSettled = false;
  }
}
// =====================================================================
// Semantic zoom — labels as a function of altitude, degree + screen space
// =====================================================================
let altPending = false;
let altPendingFromZoom = false;
let altSettled = false; // has ticked() already fired the settle-time declutter for this cooling run?
function scheduleAltitude(fromZoom = false) {
  if (fromZoom) altPendingFromZoom = true;
  if (altPending) return;
  altPending = true;
  requestAnimationFrame(() => {
    altPending = false;
    const fz = altPendingFromZoom;
    altPendingFromZoom = false;
    updateAltitude(fz);
  });
}
// Placement priority when labels compete for screen space.
const labPrio = (d: GraphNode) =>
  d.paper_id === G.seed || G.pathIds.has(d.paper_id)
    ? 0
    : d.paper_id === G.selected
      ? 1
      : G.focusId != null && G.neighbors.has(d.paper_id)
        ? 2
        : 3;
let lastAltBand: number | null = null;
function updateAltitude(fromZoom = false) {
  if (!G.nodeSel) return;
  const k = G.k || 1;
  G.zoomLayer.style("--ls", 1 / k); // counter-scale before any zoom event fires
  const band = k < K_LOW ? 0 : k < K_HIGH ? 1 : 2;
  // A pure zoom that stays inside the same altitude band while the sim is
  // settled changes nothing this function would decide — the --ls
  // counter-scale above already keeps existing labels crisp at the new
  // scale. Skip the O(n log n) declutter re-place.
  if (fromZoom && band === lastAltBand && G.sim.alpha() < ALPHA_SETTLE) return;
  lastAltBand = band;
  const n = G.active.length;
  let cutoff: number;
  if (k < K_LOW)
    cutoff = Math.min(HUB_LABELS, n); // overview: hubs only
  else if (k < K_HIGH) {
    // mid: fade in by rank
    const f = (k - K_LOW) / (K_HIGH - K_LOW);
    const cap = Math.max(HUB_LABELS, Math.round(n * MID_LABEL_FRAC));
    cutoff = Math.round(HUB_LABELS + f * (cap - HUB_LABELS));
  } else cutoff = n; // high: all may compete
  const wants = (d: GraphNode) =>
    d.paper_id === G.seed ||
    d.paper_id === G.selected ||
    G.pathIds.has(d.paper_id) ||
    (G.focusId != null && G.neighbors.has(d.paper_id)) ||
    (d.__labRank != null && d.__labRank < cutoff);
  // Greedy screen-space declutter: place candidates in priority order and
  // drop any whose estimated label rect overlaps one already placed. Rects
  // come from cached char counts — labels hold LABEL_FS screen px under the
  // --ls counter-scale, so no getBBox and no layout thrash.
  const t = d3.zoomTransform(G.svg.node()!);
  const cands: GraphNode[] = [];
  for (const d of G.active) {
    if (d.x != null && wants(d)) cands.push(d);
  }
  cands.sort((a: GraphNode, b: GraphNode) => labPrio(a) - labPrio(b) || (a.__labRank || 0) - (b.__labRank || 0));
  const placed: Array<{ x: number; y: number; w: number; h: number }> = [];
  // Below K_HIGH the hull labels carry the overview reading, so they own their
  // patch of screen: seed the occupancy list with them and node labels yield
  // instead of striking through them. Above it they are faint tags and don't.
  if (k < K_HIGH) {
    // Font sizes must track the .hull-label rules in app.css, which drop to
    // 12/11px under @media (max-width: 640px) — reserving the desktop rect on
    // a narrow stage over-suppresses node labels by a third.
    const narrow = window.matchMedia("(max-width: 640px)").matches;
    const hfs = k < K_LOW ? (narrow ? 12 : 16) : narrow ? 11 : 13;
    for (const h of hullFrame) {
      const chars = (G.clusterLabelMap.get(h.cluster) || "").length;
      if (!chars) continue;
      const w = chars * LABEL_EM * hfs;
      placed.push({ x: t.applyX(h.cx) - w / 2, y: t.applyY(h.cy) - hfs, w, h: hfs * 2.6 });
    }
  }
  const vis = new Set<string>();
  for (const d of cands) {
    const w = (d.__labChars || 12) * LABEL_EM * LABEL_FS;
    const h = LABEL_FS * 1.25;
    const x = t.applyX(d.x ?? 0) + ((d.__r || 8) + 4) * k;
    const y = t.applyY(d.y ?? 0) + 4 * k - LABEL_FS; // baseline sits 4 layer-px below centre
    let hit = false;
    for (const r of placed) {
      if (x < r.x + r.w && x + w > r.x && y < r.y + r.h && y + h > r.y) {
        hit = true;
        break;
      }
    }
    if (hit) continue;
    placed.push({ x, y, w, h });
    vis.add(d.paper_id);
  }
  G.nodeSel.classed("lab-on", (d: GraphNode) => vis.has(d.paper_id));
  if (G.hullLabelG) {
    G.hullLabelG.attr("class", "hull-labels " + (k < K_LOW ? "k-low" : k < K_HIGH ? "k-mid" : "k-high"));
  }
}
// =====================================================================
// Emphasis — focus, cluster hover, cluster isolate
// =====================================================================
function neighborIds(id: string) {
  const s = new Set<string>([id]);
  for (const l of G.activeLinks) {
    const a = srcId(l),
      b = tgtId(l);
    if (a === id) s.add(b);
    else if (b === id) s.add(a);
  }
  return s;
}
// Recompute dim / focus classes from the current chain, focus and cluster
// modes. A traced chain leads — it is the thing just asked for — then focus,
// then cluster hover/isolate. `skipAltitude` skips the trailing label re-place:
// label placement depends on chain/focus/selection, not cluster dimming, so
// cluster-chip hover/isolate must not trigger the O(n log n) declutter.
function refreshEmphasis(skipAltitude = false) {
  if (!G.nodeSel) return;
  const onPath = G.pathIds.size > 0;
  const foc = G.focusId,
    iso = G.isolateCluster,
    hov = G.hoverCluster;
  const modeOn = onPath || foc != null || iso != null || hov != null;
  // A chain is provenance: only the citation edge between two chain papers is
  // part of it. A semantic edge over the same pair is a resemblance the trace
  // never claimed, so it dims with everything else.
  const pathEdge = (l: GraphLink) => l.type === "citation" && G.pathEdges.has(edgeKey(srcId(l), tgtId(l)));
  const nodeEmp = (n: GraphNode) =>
    onPath
      ? G.pathIds.has(n.paper_id)
      : foc != null
        ? n.paper_id === foc || G.neighbors.has(n.paper_id)
        : iso != null
          ? clusterOf(n) === iso
          : hov != null
            ? clusterOf(n) === hov
            : true;
  const linkEmp = (l: GraphLink) => {
    const a = srcId(l),
      b = tgtId(l);
    return onPath
      ? pathEdge(l)
      : foc != null
        ? a === foc || b === foc
        : iso != null
          ? clOf(a) === iso && clOf(b) === iso
          : hov != null
            ? clOf(a) === hov && clOf(b) === hov
            : true;
  };
  G.nodeSel
    .classed("dim", (n: GraphNode) => modeOn && !nodeEmp(n))
    .classed("selected", (n: GraphNode) => n.paper_id === G.selected)
    .classed("path-node", (n: GraphNode) => G.pathIds.has(n.paper_id))
    .classed("focus-node", (n: GraphNode) => foc != null && n.paper_id === foc)
    .classed("focus-neighbor", (n: GraphNode) => foc != null && n.paper_id !== foc && G.neighbors.has(n.paper_id));
  if (G.linkSel) {
    G.linkSel
      .classed("dim", (l: GraphLink) => modeOn && !linkEmp(l))
      .classed("path-edge", (l: GraphLink) => onPath && pathEdge(l))
      .classed("focus-edge", (l: GraphLink) => foc != null && (srcId(l) === foc || tgtId(l) === foc));
  }
  if (G.hullG) {
    const hv = iso != null ? iso : hov; // hulls dim for cluster modes only
    G.hullG
      .selectAll<SVGPathElement, HullFrame>("path")
      .classed("dim", (d: HullFrame) => hv != null && d.cluster !== hv);
    G.hullLabelG
      .selectAll<SVGGElement, HullFrame>("g.hlab")
      .classed("dim", (d: HullFrame) => hv != null && d.cluster !== hv);
  }
  if (!skipAltitude) updateAltitude();
}
function clearFocus() {
  G.focusId = null;
  G.neighbors = new Set();
  refreshEmphasis();
}
// =====================================================================
// Claim chain on the canvas
// =====================================================================
// Edges are undirected as far as the render is concerned — a chain hop may run
// against its citation — so the key ignores order.
const edgeKey = (a: string, b: string) => (a < b ? a + "|" + b : b + "|" + a);
// Reduce the traced chain to the part the current slice can actually show: its
// on-slice papers, and the hops whose two ends are both there. Returns how many
// of the chain's papers that is, which is what the rail states.
function derivePath() {
  G.pathIds = new Set(G.pathChain.filter((id) => G.activeIds.has(id)));
  G.pathEdges = new Set();
  for (let i = 0; i < G.pathChain.length - 1; i++) {
    const a = G.pathChain[i],
      b = G.pathChain[i + 1];
    if (G.pathIds.has(a) && G.pathIds.has(b)) G.pathEdges.add(edgeKey(a, b));
  }
  return G.pathIds.size;
}
// Light up a traced chain. Trace endpoints are corpus-wide while the slice is an
// ego graph, so the chain rarely lands whole — highlight the part that is here
// and let the rail say how much that was, rather than re-fetching the graph to
// fit the chain and moving the view out from under the reader.
function highlightPath(ids: string[] | null) {
  G.pathChain = ids && ids.length > 1 ? ids.slice() : [];
  const shown = derivePath();
  refreshEmphasis();
  return shown;
}
// =====================================================================
// Selection + detail panel
// =====================================================================
// Map-node click: focus the 1-hop neighbourhood, pan it to centre, open panel.
function selectNode(d: GraphNode) {
  focusNode(d);
}
function focusNode(d: GraphNode) {
  G.selected = d.paper_id;
  G.focusId = d.paper_id;
  G.neighbors = neighborIds(d.paper_id);
  refreshEmphasis();
  showPanel();
  requestAnimationFrame(() => panToNode(d));
  populatePanel(d);
}
// Tray-chip click: the paper isn't on the map, so just open its panel.
function selectTrayNode(n: GraphNode) {
  G.selected = n.paper_id;
  clearFocus();
  showPanel();
  populatePanel(n);
}
// "Show in graph": focus the node if it's on the map, else reseed from it.
function showInGraph(id: string, title?: string | null) {
  const n = G.byId.get(id);
  if (n && G.activeIds.has(id)) focusNode(n);
  else seedFrom(id, title);
}
// A chain card points at the canvas without taking the rail back from the
// chain: pan to the paper when it is already on the map, travel there when it
// is not (which may drop the chain highlight, honestly, along with the slice).
function revealOnCanvas(id: string, title?: string | null) {
  const n = G.byId.get(id);
  if (n && G.activeIds.has(id)) panToNode(n);
  else seedFrom(id, title);
}
function showPanel() {
  trace.closePanel(); // one rail, one occupant
  $("graph-panel").hidden = false;
  $("view-graph").classList.add("panel-open");
  resize(); // stage shrank by the panel width — recompute centre for panToNode
}
// The chain rail opening or closing changes the stage width exactly as the
// detail panel does; reclaimed space gets re-framed.
function traceRailChanged(open: boolean) {
  resize();
  if (!open) {
    G.fitPending = true;
    if (G.sim) G.sim.alpha(0.2).restart();
  }
}
function closePanel() {
  const wasOpen = !$("graph-panel").hidden;
  const hadIso = G.isolateCluster != null || G.hoverCluster != null;
  G.selected = null;
  G.isolateCluster = null;
  G.hoverCluster = null;
  clearFocus(); // clears focusId + repaints emphasis (now with isolate cleared)
  if (hadIso) renderLegend(); // refresh chip aria-pressed state
  $("graph-panel").hidden = true;
  $("view-graph").classList.remove("panel-open");
  resize();
  if (wasOpen) {
    // Stage grew back to full width: re-frame in the reclaimed space.
    G.fitPending = true;
    if (G.sim) G.sim.alpha(0.2).restart();
  }
}
async function populatePanel(node: GraphNode) {
  const panel = $("graph-panel");
  const paperId = node.paper_id;
  panel.setAttribute("aria-busy", "true");
  panel.innerHTML =
    '<div class="gp-head"><div class="gp-top"><h2 class="gp-title">' +
    esc(node.title || paperId) +
    '</h2><button type="button" class="tool-btn gp-close">Close</button></div>' +
    '<div class="gp-sub">' +
    skeleton(["58%"]) +
    "</div>" +
    '<div class="gp-count mono">' +
    skeleton(["34%"]) +
    "</div>" +
    '<div class="gp-actions"></div></div>' +
    '<div class="gp-tabs" role="tablist"></div>' +
    '<div class="gp-body">' +
    skeleton(["88%", "62%", "80%", "50%", "84%"]) +
    "</div>";
  panel.querySelector<HTMLElement>(".gp-close")!.addEventListener("click", closePanel);
  const retry = () => {
    populatePanel(node);
  };
  // allSettled, not Promise.all with per-call .catch fallbacks: an empty tab and
  // a tab whose fetch failed have to read differently (see renderTabs).
  const [paperRes, citesRes, citedByRes, neighborsRes] = await Promise.allSettled([
    api<PaperDetail>("/papers/" + encodeURIComponent(paperId)),
    api<CitationRecord[]>("/papers/" + encodeURIComponent(paperId) + "/citations"),
    api<CitedByRecord[]>("/papers/" + encodeURIComponent(paperId) + "/cited-by"),
    api<NeighborRecord[]>("/papers/" + encodeURIComponent(paperId) + "/neighbors?edge_types=SEMANTICALLY_SIMILAR_TO"),
  ]);
  if (G.selected !== paperId || panel.hidden) return;
  panel.removeAttribute("aria-busy");
  const paper = paperRes.status === "fulfilled" ? paperRes.value : null;
  const neighbors = neighborsRes.status === "fulfilled" ? neighborsRes.value : null;
  // Sub-line: authors · year, or the failure if the record never arrived.
  const sub = panel.querySelector<HTMLElement>(".gp-sub")!;
  const bits: string[] = [];
  if (paper) {
    const who = authorsLine(paper.authors, 4);
    if (who) bits.push(esc(who));
  }
  if ((paper && paper.year) || node.year) bits.push(esc((paper && paper.year) || node.year));
  if (paperRes.status === "rejected") {
    sub.textContent = "";
    sub.appendChild(failNote(retry));
  } else {
    sub.innerHTML = bits.join(" · ") || "&nbsp;";
  }
  // Build the three lists, keeping only rows with a usable title.
  const cites = (citesRes.status === "fulfilled" ? citesRes.value || [] : [])
    .map(
      (c): PanelRow => ({
        id: c.cited_paper_id,
        title: citeTitle(c) || "",
        year: c.year,
        ctx: c.context_sentence,
        arxivId: c.arxiv_id,
      }),
    )
    .filter((r) => Boolean(r.title));
  const citedby = (citedByRes.status === "fulfilled" ? citedByRes.value || [] : [])
    .map((c): PanelRow => ({ id: c.citing_paper_id, title: c.citing_title || c.citing_paper_id || "", year: c.year }))
    .filter((r) => Boolean(r.title));
  const similar = similarRows(paperId, neighbors);
  const citesFailed = citesRes.status === "rejected";
  const citedByFailed = citedByRes.status === "rejected";
  // similarRows falls back to the loaded graph edges, so a failed neighbours
  // fetch is only a failure when that fallback also found nothing.
  const similarFailed = neighborsRes.status === "rejected" && !similar.length;
  // Count line derived from the same arrays the lists render — never the graph
  // edge counts, so "0 refs but entries listed" can't happen. A failed list
  // counts as unknown, not zero.
  const shown = (failed: boolean, n: number) => (failed ? "—" : String(n));
  panel.querySelector<HTMLElement>(".gp-count")!.textContent =
    shown(citesFailed, cites.length) +
    " cites · " +
    shown(citedByFailed, citedby.length) +
    " cited by · " +
    shown(similarFailed, similar.length) +
    " similar";
  const actions = panel.querySelector<HTMLElement>(".gp-actions")!;
  const readBtn = el('<button type="button" class="btn primary">Open in reader</button>');
  readBtn.addEventListener("click", () => emit("open-reader", paperId));
  const detailBtn = el('<button type="button" class="btn ghost">Full record</button>');
  detailBtn.addEventListener("click", () => openPaperDrawer(paperId));
  actions.appendChild(readBtn);
  actions.appendChild(detailBtn);
  // Claim trace: the label names whichever end of the chain this paper becomes,
  // so the action is legible before it is pressed.
  const seedNode = G.seed ? G.byId.get(G.seed) : null;
  const action = trace.traceAction(
    { id: paperId, title: node.title || paperId },
    seedNode ? { id: seedNode.paper_id, title: seedNode.title || seedNode.paper_id } : null,
  );
  const traceBtn = el('<button type="button" class="btn ghost">' + esc(action.label) + "</button>");
  traceBtn.addEventListener("click", action.run);
  actions.appendChild(traceBtn);
  renderTabs(
    panel,
    [
      {
        key: "cites",
        label: "Cites",
        rows: cites,
        cite: true,
        failed: citesFailed,
        empty: "This paper's references. None resolved into the corpus.",
      },
      {
        key: "citedby",
        label: "Cited by",
        rows: citedby,
        failed: citedByFailed,
        empty: "No corpus paper cites this one yet.",
      },
      {
        key: "similar",
        label: "Similar",
        rows: similar,
        failed: similarFailed,
        empty: "No semantic neighbours in this slice.",
      },
    ],
    retry,
  );
}
function failNote(retry: () => void) {
  const note = el('<div class="gp-fail mono">couldn\'t load — <button type="button">retry</button></div>');
  note.querySelector<HTMLButtonElement>("button")!.addEventListener("click", retry);
  return note;
}
function similarRows(paperId: string, neighbors: NeighborRecord[] | null) {
  let similar: PanelRow[] = [];
  if (Array.isArray(neighbors) && neighbors.length) {
    similar = neighbors.map((n: NeighborRecord) => ({
      id: n.paper_id,
      title: (n.metadata && n.metadata.title) || (G.byId.get(n.paper_id) || {}).title || n.paper_id,
      year: n.metadata && n.metadata.year,
    }));
  }
  if (!similar.length) {
    for (const l of G.links) {
      if (l.type !== "semantic") continue;
      const s = srcId(l),
        t = tgtId(l);
      const other = s === paperId ? t : t === paperId ? s : null;
      if (!other) continue;
      const m = G.byId.get(other);
      similar.push({ id: other, title: (m && m.title) || other, year: m && m.year });
    }
  }
  return similar.filter((r) => r.title);
}
// Pick a display title for a citation row. Defense in depth against the
// raw_reference fallback leaking garbage proof text: skip references that are
// overlong or lack title-like alphabetic content, and truncate the rest to a
// single tidy line. (Backend filtering now rejects this at ingest time, but
// the guard stays load-bearing for legacy Citation rows already in the DB
// from before the fix.)
function citeTitle(c: CitationRecord): string | null {
  const resolved = c.cited_title || c.normalized_title;
  if (resolved) return resolved;
  if (!c.raw_reference) return null;
  const s = String(c.raw_reference).replace(/\s+/g, " ").trim();
  if (s.length > 400 || !/[A-Za-z]{3,}/.test(s)) return null;
  return s.length > 140 ? s.slice(0, 139) + "…" : s;
}
function renderTabs(panel: HTMLElement, defs: TabDefinition[], retry: () => void) {
  const tabsEl = panel.querySelector<HTMLElement>(".gp-tabs")!;
  const body = panel.querySelector<HTMLElement>(".gp-body")!;
  tabsEl.innerHTML = "";
  body.innerHTML = "";
  const sections = new Map<string, HTMLElement>();
  for (const d of defs) {
    const btn = el(
      '<button type="button" class="gp-tab" role="tab">' +
        esc(d.label) +
        ' <span class="count mono">' +
        (d.failed ? "—" : d.rows.length) +
        "</span></button>",
    );
    btn.addEventListener("click", () => activateTab(d.key));
    tabsEl.appendChild(btn);
    btn.dataset.tab = d.key;
    const sec = el('<div class="gp-tabpanel" role="tabpanel" hidden></div>');
    if (d.failed) {
      sec.appendChild(failNote(retry));
    } else if (!d.rows.length) {
      sec.appendChild(el('<div class="gp-none">' + esc(d.empty) + "</div>"));
    } else {
      for (const r of d.rows.slice(0, 40)) sec.appendChild(cardEl(r, !!d.cite));
      if (d.rows.length > 40) sec.appendChild(el('<div class="gp-none">and ' + (d.rows.length - 40) + " more…</div>"));
    }
    body.appendChild(sec);
    sec.dataset.tab = d.key;
    sections.set(d.key, sec);
  }
  function activateTab(key: string) {
    tabsEl.querySelectorAll<HTMLElement>(".gp-tab").forEach((b) => {
      b.setAttribute("aria-selected", String(b.dataset.tab === key));
    });
    sections.forEach((sec, k) => {
      sec.hidden = k !== key;
    });
  }
  // Default to the first tab that has rows, else the first tab.
  const first = defs.find((d) => d.rows.length) || defs[0];
  activateTab(first.key);
}
function cardEl(r: PanelRow, isCite = false) {
  const card = el('<div class="gp-card"></div>');
  fillCard(card, r);
  if (isCite && r.ctx) {
    const chev = el(
      '<button type="button" class="gp-card-expand" aria-expanded="false">' +
        '<span class="chev" aria-hidden="true">▸</span> context</button>',
    );
    const ctx = el('<div class="gp-card-ctx" hidden>' + esc(r.ctx) + "</div>");
    chev.addEventListener("click", () => {
      const open = ctx.hidden;
      ctx.hidden = !open;
      chev.setAttribute("aria-expanded", String(open));
    });
    card.appendChild(chev);
    card.appendChild(ctx);
  }
  return card;
}
// Everything above the context expander: the title line, plus the actions a
// paper in the library earns. Re-run in place once an arXiv add lands, so the
// row that was a dead reference becomes a live cross-reference without
// reloading the panel out from under the reader.
function fillCard(card: HTMLElement, r: PanelRow) {
  card.querySelector(".gp-card-main")?.remove();
  card.querySelector(".gp-card-actions")?.remove();
  const inCorpus = !!r.id;
  card.classList.toggle("xref", inCorpus);
  card.classList.toggle("plain", !inCorpus);
  const main = el('<div class="gp-card-main"></div>');
  const title = inCorpus
    ? el('<button type="button" class="gp-card-title">' + esc(r.title) + "</button>")
    : el('<span class="gp-card-title">' + esc(r.title) + "</span>");
  main.appendChild(title);
  if (r.year) main.appendChild(el('<span class="gp-card-year mono">' + esc(r.year) + "</span>"));
  const head = document.createDocumentFragment();
  head.appendChild(main);
  if (!inCorpus) {
    main.appendChild(addChip(card, r));
    card.prepend(head);
    return;
  }
  // Only a row this session added says so; rows that were always resolved need
  // no chip to explain themselves.
  if (r.added) main.appendChild(el('<span class="gp-tag">in library</span>'));
  title.addEventListener("click", () => showInGraph(r.id!, r.title));
  const acts = el('<div class="gp-card-actions"></div>');
  const show = el('<button type="button" class="gp-mini">Show in graph</button>');
  show.addEventListener("click", () => showInGraph(r.id!, r.title));
  const read = el('<button type="button" class="gp-mini">Reader</button>');
  read.addEventListener("click", () => emit("open-reader", r.id!));
  acts.appendChild(show);
  acts.appendChild(read);
  head.appendChild(acts);
  card.prepend(head);
}
// A reference that names no arXiv id keeps the plain chip: no affordance for a
// paper there is no way to fetch.
function addChip(card: HTMLElement, r: PanelRow) {
  if (!r.arxivId) return el('<span class="gp-tag">not in library</span>');
  const btn = el<HTMLButtonElement>('<button type="button" class="gp-tag gp-add">add from arXiv</button>');
  btn.addEventListener("click", () => {
    void addFromArxiv(card, r, btn);
  });
  return btn;
}
// Adding runs a real ingestion — fetch, PDF, parse, index — so the chip carries
// the busy idiom for the seconds it takes instead of pretending it was instant.
async function addFromArxiv(card: HTMLElement, r: PanelRow, btn: HTMLButtonElement) {
  if (btn.disabled) return;
  btn.disabled = true;
  btn.classList.add("busy");
  const stopTimer = showElapsed(btn, "downloading and indexing");
  let added: IngestedPaper;
  try {
    added = await api<IngestedPaper>("/ingest/arxiv", { method: "POST", body: { arxiv_id: r.arxivId! } });
  } catch (error: unknown) {
    stopTimer();
    btn.disabled = false;
    btn.classList.remove("busy");
    btn.textContent = "add from arXiv";
    toast(error instanceof Error ? error.message : String(error));
    return;
  }
  stopTimer();
  r.id = added.paper_id;
  r.added = true;
  fillCard(card, r);
  emit("library-changed", added.paper_id);
  toast(added.created ? "Added from arXiv — ready in your library." : "Already in your library.");
}
// =====================================================================
// Legend — links line + interactive cluster chips
// =====================================================================
function renderLegend() {
  const lg = $("graph-legend");
  if (!G.active.length) {
    lg.hidden = true;
    return;
  }
  lg.hidden = false;
  lg.innerHTML = "";
  const hasCite = G.activeLinks.some((l: GraphLink) => l.type === "citation");
  const hasSem = G.activeLinks.some((l: GraphLink) => l.type === "semantic");
  if (hasCite || hasSem) {
    const links = el('<div class="lg-links"></div>');
    if (hasCite) {
      links.appendChild(
        el(
          '<span class="lg-link"><svg class="lg-edge" viewBox="0 0 22 8" aria-hidden="true">' +
            '<line x1="0" y1="4" x2="16" y2="4" stroke="currentColor" stroke-width="1.4"></line>' +
            '<path d="M15,1 L21,4 L15,7 z" fill="currentColor"></path></svg>cites</span>',
        ),
      );
    }
    if (hasSem) {
      links.appendChild(
        el(
          '<span class="lg-link"><svg class="lg-edge" viewBox="0 0 22 8" aria-hidden="true">' +
            '<line x1="0" y1="4" x2="22" y2="4" stroke="currentColor" stroke-width="1.4" stroke-dasharray="3 3"></line>' +
            "</svg>semantic</span>",
        ),
      );
    }
    lg.appendChild(links);
  }
  const clusters = G.clusters.filter((c: GraphCluster) => G.activeClusters.has(c.id));
  if (clusters.length > 1) {
    const wrap = el('<div class="cl-chips"></div>');
    for (const c of clusters.slice(0, 8)) {
      const idx = clIdx(c.id);
      const chip = el(
        '<button type="button" class="cl-chip" aria-pressed="' +
          (G.isolateCluster === c.id) +
          '">' +
          '<span class="dot" style="background:var(--cluster-' +
          idx +
          ')"></span>' +
          '<span class="cl-terms">' +
          esc(c.label || "cluster " + c.id) +
          "</span>" +
          '<span class="cl-count mono">' +
          esc(c.size != null ? c.size : "") +
          "</span></button>",
      );
      chip.addEventListener("mouseenter", () => {
        if (G.focusId != null) return;
        G.hoverCluster = c.id;
        refreshEmphasis(true);
      });
      chip.addEventListener("mouseleave", () => {
        if (G.focusId != null) return;
        G.hoverCluster = null;
        refreshEmphasis(true);
      });
      chip.addEventListener("click", () => {
        G.isolateCluster = G.isolateCluster === c.id ? null : c.id;
        G.hoverCluster = null;
        renderLegend();
        refreshEmphasis(true);
      });
      wrap.appendChild(chip);
    }
    lg.appendChild(wrap);
  }
}
// =====================================================================
// Unconnected tray
// =====================================================================
function renderTray() {
  const tray = $("graph-tray");
  const list = $("graph-tray-list");
  const count = $("graph-tray-count");
  const items = G.unconnected;
  if (!items.length) {
    tray.hidden = true;
    return;
  }
  tray.hidden = false;
  count.textContent = items.length + " paper" + (items.length === 1 ? "" : "s") + " unconnected at this threshold";
  list.innerHTML = "";
  for (const n of items) {
    const chip = el(
      '<button type="button" class="tray-chip">' +
        '<span class="tray-dot" style="background:var(--cluster-' +
        clIdx(clusterOf(n)) +
        ')"></span>' +
        '<span class="tray-chip-title">' +
        esc(labelFor(n)) +
        "</span></button>",
    );
    chip.addEventListener("click", () => selectTrayNode(n));
    list.appendChild(chip);
  }
}
// =====================================================================
// Confidence histogram
// =====================================================================
function renderHistogram() {
  const host = $("graph-conf-hist");
  const sem = G.links.filter((l: GraphLink) => l.type === "semantic");
  host.innerHTML = "";
  if (!sem.length) {
    host.hidden = true;
    return;
  }
  host.hidden = false;
  const B = 20;
  const buckets = new Array(B).fill(0);
  for (const l of sem) {
    let b = Math.floor((l.confidence || 0) * B);
    b = Math.max(0, Math.min(B - 1, b));
    buckets[b] += 1;
  }
  const max = Math.max(1, ...buckets);
  for (let i = 0; i < B; i++) {
    const bar = el('<span class="conf-hist-bar"></span>');
    bar.style.height = ((buckets[i] / max) * 100).toFixed(1) + "%";
    bar.dataset.mid = ((i + 0.5) / B).toFixed(3);
    host.appendChild(bar);
  }
  markHistogram();
}
function markHistogram() {
  const host = $("graph-conf-hist");
  host.querySelectorAll<HTMLElement>(".conf-hist-bar").forEach((b) => {
    b.classList.toggle("under", parseFloat(b.dataset.mid || "0") < G.minConf);
  });
}
// =====================================================================
// Controls
// =====================================================================
function toggleEdge(kind: "cites" | "semantic") {
  // At least one edge type must stay on.
  if (kind === "cites") {
    if (G.cites && !G.semantic) return;
    G.cites = !G.cites;
  } else {
    if (G.semantic && !G.cites) return;
    G.semantic = !G.semantic;
  }
  $("graph-cites-chip").setAttribute("aria-pressed", String(G.cites));
  $("graph-sem-chip").setAttribute("aria-pressed", String(G.semantic));
  applyFilters(true);
  if (!G.active.length) renderEmpty();
  else setStageState(null);
}
export function seedFrom(paperId: string, title?: string | null) {
  if (!initGraph()) return;
  G.pendingTitle = title || null;
  $<HTMLInputElement>("graph-seed-input").value = title || "";
  G.isolateCluster = null;
  closePanel();
  loadGraph({ seed: paperId });
}
// Double-click reseed, with a brief fade so it reads as travelling. The
// settle-time zoomToFit (armed by render) reframes the destination.
function reseedAnimated(paperId: string, title?: string | null) {
  if (reducedMotion() || !G.zoomLayer) {
    seedFrom(paperId, title);
    return;
  }
  G.zoomLayer
    .transition()
    .duration(150)
    .style("opacity", 0.25)
    .on("end", () => {
      seedFrom(paperId, title);
      G.zoomLayer.transition().delay(60).duration(260).style("opacity", 1);
    });
}
export function suggestOpen() {
  if (trace.closeTraceSuggest()) return true;
  const box = $("graph-suggest");
  if (!box.hidden) {
    box.hidden = true;
    return true;
  }
  return false;
}
// Esc handler (app.js), one layer per press, innermost first: the chain rail,
// then the trace bar that produced it (the bar owns the rail — its toggle closes
// both — so the rail unwinds first and the endpoints survive one press), then
// the detail panel and any emphasis left behind.
export function panelOpen() {
  if (trace.closePanel()) return true;
  if (trace.closeBar()) return true;
  // Esc teardown: also unwinds a cluster isolate even with no panel/focus open.
  if (!$("graph-panel").hidden || G.focusId != null || G.isolateCluster != null) {
    closePanel();
    return true;
  }
  return false;
}
// =====================================================================
export function init() {
  $("graph-cites-chip").addEventListener("click", () => toggleEdge("cites"));
  $("graph-sem-chip").addEventListener("click", () => toggleEdge("semantic"));
  $("graph-depth").addEventListener("change", function () {
    G.depth = num((this as HTMLInputElement).value) || 1;
    loadGraph({});
  });
  const applyConf = debounce(() => applyFilters(true), 90);
  $("graph-conf").addEventListener("input", function () {
    G.minConf = parseFloat((this as HTMLInputElement).value) || 0;
    $("graph-conf-val").textContent = G.minConf.toFixed(2);
    markHistogram();
    applyConf();
  });
  $("graph-zoom-in").addEventListener("click", () => zoomBy(1.4));
  $("graph-zoom-out").addEventListener("click", () => zoomBy(0.7));
  $("graph-zoom-fit").addEventListener("click", () => zoomToFit());
  $("graph-tray-toggle").addEventListener("click", () => {
    const list = $("graph-tray-list");
    const open = list.hidden;
    list.hidden = !open;
    $("graph-tray-toggle").setAttribute("aria-expanded", String(open));
  });
  $("graph-reset").addEventListener("click", () => {
    $<HTMLInputElement>("graph-seed-input").value = "";
    $("graph-suggest").hidden = true;
    G.pendingTitle = null;
    G.isolateCluster = null;
    // Full reset: both edge types on, confidence floor back to zero.
    G.cites = true;
    G.semantic = true;
    $("graph-cites-chip").setAttribute("aria-pressed", "true");
    $("graph-sem-chip").setAttribute("aria-pressed", "true");
    G.minConf = 0;
    $<HTMLInputElement>("graph-conf").value = "0";
    $("graph-conf-val").textContent = "0.00";
    markHistogram();
    closePanel();
    loadGraph({ seed: null });
  });
  mountPaperTypeahead({
    input: $<HTMLInputElement>("graph-seed-input"),
    box: $("graph-suggest"),
    onPick: (paper) => seedFrom(paper.paper_id, paper.title),
  });
  trace.init({
    highlightPath,
    railChanged: traceRailChanged,
    closeDetail: closePanel,
    reveal: revealOnCanvas,
  });
  // 'f' fits the view — but not while typing into the seed box.
  document.addEventListener("keydown", (e: KeyboardEvent) => {
    if ($("view-graph").hidden) return;
    if (e.key !== "f" && e.key !== "F") return;
    const t = document.activeElement;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) return;
    e.preventDefault();
    zoomToFit();
  });
  window.addEventListener(
    "resize",
    debounce(() => {
      if (!$("view-graph").hidden) {
        resize();
        if (G.sim) G.sim.alpha(0.3).restart();
      }
    }, 200),
  );
}
export function activate() {
  if (!initGraph()) return;
  requestAnimationFrame(() => {
    resize();
    if (!G.loaded) loadGraph({ seed: null });
  });
}
