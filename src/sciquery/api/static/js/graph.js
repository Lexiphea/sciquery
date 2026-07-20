import { api } from "./api.js";
import { $, el, esc, num, debounce, authorsLine, toast } from "./dom.js";
import { openPaperDrawer } from "./drawer.js";
import { on, emit } from "./bus.js";
const G = {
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
    isolateCluster: null,
    hoverCluster: null,
    maxDeg: 1,
    k: 1, // current zoom scale
    __lastZoom: 0,
    w: 800,
    h: 600,
    svg: null, sim: null, zoomLayer: null, hullG: null, hullLabelG: null, linkG: null, nodeG: null,
    linkSel: null, nodeSel: null,
    zoom: null, fitPending: false,
};
const SCALE_EXTENT = [0.2, 4];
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
const deg = (d) => (d.in_citations || 0) + (d.out_citations || 0);
const radius = (d) => 6 + (Math.sqrt(deg(d)) / Math.sqrt(G.maxDeg || 1)) * 14;
const clusterOf = (d) => (typeof d.cluster === "number" ? d.cluster : 0);
const clIdx = (c) => (((c) % 8) + 8) % 8;
const clusterClass = (d) => "cl-" + clIdx(clusterOf(d));
const srcId = (l) => (typeof l.source === "object" ? l.source.paper_id : l.source);
const tgtId = (l) => (typeof l.target === "object" ? l.target.paper_id : l.target);
const clOf = (id) => { const m = G.byId.get(id); return m ? clusterOf(m) : -1; };
const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
function labelFor(d) {
    const t = d.title || d.paper_id;
    return t.length > 30 ? t.slice(0, 29) + "…" : t;
}
// =====================================================================
// Setup
// =====================================================================
function initGraph() {
    if (G.inited)
        return;
    if (typeof d3 === "undefined") {
        toast("The graph library failed to load.");
        return;
    }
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
    // Hull labels ride above nodes: they carry the overview reading and must
    // not drown under edges and node labels.
    G.hullLabelG = G.zoomLayer.append("g").attr("class", "hull-labels k-mid");
    resize();
    G.sim = d3.forceSimulation()
        .force("link", d3.forceLink().id((d) => d.paper_id).distance(76).strength(0.3))
        // distanceMax keeps long-range repulsion from flinging disconnected
        // components to the edges of the stage.
        .force("charge", d3.forceManyBody().strength(-240).distanceMax(360))
        .force("center", d3.forceCenter(G.w / 2, G.h / 2))
        // forceCenter only pins the centroid; x/y tether each node individually so
        // linkless outliers settle near the main mass instead of drifting away.
        .force("x", d3.forceX(G.w / 2).strength(0.05))
        .force("y", d3.forceY(G.h / 2).strength(0.05))
        .force("collide", d3.forceCollide().radius((d) => (d.__r || 8) + 6))
        .force("cluster", forceCluster(0.06))
        .on("tick", ticked)
        // Guarantees the "once at sim end" declutter pass even if a run happens
        // to cool without ever registering a downward crossing in ticked().
        .on("end", () => scheduleAltitude());
    G.zoom = d3.zoom().scaleExtent(SCALE_EXTENT).on("zoom", (ev) => {
        G.zoomLayer.attr("transform", String(ev.transform));
        G.k = ev.transform.k;
        // Counter-scale synchronously so labels don't shimmer a frame behind the
        // transform; the declutter pass itself is rAF-throttled.
        G.zoomLayer.style("--ls", 1 / G.k);
        if (ev.sourceEvent)
            G.__lastZoom = Date.now();
        scheduleAltitude(true);
    });
    G.svg.call(G.zoom).on("dblclick.zoom", null);
    // Double-click empty canvas fits; single-click clears focus. Node handlers
    // stopPropagation so these never fire for a node. The clear is deferred and
    // cancelled by dblclick, so a double-click never both closes the panel and fits.
    let clickTimer = null;
    G.svg.on("dblclick", () => {
        if (clickTimer) {
            clearTimeout(clickTimer);
            clickTimer = null;
        }
        zoomToFit();
    });
    G.svg.on("click", (ev) => {
        if (ev.target instanceof Element && ev.target.closest("g.gnode"))
            return;
        if (Date.now() - G.__lastZoom < 250)
            return; // ignore the click that ends a pan
        if (clickTimer)
            clearTimeout(clickTimer);
        clickTimer = setTimeout(() => {
            clickTimer = null;
            if (G.selected != null || G.focusId != null)
                closePanel();
        }, 260);
    });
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
            agg.x += n.x ?? 0;
            agg.y += n.y ?? 0;
            agg.n += 1;
            centroids.set(c, agg);
        }
        for (const n of nodes) {
            const agg = centroids.get(clusterOf(n));
            if (!agg || agg.n < 2)
                continue;
            n.vx = (n.vx ?? 0) + (agg.x / agg.n - (n.x ?? 0)) * strength * alpha;
            n.vy = (n.vy ?? 0) + (agg.y / agg.n - (n.y ?? 0)) * strength * alpha;
        }
    };
    force.initialize = (ns) => { nodes = ns; };
    return force;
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
// Frame the whole layout inside the (panel-aware) stage. Builds an absolute
// transform from settled node positions — never composes with the current one,
// so repeated reseeds can't drift the view. Cap the zoom-in at overview
// altitude (just above K_LOW) so the default framing reads as clusters +
// hubs, never a wall of labels — and a tiny graph can't balloon.
function zoomToFit(padding = 48) {
    if (!G.active.length || !G.svg || !G.zoom)
        return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of G.active) {
        if (n.x == null || n.y == null)
            continue;
        const r = n.__r || 8;
        minX = Math.min(minX, n.x - r);
        minY = Math.min(minY, n.y - r);
        maxX = Math.max(maxX, n.x + r);
        maxY = Math.max(maxY, n.y + r);
    }
    if (!isFinite(minX))
        return;
    const bw = Math.max(1, maxX - minX), bh = Math.max(1, maxY - minY);
    const availW = Math.max(1, G.w - padding * 2), availH = Math.max(1, G.h - padding * 2);
    let k = Math.min(availW / bw, availH / bh, 0.9);
    k = Math.max(SCALE_EXTENT[0], Math.min(SCALE_EXTENT[1], k));
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
    const t = d3.zoomIdentity.translate(G.w / 2, G.h / 2).scale(k).translate(-cx, -cy);
    const sel = reducedMotion() ? G.svg : G.svg.transition().duration(400);
    sel.call(G.zoom.transform, t);
}
// Translate-only pan (scale preserved) that carries a node to the visible
// centre of the panel-aware stage. Never touches k.
function panToNode(d, dur = 350) {
    if (!G.zoom || !G.svg || d.x == null)
        return;
    const t = d3.zoomTransform(G.svg.node());
    const k = t.k;
    const tx = G.w / 2 - k * d.x;
    const ty = G.h / 2 - k * (d.y ?? 0);
    const nt = d3.zoomIdentity.translate(tx, ty).scale(k);
    const sel = reducedMotion() ? G.svg : G.svg.transition().duration(dur);
    sel.call(G.zoom.transform, nt);
}
function zoomBy(factor) {
    const sel = reducedMotion() ? G.svg : G.svg.transition().duration(200);
    sel.call(G.zoom.scaleBy, factor);
}
// =====================================================================
// Data
// =====================================================================
function params(seed) {
    // Fetch the full slice; edge-type + confidence filtering is client-side.
    const p = { edge_types: "both", depth: G.depth, min_confidence: 0, limit: 150 };
    if (seed)
        p.seed = seed;
    return "?" + Object.entries(p).map(([k, v]) => encodeURIComponent(k) + "=" + encodeURIComponent(String(v))).join("&");
}
function ingest(data, replace = false) {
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
        if (G.linkIds.has(id))
            continue;
        G.linkIds.add(id);
        G.links.push({ _id: id, type: raw.type, confidence: raw.confidence, source: raw.source, target: raw.target });
    }
    // Tolerate servers without clustering: everything is one unlabeled cluster.
    if (Array.isArray(data.clusters) && data.clusters.length) {
        G.clusters = data.clusters;
    }
    else {
        G.nodes.forEach((n) => {
            if (typeof n.cluster !== "number")
                n.cluster = 0;
        });
        G.clusters = [{ id: 0, size: G.nodes.length, label: null }];
    }
    G.clusterLabelMap = new Map((G.clusters || []).map((c) => [c.id, c.label || "cluster " + c.id]));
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
    }
    catch (e) {
        if (token !== loadToken)
            return;
        setStageState('<span class="big">The graph is unavailable.</span><p>' + esc(e instanceof Error ? e.message : String(e)) + "</p>");
        return;
    }
    if (token !== loadToken)
        return;
    G.seed = seed || null;
    ingest(data, !opts.merge);
    setStageState(null);
    render();
    $("graph-note").hidden = !data.truncated;
    if (data.truncated) {
        $("graph-note").textContent = "showing " + G.nodes.length + " papers — narrow by edges or confidence";
    }
    if (!G.active.length)
        renderEmpty();
}
function setStageState(html) {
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
    const msg = (G.cites && !G.semantic)
        ? "No citation links resolved in this slice. Turn on semantic links, or grow the corpus so references resolve."
        : "No links to explore here. Loosen the confidence filter, seed from another paper, or grow the corpus.";
    setStageState('<span class="big">Nothing to connect yet.</span><p>' + esc(msg) + '</p><div class="actions"></div>');
    const actions = $("graph-state").querySelector(".actions");
    if (!G.semantic) {
        const b = el('<button type="button" class="btn primary">Show semantic links</button>');
        b.addEventListener("click", () => {
            if (!G.semantic)
                toggleEdge("semantic");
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
function linkVisible(l) {
    if (l.type === "citation")
        return G.cites;
    if (l.type === "semantic")
        return G.semantic && (l.confidence || 0) >= G.minConf;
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
    if (G.seed)
        conn.add(G.seed);
    G.active = [];
    G.unconnected = [];
    G.activeIds = new Set();
    for (const n of G.nodes) {
        if (conn.has(n.paper_id)) {
            G.active.push(n);
            G.activeIds.add(n.paper_id);
        }
        else
            G.unconnected.push(n);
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
    // A cluster isolate/hover whose members all dropped to the tray would dim the
    // whole graph with no on-screen chip to undo it — clear it automatically.
    if (G.isolateCluster != null && !G.activeClusters.has(G.isolateCluster))
        G.isolateCluster = null;
    if (G.hoverCluster != null && !G.activeClusters.has(G.hoverCluster))
        G.hoverCluster = null;
}
// One place that (re)binds selections and steps the sim. `refit` arms the
// settle-time zoomToFit; `fade` animates removed edges out.
function paint({ refit = false, alpha = 0.6, fade = false } = {}) {
    partition();
    G.maxDeg = 1;
    for (const d of G.active)
        G.maxDeg = Math.max(G.maxDeg, deg(d));
    // Degree rank drives which labels appear at mid altitude (hubs first).
    [...G.active].sort((a, b) => deg(b) - deg(a)).forEach((d, i) => { d.__labRank = i; });
    // Cluster membership is fixed for this paint cycle — regroup once here
    // rather than every tick (see rebuildHullGroups / drawHulls).
    rebuildHullGroups();
    bindLinks(fade);
    bindNodes();
    G.sim.nodes(G.active);
    G.sim.force("link")?.links(G.activeLinks);
    if (refit)
        G.fitPending = true;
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
    const link = G.linkG.selectAll("line").data(G.activeLinks, (d) => d._id);
    const exit = link.exit();
    if (fade && !reducedMotion()) {
        exit.style("pointer-events", "none").transition().duration(220).style("opacity", 0).remove();
    }
    else {
        exit.remove();
    }
    G.linkSel = link.enter().append("line").merge(link)
        // A link that re-enters mid-fade rejoins the update selection while its
        // exit transition (and pending .remove()) is still queued — interrupt it so
        // a now-active line isn't deleted out from under us, and reset its style.
        .interrupt()
        .attr("class", (d) => "glink " + d.type)
        .attr("marker-end", (d) => (d.type === "citation" ? "url(#graph-arrow)" : null))
        .style("opacity", null)
        .style("pointer-events", null);
}
function bindNodes() {
    const node = G.nodeG.selectAll("g.gnode").data(G.active, (d) => d.paper_id);
    node.exit().remove();
    const enter = node.enter().append("g").attr("class", "gnode").call(drag());
    enter.append("circle");
    enter.append("title");
    enter.append("text").attr("y", 4);
    enter
        .on("click", (ev, d) => {
        ev.stopPropagation();
        if (d.__dragged) {
            d.__dragged = false;
            return;
        }
        selectNode(d);
    })
        .on("dblclick", (ev, d) => {
        ev.stopPropagation();
        reseedAnimated(d.paper_id, d.title);
    });
    G.nodeSel = enter.merge(node);
    G.nodeSel.classed("seed", (d) => d.paper_id === G.seed);
    G.nodeSel.select("circle")
        .attr("r", (d) => { d.__r = radius(d); return d.__r; })
        .attr("class", (d) => clusterClass(d));
    G.nodeSel.select("title").text((d) => (d.title || d.paper_id) + (d.year ? " (" + d.year + ")" : "") +
        "\n" + (d.in_citations || 0) + " cited-by · " + (d.out_citations || 0) + " references");
    G.nodeSel.select("text")
        .attr("x", (d) => (d.__r || 8) + 4)
        // Cache char count for the declutter width estimate — once per paint,
        // never getBBox in the zoom path.
        .text((d) => { const s = labelFor(d); d.__labChars = s.length; return s; });
}
function drag() {
    return d3.drag()
        .on("start", (ev, d) => {
        if (!ev.active)
            G.sim.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
        d.__dragged = false;
    })
        .on("drag", (ev, d) => { d.fx = ev.x; d.fy = ev.y; d.__dragged = true; })
        .on("end", (ev, d) => {
        if (!ev.active)
            G.sim.alphaTarget(0);
        d.fx = null;
        d.fy = null;
    });
}
function trimEnd(d) {
    const sx = d.source.x ?? 0, sy = d.source.y ?? 0;
    const tx = d.target.x ?? 0, ty = d.target.y ?? 0;
    const dx = tx - sx, dy = ty - sy;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const pad = (d.target.__r || 8) + (d.type === "citation" ? 7 : 2);
    return { x: tx - (dx / dist) * pad, y: ty - (dy / dist) * pad };
}
const HULL_LINE = d3.line().curve(d3.curveCatmullRomClosed.alpha(0.8));
// Cluster membership is fixed for the life of a paint() cycle — only member
// positions move between ticks — so group once here and let drawHulls reuse
// it every tick instead of re-partitioning G.active each frame.
let hullFrame = []; // [{cluster, members, hull, cx, cy, n}] — one entry per rendered hull
let hullTick = 0;
let hullDirty = true; // forces one full geometry pass the next time drawHulls runs
function rebuildHullGroups() {
    const groups = new Map();
    for (const n of G.active) {
        const c = clusterOf(n);
        const members = groups.get(c) ?? [];
        members.push(n);
        groups.set(c, members);
    }
    hullFrame = [];
    for (const [c, members] of groups) {
        if (members.length < 3 || groups.size < 2)
            continue;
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
    if (fullGeometry)
        hullDirty = false;
    const pad = 26;
    for (const h of hullFrame) {
        let cx = 0, cy = 0;
        for (const m of h.members) {
            cx += m.x ?? 0;
            cy += m.y ?? 0;
        }
        h.cx = cx / h.n;
        h.cy = cy / h.n;
        if (fullGeometry) {
            const pts = [];
            for (const m of h.members)
                pts.push([(m.x ?? 0) - pad, m.y ?? 0], [(m.x ?? 0) + pad, m.y ?? 0], [m.x ?? 0, (m.y ?? 0) - pad], [m.x ?? 0, (m.y ?? 0) + pad]);
            h.hull = d3.polygonHull(pts);
        }
    }
    const hulls = hullFrame.filter((h) => h.hull !== null);
    const sel = G.hullG.selectAll("path").data(hulls, (d) => d.cluster);
    sel.exit().remove();
    const pathSel = sel.enter().append("path")
        .attr("class", (d) => "cluster-hull cl-" + clIdx(d.cluster))
        .merge(sel);
    if (fullGeometry)
        pathSel.attr("d", (d) => HULL_LINE(d.hull));
    // Hull labels: cluster terms + paper count, rendered near the centroid.
    // Text and dim state are static per hull-set/emphasis-state, so they're
    // only (re)bound on enter or a full-geometry pass — never every tick.
    const lab = G.hullLabelG.selectAll("g.hlab").data(hulls, (d) => d.cluster);
    lab.exit().remove();
    const le = lab.enter().append("g").attr("class", "hlab");
    le.append("text").attr("class", "hull-label terms").text((d) => G.clusterLabelMap.get(d.cluster) || "");
    le.append("text").attr("class", "hull-label count").attr("dy", "1.2em").text((d) => d.n + " paper" + (d.n === 1 ? "" : "s"));
    const merged = le.merge(lab);
    merged.attr("transform", (d) => "translate(" + d.cx + "," + d.cy + ")");
    if (fullGeometry) {
        // Keep dim state in sync with the current cluster hover/isolate.
        const hv = G.isolateCluster != null ? G.isolateCluster : G.hoverCluster;
        merged.classed("dim", (d) => hv != null && d.cluster !== hv);
    }
}
function ticked() {
    if (G.linkSel) {
        G.linkSel
            .attr("x1", (d) => d.source.x ?? 0)
            .attr("y1", (d) => d.source.y ?? 0)
            .attr("x2", (d) => trimEnd(d).x)
            .attr("y2", (d) => trimEnd(d).y);
    }
    if (G.nodeSel)
        G.nodeSel.attr("transform", (d) => "translate(" + d.x + "," + d.y + ")");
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
    }
    else {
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
    if (fromZoom)
        altPendingFromZoom = true;
    if (altPending)
        return;
    altPending = true;
    requestAnimationFrame(() => {
        altPending = false;
        const fz = altPendingFromZoom;
        altPendingFromZoom = false;
        updateAltitude(fz);
    });
}
// Placement priority when labels compete for screen space.
const labPrio = (d) => d.paper_id === G.seed ? 0
    : d.paper_id === G.selected ? 1
        : (G.focusId != null && G.neighbors.has(d.paper_id)) ? 2
            : 3;
let lastAltBand = null;
function updateAltitude(fromZoom = false) {
    if (!G.nodeSel)
        return;
    const k = G.k || 1;
    G.zoomLayer.style("--ls", 1 / k); // counter-scale before any zoom event fires
    const band = k < K_LOW ? 0 : k < K_HIGH ? 1 : 2;
    // A pure zoom that stays inside the same altitude band while the sim is
    // settled changes nothing this function would decide — the --ls
    // counter-scale above already keeps existing labels crisp at the new
    // scale. Skip the O(n log n) declutter re-place.
    if (fromZoom && band === lastAltBand && G.sim.alpha() < ALPHA_SETTLE)
        return;
    lastAltBand = band;
    const n = G.active.length;
    let cutoff;
    if (k < K_LOW)
        cutoff = Math.min(HUB_LABELS, n); // overview: hubs only
    else if (k < K_HIGH) { // mid: fade in by rank
        const f = (k - K_LOW) / (K_HIGH - K_LOW);
        const cap = Math.max(HUB_LABELS, Math.round(n * MID_LABEL_FRAC));
        cutoff = Math.round(HUB_LABELS + f * (cap - HUB_LABELS));
    }
    else
        cutoff = n; // high: all may compete
    const wants = (d) => d.paper_id === G.seed ||
        d.paper_id === G.selected ||
        (G.focusId != null && G.neighbors.has(d.paper_id)) ||
        (d.__labRank != null && d.__labRank < cutoff);
    // Greedy screen-space declutter: place candidates in priority order and
    // drop any whose estimated label rect overlaps one already placed. Rects
    // come from cached char counts — labels hold LABEL_FS screen px under the
    // --ls counter-scale, so no getBBox and no layout thrash.
    const t = d3.zoomTransform(G.svg.node());
    const cands = [];
    for (const d of G.active) {
        if (d.x != null && wants(d))
            cands.push(d);
    }
    cands.sort((a, b) => labPrio(a) - labPrio(b) || (a.__labRank || 0) - (b.__labRank || 0));
    const placed = [];
    const vis = new Set();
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
        if (hit)
            continue;
        placed.push({ x, y, w, h });
        vis.add(d.paper_id);
    }
    G.nodeSel.classed("lab-on", (d) => vis.has(d.paper_id));
    if (G.hullLabelG) {
        G.hullLabelG.attr("class", "hull-labels " + (k < K_LOW ? "k-low" : k < K_HIGH ? "k-mid" : "k-high"));
    }
}
// =====================================================================
// Emphasis — focus, cluster hover, cluster isolate
// =====================================================================
function neighborIds(id) {
    const s = new Set([id]);
    for (const l of G.activeLinks) {
        const a = srcId(l), b = tgtId(l);
        if (a === id)
            s.add(b);
        else if (b === id)
            s.add(a);
    }
    return s;
}
// Recompute dim / focus classes from the current focus + cluster modes. Focus
// wins over cluster hover/isolate when both are set. `skipAltitude` skips the
// trailing label re-place: label placement depends on focus/selection, not
// cluster dimming, so cluster-chip hover/isolate must not trigger the
// O(n log n) declutter — only a focus change does.
function refreshEmphasis(skipAltitude = false) {
    if (!G.nodeSel)
        return;
    const foc = G.focusId, iso = G.isolateCluster, hov = G.hoverCluster;
    const modeOn = foc != null || iso != null || hov != null;
    const nodeEmp = (n) => foc != null ? (n.paper_id === foc || G.neighbors.has(n.paper_id))
        : iso != null ? clusterOf(n) === iso
            : hov != null ? clusterOf(n) === hov
                : true;
    const linkEmp = (l) => {
        const a = srcId(l), b = tgtId(l);
        return foc != null ? (a === foc || b === foc)
            : iso != null ? (clOf(a) === iso && clOf(b) === iso)
                : hov != null ? (clOf(a) === hov && clOf(b) === hov)
                    : true;
    };
    G.nodeSel
        .classed("dim", (n) => modeOn && !nodeEmp(n))
        .classed("selected", (n) => n.paper_id === G.selected)
        .classed("focus-node", (n) => foc != null && n.paper_id === foc)
        .classed("focus-neighbor", (n) => foc != null && n.paper_id !== foc && G.neighbors.has(n.paper_id));
    if (G.linkSel) {
        G.linkSel
            .classed("dim", (l) => modeOn && !linkEmp(l))
            .classed("focus-edge", (l) => foc != null && (srcId(l) === foc || tgtId(l) === foc));
    }
    if (G.hullG) {
        const hv = iso != null ? iso : hov; // hulls dim for cluster modes only
        G.hullG.selectAll("path").classed("dim", (d) => hv != null && d.cluster !== hv);
        G.hullLabelG.selectAll("g.hlab").classed("dim", (d) => hv != null && d.cluster !== hv);
    }
    if (!skipAltitude)
        updateAltitude();
}
function clearFocus() {
    G.focusId = null;
    G.neighbors = new Set();
    refreshEmphasis();
}
// =====================================================================
// Selection + detail panel
// =====================================================================
// Map-node click: focus the 1-hop neighbourhood, pan it to centre, open panel.
function selectNode(d) {
    focusNode(d);
}
function focusNode(d) {
    G.selected = d.paper_id;
    G.focusId = d.paper_id;
    G.neighbors = neighborIds(d.paper_id);
    refreshEmphasis();
    showPanel();
    requestAnimationFrame(() => panToNode(d));
    populatePanel(d);
}
// Tray-chip click: the paper isn't on the map, so just open its panel.
function selectTrayNode(n) {
    G.selected = n.paper_id;
    clearFocus();
    showPanel();
    populatePanel(n);
}
// "Show in graph": focus the node if it's on the map, else reseed from it.
function showInGraph(id, title) {
    const n = G.byId.get(id);
    if (n && G.activeIds.has(id))
        focusNode(n);
    else
        seedFrom(id, title);
}
function showPanel() {
    $("graph-panel").hidden = false;
    $("view-graph").classList.add("panel-open");
    resize(); // stage shrank by the panel width — recompute centre for panToNode
}
function closePanel() {
    const wasOpen = !$("graph-panel").hidden;
    const hadIso = G.isolateCluster != null || G.hoverCluster != null;
    G.selected = null;
    G.isolateCluster = null;
    G.hoverCluster = null;
    clearFocus(); // clears focusId + repaints emphasis (now with isolate cleared)
    if (hadIso)
        renderLegend(); // refresh chip aria-pressed state
    $("graph-panel").hidden = true;
    $("view-graph").classList.remove("panel-open");
    resize();
    if (wasOpen) {
        // Stage grew back to full width: re-frame in the reclaimed space.
        G.fitPending = true;
        if (G.sim)
            G.sim.alpha(0.2).restart();
    }
}
async function populatePanel(node) {
    const panel = $("graph-panel");
    const paperId = node.paper_id;
    panel.innerHTML =
        '<div class="gp-head"><div class="gp-top"><h2 class="gp-title">' + esc(node.title || paperId) +
            '</h2><button type="button" class="tool-btn gp-close">Close</button></div>' +
            '<div class="gp-sub">fetching the record…</div>' +
            '<div class="gp-count mono"></div>' +
            '<div class="gp-actions"></div></div>' +
            '<div class="gp-tabs" role="tablist"></div>' +
            '<div class="gp-body"></div>';
    panel.querySelector(".gp-close").addEventListener("click", closePanel);
    const [paper, citations, citedBy, neighbors] = await Promise.all([
        api("/papers/" + encodeURIComponent(paperId)).catch(() => null),
        api("/papers/" + encodeURIComponent(paperId) + "/citations").catch(() => []),
        api("/papers/" + encodeURIComponent(paperId) + "/cited-by").catch(() => []),
        api("/papers/" + encodeURIComponent(paperId) + "/neighbors?edge_types=SEMANTICALLY_SIMILAR_TO").catch(() => null),
    ]);
    if (G.selected !== paperId || panel.hidden)
        return;
    // Sub-line: authors · year.
    const sub = panel.querySelector(".gp-sub");
    const bits = [];
    if (paper) {
        const who = authorsLine(paper.authors, 4);
        if (who)
            bits.push(esc(who));
    }
    if ((paper && paper.year) || node.year)
        bits.push(esc((paper && paper.year) || node.year));
    sub.innerHTML = bits.join(" · ") || "&nbsp;";
    // Build the three lists, keeping only rows with a usable title.
    const cites = (citations || [])
        .map((c) => ({ id: c.cited_paper_id, title: citeTitle(c) || "", year: c.year, ctx: c.context_sentence }))
        .filter((r) => Boolean(r.title));
    const citedby = (citedBy || [])
        .map((c) => ({ id: c.citing_paper_id, title: c.citing_title || c.citing_paper_id || "", year: c.year }))
        .filter((r) => Boolean(r.title));
    const similar = similarRows(paperId, neighbors);
    // Count line derived from the same arrays the lists render — never the graph
    // edge counts, so "0 refs but entries listed" can't happen.
    panel.querySelector(".gp-count").textContent =
        cites.length + " cites · " + citedby.length + " cited by · " + similar.length + " similar";
    const actions = panel.querySelector(".gp-actions");
    const readBtn = el('<button type="button" class="btn primary">Open in reader</button>');
    readBtn.addEventListener("click", () => emit("open-reader", paperId));
    const detailBtn = el('<button type="button" class="btn ghost">Full record</button>');
    detailBtn.addEventListener("click", () => openPaperDrawer(paperId));
    actions.appendChild(readBtn);
    actions.appendChild(detailBtn);
    renderTabs(panel, [
        { key: "cites", label: "Cites", rows: cites, cite: true, empty: "This paper's references. None resolved into the corpus." },
        { key: "citedby", label: "Cited by", rows: citedby, empty: "No corpus paper cites this one yet." },
        { key: "similar", label: "Similar", rows: similar, empty: "No semantic neighbours in this slice." },
    ]);
}
function similarRows(paperId, neighbors) {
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
            if (l.type !== "semantic")
                continue;
            const s = srcId(l), t = tgtId(l);
            const other = s === paperId ? t : (t === paperId ? s : null);
            if (!other)
                continue;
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
function citeTitle(c) {
    const resolved = c.cited_title || c.normalized_title;
    if (resolved)
        return resolved;
    if (!c.raw_reference)
        return null;
    const s = String(c.raw_reference).replace(/\s+/g, " ").trim();
    if (s.length > 400 || !/[A-Za-z]{3,}/.test(s))
        return null;
    return s.length > 140 ? s.slice(0, 139) + "…" : s;
}
function renderTabs(panel, defs) {
    const tabsEl = panel.querySelector(".gp-tabs");
    const body = panel.querySelector(".gp-body");
    tabsEl.innerHTML = "";
    body.innerHTML = "";
    const sections = new Map();
    for (const d of defs) {
        const btn = el('<button type="button" class="gp-tab" role="tab">' + esc(d.label) +
            ' <span class="count mono">' + d.rows.length + "</span></button>");
        btn.addEventListener("click", () => activateTab(d.key));
        tabsEl.appendChild(btn);
        btn.dataset.tab = d.key;
        const sec = el('<div class="gp-tabpanel" role="tabpanel" hidden></div>');
        if (!d.rows.length) {
            sec.appendChild(el('<div class="gp-none">' + esc(d.empty) + "</div>"));
        }
        else {
            for (const r of d.rows.slice(0, 40))
                sec.appendChild(cardEl(r, !!d.cite));
            if (d.rows.length > 40)
                sec.appendChild(el('<div class="gp-none">and ' + (d.rows.length - 40) + " more…</div>"));
        }
        body.appendChild(sec);
        sec.dataset.tab = d.key;
        sections.set(d.key, sec);
    }
    function activateTab(key) {
        tabsEl.querySelectorAll(".gp-tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === key)));
        sections.forEach((sec, k) => { sec.hidden = k !== key; });
    }
    // Default to the first tab that has rows, else the first tab.
    const first = defs.find((d) => d.rows.length) || defs[0];
    activateTab(first.key);
}
function cardEl(r, isCite = false) {
    const inCorpus = !!r.id;
    const card = el('<div class="gp-card ' + (inCorpus ? "xref" : "plain") + '"></div>');
    const main = el('<div class="gp-card-main"></div>');
    const title = inCorpus
        ? el('<button type="button" class="gp-card-title">' + esc(r.title) + "</button>")
        : el('<span class="gp-card-title">' + esc(r.title) + "</span>");
    main.appendChild(title);
    if (r.year)
        main.appendChild(el('<span class="gp-card-year mono">' + esc(r.year) + "</span>"));
    if (!inCorpus)
        main.appendChild(el('<span class="gp-tag">not in library</span>'));
    card.appendChild(main);
    if (inCorpus) {
        title.addEventListener("click", () => showInGraph(r.id, r.title));
        const acts = el('<div class="gp-card-actions"></div>');
        const show = el('<button type="button" class="gp-mini">Show in graph</button>');
        show.addEventListener("click", () => showInGraph(r.id, r.title));
        const read = el('<button type="button" class="gp-mini">Reader</button>');
        read.addEventListener("click", () => emit("open-reader", r.id));
        acts.appendChild(show);
        acts.appendChild(read);
        card.appendChild(acts);
    }
    if (isCite && r.ctx) {
        const chev = el('<button type="button" class="gp-card-expand" aria-expanded="false">' +
            '<span class="chev" aria-hidden="true">▸</span> context</button>');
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
    const hasCite = G.activeLinks.some((l) => l.type === "citation");
    const hasSem = G.activeLinks.some((l) => l.type === "semantic");
    if (hasCite || hasSem) {
        const links = el('<div class="lg-links"></div>');
        if (hasCite) {
            links.appendChild(el('<span class="lg-link"><svg class="lg-edge" viewBox="0 0 22 8" aria-hidden="true">' +
                '<line x1="0" y1="4" x2="16" y2="4" stroke="currentColor" stroke-width="1.4"></line>' +
                '<path d="M15,1 L21,4 L15,7 z" fill="currentColor"></path></svg>cites</span>'));
        }
        if (hasSem) {
            links.appendChild(el('<span class="lg-link"><svg class="lg-edge" viewBox="0 0 22 8" aria-hidden="true">' +
                '<line x1="0" y1="4" x2="22" y2="4" stroke="currentColor" stroke-width="1.4" stroke-dasharray="3 3"></line>' +
                "</svg>semantic</span>"));
        }
        lg.appendChild(links);
    }
    const clusters = G.clusters.filter((c) => G.activeClusters.has(c.id));
    if (clusters.length > 1) {
        const wrap = el('<div class="cl-chips"></div>');
        for (const c of clusters.slice(0, 8)) {
            const idx = clIdx(c.id);
            const chip = el('<button type="button" class="cl-chip" aria-pressed="' + (G.isolateCluster === c.id) + '">' +
                '<span class="dot" style="background:var(--cluster-' + idx + ')"></span>' +
                '<span class="cl-terms">' + esc(c.label || "cluster " + c.id) + "</span>" +
                '<span class="cl-count mono">' + esc(c.size != null ? c.size : "") + "</span></button>");
            chip.addEventListener("mouseenter", () => {
                if (G.focusId != null)
                    return;
                G.hoverCluster = c.id;
                refreshEmphasis(true);
            });
            chip.addEventListener("mouseleave", () => {
                if (G.focusId != null)
                    return;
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
        const chip = el('<button type="button" class="tray-chip">' +
            '<span class="tray-dot" style="background:var(--cluster-' + clIdx(clusterOf(n)) + ')"></span>' +
            '<span class="tray-chip-title">' + esc(labelFor(n)) + "</span></button>");
        chip.addEventListener("click", () => selectTrayNode(n));
        list.appendChild(chip);
    }
}
// =====================================================================
// Confidence histogram
// =====================================================================
function renderHistogram() {
    const host = $("graph-conf-hist");
    const sem = G.links.filter((l) => l.type === "semantic");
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
        bar.style.height = (buckets[i] / max * 100).toFixed(1) + "%";
        bar.dataset.mid = ((i + 0.5) / B).toFixed(3);
        host.appendChild(bar);
    }
    markHistogram();
}
function markHistogram() {
    const host = $("graph-conf-hist");
    host.querySelectorAll(".conf-hist-bar").forEach((b) => {
        b.classList.toggle("under", parseFloat(b.dataset.mid || "0") < G.minConf);
    });
}
// =====================================================================
// Controls
// =====================================================================
function toggleEdge(kind) {
    // At least one edge type must stay on.
    if (kind === "cites") {
        if (G.cites && !G.semantic)
            return;
        G.cites = !G.cites;
    }
    else {
        if (G.semantic && !G.cites)
            return;
        G.semantic = !G.semantic;
    }
    $("graph-cites-chip").setAttribute("aria-pressed", String(G.cites));
    $("graph-sem-chip").setAttribute("aria-pressed", String(G.semantic));
    applyFilters(true);
    if (!G.active.length)
        renderEmpty();
    else
        setStageState(null);
}
export function seedFrom(paperId, title) {
    G.pendingTitle = title || null;
    $("graph-seed-input").value = title || "";
    G.isolateCluster = null;
    closePanel();
    loadGraph({ seed: paperId });
}
// Double-click reseed, with a brief fade so it reads as travelling. The
// settle-time zoomToFit (armed by render) reframes the destination.
function reseedAnimated(paperId, title) {
    if (reducedMotion() || !G.zoomLayer) {
        seedFrom(paperId, title);
        return;
    }
    G.zoomLayer.transition().duration(150).style("opacity", 0.25).on("end", () => {
        seedFrom(paperId, title);
        G.zoomLayer.transition().delay(60).duration(260).style("opacity", 1);
    });
}
function wireTypeahead() {
    const input = $("graph-seed-input");
    const box = $("graph-suggest");
    let searchToken = 0; // discard out-of-order typeahead responses
    const search = debounce(async () => {
        const token = ++searchToken;
        const q = input.value.trim();
        if (!q) {
            box.hidden = true;
            box.innerHTML = "";
            return;
        }
        let papers;
        try {
            papers = await api("/papers?limit=8&query=" + encodeURIComponent(q));
        }
        catch {
            return;
        }
        if (token !== searchToken)
            return;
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
                box.hidden = true;
                box.innerHTML = "";
                seedFrom(p.paper_id, p.title);
            });
            box.appendChild(b);
        }
        box.hidden = false;
    }, 220);
    input.addEventListener("input", search);
    document.addEventListener("click", (e) => {
        if (!box.hidden && e.target instanceof Node && !box.contains(e.target) && e.target !== input)
            box.hidden = true;
    });
}
export function suggestOpen() {
    const box = $("graph-suggest");
    if (!box.hidden) {
        box.hidden = true;
        return true;
    }
    return false;
}
// Esc handler (app.js): clear focus and/or close the panel.
export function panelOpen() {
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
        G.depth = num(this.value) || 1;
        loadGraph({});
    });
    const applyConf = debounce(() => applyFilters(true), 90);
    $("graph-conf").addEventListener("input", function () {
        G.minConf = parseFloat(this.value) || 0;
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
        $("graph-seed-input").value = "";
        $("graph-suggest").hidden = true;
        G.pendingTitle = null;
        G.isolateCluster = null;
        // Full reset: both edge types on, confidence floor back to zero.
        G.cites = true;
        G.semantic = true;
        $("graph-cites-chip").setAttribute("aria-pressed", "true");
        $("graph-sem-chip").setAttribute("aria-pressed", "true");
        G.minConf = 0;
        $("graph-conf").value = "0";
        $("graph-conf-val").textContent = "0.00";
        markHistogram();
        closePanel();
        loadGraph({ seed: null });
    });
    wireTypeahead();
    // 'f' fits the view — but not while typing into the seed box.
    document.addEventListener("keydown", (e) => {
        if ($("view-graph").hidden)
            return;
        if (e.key !== "f" && e.key !== "F")
            return;
        const t = document.activeElement;
        if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT"))
            return;
        e.preventDefault();
        zoomToFit();
    });
    window.addEventListener("resize", debounce(() => {
        if (!$("view-graph").hidden) {
            resize();
            if (G.sim)
                G.sim.alpha(0.3).restart();
        }
    }, 200));
    on("seed-graph", (payload) => {
        if (!payload || typeof payload !== "object" || !("paperId" in payload) || typeof payload.paperId !== "string")
            return;
        const { paperId } = payload;
        const title = "title" in payload && typeof payload.title === "string" ? payload.title : undefined;
        activate();
        seedFrom(paperId, title);
    });
}
export function activate() {
    initGraph();
    requestAnimationFrame(() => {
        resize();
        if (!G.loaded)
            loadGraph({ seed: null });
    });
}
