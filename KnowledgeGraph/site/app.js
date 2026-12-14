/* Physics of Learning concept map: graph rendering, details sidebar, learning plans. */
"use strict";

/* ------------------------------------------------------------------ */
/* Pure graph logic (no DOM) — also loadable from Node for testing.    */
/* ------------------------------------------------------------------ */
const KG = {
  /** prereqs[id] = [{id, type, reason}], usedBy[id] = [{id, type, reason}] */
  index(data) {
    const prereqs = {}, usedBy = {}, byId = {};
    for (const n of data.nodes) { prereqs[n.id] = []; usedBy[n.id] = []; byId[n.id] = n; }
    for (const e of data.edges) {
      prereqs[e.target].push({ id: e.source, type: e.type, reason: e.reason });
      usedBy[e.source].push({ id: e.target, type: e.type, reason: e.reason });
    }
    return { prereqs, usedBy, byId };
  },

  /**
   * Metacademy-style learning plan: every concept the target depends on
   * (through hard edges, plus soft ones if includeSoft), in an order where
   * each concept comes after all of its prerequisites. A known concept is
   * dropped and its own prerequisites are assumed known too.
   */
  learningPlan(idx, target, known, includeSoft) {
    const ok = (e) => includeSoft || e.type === "hard";
    const needed = new Set();
    const stack = [target];
    while (stack.length) {
      const id = stack.pop();
      if (needed.has(id)) continue;
      if (id !== target && known.has(id)) continue;
      needed.add(id);
      for (const p of idx.prereqs[id]) if (ok(p)) stack.push(p.id);
    }

    // Kahn's algorithm restricted to `needed`; ties broken by title for stability.
    const indeg = {};
    for (const id of needed) {
      indeg[id] = idx.prereqs[id].filter((p) => ok(p) && needed.has(p.id)).length;
    }
    const title = (id) => idx.byId[id].title;
    let ready = [...needed].filter((id) => indeg[id] === 0).sort((a, b) => title(a).localeCompare(title(b)));
    const order = [];
    while (ready.length) {
      const id = ready.shift();
      order.push(id);
      for (const u of idx.usedBy[id]) {
        if (!ok(u) || !needed.has(u.id)) continue;
        if (--indeg[u.id] === 0) {
          ready.push(u.id);
          ready.sort((a, b) => title(a).localeCompare(title(b)));
        }
      }
    }
    return order;
  },
};
if (typeof module !== "undefined") module.exports = KG;

/* ------------------------------------------------------------------ */
/* Browser UI                                                          */
/* ------------------------------------------------------------------ */
if (typeof document !== "undefined") {
  const data = window.KG_DATA;
  const idx = KG.index(data);
  const $ = (sel) => document.querySelector(sel);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /* ---------- persisted state ---------- */
  const store = {
    get(key, fallback) {
      try { const v = localStorage.getItem(key); return v == null ? fallback : JSON.parse(v); }
      catch { return fallback; }
    },
    set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ } },
  };
  const known = new Set(store.get("kg.known", []).filter((id) => idx.byId[id]));
  const saveKnown = () => store.set("kg.known", [...known]);
  const softToggle = $("#soft-toggle");
  softToggle.checked = store.get("kg.includeSoft", false);
  const papersToggle = $("#papers-toggle");
  papersToggle.checked = store.get("kg.includePapers", false);

  /* ---------- papers: optional outer ring, kept out of plans and concept degrees ---------- */
  const papers = data.papers || [];
  const paperEdges = data.paperEdges || [];
  const paperById = Object.fromEntries(papers.map((p) => [p.id, p]));
  const paperUsedBy = Object.fromEntries(papers.map((p) => [p.id, []]));
  for (const e of paperEdges) paperUsedBy[e.source].push(e.target);

  let selected = null;
  let planTarget = null;

  /* ---------- colors from CSS tokens ---------- */
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const groupOf = (n) => {
    const t = n.tags || [];
    if (t.includes("course")) return "course";
    if (t.includes("math")) return "math";
    if (t.includes("physics")) return "physics";
    if (t.includes("ml") || t.includes("optimization")) return "ml";
    return "other";
  };
  const colorOf = (n) => css(`--c-${n.data("group")}`);

  /* ---------- look & feel constants ---------- */
  const DIM = 0.28;          // rest opacity of non-core nodes; also what unrelated nodes drop to while one is highlighted
  const EDGE_REST = 0.35;    // rest opacity of edges (core-to-core edges a little stronger)
  const EDGE_DIM = 0.06;     // unrelated edges while a node is highlighted
  const CORE_R = 110;        // radius of the circle the core concepts sit on
  const SEED_R = 420;        // starting radius for every other concept
  const R_MIN = 290;         // non-core concepts end up at least this far from the centre
  const PAPER_GAP = 140;     // paper ring sits this far beyond the outermost concept's edge
  const PAPER_SPACING = 85;  // least arc length per paper on the ring, so labels don't collide

  const CORE_D = 48;         // diameter of every core concept
  const MIN_FRAC = 0.5;      // least-connected other concept, as a fraction of CORE_D
  const MAX_FRAC = 0.9;      // most-connected other concept
  const PULL_1 = 0.35;       // dragging a node moves its neighbours this fraction of the drag...
  const PULL_2 = 0.12;       // ...and neighbours-of-neighbours this much
  const STIFFNESS = 0.12;    // spring pull towards the target each frame
  const DAMPING = 0.78;      // velocity kept each frame (lower = less wobble)

  // Edge count per concept; non-core circles scale linearly between MIN_FRAC and MAX_FRAC of a core one.
  const degree = Object.fromEntries(data.nodes.map((n) => [n.id, 0]));
  for (const e of data.edges) { degree[e.source]++; degree[e.target]++; }
  const otherDegrees = data.nodes.filter((n) => !n.core).map((n) => degree[n.id]);
  const dMin = Math.min(...otherDegrees), dMax = Math.max(...otherDegrees);
  // Papers use the same rule, with their degree = number of concepts they feed (clamped to the range).
  const diameter = (n) => {
    if (n.data("core")) return CORE_D;
    const t = dMax > dMin ? Math.min(1, Math.max(0, (n.data("deg") - dMin) / (dMax - dMin))) : 1;
    return CORE_D * (MIN_FRAC + (MAX_FRAC - MIN_FRAC) * t);
  };

  // Colour `hex` blended `amount` of the way towards colour `to` (both "#rrggbb").
  const mixColor = (hex, to, amount) => {
    const a = parseInt(hex.replace("#", ""), 16), b = parseInt(to.replace("#", ""), 16);
    const ch = (shift) => Math.round(((a >> shift) & 255) + (((b >> shift) & 255) - ((a >> shift) & 255)) * amount);
    return `rgb(${ch(16)}, ${ch(8)}, ${ch(0)})`;
  };

  function buildStyle() {
    return [
      {
        selector: "node",
        style: {
          shape: "ellipse",
          width: diameter,
          height: diameter,
          "background-color": colorOf,
          "border-width": 0,
          opacity: DIM,
          label: "data(label)",
          color: css("--text"),
          "font-size": 11,
          "font-weight": 500,
          "text-valign": "bottom",
          "text-halign": "center",
          "text-margin-y": 6,
          "text-wrap": "wrap",
          "text-max-width": 120,
          "text-outline-color": css("--bg"),
          "text-outline-width": 2,
          "min-zoomed-font-size": 7,
          "transition-property": "opacity, underlay-opacity, border-width",
          "transition-duration": "200ms",
        },
      },
      {
        // Core concepts: full opacity, larger label, soft glow in their own colour.
        selector: "node[?core]",
        style: {
          opacity: 1,
          "font-size": 13,
          "font-weight": 700,
          "underlay-color": colorOf,
          "underlay-padding": 10,
          "underlay-opacity": 0.3,
          "underlay-shape": "ellipse",
          "z-index": 10,
        },
      },
      {
        // Notebook concepts get a thin outer ring so they read as "runnable".
        selector: "node[?notebook]",
        style: {
          "outline-width": 1.5,
          "outline-offset": 3,
          "outline-color": colorOf,
          "outline-opacity": 0.8,
        },
      },
      { selector: "node[?paper]", style: { "font-size": 10, "text-max-width": 110 } },
      {
        selector: "edge",
        style: {
          width: 1,
          opacity: EDGE_REST,
          "line-color": css("--edge"),
          "target-arrow-color": css("--edge"),
          "target-arrow-shape": "triangle",
          "arrow-scale": 0.7,
          "curve-style": "bezier",
          "transition-property": "opacity, line-color, target-arrow-color, width",
          "transition-duration": "200ms",
        },
      },
      { selector: "edge[?coreEdge]", style: { opacity: 0.6 } },
      {
        // Edges leaving a concept you know: tinted green and more opaque.
        selector: "edge.from-known",
        style: {
          opacity: EDGE_REST + 0.35,
          "line-color": mixColor(css("--edge"), css("--known"), 0.3),
          "target-arrow-color": mixColor(css("--edge"), css("--known"), 0.3),
        },
      },
      { selector: "edge[type = 'soft']", style: { "line-style": "dashed", "line-dash-pattern": [4, 4] } },
      {
        selector: "edge[?paperEdge]",
        style: { opacity: 0.25, "line-color": css("--c-paper"), "target-arrow-color": css("--c-paper") },
      },
      { selector: ".paper-hidden", style: { display: "none" } },
      { selector: "node.known", style: { "background-opacity": 0.45, "border-width": 1.5, "border-style": "dashed", "border-color": css("--muted") } },
      { selector: "node.match", style: { "border-width": 3, "border-style": "solid", "border-color": css("--highlight") } },

      /* hover / click highlight */
      { selector: "node.hl-dim", style: { opacity: DIM, "underlay-opacity": 0.08 } },
      { selector: "edge.hl-dim", style: { opacity: EDGE_DIM } },
      { selector: "node.hl-near", style: { opacity: 1 } },
      {
        selector: "node.hl-focus",
        style: {
          opacity: 1,
          "underlay-color": colorOf,
          "underlay-padding": 12,
          "underlay-opacity": 0.45,
          "underlay-shape": "ellipse",
          "z-index": 20,
        },
      },
      {
        selector: "edge.hl-edge",
        style: {
          opacity: 1,
          width: 2,
          "line-color": (e) => e.data("hlColor") || css("--edge"),
          "target-arrow-color": (e) => e.data("hlColor") || css("--edge"),
          "z-index": 5,
        },
      },
      { selector: "node:selected", style: { "border-width": 2.5, "border-style": "solid", "border-color": css("--text") } },

      /* learning plan (wins over everything above) */
      { selector: ".faded", style: { opacity: 0.1, "underlay-opacity": 0 } },
      { selector: "node.in-plan", style: { opacity: 1 } },
      { selector: "edge.in-plan", style: { opacity: 1, "line-color": css("--highlight"), "target-arrow-color": css("--highlight"), width: 2.2 } },
      { selector: "node.plan-target", style: { "border-width": 3, "border-style": "solid", "border-color": css("--highlight") } },
    ];
  }

  const coreIds = new Set(data.nodes.filter((n) => n.core).map((n) => n.id));
  const cy = cytoscape({
    container: $("#cy"),
    elements: [
      ...data.nodes.map((n) => ({
        data: { id: n.id, label: n.title, group: groupOf(n), deg: degree[n.id], notebook: n.kind === "notebook", core: !!n.core },
      })),
      ...data.edges.map((e, i) => ({
        data: { id: `e${i}`, source: e.source, target: e.target, type: e.type, coreEdge: coreIds.has(e.source) && coreIds.has(e.target) },
      })),
      ...papers.map((p) => ({
        data: { id: p.id, label: p.label, group: "paper", deg: paperUsedBy[p.id].length, paper: true },
        classes: "paper-hidden",
        grabbable: false,
      })),
      ...paperEdges.map((e, i) => ({
        data: { id: `p${i}`, source: e.source, target: e.target, paperEdge: true },
        classes: "paper-hidden",
      })),
    ],
    style: buildStyle(),
    layout: { name: "preset" },
    minZoom: 0.15,
    maxZoom: 3,
    wheelSensitivity: 0.3,
    selectionType: "single",
    autoungrabify: false,
  });

  /* ---------- layout: core concepts in the centre, everything else around them ---------- */
  const conceptNodes = () => cy.nodes("[!paper]");
  // Centre of the map: the centroid of the core concepts (the origin if there are none).
  function graphCentre() {
    const core = cy.nodes("[?core]");
    if (core.empty()) return { x: 0, y: 0 };
    return {
      x: core.reduce((s, n) => s + n.position("x"), 0) / core.length,
      y: core.reduce((s, n) => s + n.position("y"), 0) / core.length,
    };
  }

  function runLayout(done) {
    const byGroupThenId = (a, b) => a.data("group").localeCompare(b.data("group")) || a.id().localeCompare(b.id());
    const core = cy.nodes("[?core]").sort((a, b) => a.id().localeCompare(b.id()));
    const rest = cy.nodes("[!core][!paper]").sort(byGroupThenId);
    const onCircle = (i, k, r) => k === 1 ? { x: 0, y: 0 }
      : { x: r * Math.cos((2 * Math.PI * i) / k - Math.PI / 2), y: r * Math.sin((2 * Math.PI * i) / k - Math.PI / 2) };

    // Deterministic seed (no randomness), so the map looks the same on every visit.
    const fixed = core.map((n, i) => ({ nodeId: n.id(), position: onCircle(i, core.length, CORE_R) }));
    core.forEach((n, i) => n.position(onCircle(i, core.length, CORE_R)));
    rest.forEach((n, i) => n.position(onCircle(i, rest.length, SEED_R)));

    const layout = cy.elements().not("[?paper], [?paperEdge]").layout({
      name: "fcose",
      quality: "proof",
      randomize: false,
      animate: false,
      fit: false,
      nodeDimensionsIncludeLabels: true,
      packComponents: false,
      nodeRepulsion: 9000,
      idealEdgeLength: 110,
      edgeElasticity: 0.35,
      nodeSeparation: 60,
      gravity: 0.05,
      gravityRange: 3.8,
      numIter: 4000,
      fixedNodeConstraint: core.length ? fixed : undefined,
    });
    layout.one("layoutstop", () => {
      // Shift every non-core node straight outward by the same amount so the closest one sits at R_MIN.
      // A uniform radial shift never brings two nodes closer, so it can't create overlaps.
      const c = graphCentre();
      const radius = (n) => Math.hypot(n.position("x") - c.x, n.position("y") - c.y);
      const minR = rest.length ? Math.min(...rest.map(radius)) : R_MIN;
      const shift = Math.max(0, R_MIN - minR);
      if (core.length && shift > 0) {
        cy.batch(() => rest.forEach((n) => {
          const r = radius(n) || 1;
          const k = (r + shift) / r;
          n.position({ x: c.x + (n.position("x") - c.x) * k, y: c.y + (n.position("y") - c.y) * k });
        }));
      }
      applyPapers();
      cy.fit(cy.elements(":visible"), 40);
      done?.();
    });
    layout.run();
  }

  /*
   * Papers sit evenly spaced on one ring outside every concept. Each wants the angle of the
   * (circular) mean of the concepts it feeds; they keep that order around the ring, and the
   * ring is rotated to best match those angles, so edges run roughly straight inward.
   */
  function placePapers() {
    const ps = cy.nodes("[?paper]");
    if (ps.empty()) return;
    const c = graphCentre();
    const angle = (n) => Math.atan2(n.position("y") - c.y, n.position("x") - c.x);
    const outer = Math.max(0, ...conceptNodes().map((n) =>
      Math.hypot(n.position("x") - c.x, n.position("y") - c.y) + diameter(n) / 2));
    const R = Math.max(outer + PAPER_GAP, (ps.length * PAPER_SPACING) / (2 * Math.PI));

    const want = ps.map((p) => {
      let sx = 0, sy = 0;
      p.outgoers("node").forEach((t) => { const a = angle(t); sx += Math.cos(a); sy += Math.sin(a); });
      return { node: p, a: Math.atan2(sy, sx) };
    }).sort((a, b) => a.a - b.a || a.node.id().localeCompare(b.node.id()));

    const step = (2 * Math.PI) / want.length;
    let ox = 0, oy = 0;
    want.forEach((w, i) => { ox += Math.cos(w.a - i * step); oy += Math.sin(w.a - i * step); });
    const offset = Math.atan2(oy, ox);
    cy.batch(() => want.forEach((w, i) => {
      const a = offset + i * step;
      w.node.position({ x: c.x + R * Math.cos(a), y: c.y + R * Math.sin(a) });
    }));
  }

  // Show or hide the paper ring to match the checkbox.
  function applyPapers() {
    const on = papersToggle.checked;
    $("#legend-paper").hidden = !on;
    if (on) placePapers();
    cy.elements("[?paper], [?paperEdge]").toggleClass("paper-hidden", !on);
  }

  /* ---------- Obsidian-style pull: neighbours follow a dragged node on springs ---------- */
  const followers = new Map(); // node id -> { node, anchor, weight, target, v }
  let dragStart = null, dragging = false, springing = false;

  cy.on("grab", "node", (evt) => {
    const node = evt.target;
    dragStart = { ...node.position() };
    dragging = true;
    followers.clear();
    const add = (n, weight) => {
      if (n.same(node) || n.data("paper") || followers.has(n.id())) return;
      followers.set(n.id(), { node: n, anchor: { ...n.position() }, weight, target: { ...n.position() }, v: { x: 0, y: 0 } });
    };
    const near = node.neighborhood().nodes();
    near.forEach((n) => add(n, PULL_1));
    near.neighborhood().nodes().forEach((n) => add(n, PULL_2));
  });
  cy.on("drag", "node", (evt) => {
    if (!dragStart) return;
    const p = evt.target.position();
    const dx = p.x - dragStart.x, dy = p.y - dragStart.y;
    for (const f of followers.values()) f.target = { x: f.anchor.x + f.weight * dx, y: f.anchor.y + f.weight * dy };
    if (!springing) { springing = true; requestAnimationFrame(step); }
  });
  cy.on("free", "node", () => { dragging = false; dragStart = null; });

  function step() {
    let moving = false;
    cy.batch(() => {
      for (const f of followers.values()) {
        if (f.node.grabbed()) continue;
        const p = f.node.position();
        f.v.x = (f.v.x + (f.target.x - p.x) * STIFFNESS) * DAMPING;
        f.v.y = (f.v.y + (f.target.y - p.y) * STIFFNESS) * DAMPING;
        f.node.position({ x: p.x + f.v.x, y: p.y + f.v.y });
        if (Math.abs(f.v.x) + Math.abs(f.v.y) > 0.1 || Math.hypot(f.target.x - p.x, f.target.y - p.y) > 0.1) moving = true;
      }
    });
    if (moving || dragging) requestAnimationFrame(step);
    else springing = false;
  }

  /* ---------- hover / click highlight ---------- */
  let locked = null; // node id whose neighbourhood stays lit after a click

  function clearHighlight() {
    cy.elements().removeClass("hl-dim hl-near hl-focus hl-edge");
  }
  function highlight(id) {
    const node = cy.getElementById(id);
    if (node.empty()) return;
    const hood = node.closedNeighborhood();
    const color = colorOf(node);
    cy.batch(() => {
      clearHighlight();
      cy.elements().not(hood).addClass("hl-dim");
      hood.nodes().addClass("hl-near");
      node.addClass("hl-focus");
      hood.edges().forEach((e) => { e.data("hlColor", color); e.addClass("hl-edge"); });
    });
  }
  // Back to whatever should show when the pointer isn't over a node.
  function restoreHighlight() {
    if (!planTarget && locked) highlight(locked);
    else clearHighlight();
  }

  /* ---------- rendering helpers ---------- */
  function typeset(el) {
    if (window.renderMathInElement) {
      renderMathInElement(el, {
        delimiters: [{ left: "$$", right: "$$", display: true }, { left: "$", right: "$", display: false }],
        throwOnError: false,
      });
    }
  }
  const conceptLink = (id) =>
    `<button type="button" class="linklike" data-goto="${esc(id)}">${esc(idx.byId[id].title)}</button>`;

  function refreshKnownClasses() {
    cy.nodes().forEach((n) => n.toggleClass("known", known.has(n.id())));
    cy.edges().forEach((e) => e.toggleClass("from-known", known.has(e.source().id())));
  }

  /* ---------- details panel ---------- */
  function showPaper(id) {
    const p = paperById[id];
    selected = id;
    locked = id;
    cy.$(":selected").unselect();
    cy.getElementById(id).select();
    if (!planTarget) highlight(id);

    const arxiv = /^https?:\/\/(www\.)?arxiv\.org\//i.test(p.url || "");
    $("#details").innerHTML = `
      <h2>${esc(p.title)}</h2>
      <div class="tags"><span class="tag">paper</span></div>
      <p>${esc(p.authors)}${p.year ? ` (${esc(p.year)})` : ""}</p>
      <div class="actions">
        ${p.url ? `<a class="button" href="${esc(p.url)}" target="_blank" rel="noopener">${arxiv ? "Open on arXiv" : "Open paper"}</a>`
                : `<span class="muted">No link listed yet.</span>`}
      </div>
      <h3>Used by</h3>
      <ul>${paperUsedBy[id].map((cid) => `<li>${conceptLink(cid)}</li>`).join("")}</ul>
    `;
    typeset($("#details"));
  }

  function showDetails(id) {
    if (paperById[id]) return showPaper(id);
    const n = idx.byId[id];
    if (!n) return;
    selected = id;
    locked = id;
    cy.$(":selected").unselect();
    cy.getElementById(id).select();
    if (!planTarget) highlight(id);

    const edgeList = (list) => list.length
      ? `<ul>${list.map((p) => `<li>${conceptLink(p.id)} <span class="edge-type">${p.type === "hard" ? "required" : "helpful"}</span>${p.reason ? `<span class="reason">${esc(p.reason)}</span>` : ""}</li>`).join("")}</ul>`
      : `<p class="muted">None</p>`;

    const openLabel = n.host === "molab" ? "Open in molab" : n.kind === "notebook" ? "Open notebook" : "Read page";
    $("#details").innerHTML = `
      <h2>${esc(n.title)}</h2>
      <div class="tags">${n.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>
      <p>${esc(n.summary)}</p>
      <div class="actions">
        ${n.href ? `<a class="button" href="${esc(n.href)}" target="_blank" rel="noopener">${openLabel}</a>` : ""}
        <button type="button" data-plan="${esc(id)}">Plan to learn this</button>
        <label class="known-toggle"><input type="checkbox" data-known="${esc(id)}" ${known.has(id) ? "checked" : ""}> I know this</label>
      </div>
      ${n.source ? `<p><a href="${esc(n.source)}" target="_blank" rel="noopener">Notebook source</a></p>` : ""}
      ${n.goals.length ? `<h3>Goals</h3><ul>${n.goals.map((g) => `<li>${esc(g)}</li>`).join("")}</ul>` : ""}
      <h3>Prerequisites</h3>${edgeList(idx.prereqs[id])}
      <h3>Used by</h3>${edgeList(idx.usedBy[id])}
      ${n.resources.length ? `<h3>Resources</h3><ul>${n.resources.map((r) => `<li><a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a></li>`).join("")}</ul>` : ""}
    `;
    typeset($("#details"));
    if (!planTarget) setHash({ concept: id });
  }

  /* ---------- learning plan ---------- */
  function showPlan(target) {
    planTarget = target;
    const order = KG.learningPlan(idx, target, known, softToggle.checked);
    const inPlan = new Set(order);

    cy.batch(() => {
      clearHighlight();
      cy.elements().removeClass("faded in-plan plan-target");
      cy.nodes().forEach((n) => n.addClass(inPlan.has(n.id()) ? "in-plan" : "faded"));
      cy.edges().forEach((e) => {
        const okType = softToggle.checked || e.data("type") === "hard";
        if (okType && inPlan.has(e.source().id()) && inPlan.has(e.target().id())) e.addClass("in-plan");
        else e.addClass("faded");
      });
      cy.getElementById(target).addClass("plan-target");
    });
    cy.animate({ fit: { eles: cy.nodes().filter((n) => inPlan.has(n.id())), padding: 50 }, duration: 300 });

    const steps = order.map((id) => {
      const n = idx.byId[id];
      const kind = n.kind === "notebook" ? "notebook" : n.kind === "markdown" ? "page" : "";
      return `<li class="${id === target ? "is-target" : ""}">${conceptLink(id)}<span class="kind">${kind}</span></li>`;
    }).join("");
    const plan = $("#plan");
    plan.hidden = false;
    plan.innerHTML = `
      <h2>Plan: ${esc(idx.byId[target].title)}</h2>
      <p class="muted">${order.length - 1} concept${order.length === 2 ? "" : "s"} to cover first${softToggle.checked ? " (including helpful ones)" : ""}${known.size ? `, skipping ${known.size} you know` : ""}.</p>
      <ol class="plan-list">${steps}</ol>
    `;
    $("#clear-plan").hidden = false;
    setHash({ plan: target, concept: selected && selected !== target ? selected : undefined });
  }

  function clearPlan() {
    planTarget = null;
    cy.elements().removeClass("faded in-plan plan-target");
    restoreHighlight();
    $("#plan").hidden = true;
    $("#clear-plan").hidden = true;
    setHash(selected ? { concept: selected } : {});
  }

  /* ---------- URL hash: #concept=<id>&plan=<id> ---------- */
  function setHash(obj) {
    const p = new URLSearchParams();
    for (const [k, v] of Object.entries(obj)) if (v) p.set(k, v);
    const s = p.toString();
    try { history.replaceState(null, "", s ? `#${s}` : location.pathname + location.search); }
    catch { /* some file:// contexts disallow this */ }
  }
  function readHash() {
    const p = new URLSearchParams(location.hash.slice(1));
    const plan = p.get("plan"), concept = p.get("concept");
    if (plan && idx.byId[plan]) { showDetails(concept && idx.byId[concept] ? concept : plan); showPlan(plan); }
    else if (concept && idx.byId[concept]) { showDetails(concept); cy.center(cy.getElementById(concept)); }
  }

  /* ---------- events ---------- */
  cy.on("tap", "node", (evt) => showDetails(evt.target.id()));
  cy.on("tap", (evt) => {
    if (evt.target !== cy) return; // background click: unlock
    locked = null;
    cy.$(":selected").unselect();
    restoreHighlight();
  });
  cy.on("mouseover", "node", (evt) => {
    cy.container().style.cursor = "pointer";
    if (!planTarget && !locked) highlight(evt.target.id());
  });
  cy.on("mouseout", "node", () => {
    cy.container().style.cursor = "";
    restoreHighlight();
  });

  document.addEventListener("click", (e) => {
    const go = e.target.closest("[data-goto]");
    if (go) { showDetails(go.dataset.goto); cy.animate({ center: { eles: cy.getElementById(go.dataset.goto) }, duration: 250 }); return; }
    const plan = e.target.closest("[data-plan]");
    if (plan) showPlan(plan.dataset.plan);
  });
  document.addEventListener("change", (e) => {
    const box = e.target.closest("[data-known]");
    if (!box) return;
    const id = box.dataset.known;
    box.checked ? known.add(id) : known.delete(id);
    saveKnown();
    refreshKnownClasses();
    if (planTarget) showPlan(planTarget);
  });
  softToggle.addEventListener("change", () => {
    store.set("kg.includeSoft", softToggle.checked);
    if (planTarget) showPlan(planTarget);
  });
  papersToggle.addEventListener("change", () => {
    store.set("kg.includePapers", papersToggle.checked);
    if (!papersToggle.checked && paperById[locked]) {
      locked = null;
      selected = null;
      cy.$(":selected").unselect();
    }
    applyPapers();
    restoreHighlight();
    cy.animate({ fit: { eles: cy.elements(":visible"), padding: 40 }, duration: 300 });
  });
  $("#clear-plan").addEventListener("click", clearPlan);
  $("#fit").addEventListener("click", () => cy.animate({ fit: { eles: cy.elements(":visible"), padding: 40 }, duration: 250 }));

  /* ---------- search ---------- */
  $("#concept-list").innerHTML = data.nodes.map((n) => `<option value="${esc(n.title)}"></option>`).join("");
  const search = $("#search");
  const matches = (q) => {
    q = q.trim().toLowerCase();
    if (!q) return [];
    return data.nodes.filter((n) => n.title.toLowerCase().includes(q) || n.tags.some((t) => t.toLowerCase() === q));
  };
  search.addEventListener("input", () => {
    const ids = new Set(matches(search.value).map((n) => n.id));
    cy.nodes().forEach((n) => n.toggleClass("match", ids.has(n.id())));
    const exact = data.nodes.find((n) => n.title.toLowerCase() === search.value.trim().toLowerCase());
    if (exact) { showDetails(exact.id); cy.animate({ center: { eles: cy.getElementById(exact.id) }, duration: 250 }); }
  });
  search.addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const m = matches(search.value);
    if (m.length) { showDetails(m[0].id); cy.animate({ center: { eles: cy.getElementById(m[0].id) }, duration: 250 }); }
  });

  /* ---------- "How to use this map" guide ---------- */
  const guide = $("#guide");
  const guideHide = $("#guide-hide");
  const saveGuidePref = () => store.set("kg.guideHidden", guideHide.checked);
  const openGuide = () => { if (!guide.open) guide.showModal(); };
  const closeGuide = () => { saveGuidePref(); if (guide.open) guide.close(); };
  guide.addEventListener("close", saveGuidePref);   // also covers Esc
  guideHide.addEventListener("change", saveGuidePref);
  guide.addEventListener("click", (e) => {
    if (e.target === guide || e.target.closest("[data-close-guide]")) closeGuide();  // backdrop or close buttons
  });
  $("#open-guide").addEventListener("click", openGuide);
  document.addEventListener("click", (e) => {
    if (e.target.closest("[data-open-guide]")) { e.preventDefault(); openGuide(); }
  });
  guideHide.checked = store.get("kg.guideHidden", true);
  if (!store.get("kg.guideHidden", false)) openGuide();

  /* ---------- init ---------- */
  refreshKnownClasses();
  cy.ready(() => runLayout(readHash));
}
