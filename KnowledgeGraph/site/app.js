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

  let selected = null;
  let planTarget = null;

  /* ---------- colors from CSS tokens (theme aware) ---------- */
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const groupOf = (n) => {
    const t = n.tags || [];
    if (t.includes("course")) return "course";
    if (t.includes("math")) return "math";
    if (t.includes("physics")) return "physics";
    if (t.includes("ml") || t.includes("optimization")) return "ml";
    return "other";
  };

  const nodeScale = (n) => Math.max(0.6, Math.min(Number(n.data("size")) || 1, 3));

  function buildStyle() {
    return [
      {
        // Pill-shaped nodes; `size` (from build.py: connections, notebook bump, or YAML override) scales them.
        selector: "node",
        style: {
          label: "data(label)",
          "background-color": (n) => css(`--c-${n.data("group")}`),
          color: css("--node-text"),
          "font-size": (n) => Math.round(12 + 2.5 * (nodeScale(n) - 1)),
          "font-weight": 600,
          "text-wrap": "wrap",
          "text-max-width": (n) => 118 * nodeScale(n),
          "text-valign": "center",
          "text-halign": "center",
          shape: "round-rectangle",
          width: (n) => 150 * nodeScale(n),
          height: (n) => 44 * Math.sqrt(nodeScale(n)) + 8,
          "corner-radius": (n) => (44 * Math.sqrt(nodeScale(n)) + 8) / 2,
          padding: 6,
          "border-width": 0,
          "transition-property": "opacity, border-width",
          "transition-duration": "150ms",
        },
      },
      {
        // Notebook concepts get a thin outer ring so they read as "runnable".
        selector: "node[?notebook]",
        style: {
          "outline-width": 2,
          "outline-offset": 2,
          "outline-color": (n) => css(`--c-${n.data("group")}`),
          "outline-opacity": 0.9,
        },
      },
      {
        selector: "edge",
        style: {
          width: 1.6,
          "line-color": css("--edge"),
          "target-arrow-color": css("--edge"),
          "target-arrow-shape": "triangle",
          "arrow-scale": 0.9,
          "curve-style": "bezier",
        },
      },
      { selector: "edge[type = 'soft']", style: { "line-style": "dashed" } },
      { selector: "node.known", style: { opacity: 0.38 } },
      { selector: "node.match", style: { "border-width": 3, "border-color": css("--highlight") } },
      { selector: "node:selected", style: { "border-width": 4, "border-color": css("--text") } },
      { selector: ".faded", style: { opacity: 0.15 } },
      { selector: "edge.in-plan", style: { "line-color": css("--highlight"), "target-arrow-color": css("--highlight"), width: 2.6 } },
      { selector: "node.plan-target", style: { "border-width": 4, "border-color": css("--highlight") } },
    ];
  }

  const cy = cytoscape({
    container: $("#cy"),
    elements: [
      ...data.nodes.map((n) => ({
        data: { id: n.id, label: n.title, group: groupOf(n), size: n.size ?? 1, notebook: n.kind === "notebook" },
      })),
      ...data.edges.map((e, i) => ({ data: { id: `e${i}`, source: e.source, target: e.target, type: e.type } })),
    ],
    style: buildStyle(),
    layout: { name: "dagre", rankDir: "TB", nodeSep: 40, rankSep: 85, edgeSep: 12 },
    minZoom: 0.2,
    maxZoom: 2.5,
    wheelSensitivity: 0.3,
    selectionType: "single",
    autoungrabify: false,
  });

  // Re-read tokens when the OS theme flips.
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => cy.style(buildStyle()));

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
  }

  /* ---------- details panel ---------- */
  function showDetails(id) {
    const n = idx.byId[id];
    if (!n) return;
    selected = id;
    cy.$(":selected").unselect();
    cy.getElementById(id).select();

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
      cy.elements().removeClass("faded in-plan plan-target");
      cy.nodes().forEach((n) => { if (!inPlan.has(n.id())) n.addClass("faded"); });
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
  $("#clear-plan").addEventListener("click", clearPlan);
  $("#fit").addEventListener("click", () => cy.animate({ fit: { padding: 30 }, duration: 250 }));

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

  /* ---------- init ---------- */
  refreshKnownClasses();
  cy.ready(() => { cy.fit(undefined, 30); readHash(); });
}
