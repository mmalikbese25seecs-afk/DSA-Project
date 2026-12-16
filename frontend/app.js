/* ScholarSearch frontend. The same server serves these pages and the API. */
const terms = s => (s.toLowerCase().match(/[a-z0-9]+/g) || []);

/* ---------- API layer ---------- */
const api = {
  async search(q, page, mode, signal) {
    const params = new URLSearchParams({ q, page, mode });
    const response = await fetch(`/search?${params}`, { signal });
    if (response.status === 503) return { unavailable: (await response.json()).detail };
    if (!response.ok) throw new Error("Search failed.");
    return response.json();
  },
  async paper(docId) {
    const response = await fetch(`/papers/${docId}`);
    if (!response.ok) throw new Error("Paper details unavailable.");
    return response.json();
  },
  async autocomplete(prefix, signal) {
    const params = new URLSearchParams({ prefix });
    const response = await fetch(`/autocomplete?${params}`, { signal });
    if (!response.ok) throw new Error("Autocomplete failed.");
    return response.json();
  },
  async add(kind, payload) {
    const options = kind === "manual"
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }
      : { method: "POST", body: payload };
    const response = await fetch(`/add/${kind}`, options);
    if (!response.ok) {
      const error = await response.json().catch(() => null);
      const detail = error?.detail;
      throw new Error(typeof detail === "string" ? detail : "Upload failed.");
    }
    return response.json();
  }
};

const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const mark = (text, ts) => { const h = esc(text); return ts.length ? h.replace(new RegExp("(" + ts.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi"), "<mark>$1</mark>") : h; };


const icon = name => `<svg class="icon" aria-hidden="true"><use href="icons.svg#${name}"/></svg>`;

// Keep math rendering independent of search and navigation if the CDN is slow.
function renderMath(element) {
  const math = window.MathJax;
  if (math?.typesetPromise) {
    math.typesetPromise([element]).catch(() => {}); // Plain TeX remains readable offline.
  } else {
    document.getElementById("mathjax")?.addEventListener("load", () => {
      window.MathJax?.startup?.promise?.then(() => renderMath(element));
    }, { once: true });
  }
}

const savedKey = "scholarsearch.saved.v1";
function readSaved() {
  try {
    const items = JSON.parse(localStorage.getItem(savedKey) || "[]");
    return Array.isArray(items) ? items : [];
  } catch {
    return [];
  }
}

let saved = readSaved();
const savedList = document.getElementById("saved-papers");

function setupSave(button, paper) {
  const on = saved.some(item => item.id === paper.id);
  button.hidden = false;
  button.setAttribute("aria-pressed", String(on));
  button.setAttribute("aria-label", (on ? "Remove from saved papers: " : "Save paper: ") + paper.title);
  button.title = on ? "Remove from saved" : "Save paper";
  button.innerHTML = icon("bookmark") + (button.id ? (on ? "Saved" : "Save paper") : "");
  button.onclick = () => {
    const entries = readSaved().filter(item => item.id !== paper.id);
    if (!on) {
      const {id, doc_id, title, authors, year, categories, abstract} = paper;
      entries.unshift({id, doc_id, title, authors, year, categories, abstract: abstract.slice(0, 300)});
    }
    try {
      localStorage.setItem(savedKey, JSON.stringify(entries));
    } catch {
      document.getElementById("notice").textContent = "Storage unavailable. Enable browser storage to save papers.";
      button.title = "Storage unavailable";
      return;
    }
    saved = entries;
    document.getElementById("notice").textContent = on ? "Paper removed" : "Paper saved";
    if (savedList) showSaved();
    else setupSave(button, paper);
  };
}

function renderPapers(list, papers, highlights = []) {
  window.MathJax?.typesetClear?.([list]);
  list.innerHTML = papers.map(paper => {
    const names = Array.isArray(paper.authors) ? paper.authors : paper.authors.split(", ");
    const authors = names.slice(0, 3).join(", ") || "Authors unavailable";
    const more = names.length > 3 ? ` +${names.length - 3} more` : "";
    return `
      <li class="result">
        <a href="paper.html?doc=${Number(paper.doc_id)}" aria-labelledby="title-${Number(paper.doc_id)}">
          <div class="meta">
            ${paper.year ? `<span>${esc(paper.year)}</span>` : ""}
            ${paper.categories.slice(0, 4).map(c => `<span class="chip">${esc(c)}</span>`).join("")}
            ${paper.similarity == null ? "" : `<span class="chip">Cosine ${paper.similarity.toFixed(3)}</span>`}
          </div>
          <h2 id="title-${Number(paper.doc_id)}">${mark(paper.title || "Untitled", highlights)}</h2>
          <div class="byline">${esc(authors)}${more}</div>
          <p>${esc(paper.abstract)}</p>
          <span class="view">View paper ${icon("forward")}</span>
        </a>
        <button class="bookmark"></button>
      </li>`;
  }).join("");
  list.querySelectorAll(".bookmark").forEach((button, i) => setupSave(button, papers[i]));
  renderMath(list);
}

function showSaved() {
  if (saved.length) renderPapers(savedList, saved);
  else savedList.innerHTML = `<li class="empty">${icon("bookmark")}<h2>No saved papers yet</h2>
    <p>Select the bookmark beside a paper to save it here.</p>
    <a class="primary" href="index.html">Find papers ${icon("forward")}</a></li>`;
}
if (savedList) showSaved();

window.addEventListener("pageshow", event => {
  if (event.persisted && JSON.stringify(readSaved()) !== JSON.stringify(saved)) location.reload();
});

/* ---------- search page ---------- */
const form = document.getElementById("search-form");
if (form) {
  const q = document.getElementById("q");
  const list = document.getElementById("suggestions");
  const clear = document.getElementById("clear");
  const status = document.getElementById("status");
  const out = document.getElementById("results");
  const overview = document.getElementById("overview");
  const body = document.getElementById("overview-body");
  const fold = document.getElementById("fold");
  fold.onclick = () => {
    body.hidden = !body.hidden;
    fold.setAttribute("aria-expanded", String(!body.hidden));
    fold.setAttribute("aria-label", (body.hidden ? "Expand" : "Collapse") + " research overview");
  };

  async function showOverview(query, results, signal) {
    if (signal.aborted) return;
    const params = new URLSearchParams({ q: query });
    for (const paper of results.slice(0, 6)) params.append("ids", paper.doc_id);
    try {
      const response = await fetch("/overview?" + params, { signal, priority: "low" });
      if (!response.ok) return;
      const rows = await response.json();
      if (signal.aborted || rows.length < 2) return;
      const excerpts = [], sources = [];
      rows.forEach(({ doc_id, sentence }, i) => {
        const paper = results.find(p => p.doc_id === doc_id);
        const url = "paper.html?doc=" + Number(doc_id);
        const title = esc(paper.title);
        excerpts.push(`<p>${esc(sentence)} <a class="cite" href="${url}" title="${title}" aria-label="Source ${i+1}: ${title}">${i+1}</a></p>`);
        sources.push(`<a class="source" href="${url}"><span>${i+1}</span>${title}${icon("forward")}</a>`);
      });
      body.innerHTML = excerpts.join("") + `<details><summary>View ${rows.length} sources</summary>${sources.join("")}</details>`;
      overview.hidden = false;
    } catch {
      // Optional excerpts must never replace or interrupt the search results.
    }
  }
  const pager = document.getElementById("pager");
  const info = document.getElementById("page-info");
  const help = document.getElementById("search-help");
  const keywordHelp = help.textContent;
  const modes = form.querySelectorAll('input[name="mode"]');
  const mode = () => form.elements.mode.value;
  const compact = matchMedia("(max-width: 600px)");
  let page = 1, items = [], active = -1, suggestionsRequest, searchRequest;

  function updateHelp() {
    const semantic = mode() === "semantic";
    help.textContent = semantic ? "Find up to 100 papers with similar meanings." : keywordHelp;
    if (compact.matches) q.placeholder = semantic ? "Describe a topic…" : "Search papers…";
    else q.placeholder = semantic ? "Describe a topic or research question…" : "Search by title, keyword, or author…";
  }
  compact.addEventListener("change", updateHelp);

  function hideSuggestions() {
    suggestionsRequest?.abort();
    list.hidden = true;
    q.setAttribute("aria-expanded", "false");
    q.removeAttribute("aria-activedescendant");
    active = -1;
  }

  function resetResults() {
    overview.hidden = true;
    searchRequest?.abort();
    window.MathJax?.typesetClear?.([out]);
    out.replaceChildren();
    status.textContent = "";
    pager.hidden = true;
    document.body.classList.remove("showing-results");
    document.title = "ScholarSearch | Computer science papers";
    history.replaceState(null, "", "?mode=" + mode());
  }

  async function run(newPage = 1, scrollY = 0) {
    const query = q.value.trim();
    hideSuggestions();
    clear.hidden = !query;
    if (!query) {
      resetResults();
      q.focus();
      return;
    }
    searchRequest?.abort();
    const request = searchRequest = new AbortController();
    page = newPage;
    document.body.classList.add("showing-results");
    document.title = query + " | ScholarSearch";
    history.replaceState(null, "", "?" + new URLSearchParams({q: query, page, mode: mode()}));
    status.textContent = "Searching…";
    overview.hidden = true;
    window.MathJax?.typesetClear?.([out]);
    out.replaceChildren();
    pager.hidden = true;
    try {
      const data = await api.search(query, page, mode(), request.signal);
      if (request.signal.aborted) return;
      if (data.unavailable) {
        status.textContent = data.unavailable;
        return;
      }
      const pages = Math.max(1, Math.ceil(data.total / data.page_size));
      const count = data.total.toLocaleString();
      status.textContent = `${count} ${data.total === 1 ? "paper" : "papers"} · ${data.time_ms} ms`;
      if (data.results.length) {
        renderPapers(out, data.results, terms(query));
        if (page === 1 && data.results.length > 1 && !/^author:/i.test(query)) {
          requestAnimationFrame(() => requestAnimationFrame(() =>
            showOverview(query, data.results, request.signal)));
        }
      } else {
        out.innerHTML = `<li class="empty">${icon("search")}<h2>No papers found</h2>
          <p>Try fewer words, check the spelling, or switch search mode.</p></li>`;
      }
      pager.hidden = pages < 2;
      info.textContent = `Page ${page} of ${pages.toLocaleString()}`;
      document.getElementById("prev").disabled = page <= 1;
      document.getElementById("next").disabled = page >= pages;
      window.scrollTo(0, scrollY);
    } catch (error) {
      if (!request.signal.aborted) status.textContent = "Search is unavailable. Try again.";
    }
  }

  function setActive(i) {
    [...list.children].forEach((li, n) => li.setAttribute("aria-selected", String(n === i)));
    active = i;
    q.setAttribute("aria-activedescendant", "s" + i);
  }

  function pick(index) {
    q.value = items[index];
    form.requestSubmit();
  }

  q.addEventListener("input", async () => {
    hideSuggestions();
    clear.hidden = !q.value;
    if (!q.value) resetResults();
    const prefix = q.value.match(/[a-z0-9]+$/i)?.[0];
    if (!prefix || /^author:/i.test(q.value.trimStart())) return;
    const prior = q.value.slice(0, -prefix.length);
    const request = suggestionsRequest = new AbortController();
    try {
      const data = await api.autocomplete(prefix, request.signal);
      if (request.signal.aborted) return;
      items = data.suggestions.slice(0, 5).map(s => prior + s).filter(s => s.length <= q.maxLength);
      list.innerHTML = items.map((s, i) => `<li role="option" id="s${i}" data-index="${i}" aria-selected="false">
        ${icon("search")}<span>${esc(s)}</span>${icon("enter")}</li>`).join("");
      list.hidden = !items.length;
      q.setAttribute("aria-expanded", String(items.length > 0));
    } catch {
      // Typing and submission remain available if suggestions are offline.
    }
  });
  q.addEventListener("keydown", event => {
    if (event.isComposing || list.hidden) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const next = event.key === "ArrowDown" ? active + 1 : (active < 0 ? -1 : active - 1);
      setActive((next + items.length) % items.length);
    } else if (event.key === "Enter" && active >= 0) {
      event.preventDefault();
      pick(active);
    } else if (event.key === "Escape") {
      event.preventDefault();
      hideSuggestions();
    } else if (event.key === "Tab") hideSuggestions();
  });
  list.addEventListener("mousedown", event => event.preventDefault());
  list.addEventListener("click", event => {
    const option = event.target.closest('[role="option"]');
    if (option && !list.hidden) pick(Number(option.dataset.index));
  });
  document.addEventListener("pointerdown", event => {
    if (!event.target.closest(".combo")) hideSuggestions();
  });
  form.addEventListener("submit", event => {
    event.preventDefault();
    run();
  });
  clear.onclick = () => {
    q.value = "";
    hideSuggestions();
    clear.hidden = true;
    resetResults();
    q.focus();
  };
  for (const option of modes) option.addEventListener("change", () => {
    hideSuggestions();
    updateHelp();
    if (q.value.trim()) run();
    else resetResults();
  });
  document.querySelectorAll(".examples button").forEach(button => {
    button.onclick = () => {
      q.value = button.textContent;
      form.requestSubmit();
    };
  });
  document.getElementById("tips").onclick = () => document.getElementById("guide").showModal();
  document.getElementById("prev").onclick = () => run(page - 1);
  document.getElementById("next").onclick = () => run(page + 1);
  out.addEventListener("click", event => {
    if (event.target.closest("a")) history.replaceState({ scrollY: window.scrollY }, "");
  });
  const params = new URLSearchParams(location.search);
  form.elements.mode.value = params.get("mode") === "semantic" ? "semantic" : "keyword";
  updateHelp();
  if (params.get("q")) {
    q.value = params.get("q");
    run(Math.max(1, parseInt(params.get("page"), 10) || 1), history.state?.scrollY);
  }
}

/* ---------- paper page ---------- */
const article = document.getElementById("paper");
if (article) {
  const back = document.getElementById("back");
  const from = document.referrer && new URL(document.referrer);
  if (from && from.origin === location.origin && ["/", "/index.html"].includes(from.pathname) && from.searchParams.has("q")) {
    back.href = from.href;
    back.textContent = "← Back to results";
    if (history.length > 1) back.onclick = e => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      history.back();
    };
  }

  async function showPaper() {
    const docId = new URLSearchParams(location.search).get("doc");
    if (!/^[1-9]\d*$/.test(docId)) { article.textContent = "Paper not found."; return; }
    try {
      const paper = await api.paper(docId);
      const title = paper.title || "Untitled";
      document.title = title + " | ScholarSearch";
      article.innerHTML = `
        <div class="categories"><span class="sr">Categories</span>
          ${paper.categories.map(c => `<span class="chip">${esc(c)}</span>`).join("") || "No categories provided"}</div>
        <h1>${esc(title)}</h1>
        <p class="authors"><span class="sr">Authors</span>${esc(paper.authors || "Authors not provided")}</p>
        <dl>
          <div><dt>Paper ID</dt><dd>${esc(paper.id)}</dd></div>
          <div><dt>Year</dt><dd>${esc(paper.year ?? "—")}</dd></div>
          <div><dt>Last updated</dt><dd>${esc(paper.update_date || "—")}</dd></div>
          <div><dt>Versions</dt><dd>${esc(paper.n_versions ?? "—")}</dd></div>
        </dl>
        <h2>Abstract</h2>
        <p class="abstract">${esc(paper.abstract)}</p>`;
      setupSave(document.getElementById("save-paper"), paper);
      renderMath(article);
    } catch (error) {
      article.textContent = "Could not load this paper. Check the link or try again.";
    }
  }
  showPaper();
}

/* ---------- add page ---------- */
const tabs = [...document.querySelectorAll('[role="tab"]')];
if (tabs.length) {
  const msg = document.getElementById("msg");
  document.querySelectorAll(".file-picker input").forEach(input => {
    const label = input.parentElement.querySelector("strong");
    const initial = label.textContent;
    input.addEventListener("change", () => { label.textContent = input.files[0]?.name || initial; });
    input.form.addEventListener("reset", () => { label.textContent = initial; });
  });
  const show = t => tabs.forEach(b => {
    const on = b === t; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1;
    document.getElementById(b.getAttribute("aria-controls")).hidden = !on;
  });
  tabs.forEach((b, i) => {
    b.onclick = () => { msg.hidden = true; show(b); };
    b.onkeydown = e => { const n = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (n) { const t = tabs[(i + n + tabs.length) % tabs.length]; show(t); t.focus(); } };
  });
  document.querySelectorAll("form[data-kind]").forEach(f => f.addEventListener("submit", async e => {
    e.preventDefault(); const kind = f.dataset.kind, btn = f.querySelector("button"); btn.disabled = true;
    msg.hidden = false; msg.className = "msg"; msg.textContent = "Adding…";
    try {
      let payload;
      if (kind === "manual") {
        const d = Object.fromEntries(new FormData(f));
        payload = { title: d.title.trim(), abstract: d.abstract.trim(), authors: d.authors.split(",").map(s => s.trim()).filter(Boolean), categories: d.categories.split(",").map(s => s.trim()).filter(Boolean) };
      } else payload = new FormData(f);
      const r = await api.add(kind, payload);
      msg.className = "msg ok";
      msg.textContent = r.added === 1
        ? `Paper ${r.doc_id} is now searchable.`
        : `${r.added} papers are now searchable.`;
      f.reset();
    } catch (err) { msg.className = "msg err"; msg.textContent = "Could not add the paper: " + err.message; }
    btn.disabled = false;
  }));
}
