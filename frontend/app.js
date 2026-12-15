/* Papertrail frontend. The same server serves these pages and the API. */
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

/* ---------- search page ---------- */
const form = document.getElementById("search-form");
if (form) {
  const q = document.getElementById("q"), list = document.getElementById("suggestions"), status = document.getElementById("status"),
        out = document.getElementById("results"), pager = document.getElementById("pager"), info = document.getElementById("page-info");
  let page = 1, items = [], active = -1, timer, ctl, searchRequest;
  const modes = document.querySelectorAll('input[name="mode"]');
  const help = document.getElementById("search-help"), keywordHelp = help.textContent;
  const mode = () => document.querySelector('input[name="mode"]:checked').value;
  function updateHelp() {
    help.textContent = mode() === "semantic"
      ? "Find up to 100 related papers by meaning, even when the wording differs."
      : keywordHelp;
  }
  for (const option of modes) option.addEventListener("change", () => {
    updateHelp();
    if (q.value.trim()) run(1);
    else {
      searchRequest?.abort();
      out.innerHTML = ""; status.textContent = ""; pager.hidden = true;
      history.replaceState(null, "", "?mode=" + mode());
    }
  });

  async function run(newPage = 1) {
    const query = q.value.trim(); if (!query) return;
    searchRequest?.abort();
    searchRequest = new AbortController();
    page = newPage; hideSuggestions();
    history.replaceState(null, "", "?"+new URLSearchParams({q: query, page, mode: mode()}));
    status.textContent = "Searching…"; out.innerHTML = ""; pager.hidden = true;
    try {
      const data = await api.search(query, page, mode(), searchRequest.signal);
      if (data.unavailable) { status.textContent = data.unavailable; return; }
      const pages = Math.max(1, Math.ceil(data.total / data.page_size)), ts = terms(query);
      status.textContent = data.total ? `${data.total} results (${data.time_ms} ms)` : "";
      out.innerHTML = data.results.length ? data.results.map(d => `
        <li class="result"><h2>${mark(d.title, ts)}</h2>
          <div class="meta"><span>${esc(d.authors.join(", "))}</span><span>${esc(d.date || "")}</span>
          ${d.similarity == null ? "" : `<span class="chip">Cosine ${d.similarity.toFixed(3)}</span>`}
          ${d.categories.map(c => `<span class="chip">${esc(c)}</span>`).join("")}</div>
          <p>${mark(d.abstract.length > 240 ? d.abstract.slice(0, 240) + "…" : d.abstract, ts)}</p></li>`).join("")
        : `<li class="empty">No papers match "${esc(query)}". Check the spelling or try fewer words.</li>`;
      pager.hidden = pages < 2; info.textContent = `Page ${page} of ${pages}`;
      document.getElementById("prev").disabled = page <= 1; document.getElementById("next").disabled = page >= pages;
    } catch (error) {
      if (error.name !== "AbortError") status.textContent = "Search is unavailable. Try again.";
    }
  }

  function hideSuggestions() {
    clearTimeout(timer);
    ctl?.abort();
    list.hidden = true;
    q.setAttribute("aria-expanded", "false");
    q.removeAttribute("aria-activedescendant");
    active = -1;
  }
  function showSuggestions() {
    list.innerHTML = items.map((s, i) => `<li role="option" id="s${i}" aria-selected="false">${esc(s)}</li>`).join("");
    list.hidden = !items.length; q.setAttribute("aria-expanded", String(items.length > 0));
  }
  function setActive(i) {
    [...list.children].forEach((li, n) => li.setAttribute("aria-selected", String(n === i)));
    active = i; i >= 0 ? q.setAttribute("aria-activedescendant", "s" + i) : q.removeAttribute("aria-activedescendant");
  }
  function pick(s) {  // replace the last word being typed with the suggestion
    q.value = q.value.replace(/\S*$/, "") + s + " "; hideSuggestions(); q.focus();
  }

  q.addEventListener("input", () => {
    hideSuggestions();
    const prefix = (q.value.match(/\S+$/) || [""])[0];
    if (!prefix) return;
    timer = setTimeout(async () => {
      ctl = new AbortController();
      try { items = (await api.autocomplete(prefix, ctl.signal)).suggestions.slice(0, 5); showSuggestions(); } catch (e) { /* aborted or offline */ }
    }, 20);
  });
  q.addEventListener("keydown", e => {
    if (list.hidden) return;
    if (e.key === "ArrowDown") { e.preventDefault(); setActive((active + 1) % items.length); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((active - 1 + items.length) % items.length); }
    else if (e.key === "Enter" && active >= 0) { e.preventDefault(); pick(items[active]); }
    else if (e.key === "Escape") hideSuggestions();
  });
  list.addEventListener("mousedown", e => { const li = e.target.closest("li"); if (li) { e.preventDefault(); pick(items[+li.id.slice(1)]); } });
  document.addEventListener("click", e => { if (!e.target.closest(".combo")) hideSuggestions(); });
  form.addEventListener("submit", e => { e.preventDefault(); run(1); });
  document.getElementById("prev").onclick = () => { run(page - 1); window.scrollTo(0, 0); };
  document.getElementById("next").onclick = () => { run(page + 1); window.scrollTo(0, 0); };

  const p = new URLSearchParams(location.search);
  for (const option of modes) option.checked = option.value === (p.get("mode") === "semantic" ? "semantic" : "keyword");
  updateHelp();
  if (p.get("q")) {
    q.value = p.get("q");
    run(Math.max(1, parseInt(p.get("page"), 10) || 1));
  }
}

/* ---------- add page ---------- */
const tabs = [...document.querySelectorAll('[role="tab"]')];
if (tabs.length) {
  const msg = document.getElementById("msg");
  const show = t => tabs.forEach(b => {
    const on = b === t; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1;
    document.getElementById(b.getAttribute("aria-controls")).hidden = !on;
  });
  tabs.forEach((b, i) => {
    b.onclick = () => show(b);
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
