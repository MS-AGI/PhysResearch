document.addEventListener("DOMContentLoaded", function () {
  const searchInner = document.querySelector(".md-search__inner");
  const searchInput = document.querySelector(".md-search__input");
  const searchOutput = document.querySelector(".md-search__output");
  if (!searchInner || !searchInput || !searchOutput) return;

  let mode = "all"; // "all" | "api" | "docs"

  // Create filter bar inside the search dropdown
  const bar = document.createElement("div");
  bar.style.cssText =
    "display:flex;gap:6px;padding:6px 12px;border-bottom:1px solid var(--md-default-fg-color--lightest);background:var(--md-default-bg-color);font-size:0.72rem;";

  const buttons = [
    { id: "all", label: "All" },
    { id: "api", label: "API Reference" },
    { id: "docs", label: "Theory & Guides" },
  ];

  function applyFilter() {
    const items = searchOutput.querySelectorAll(".md-search-result__item");
    items.forEach((item) => {
      const link = item.querySelector("a");
      if (!link) return;
      const isApi = link.getAttribute("href").includes("api/");
      if (mode === "all") item.style.display = "";
      else if (mode === "api") item.style.display = isApi ? "" : "none";
      else item.style.display = !isApi ? "" : "none";
    });
  }

  buttons.forEach(({ id, label }) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = label;
    btn.dataset.mode = id;
    btn.style.cssText =
      "padding:2px 8px;border-radius:4px;cursor:pointer;border:1px solid var(--md-primary-fg-color);font-weight:600;";
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      mode = id;
      updateButtons();
      applyFilter();
      searchInput.focus();
    });
    bar.appendChild(btn);
  });

  function updateButtons() {
    bar.querySelectorAll("button").forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.style.background = active ? "var(--md-primary-fg-color)" : "transparent";
      btn.style.color = active ? "var(--md-primary-bg-color)" : "var(--md-primary-fg-color)";
    });
  }

  searchOutput.insertBefore(bar, searchOutput.firstChild);
  updateButtons();

  // Re-apply filter whenever Material updates search results
  const observer = new MutationObserver(applyFilter);
  observer.observe(searchOutput, { childList: true, subtree: true });
});
