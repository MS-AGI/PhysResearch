document.addEventListener("DOMContentLoaded", function () {
  const sourceContainer = document.querySelector(".md-header__source");
  if (!sourceContainer) return;

  const doiLink = document.createElement("a");
  doiLink.href = "https://doi.org";
  doiLink.title = "Cite PhysResearch (DOI)";
  doiLink.target = "_blank";
  doiLink.rel = "noopener";
  doiLink.style.cssText =
    "display: inline-flex; align-items: center; gap: 5px; color: inherit; text-decoration: none; font-size: 0.66rem; opacity: 0.9; line-height: 1.15; padding-left: 0.4rem;";

  doiLink.innerHTML = `
    <span style="display: inline-flex; align-items: center; width: 0.85rem; height: 0.85rem; flex-shrink: 0;">
      <svg viewBox="0 0 24 24" fill="currentColor" style="width: 100%; height: 100%;"><path d="M12 0C5.373 0 0 5.373 0 12s5.373 12 12 12 12-5.373 12-12S18.627 0 12 0zm-2.4 7.2h1.92v9.6H9.6v-.96c-.48.64-1.2 1.12-2.16 1.12-1.92 0-3.36-1.52-3.36-3.68 0-2.16 1.44-3.68 3.36-3.68.96 0 1.68.48 2.16 1.12V7.2zm5.76 2.4c2.16 0 3.84 1.52 3.84 3.68 0 2.16-1.68 3.68-3.84 3.68-2.16 0-3.84-1.52-3.84-3.68 0-2.16 1.68-3.68 3.84-3.68zm-7.68 1.68c-1.04 0-1.76.8-1.76 2s.72 2 1.76 2 1.76-.8 1.76-2-.72-2-1.76-2zm7.68 0c-1.12 0-1.92.8-1.92 2s.8 2 1.92 2 1.92-.8 1.92-2-.8-2-1.92-2z"/></svg>
    </span>
    <span style="white-space: nowrap;">10.5281/zenodo.17214724</span>
  `;

  sourceContainer.appendChild(doiLink);

  const headerInner = document.querySelector(".md-header__inner");
  const repoLink = sourceContainer.querySelector("a.md-source");

  function syncLayout() {
    if (window.innerWidth >= 1220) {
      if (headerInner) headerInner.style.minHeight = "3.2rem";
      sourceContainer.style.cssText =
        "display: flex; flex-direction: column; justify-content: center; gap: 2px; line-height: 1.1; padding: 4px 0;";
      if (repoLink) repoLink.style.cssText = "height: auto; padding: 1px 0; line-height: 1.15;";
      doiLink.style.paddingLeft = "0.4rem";
    } else {
      if (headerInner) headerInner.style.minHeight = "";
      sourceContainer.style.cssText = "";
      if (repoLink) repoLink.style.cssText = "";
    }
  }

  syncLayout();
  window.addEventListener("resize", syncLayout);
});
