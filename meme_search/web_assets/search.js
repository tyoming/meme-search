import { bindImageViewer, bindQueryForm, showImage } from "/web-common.js";
const form = document.querySelector("#search-form");
const queryInput = document.querySelector("#query");
const searchButton = form.querySelector('button[type="submit"]');
const results = document.querySelector("#results");
const resultMode = document.querySelector("#result-mode");
const status = document.querySelector("#search-status");
const retryButton = document.querySelector("#retry-search");
const gallery = document.querySelector("#gallery");
const cardTemplate = document.querySelector("#card-template");
const viewer = document.querySelector("#meme-viewer");
const viewerRank = document.querySelector("#viewer-rank");
const displayImage = bindImageViewer(viewer, queryInput);

const modeNames = new Map([...form.querySelectorAll('input[name="mode"]')]
  .map(input => [input.value, input.labels[0].textContent.trim()]));

let lastSearch;
let displayedMode;
let pendingSearch;
let failedSearch;

function selectedMode() {
  return form.elements.mode.value;
}

function updateResultMode() {
  const differentMode = displayedMode && displayedMode !== selectedMode();
  resultMode.hidden = !differentMode;
  resultMode.textContent = differentMode ? "Results from " + modeNames.get(displayedMode) : "";
}

function showState(state, message) {
  status.dataset.state = state;
  status.textContent = message;
  retryButton.hidden = state !== "error";
  gallery.setAttribute("aria-busy", String(state === "loading"));
}

function makeCard(hit) {
  const card = cardTemplate.content.firstElementChild.cloneNode(true);
  const preview = card.querySelector(".preview");
  preview.setAttribute("aria-label", "Open meme ranked " + hit.rank);
  if (hit.text) preview.setAttribute("aria-description", hit.text);
  preview.querySelector(".rank").textContent = "#" + hit.rank;
  showImage(preview, "", [hit.thumbnail_url]);
  preview.addEventListener("click", () => {
    viewerRank.textContent = "#" + hit.rank;
    displayImage(hit, preview);
  });
  return card;
}

async function runSearch(search) {
  pendingSearch?.abort();
  const request = new AbortController();
  pendingSearch = request;
  lastSearch = search;
  failedSearch = undefined;
  results.hidden = false;
  displayedMode = undefined;
  updateResultMode();
  showState("loading", "Searching with " + modeNames.get(search.mode) + "…");
  gallery.replaceChildren(...Array.from({ length: 3 }, () => {
    const placeholder = document.createElement("div");
    placeholder.className = "card skeleton";
    placeholder.setAttribute("aria-hidden", "true");
    return placeholder;
  }));

  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(search),
      signal: request.signal,
    });
    const data = await response.json();
    if (pendingSearch !== request) return;
    if (!response.ok) {
      throw new Error(data.error);
    }

    displayedMode = search.mode;
    updateResultMode();
    const hits = data.results;
    gallery.replaceChildren(...hits.map(makeCard));
    if (hits.length) {
      showState("success", "Showing " + hits.length + (hits.length === 1 ? " meme" : " memes"));
    } else {
      showState("empty", "No memes found. Try another quote or description.");
    }
  } catch (error) {
    if (pendingSearch !== request) return;
    failedSearch = search;
    gallery.replaceChildren();
    showState("error", error.message === "mode_unavailable" ?
      modeNames.get(search.mode) + " is currently unavailable." :
      "Search failed. Please try again.");
  } finally {
    if (pendingSearch === request) pendingSearch = undefined;
  }
}

const updateFeedback = bindQueryForm(form, query => runSearch({ query, mode: selectedMode() }));

form.addEventListener("change", event => {
  if (event.target.name !== "mode") return;
  updateResultMode();
  const query = queryInput.value.trim();
  if (lastSearch && query === lastSearch.query && updateFeedback(true)) {
    runSearch({ query, mode: selectedMode() });
  }
});

retryButton.addEventListener("click", () => {
  if (!failedSearch) return;
  // The retry control is hidden during the request, so move focus to its stable action.
  searchButton.focus();
  if (document.activeElement !== searchButton) queryInput.focus();
  runSearch(failedSearch);
});
