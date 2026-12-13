const QUERY_LIMIT = 200;
const form = document.querySelector("#search-form");
const queryInput = document.querySelector("#query");
const searchButton = form.querySelector('button[type="submit"]');
const queryMessage = document.querySelector("#query-message");
const queryCount = document.querySelector("#query-count");
const results = document.querySelector("#results");
const resultMode = document.querySelector("#result-mode");
const status = document.querySelector("#search-status");
const retryButton = document.querySelector("#retry-search");
const gallery = document.querySelector("#gallery");
const cardTemplate = document.querySelector("#card-template");
const viewer = document.querySelector("#meme-viewer");
const closeButton = document.querySelector("#close-viewer");
const viewerImage = viewer.querySelector(".viewer-image");
const viewerRank = document.querySelector("#viewer-rank");

const modeNames = new Map([...form.querySelectorAll('input[name="mode"]')]
  .map(input => [input.value, input.labels[0].textContent.trim()]));

let lastSearch;
let displayedMode;
let pendingSearch;
let failedSearch;
let opener;
let composing = false;
let startedOnBackdrop = false;

function selectedMode() {
  return form.elements.mode.value;
}

function updateFeedback(requireQuery = false) {
  const length = Array.from(queryInput.value).length;
  const tooLong = length > QUERY_LIMIT;
  const message = tooLong ? "Use 200 characters or fewer." :
    requireQuery && !queryInput.value.trim() ? "Enter a search query." : "";
  queryMessage.textContent = message;
  queryCount.hidden = length < 180;
  if (!queryCount.hidden) {
    queryCount.textContent = length + " / " + QUERY_LIMIT;
  }
  queryInput.setAttribute("aria-invalid", String(Boolean(message)));
  searchButton.disabled = tooLong;
  return !message;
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

function showImage(surface, text, ...sources) {
  const image = document.createElement("img");
  const message = surface.querySelector(".image-message");
  surface.querySelector("img").replaceWith(image);
  image.alt = text;
  message.hidden = true;

  const remaining = [...new Set(sources.filter(Boolean))];
  function loadNext() {
    const source = remaining.shift();
    if (source) {
      image.src = source;
    } else {
      image.hidden = true;
      message.hidden = false;
    }
  }
  image.addEventListener("error", loadNext);
  loadNext();
}

function openViewer(hit, button) {
  opener = button;
  viewerRank.textContent = "#" + hit.rank;
  showImage(viewerImage, hit.text || "Meme image", hit.original_url, hit.thumbnail_url);
  viewer.showModal();
}

function makeCard(hit) {
  const card = cardTemplate.content.firstElementChild.cloneNode(true);
  const preview = card.querySelector(".preview");
  preview.setAttribute("aria-label", "Open meme ranked " + hit.rank);
  if (hit.text) preview.setAttribute("aria-description", hit.text);
  preview.querySelector(".rank").textContent = "#" + hit.rank;
  showImage(preview, "", hit.thumbnail_url);
  preview.addEventListener("click", () => openViewer(hit, preview));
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

queryInput.addEventListener("input", () => updateFeedback());
queryInput.addEventListener("compositionstart", () => { composing = true; });
queryInput.addEventListener("compositionend", () => { composing = false; });

queryInput.addEventListener("paste", event => {
  const text = event.clipboardData.getData("text/plain");
  if (!/[\r\n]/.test(text)) return;
  event.preventDefault();
  queryInput.setRangeText(
    text.replace(/\r\n?|\n/g, " "),
    queryInput.selectionStart, queryInput.selectionEnd, "end",
  );
  if (queryInput.selectionEnd === queryInput.value.length) {
    queryInput.scrollLeft = queryInput.scrollWidth;
  }
  updateFeedback();
});

// Leaving a native text input can reset its horizontal viewport in some browsers.
queryInput.addEventListener("blur", () => {
  const left = queryInput.scrollLeft;
  requestAnimationFrame(() => {
    if (document.activeElement !== queryInput) queryInput.scrollLeft = left;
  });
});

form.addEventListener("submit", event => {
  event.preventDefault();
  if (composing) return;
  if (!updateFeedback(true)) {
    queryInput.focus();
    return;
  }
  runSearch({ query: queryInput.value.trim(), mode: selectedMode() });
});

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

function isBackdrop(event) {
  if (event.target !== viewer) return false;
  const bounds = viewer.getBoundingClientRect();
  return event.clientX < bounds.left || event.clientX >= bounds.right ||
    event.clientY < bounds.top || event.clientY >= bounds.bottom;
}

viewer.addEventListener("pointerdown", event => { startedOnBackdrop = isBackdrop(event); });
viewer.addEventListener("click", event => {
  if (startedOnBackdrop && isBackdrop(event)) viewer.close();
  startedOnBackdrop = false;
});
closeButton.addEventListener("click", () => viewer.close());
viewer.addEventListener("close", () => {
  if (opener?.isConnected) opener.focus({ preventScroll: true });
  else queryInput.focus({ preventScroll: true });
  opener = undefined;
});
