import { bindImageViewer, bindQueryForm, showImage } from "/web-common.js";

const form = document.querySelector("#analysis-form");
const queryInput = document.querySelector("#query");
const section = document.querySelector(".results");
const status = document.querySelector("#analysis-status");
const retry = document.querySelector("#retry-analysis");
const table = document.querySelector("#candidate-table");
const tableBody = table.querySelector("tbody");
const rowTemplate = document.querySelector("#candidate-template");
const thumbnailTemplate = document.querySelector("#thumbnail-template");
const viewer = document.querySelector("#meme-viewer");
const displayImage = bindImageViewer(viewer, queryInput);

const stages = {
  bm25: "BM25",
  dense_ivf: "MiniLM + IVF",
  clip_image: "CLIP retrieval",
  fused: "RRF",
  reranked: "Cross-encoder rerank",
  clip_reranked: "CLIP rerank",
  final_rrf: "Final RRF",
};
let activeRequest;
let lastQuery;
let rankLimits;

function showRanks(container, meme) {
  for (const tile of container.querySelectorAll("[data-stage]")) {
    const stage = tile.dataset.stage;
    const rank = meme.ranks?.[stage];
    const label = stages[stage];
    tile.textContent = rank == null ? "" : "#" + rank;
    const rerank = stage === "reranked" || stage === "clip_reranked";
    const description = rank == null
      ? label + ": " + (rerank ? "outside the reranking top " + rankLimits.rerank : "no rank")
      : label + " rank " + rank;
    tile.setAttribute("role", "img");
    tile.setAttribute("aria-label", description);
    tile.title = description;
  }
}

function makeThumbnail(meme) {
  const button = thumbnailTemplate.content.firstElementChild.cloneNode(true);
  button.setAttribute("aria-label", "Open meme " + meme.meme_id);
  if (meme.text) button.setAttribute("aria-description", meme.text);
  showImage(button, "", [meme.thumbnail_url], { lazy: true });
  button.addEventListener("click", () => {
    viewer.setAttribute("aria-label", "Meme preview for " + meme.meme_id);
    showRanks(viewer, meme);
    displayImage(meme, button);
  });
  return button;
}

function makeRow(meme) {
  const row = rowTemplate.content.firstElementChild.cloneNode(true);
  const button = makeThumbnail(meme);
  row.querySelector(".candidate-meme").append(button);
  showRanks(row, meme);
  return row;
}

async function analyze(query) {
  activeRequest?.abort();
  const request = new AbortController();
  activeRequest = request;
  lastQuery = query;
  tableBody.replaceChildren();
  section.hidden = false;
  section.setAttribute("aria-busy", "true");
  table.hidden = true;
  retry.hidden = true;
  status.textContent = "Analyzing…";

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
      signal: request.signal,
    });
    if (!response.ok) throw new Error("Analysis failed");
    const data = await response.json();
    if (activeRequest !== request) return;
    rankLimits = data.limits;
    const count = data.candidates.length;
    tableBody.replaceChildren(...data.candidates.map(makeRow));
    table.hidden = !count;
    status.textContent = count ? count + (count === 1 ? " candidate" : " candidates") : "No candidates found";
  } catch {
    if (activeRequest !== request) return;
    status.textContent = "Analysis failed";
    retry.hidden = false;
  } finally {
    if (activeRequest === request) section.setAttribute("aria-busy", "false");
  }
}

bindQueryForm(form, analyze);
retry.addEventListener("click", () => {
  queryInput.focus({ preventScroll: true });
  analyze(lastQuery);
});
