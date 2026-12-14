const QUERY_LIMIT = 200;

export function bindQueryForm(form, submitQuery) {
  const input = form.querySelector("#query");
  const submit = form.querySelector('button[type="submit"]');
  const feedback = form.querySelector("#query-message");
  const counter = form.querySelector("#query-count");
  let composing = false;

  function updateFeedback(requireQuery = false) {
    const length = Array.from(input.value).length;
    const tooLong = length > QUERY_LIMIT;
    const message = tooLong ? "Use 200 characters or fewer." :
      requireQuery && !input.value.trim() ? "Enter a search query." : "";
    feedback.textContent = message;
    counter.hidden = length < 180;
    if (!counter.hidden) counter.textContent = length + " / " + QUERY_LIMIT;
    input.setAttribute("aria-invalid", String(Boolean(message)));
    submit.disabled = tooLong;
    return !message;
  }

  input.addEventListener("input", () => updateFeedback());
  input.addEventListener("compositionstart", () => { composing = true; });
  input.addEventListener("compositionend", () => { composing = false; });
  input.addEventListener("paste", event => {
    const text = event.clipboardData.getData("text/plain");
    if (!/[\r\n]/.test(text)) return;
    event.preventDefault();
    input.setRangeText(text.replace(/\r\n?|\n/g, " "), input.selectionStart, input.selectionEnd, "end");
    if (input.selectionEnd === input.value.length) input.scrollLeft = input.scrollWidth;
    updateFeedback();
  });

  // A native text input can reset its horizontal viewport when it loses focus.
  input.addEventListener("blur", () => {
    const left = input.scrollLeft;
    requestAnimationFrame(() => {
      if (document.activeElement !== input) input.scrollLeft = left;
    });
  });

  form.addEventListener("submit", event => {
    event.preventDefault();
    if (composing) return;
    if (!updateFeedback(true)) {
      input.focus();
      return;
    }
    submitQuery(input.value.trim());
  });

  return updateFeedback;
}

export function showImage(surface, text, sources, { lazy = false } = {}) {
  const image = document.createElement("img");
  const message = surface.querySelector(".image-message");
  surface.querySelector("img").replaceWith(image);
  image.alt = text;
  if (lazy) image.loading = "lazy";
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

export function bindImageViewer(viewer, fallbackFocus) {
  const image = viewer.querySelector(".viewer-image");
  let opener;
  let startedOnBackdrop = false;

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
  viewer.querySelector("#close-viewer").addEventListener("click", () => viewer.close());
  viewer.addEventListener("close", () => {
    (opener?.isConnected ? opener : fallbackFocus).focus({ preventScroll: true });
    opener = undefined;
  });

  return (meme, button) => {
    opener = button;
    showImage(image, meme.text || "Meme image", [meme.original_url, meme.thumbnail_url]);
    viewer.showModal();
    viewer.querySelector(".viewer-content").scrollTop = 0;
  };
}
