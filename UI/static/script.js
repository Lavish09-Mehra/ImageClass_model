/* ImageClass UI — interactions
   Vanilla JS, no dependencies. Talks to the FastAPI /api endpoints. */

(() => {
  "use strict";

  const CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"];
  const MAX_BYTES = 10 * 1024 * 1024;
  const MAX_HISTORY = 5;

  const $ = (id) => document.getElementById(id);

  const els = {
    progress: $("scrollProgress"),
    status: $("engineStatus"),
    statusText: $("engineStatusText"),
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    dropzoneEmpty: $("dropzoneEmpty"),
    dropzonePreview: $("dropzonePreview"),
    preview: $("previewImage"),
    fileMeta: $("fileMeta"),
    classify: $("classifyBtn"),
    clear: $("clearBtn"),
    error: $("errorBox"),
    timing: $("timing"),
    result: $("result"),
    resultEmpty: $("resultEmpty"),
    resultContent: $("resultContent"),
    topClass: $("topClass"),
    topConfidence: $("topConfidence"),
    bars: $("bars"),
    resultFile: $("resultFile"),
    history: $("history"),
    historyList: $("historyList"),
  };

  const state = {
    file: null,
    url: null,
    busy: false,
  };

  /* ---------------- formatting ---------------- */

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function formatPercent(probability) {
    const value = probability * 100;
    if (value > 0 && value < 0.05) return "<0.1%";
    return `${value.toFixed(1)}%`;
  }

  /* ---------------- header / scroll ---------------- */

  const navLinks = new Map(
    [...document.querySelectorAll(".nav a")].map((link) => [link.getAttribute("href").slice(1), link])
  );
  const sectionEls = [...document.querySelectorAll("main section[id]")];

  function syncNav() {
    const marker = window.scrollY + window.innerHeight * 0.35;
    let current = null;
    for (const section of sectionEls) {
      if (section.offsetTop <= marker) current = section.id;
    }
    navLinks.forEach((link, id) => {
      if (id === current) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    });
  }

  function onScroll() {
    const doc = document.documentElement;
    const max = doc.scrollHeight - window.innerHeight;
    const ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    els.progress.style.transform = `scaleX(${ratio})`;
    syncNav();
  }

  let scrollQueued = false;
  window.addEventListener(
    "scroll",
    () => {
      if (scrollQueued) return;
      scrollQueued = true;
      requestAnimationFrame(() => {
        scrollQueued = false;
        onScroll();
      });
    },
    { passive: true }
  );
  window.addEventListener("resize", onScroll);
  onScroll();

  /* ---------------- reveal + counters ---------------- */

  const counted = new Set();

  function animateCount(el) {
    if (counted.has(el)) return;
    counted.add(el);

    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const target = Number(el.dataset.count || 0);
    const formatter = new Intl.NumberFormat("en-US");
    const duration = 1100;
    const start = performance.now();

    el.textContent = "0";

    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = formatter.format(Math.round(target * eased));
      if (t < 1) requestAnimationFrame(tick);
    }

    requestAnimationFrame(tick);
  }

  function startCounts(scope) {
    if (scope.matches?.("[data-count]")) animateCount(scope);
    scope.querySelectorAll?.("[data-count]").forEach(animateCount);
  }

  const revealObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("is-in");
        startCounts(entry.target);
        revealObserver.unobserve(entry.target);
      }
    },
    { threshold: 0.14, rootMargin: "0px 0px -6% 0px" }
  );

  document.querySelectorAll("[data-reveal]").forEach((el) => revealObserver.observe(el));

  /* ---------------- health ---------------- */

  async function checkHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();

      if (data.model_loaded) {
        els.status.classList.remove("is-offline");
        els.statusText.textContent = "Model online";
        els.status.title = `Keras ${data.engine || "3"} — ${data.input_size.join(" × ")} input`;
      } else {
        els.status.classList.add("is-offline");
        els.statusText.textContent = "Engine offline";
        els.status.title = data.error || "TensorFlow is not available on the server.";
      }
    } catch {
      els.status.classList.add("is-offline");
      els.statusText.textContent = "API offline";
      els.status.title = "Could not reach the FastAPI server.";
    }
  }

  checkHealth();

  /* ---------------- errors ---------------- */

  function showError(message) {
    els.error.textContent = message;
    els.error.hidden = false;
  }

  function clearError() {
    els.error.hidden = true;
    els.error.textContent = "";
  }

  /* ---------------- file selection ---------------- */

  function resetResult() {
    els.resultEmpty.hidden = false;
    els.resultContent.hidden = true;
    els.bars.replaceChildren();
    els.topClass.textContent = "—";
    els.topConfidence.textContent = "—";
    els.resultFile.textContent = "—";
    els.timing.textContent = "IDLE";
    els.result.classList.remove("is-busy");
  }

  function setFile(file) {
    if (state.busy) return;

    clearError();

    if (!file) return;

    if (!file.type.startsWith("image/")) {
      showError("That file is not an image. Use JPG, PNG, WebP or BMP.");
      return;
    }

    if (file.size > MAX_BYTES) {
      showError("Image is larger than 10 MB. Pick a smaller file.");
      return;
    }

    if (state.url) URL.revokeObjectURL(state.url);

    state.file = file;
    state.url = URL.createObjectURL(file);

    els.preview.src = state.url;
    els.preview.alt = `Preview of ${file.name}`;
    els.dropzonePreview.hidden = false;
    els.dropzoneEmpty.hidden = true;
    els.dropzone.classList.add("has-file");

    els.classify.disabled = false;
    els.clear.disabled = false;

    els.fileMeta.textContent = `${file.name} · ${formatBytes(file.size)}`;

    resetResult();
  }

  function clearFile() {
    if (state.busy) return;

    if (state.url) URL.revokeObjectURL(state.url);
    state.file = null;
    state.url = null;

    els.preview.removeAttribute("src");
    els.preview.alt = "";
    els.dropzonePreview.hidden = true;
    els.dropzoneEmpty.hidden = false;
    els.dropzone.classList.remove("has-file");

    els.classify.disabled = true;
    els.clear.disabled = true;
    els.fileInput.value = "";
    els.fileMeta.textContent = "No file selected";

    clearError();
    resetResult();
  }

  /* ---------------- prediction ---------------- */

  function renderResult(data) {
    const probabilities = new Map(
      data.predictions.map((item) => [item.class, Number(item.probability)])
    );

    els.resultEmpty.hidden = true;
    els.resultContent.hidden = false;

    els.topClass.textContent = data.top.class;
    els.topConfidence.textContent = formatPercent(data.top.probability);
    els.resultFile.textContent = (data.image?.filename || "upload").toUpperCase();

    els.bars.replaceChildren();

    for (const cls of CLASSES) {
      const probability = probabilities.get(cls) ?? 0;

      const row = document.createElement("div");
      row.className = "bar" + (cls === data.top.class ? " is-top" : "");

      const label = document.createElement("span");
      label.className = "bar__label";
      label.textContent = cls;

      const track = document.createElement("span");
      track.className = "bar__track";

      const fill = document.createElement("span");
      fill.className = "bar__fill";
      track.append(fill);

      const value = document.createElement("span");
      value.className = "bar__value";
      value.textContent = formatPercent(probability);

      row.append(label, track, value);
      els.bars.append(row);

      const width = probability > 0 ? Math.max(probability * 100, 0.8) : 0;
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          fill.style.width = `${width}%`;
        });
      });
    }

    els.timing.textContent = `${Math.round(data.took_ms)} MS`;
  }

  function addHistory(file, data) {
    const url = URL.createObjectURL(file);

    const item = document.createElement("li");
    item.className = "history__item";

    const thumb = document.createElement("img");
    thumb.src = url;
    thumb.alt = "";
    thumb.width = 30;
    thumb.height = 30;
    thumb.loading = "lazy";

    const meta = document.createElement("div");
    meta.className = "history__meta";

    const name = document.createElement("span");
    name.className = "history__name";
    name.textContent = file.name;

    const cls = document.createElement("span");
    cls.className = "history__class";
    cls.textContent = data.top.class;

    meta.append(name, cls);

    const confidence = document.createElement("span");
    confidence.className = "history__conf mono";
    confidence.textContent = formatPercent(data.top.probability);

    item.append(thumb, meta, confidence);
    els.historyList.prepend(item);
    els.history.hidden = false;

    while (els.historyList.children.length > MAX_HISTORY) {
      els.historyList.lastElementChild.remove();
    }
  }

  async function classify() {
    if (!state.file || state.busy) return;

    state.busy = true;
    clearError();

    els.classify.disabled = true;
    els.classify.textContent = "Classifying…";
    els.result.classList.add("is-busy");
    els.timing.textContent = "RUNNING";

    const form = new FormData();
    form.append("file", state.file, state.file.name);

    try {
      const response = await fetch("/api/predict", { method: "POST", body: form });
      const data = await response.json().catch(() => ({}));

      if (!response.ok) {
        throw new Error(data.detail || `The server returned ${response.status}.`);
      }

      renderResult(data);
      addHistory(state.file, data);
    } catch (error) {
      const message =
        error instanceof TypeError
          ? "Cannot reach the prediction API. Is the FastAPI server running?"
          : error.message || "Prediction failed.";
      showError(message);
      els.timing.textContent = "ERROR";
    } finally {
      state.busy = false;
      els.classify.disabled = !state.file;
      els.classify.textContent = "Classify image";
      els.result.classList.remove("is-busy");
    }
  }

  /* ---------------- dropzone events ---------------- */

  els.dropzone.addEventListener("click", (event) => {
    if (event.target === els.fileInput) return;
    if (!state.busy) els.fileInput.click();
  });

  // The input is nested inside the dropzone; stop its click from bubbling back.
  els.fileInput.addEventListener("click", (event) => event.stopPropagation());

  els.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (!state.busy) els.fileInput.click();
    }
  });

  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files?.[0];
    if (file) setFile(file);
  });

  els.dropzone.addEventListener("dragenter", (event) => {
    event.preventDefault();
    if (!state.busy) els.dropzone.classList.add("is-dragging");
  });

  els.dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
  });

  els.dropzone.addEventListener("dragleave", (event) => {
    if (!els.dropzone.contains(event.relatedTarget)) {
      els.dropzone.classList.remove("is-dragging");
    }
  });

  els.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    els.dropzone.classList.remove("is-dragging");
    const file = event.dataTransfer?.files?.[0];
    if (file) setFile(file);
  });

  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  document.addEventListener("paste", (event) => {
    const item = [...(event.clipboardData?.items || [])].find((entry) =>
      entry.type.startsWith("image/")
    );
    if (item) {
      const file = item.getAsFile();
      if (file) setFile(file);
    }
  });

  /* ---------------- buttons / samples ---------------- */

  els.classify.addEventListener("click", classify);

  els.clear.addEventListener("click", () => {
    clearFile();
  });

  document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", async () => {
      if (state.busy) return;

      const name = button.dataset.sample;
      button.classList.add("is-loading");

      try {
        const response = await fetch(`/static/samples/${name}`);
        if (!response.ok) throw new Error("Sample unavailable.");
        const blob = await response.blob();
        const file = new File([blob], name, { type: blob.type || "image/jpeg" });
        setFile(file);
        if (state.file) await classify();
      } catch {
        showError("Could not load the sample image.");
      } finally {
        button.classList.remove("is-loading");
      }
    });
  });
})();
