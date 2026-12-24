/**
 * Screen controllers for the Stitch-designed DocQA HTML frontend.
 * Hydrates Chat, Documents, Evaluation, and Settings screens with live FastAPI calls
 * while preserving the exact Stitch layout, tokens, and components.
 */
(function (global) {
  "use strict";

  const api = global.DocQaApi;
  const SESSION_STORAGE_KEY = "docqa_session_id";
  const SHOW_META_STORAGE_KEY = "docqa_show_metadata";
  const MAX_FILE_BYTES = 20 * 1024 * 1024;
  const SUGGESTED_QUESTIONS = [
    "Summarize the main policies in these documents",
    "What key deadlines or limits are mentioned?",
    "List the eligibility rules described in the files",
  ];

  // Clearly marked development-only fallback when ?demo=1 is explicitly requested
  const DEV_DEMO_DOCS = [
    {
      docId: "demo-1",
      fileName: "Leave_Policy_2026.pdf",
      status: "ready",
      statusLabel: "Ready",
      pageCount: 18,
      chunkCount: 44,
      uploadedDateLabel: "Demo fallback",
    },
  ];

  let toastTimer = null;
  let cachedDocuments = [];
  let cachedMessages = [];
  let currentSources = [];
  let lastQuestion = "";
  let showMetadata = true;
  let isAsking = false;

  function isDemoFallbackEnabled() {
    try {
      return new URLSearchParams(global.location.search).get("demo") === "1";
    } catch (_err) {
      return false;
    }
  }

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSimpleMarkdown(text) {
    const lines = escapeHtml(text).split(/\r?\n/);
    const htmlParts = [];
    let inList = false;

    for (const rawLine of lines) {
      const line = rawLine.trim();
      const formatted = line
        .replace(/\*\*(.+?)\*\*/g, '<strong class="font-semibold text-navy">$1</strong>')
        .replace(/`([^`]+)`/g, '<code class="font-mono text-mono-sm bg-surface-container-low px-1 rounded">$1</code>');

      if (/^[-*]\s+/.test(line)) {
        if (!inList) {
          htmlParts.push('<ul class="list-disc pl-xl flex flex-col gap-xs">');
          inList = true;
        }
        htmlParts.push(`<li>${formatted.replace(/^[-*]\s+/, "")}</li>`);
      } else {
        if (inList) {
          htmlParts.push("</ul>");
          inList = false;
        }
        if (line) {
          htmlParts.push(`<p>${formatted}</p>`);
        }
      }
    }
    if (inList) htmlParts.push("</ul>");
    return htmlParts.join("");
  }

  function highlightKeywords(text, question) {
    const escaped = escapeHtml(text);
    const words = Array.from(
      new Set(
        String(question || "")
          .toLowerCase()
          .split(/[^a-z0-9]+/)
          .filter((w) => w.length >= 4)
      )
    );
    if (!words.length) return escaped;
    const pattern = new RegExp(
      `\\b(${words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})\\b`,
      "gi"
    );
    return escaped.replace(
      pattern,
      '<mark class="bg-warning-container text-navy px-0.5 rounded-sm">$1</mark>'
    );
  }

  function showToast(msg, isError) {
    const toast = document.getElementById("toast");
    const toastMsg = document.getElementById("toast-msg");
    if (!toast || !toastMsg) return;
    toastMsg.textContent = msg;
    const icon = toast.querySelector(".material-symbols-outlined");
    if (icon) {
      icon.textContent = isError ? "error" : "check_circle";
      icon.className = isError
        ? "material-symbols-outlined text-[18px] text-error-container"
        : "material-symbols-outlined text-[18px] text-success-container";
    }
    toast.removeAttribute("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.setAttribute("hidden", ""), 3200);
  }

  function statusBadgeHtml(doc) {
    if (doc.status === "ready") {
      return `<span class="inline-flex items-center gap-xs px-sm py-0.5 rounded-full bg-success-container text-on-success-container font-label text-label-sm">
        <span class="material-symbols-outlined text-[12px]" aria-hidden="true">check_circle</span>
        Ready
      </span>`;
    }
    if (doc.status === "failed") {
      return `<span class="inline-flex items-center gap-xs px-sm py-0.5 rounded-full bg-error-container text-on-error-container font-label text-label-sm">
        <span class="material-symbols-outlined text-[12px]" aria-hidden="true">error</span>
        Failed
      </span>`;
    }
    return `<span class="inline-flex items-center gap-xs px-sm py-0.5 rounded-full bg-warning-container text-on-warning-container font-label text-label-sm">
      <span class="material-symbols-outlined text-[12px] animate-spin" aria-hidden="true">progress_activity</span>
      Processing
    </span>`;
  }

  function renderSidebarDocuments(docs, onDeleteClick) {
    const countEl = document.getElementById("sidebar-doc-count");
    const listEl = document.getElementById("sidebar-doc-list");
    const mobileListEl = document.getElementById("mobile-doc-list");

    if (countEl) {
      countEl.textContent = `${docs.length} ${docs.length === 1 ? "file" : "files"}`;
    }

    if (listEl) {
      if (!docs.length) {
        listEl.innerHTML =
          '<li class="p-sm rounded bg-surface-container-low border border-outline-variant font-body text-body-sm text-on-surface-muted">No PDFs uploaded yet.</li>';
      } else {
        listEl.innerHTML = docs
          .map(
            (doc) => `
          <li class="flex items-center justify-between gap-sm p-sm rounded bg-surface-container-low border border-outline-variant">
            <div class="min-w-0 flex-1">
              <p class="font-title text-title-sm text-navy truncate">${escapeHtml(doc.fileName)}</p>
              <div class="flex items-center gap-sm mt-xs">
                <span class="font-body text-body-sm text-on-surface-muted tabular-nums">${doc.pageCount} pages</span>
                ${statusBadgeHtml(doc)}
              </div>
            </div>
            <button type="button" data-delete-doc="${escapeHtml(doc.docId)}" data-delete-name="${escapeHtml(doc.fileName)}" aria-label="Delete ${escapeHtml(doc.fileName)}" class="inline-flex items-center justify-center w-8 h-8 rounded text-on-surface-muted hover:bg-error-container hover:text-on-error-container focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue transition-colors duration-state-change">
              <span class="material-symbols-outlined text-[18px]" aria-hidden="true">delete</span>
            </button>
          </li>`
          )
          .join("");

        listEl.querySelectorAll("[data-delete-doc]").forEach((btn) => {
          btn.addEventListener("click", () => {
            onDeleteClick(btn.getAttribute("data-delete-doc"), btn.getAttribute("data-delete-name"));
          });
        });
      }
    }

    if (mobileListEl) {
      const mobileCount = document.getElementById("mobile-doc-count");
      if (mobileCount) mobileCount.textContent = `Documents (${docs.length})`;
      if (!docs.length) {
        mobileListEl.innerHTML =
          '<p class="font-body text-body-sm text-on-surface-muted">No PDFs uploaded yet.</p>';
      } else {
        mobileListEl.innerHTML = docs
          .map(
            (doc) =>
              `<p class="font-body text-body-sm text-on-surface-variant truncate">${escapeHtml(doc.fileName)} · ${escapeHtml(doc.statusLabel)}</p>`
          )
          .join("");
      }
    }
  }

  async function refreshDocuments(onDeleteClick) {
    try {
      cachedDocuments = await api.getDocuments();
    } catch (err) {
      if (isDemoFallbackEnabled()) {
        cachedDocuments = DEV_DEMO_DOCS;
      } else {
        cachedDocuments = [];
        showToast(err.message, true);
      }
    }
    renderSidebarDocuments(cachedDocuments, onDeleteClick || (() => {}));
    return cachedDocuments;
  }

  function bindUploadInputs(onFileQueued) {
    document.querySelectorAll('input[type="file"][accept*="pdf"]').forEach((input) => {
      input.addEventListener("change", async (e) => {
        const files = Array.from(e.target.files || []);
        if (!files.length) return;
        for (const file of files) {
          await onFileQueued(file);
        }
        e.target.value = "";
      });

      const dropZone = input.closest("label");
      if (dropZone) {
        dropZone.addEventListener("dragover", (e) => {
          e.preventDefault();
          dropZone.classList.add("border-bright-blue", "bg-primary-container/40");
        });
        dropZone.addEventListener("dragleave", () => {
          dropZone.classList.remove("border-bright-blue", "bg-primary-container/40");
        });
        dropZone.addEventListener("drop", async (e) => {
          e.preventDefault();
          dropZone.classList.remove("border-bright-blue", "bg-primary-container/40");
          const files = Array.from(e.dataTransfer?.files || []);
          for (const file of files) {
            await onFileQueued(file);
          }
        });
      }
    });
  }

  async function handleSidebarDelete(docId, fileName, afterDelete) {
    if (!docId) return;
    if (!global.confirm(`Delete "${fileName}" and its indexed chunks?`)) return;
    try {
      await api.deleteDocument(docId);
      showToast(`Deleted ${fileName}`);
      await afterDelete();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function setupMobileDrawer() {
    global.toggleDrawer = function (open) {
      const drawer = document.getElementById("mobile-drawer");
      if (!drawer) return;
      if (open) drawer.removeAttribute("hidden");
      else drawer.setAttribute("hidden", "");
    };
  }

  // ---------------- CHAT SCREEN ----------------
  async function initChatScreen() {
    const threadEl = document.getElementById("chat-thread");
    const filterEl = document.getElementById("doc-filter");
    const titleEl = document.getElementById("chat-title");
    const titleBtn = document.getElementById("chat-title-btn");
    const inputEl = document.getElementById("chat-input");
    const sendBtn = document.getElementById("send-btn");
    const formEl = document.getElementById("chat-form");
    const newChatBtn = document.getElementById("new-chat-btn");
    const attachBtn = document.getElementById("attach-pdf-btn");
    const attachInput = document.getElementById("chat-attach-input");

    try {
      const savedMeta = global.localStorage.getItem(SHOW_META_STORAGE_KEY);
      if (savedMeta !== null) showMetadata = savedMeta === "true";
      const s = await api.getSettings();
      showMetadata = s.showMetadata;
    } catch (_err) {
      // Keep local/default setting
    }

    async function ensureSession(forceNew) {
      let sessionId = forceNew ? null : global.localStorage.getItem(SESSION_STORAGE_KEY);
      if (sessionId) {
        try {
          const details = await api.getSession(sessionId);
          if (titleEl && details.title) titleEl.textContent = details.title;
          return sessionId;
        } catch (_err) {
          sessionId = null;
        }
      }
      const created = await api.createSession("New chat");
      global.localStorage.setItem(SESSION_STORAGE_KEY, created.sessionId);
      if (titleEl) titleEl.textContent = created.title;
      return created.sessionId;
    }

    function updateFilterDropdown(docs) {
      if (!filterEl) return;
      const readyDocs = docs.filter((d) => d.status === "ready");
      const currentVal = filterEl.value;
      const params = new URLSearchParams(global.location.search);
      const requestedFile = params.get("file");

      filterEl.innerHTML = [
        `<option value="">All documents (${readyDocs.length} ready)</option>`,
        ...readyDocs.map(
          (d) => `<option value="${escapeHtml(d.fileName)}">${escapeHtml(d.fileName)}</option>`
        ),
      ].join("");

      if (requestedFile && readyDocs.some((d) => d.fileName === requestedFile)) {
        filterEl.value = requestedFile;
      } else if (currentVal && readyDocs.some((d) => d.fileName === currentVal)) {
        filterEl.value = currentVal;
      }
    }

    function renderSourcePanel(sources) {
      currentSources = sources || [];
      const countBadge = document.getElementById("sources-count-label");
      const desktopList = document.getElementById("source-panel-list");
      const mobileList = document.getElementById("source-sheet-list");
      const toggleBtnLabel = document.getElementById("sources-toggle-label");
      if (toggleBtnLabel) toggleBtnLabel.textContent = `Sources (${currentSources.length})`;
      if (countBadge) countBadge.textContent = `Sources (top ${currentSources.length})`;

      const docIdByFile = new Map(cachedDocuments.map((d) => [d.fileName, d.docId]));

      const cardsHtml = !currentSources.length
        ? '<p class="font-body text-body-sm text-on-surface-muted">Ask a question to inspect the top retrieved document passages.</p>'
        : currentSources
            .map((src, idx) => {
              const docId = docIdByFile.get(src.fileName);
              const openAction = docId
                ? `window.open('${escapeHtml(api.getDocumentFileUrl(docId, src.pageNumber))}', '_blank', 'noopener')`
                : `showToast('Opened ${escapeHtml(src.fileName)} at page ${src.pageNumber}')`;
              const pct = Math.max(0, Math.min(100, Math.round(src.score * 100)));
              const borderCls = idx === 0 ? "border-bright-blue/40" : "border-outline-variant";
              const rankCls =
                idx === 0
                  ? "text-on-primary-container bg-primary-container"
                  : "text-on-surface-variant bg-surface-container";

              return `<article id="source-${src.rank}" class="bg-background rounded-md p-md border ${borderCls} flex flex-col gap-sm">
                <div class="flex items-center justify-between gap-sm">
                  <div class="flex items-center gap-xs min-w-0">
                    <span class="font-mono text-mono-sm ${rankCls} px-sm py-0.5 rounded-sm tabular-nums">#${src.rank}</span>
                    <span class="font-title text-title-sm text-navy truncate">${escapeHtml(src.fileName)}</span>
                  </div>
                  <span class="font-label text-label-md text-primary tabular-nums shrink-0">p. ${src.pageNumber}</span>
                </div>
                <div class="flex items-center gap-sm">
                  <div class="flex-1 h-2 bg-surface-container rounded-full overflow-hidden">
                    <div class="h-full bg-primary rounded-full" style="width: ${pct}%"></div>
                  </div>
                  <span class="font-mono text-mono-sm text-on-surface-variant tabular-nums">${src.score.toFixed(2)}</span>
                </div>
                <p class="font-body text-body-sm text-on-surface-variant text-pretty">${highlightKeywords(src.text, lastQuestion)}</p>
                <div class="flex justify-end">
                  <button type="button" onclick="${openAction}" class="inline-flex items-center gap-xs px-sm py-xs rounded text-primary hover:bg-primary-container font-label text-label-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue">
                    <span class="material-symbols-outlined text-[16px]" aria-hidden="true">open_in_new</span>
                    <span>Open page</span>
                  </button>
                </div>
              </article>`;
            })
            .join("");

      if (desktopList) desktopList.innerHTML = cardsHtml;
      if (mobileList) mobileList.innerHTML = cardsHtml;
    }

    function openSourcesPanel() {
      const panel = document.getElementById("source-panel");
      const sheet = document.getElementById("source-sheet");
      const btn = document.getElementById("sources-toggle-btn");
      if (global.innerWidth < 1024 && sheet) {
        sheet.removeAttribute("hidden");
      } else if (panel) {
        panel.removeAttribute("hidden");
        if (btn) btn.setAttribute("aria-pressed", "true");
      }
    }

    global.toggleSources = function () {
      const panel = document.getElementById("source-panel");
      const sheet = document.getElementById("source-sheet");
      const btn = document.getElementById("sources-toggle-btn");
      if (global.innerWidth < 1024 && sheet) {
        if (sheet.hasAttribute("hidden")) sheet.removeAttribute("hidden");
        else sheet.setAttribute("hidden", "");
        return;
      }
      if (!panel) return;
      const isHidden = panel.hasAttribute("hidden");
      if (isHidden) {
        panel.removeAttribute("hidden");
        if (btn) btn.setAttribute("aria-pressed", "true");
      } else {
        panel.setAttribute("hidden", "");
        if (btn) btn.setAttribute("aria-pressed", "false");
      }
    };

    global.toggleSheet = function (open) {
      const sheet = document.getElementById("source-sheet");
      if (!sheet) return;
      if (open) sheet.removeAttribute("hidden");
      else sheet.setAttribute("hidden", "");
    };

    global.focusSource = function (num) {
      openSourcesPanel();
      const el = document.getElementById(`source-${num}`);
      if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
    };

    function renderThread() {
      if (!threadEl) return;
      const readyCount = cachedDocuments.filter((d) => d.status === "ready").length;

      if (!cachedMessages.length) {
        const noticeHtml =
          readyCount === 0
            ? `<div class="mt-md p-md rounded-md bg-warning-container border border-warning/30 flex flex-wrap items-center justify-between gap-sm">
                <span class="font-body text-body-md text-on-warning-container">No Ready PDFs yet. Upload a PDF in the sidebar or Documents page to start asking questions.</span>
                <a href="../documents-desktop/DocumentsDesktop.html" class="px-md py-xs rounded bg-primary text-on-primary font-label text-label-md">Upload PDF</a>
              </div>`
            : "";

        threadEl.innerHTML = `<section class="my-auto bg-surface rounded-md p-2xl shadow-[0_2px_8px_rgba(20,24,62,0.06)] border border-outline-variant flex flex-col items-center text-center gap-lg">
          <div class="w-12 h-12 rounded-full bg-primary-container text-primary flex items-center justify-center">
            <span class="material-symbols-outlined text-[24px]" aria-hidden="true">chat_bubble</span>
          </div>
          <div class="flex flex-col gap-xs max-w-lg">
            <h2 class="font-headline text-headline-md text-navy">Ask anything about your documents</h2>
            <p class="font-body text-body-md text-on-surface-muted">Answers are strictly grounded in your uploaded PDFs with page-level citations.</p>
          </div>
          <div class="flex flex-wrap justify-center gap-sm">
            ${SUGGESTED_QUESTIONS.map(
              (q) =>
                `<button type="button" data-suggested-q="${escapeHtml(q)}" class="px-md py-xs rounded-full bg-primary-container text-on-primary-container hover:bg-surface-container font-label text-label-md transition-colors duration-state-change">${escapeHtml(q)}</button>`
            ).join("")}
          </div>
          ${noticeHtml}
        </section>`;

        threadEl.querySelectorAll("[data-suggested-q]").forEach((btn) => {
          btn.addEventListener("click", () => {
            if (inputEl) {
              inputEl.value = btn.getAttribute("data-suggested-q") || "";
              inputEl.focus();
            }
          });
        });
        return;
      }

      threadEl.innerHTML = cachedMessages
        .map((msg, idx) => {
          if (msg.role === "user") {
            return `<div class="flex justify-end">
              <div class="max-w-xl bg-primary text-on-primary rounded-md px-lg py-md shadow-[0_2px_8px_rgba(20,24,62,0.08)]">
                <p class="font-body text-body-lg text-pretty">${escapeHtml(msg.content)}</p>
              </div>
            </div>`;
          }

          if (msg.refused) {
            return `<article data-component-id="card-refusal" data-component-type="card" data-component-variant="refusal" class="bg-surface rounded-md p-xl shadow-[0_2px_8px_rgba(20,24,62,0.06)] border border-outline-variant border-l-4 border-l-warning flex flex-col gap-md">
              <div class="flex items-start gap-md">
                <div class="w-9 h-9 rounded-full bg-warning-container text-on-warning-container flex items-center justify-center shrink-0">
                  <span class="material-symbols-outlined text-[20px]" aria-hidden="true">info</span>
                </div>
                <div class="flex flex-col gap-sm">
                  <span class="font-label text-label-sm uppercase tracking-wide text-on-warning-container">Insufficient evidence</span>
                  <p class="font-body text-body-lg text-navy text-pretty">I don't know. The documents don't contain enough evidence to answer this.</p>
                  <div class="pt-xs">
                    <button type="button" data-show-sources="${idx}" class="inline-flex items-center gap-xs px-md py-sm rounded bg-surface text-on-surface border border-outline hover:bg-surface-container-low focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue transition-colors duration-state-change">
                      <span class="material-symbols-outlined text-[18px]" aria-hidden="true">manage_search</span>
                      <span class="font-label text-label-lg">Show closest matches</span>
                    </button>
                  </div>
                </div>
              </div>
            </article>`;
          }

          const citations = msg.citations || [];
          const citationChips = citations
            .map(
              (c, cIdx) =>
                `<button type="button" data-cite-msg="${idx}" data-cite-idx="${cIdx}" class="inline-flex items-center gap-xs px-md py-xs rounded-full bg-primary-container text-on-primary-container hover:bg-surface-container focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue transition-colors duration-state-change">
                  <span class="material-symbols-outlined text-[16px]" aria-hidden="true">description</span>
                  <span class="font-label text-label-md tabular-nums">${escapeHtml(c.fileName)}, p. ${c.pageNumber}</span>
                </button>`
            )
            .join("");

          const upActive = msg.feedback === "up" ? "bg-primary-container text-primary" : "text-on-surface-muted";
          const downActive = msg.feedback === "down" ? "bg-error-container text-on-error-container" : "text-on-surface-muted";
          const metaHtml =
            showMetadata && msg.metaLabel
              ? `<span class="font-mono text-mono-sm text-on-surface-muted tabular-nums">${escapeHtml(msg.metaLabel)}</span>`
              : "";

          return `<article data-component-id="card-action" data-component-type="card" data-component-variant="action" class="bg-surface rounded-md p-xl shadow-[0_2px_8px_rgba(20,24,62,0.06)] border border-outline-variant flex flex-col gap-md">
            <header class="flex items-center justify-between">
              <div class="flex items-center gap-sm">
                <div class="w-7 h-7 rounded bg-primary-container text-on-primary-container flex items-center justify-center">
                  <span class="material-symbols-outlined text-[16px]" aria-hidden="true">auto_awesome</span>
                </div>
                <span class="font-title text-title-sm text-navy">DocQA Assistant</span>
              </div>
              <span class="inline-flex items-center gap-xs px-sm py-0.5 rounded-full bg-success-container text-on-success-container font-label text-label-sm">
                <span class="material-symbols-outlined text-[14px]" aria-hidden="true">verified</span>
                ${citations.length} ${citations.length === 1 ? "citation" : "citations"}
              </span>
            </header>
            <div class="flex flex-col gap-sm font-body text-body-lg text-on-surface text-pretty">${renderSimpleMarkdown(msg.content)}</div>
            <div class="flex flex-wrap items-center gap-sm pt-xs">${citationChips}</div>
            <footer class="pt-md border-t border-outline-variant flex flex-wrap items-center justify-between gap-sm">
              <div class="flex items-center gap-xs">
                <button type="button" data-fb-msg="${escapeHtml(msg.messageId)}" data-fb-val="up" aria-label="Thumbs up" class="inline-flex items-center justify-center w-8 h-8 rounded ${upActive} hover:bg-surface-container-low hover:text-navy focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue">
                  <span class="material-symbols-outlined text-[18px]" aria-hidden="true">thumb_up</span>
                </button>
                <button type="button" data-fb-msg="${escapeHtml(msg.messageId)}" data-fb-val="down" aria-label="Thumbs down" class="inline-flex items-center justify-center w-8 h-8 rounded ${downActive} hover:bg-surface-container-low hover:text-navy focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue">
                  <span class="material-symbols-outlined text-[18px]" aria-hidden="true">thumb_down</span>
                </button>
                <button type="button" data-copy-msg="${idx}" aria-label="Copy answer" class="inline-flex items-center gap-xs px-sm py-xs rounded text-on-surface-muted hover:bg-surface-container-low hover:text-navy font-label text-label-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue">
                  <span class="material-symbols-outlined text-[16px]" aria-hidden="true">content_copy</span>
                  <span>Copy</span>
                </button>
              </div>
              ${metaHtml}
            </footer>
          </article>`;
        })
        .join("");

      if (isAsking) {
        threadEl.insertAdjacentHTML(
          "beforeend",
          `<div id="loading-indicator" class="bg-surface rounded-md p-lg border border-outline-variant shadow-[0_2px_8px_rgba(20,24,62,0.06)] flex items-center gap-md">
            <span class="material-symbols-outlined text-[20px] text-primary animate-spin" aria-hidden="true">progress_activity</span>
            <span id="loading-step-label" class="font-label text-label-lg text-navy">Searching documents...</span>
          </div>`
        );
      }

      threadEl.querySelectorAll("[data-show-sources]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const m = cachedMessages[Number(btn.getAttribute("data-show-sources"))];
          if (m && m.sources) renderSourcePanel(m.sources);
          openSourcesPanel();
        });
      });

      threadEl.querySelectorAll("[data-cite-msg]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const m = cachedMessages[Number(btn.getAttribute("data-cite-msg"))];
          const cIdx = Number(btn.getAttribute("data-cite-idx"));
          if (m && m.sources) renderSourcePanel(m.sources);
          const cited = m?.citations?.[cIdx];
          const match = currentSources.find(
            (s) => cited && s.fileName === cited.fileName && s.pageNumber === cited.pageNumber
          );
          global.focusSource(match ? match.rank : 1);
        });
      });

      threadEl.querySelectorAll("[data-fb-msg]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const messageId = btn.getAttribute("data-fb-msg");
          const val = btn.getAttribute("data-fb-val");
          if (!messageId) return;
          try {
            await api.sendFeedback(messageId, val);
            const target = cachedMessages.find((m) => m.messageId === messageId);
            if (target) target.feedback = val;
            renderThread();
            showToast("Feedback recorded");
          } catch (err) {
            showToast(err.message, true);
          }
        });
      });

      threadEl.querySelectorAll("[data-copy-msg]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const m = cachedMessages[Number(btn.getAttribute("data-copy-msg"))];
          if (!m) return;
          try {
            await global.navigator.clipboard.writeText(m.content);
            showToast("Answer copied to clipboard");
          } catch (_err) {
            showToast("Copy failed", true);
          }
        });
      });

      threadEl.scrollTop = threadEl.scrollHeight;
    }

    async function loadChatState() {
      const docs = await refreshDocuments((id, name) =>
        handleSidebarDelete(id, name, async () => {
          const updated = await refreshDocuments();
          updateFilterDropdown(updated);
          renderThread();
        })
      );
      updateFilterDropdown(docs);

      try {
        const sessionId = await ensureSession(false);
        const history = await api.getSessionMessages(sessionId);
        cachedMessages = history.map((m) => ({
          messageId: m.messageId,
          role: m.role,
          content: m.content,
          feedback: m.feedback,
          refused: m.role === "assistant" && m.content.trim() === "I don't know",
          citations: [],
          sources: [],
        }));
      } catch (_err) {
        cachedMessages = [];
      }
      renderThread();
      renderSourcePanel(currentSources);
    }

    async function startNewChat() {
      try {
        await ensureSession(true);
        cachedMessages = [];
        currentSources = [];
        renderThread();
        renderSourcePanel([]);
        showToast("Started a new chat");
      } catch (err) {
        showToast(err.message, true);
      }
    }

    async function submitQuestion() {
      if (!inputEl || isAsking) return;
      const question = inputEl.value.trim();
      if (!question) {
        showToast("Please enter a question first.", true);
        return;
      }

      isAsking = true;
      lastQuestion = question;
      if (sendBtn) sendBtn.disabled = true;
      cachedMessages.push({ role: "user", content: question });
      inputEl.value = "";
      updateCharCount(inputEl);
      renderThread();

      const stepTimer = setTimeout(() => {
        const lbl = document.getElementById("loading-step-label");
        if (lbl) lbl.textContent = "Generating answer...";
      }, 600);

      try {
        const sessionId = await ensureSession(false);
        const selectedFile = filterEl && filterEl.value ? filterEl.value : null;
        const result = await api.askQuestion({
          sessionId,
          question,
          fileName: selectedFile,
        });
        cachedMessages.push({
          role: "assistant",
          messageId: result.messageId,
          content: result.answer,
          refused: result.refused,
          citations: result.citations,
          sources: result.sources,
          metaLabel: result.metaLabel,
          feedback: "none",
        });
        renderSourcePanel(result.sources);
      } catch (err) {
        cachedMessages.pop();
        inputEl.value = question;
        showToast(err.message, true);
      } finally {
        clearTimeout(stepTimer);
        isAsking = false;
        if (sendBtn) sendBtn.disabled = false;
        renderThread();
      }
    }

    function updateCharCount(el) {
      const counter = document.getElementById("char-counter");
      if (!counter || !el) return;
      if (el.value.length >= 1800) {
        counter.removeAttribute("hidden");
        counter.textContent = `${el.value.length.toLocaleString()} / 2,000`;
      } else {
        counter.setAttribute("hidden", "");
      }
    }

    if (formEl) {
      formEl.addEventListener("submit", (e) => {
        e.preventDefault();
        submitQuestion();
      });
    }

    if (inputEl) {
      inputEl.addEventListener("input", () => {
        updateCharCount(inputEl);
        inputEl.style.height = "auto";
        inputEl.style.height = `${Math.min(inputEl.scrollHeight, 160)}px`;
      });
      inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          submitQuestion();
        }
      });
    }

    if (newChatBtn) {
      newChatBtn.addEventListener("click", startNewChat);
    }

    if (titleBtn && titleEl) {
      titleBtn.addEventListener("click", async () => {
        const next = global.prompt("Rename chat:", titleEl.textContent);
        if (!next || !next.trim()) return;
        try {
          const sid = await ensureSession(false);
          const updated = await api.renameSession(sid, next.trim());
          titleEl.textContent = updated.title;
          showToast("Chat renamed");
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    if (attachBtn && attachInput) {
      attachBtn.addEventListener("click", () => attachInput.click());
    }

    bindUploadInputs(async (file) => {
      if (file.size > MAX_FILE_BYTES) {
        showToast(`${file.name} exceeds 20 MB limit.`, true);
        return;
      }
      showToast(`Uploading ${file.name}...`);
      try {
        const res = await api.uploadDocument(file);
        showToast(
          res.duplicate
            ? `${res.fileName} already indexed`
            : `Indexed ${res.fileName} (${res.pageCount} pages)`
        );
        const docs = await refreshDocuments();
        updateFilterDropdown(docs);
        renderThread();
      } catch (err) {
        showToast(err.message, true);
      }
    });

    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        startNewChat();
      } else if (
        e.key === "/" &&
        document.activeElement?.tagName !== "TEXTAREA" &&
        document.activeElement?.tagName !== "INPUT"
      ) {
        e.preventDefault();
        if (inputEl) inputEl.focus();
      }
    });

    await loadChatState();
  }

  // ---------------- DOCUMENTS SCREEN ----------------
  async function initDocumentsScreen() {
    const tableBody = document.getElementById("documents-table-body");
    const mobileCards = document.getElementById("documents-mobile-list");
    const queueEl = document.getElementById("upload-queue");
    const dialog = document.getElementById("delete-dialog");
    const dialogMsg = document.getElementById("delete-dialog-body") || document.getElementById("delete-msg");
    const confirmBtn = document.getElementById("confirm-delete-btn");
    const cancelBtn = document.getElementById("cancel-delete-btn");
    let pendingDocId = null;
    let pendingFileName = "";

    function openDeleteDialog(docId, fileName) {
      pendingDocId = docId;
      pendingFileName = fileName;
      if (dialogMsg) {
        dialogMsg.textContent = `Remove "${fileName}" and all of its indexed chunks? This action cannot be undone.`;
      }
      if (dialog) dialog.removeAttribute("hidden");
    }

    function closeDeleteDialog() {
      pendingDocId = null;
      if (dialog) dialog.setAttribute("hidden", "");
    }

    function renderDocumentsList(docs) {
      if (tableBody) {
        if (!docs.length) {
          tableBody.innerHTML =
            '<tr><td colspan="6" class="px-lg py-xl text-center font-body text-body-md text-on-surface-muted">No PDFs uploaded yet. Drag and drop a PDF above to get started.</td></tr>';
        } else {
          tableBody.innerHTML = docs
            .map((doc) => {
              const isReady = doc.status === "ready";
              const chunksCell = doc.chunkCount !== null ? doc.chunkCount : "—";
              const openHref = `../chat-desktop/ChatDesktop.html?file=${encodeURIComponent(doc.fileName)}`;
              const disabledAttr = isReady ? "" : "disabled class='inline-flex items-center justify-center w-8 h-8 rounded text-on-surface-muted opacity-40 cursor-not-allowed'";
              return `<tr class="hover:bg-surface-container-low/50 transition-colors duration-state-change">
                <td class="px-lg py-md font-title text-title-sm text-navy">${escapeHtml(doc.fileName)}</td>
                <td class="px-lg py-md font-body text-body-md text-on-surface tabular-nums">${doc.pageCount}</td>
                <td class="px-lg py-md font-body text-body-md text-on-surface tabular-nums">${chunksCell}</td>
                <td class="px-lg py-md font-body text-body-md text-on-surface-muted tabular-nums">${escapeHtml(doc.uploadedDateLabel)}</td>
                <td class="px-lg py-md">${statusBadgeHtml(doc)}</td>
                <td class="px-lg py-md text-right">
                  <div class="inline-flex items-center gap-xs">
                    ${
                      isReady
                        ? `<a href="${openHref}" aria-label="Open ${escapeHtml(doc.fileName)} in Chat" class="inline-flex items-center justify-center w-8 h-8 rounded text-on-surface-variant hover:bg-surface-container hover:text-navy focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue"><span class="material-symbols-outlined text-[18px]" aria-hidden="true">open_in_new</span></a>`
                        : `<button type="button" aria-label="Open ${escapeHtml(doc.fileName)}" ${disabledAttr}><span class="material-symbols-outlined text-[18px]" aria-hidden="true">open_in_new</span></button>`
                    }
                    <button type="button" data-reindex-id="${escapeHtml(doc.docId)}" aria-label="Re-index ${escapeHtml(doc.fileName)}" class="inline-flex items-center justify-center w-8 h-8 rounded text-on-surface-variant hover:bg-surface-container hover:text-navy focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue">
                      <span class="material-symbols-outlined text-[18px]" aria-hidden="true">refresh</span>
                    </button>
                    <button type="button" data-del-id="${escapeHtml(doc.docId)}" data-del-name="${escapeHtml(doc.fileName)}" aria-label="Delete ${escapeHtml(doc.fileName)}" class="inline-flex items-center justify-center w-8 h-8 rounded text-on-surface-variant hover:bg-error-container hover:text-on-error-container focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue">
                      <span class="material-symbols-outlined text-[18px]" aria-hidden="true">delete</span>
                    </button>
                  </div>
                </td>
              </tr>`;
            })
            .join("");
        }
      }

      if (mobileCards) {
        if (!docs.length) {
          mobileCards.innerHTML =
            '<div class="bg-surface rounded-md p-lg border border-outline-variant font-body text-body-md text-on-surface-muted text-center">No PDFs uploaded yet.</div>';
        } else {
          mobileCards.innerHTML = docs
            .map((doc) => {
              const isReady = doc.status === "ready";
              const chunksLabel = doc.chunkCount !== null ? doc.chunkCount : "—";
              const openHref = `../chat-mobile/ChatMobile.html?file=${encodeURIComponent(doc.fileName)}`;
              return `<article class="bg-surface rounded-md p-lg shadow-[0_2px_8px_rgba(20,24,62,0.06)] border border-outline-variant flex flex-col gap-sm">
                <div class="flex items-start justify-between gap-sm">
                  <div class="min-w-0">
                    <h2 class="font-title text-title-md text-navy truncate">${escapeHtml(doc.fileName)}</h2>
                    <p class="font-body text-body-sm text-on-surface-muted tabular-nums mt-xs">${doc.pageCount} pages · ${chunksLabel} chunks · ${escapeHtml(doc.uploadedDateLabel)}</p>
                  </div>
                  ${statusBadgeHtml(doc)}
                </div>
                <div class="flex items-center justify-end gap-sm pt-xs border-t border-outline-variant">
                  ${isReady ? `<a href="${openHref}" class="px-sm py-xs rounded text-primary font-label text-label-md">Open</a>` : ""}
                  <button type="button" data-reindex-id="${escapeHtml(doc.docId)}" class="px-sm py-xs rounded text-on-surface-variant font-label text-label-md">Re-index</button>
                  <button type="button" data-del-id="${escapeHtml(doc.docId)}" data-del-name="${escapeHtml(doc.fileName)}" class="px-sm py-xs rounded text-on-error-container font-label text-label-md">Delete</button>
                </div>
              </article>`;
            })
            .join("");
        }
      }

      document.querySelectorAll("[data-del-id]").forEach((btn) => {
        btn.addEventListener("click", () => {
          openDeleteDialog(btn.getAttribute("data-del-id"), btn.getAttribute("data-del-name"));
        });
      });

      document.querySelectorAll("[data-reindex-id]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const docId = btn.getAttribute("data-reindex-id");
          try {
            showToast("Re-indexing document...");
            await api.reindexDocument(docId);
            showToast("Document re-indexed");
            await reloadAll();
          } catch (err) {
            showToast(err.message, true);
          }
        });
      });
    }

    async function reloadAll() {
      const docs = await refreshDocuments(openDeleteDialog);
      renderDocumentsList(docs);
    }

    async function uploadSingleFile(file) {
      if (!queueEl) return;
      queueEl.removeAttribute("hidden");
      const row = document.createElement("div");

      if (file.size > MAX_FILE_BYTES) {
        row.className = "flex flex-wrap items-center justify-between gap-md p-md rounded bg-error-container border border-error/30";
        row.innerHTML = `<div class="flex items-center gap-md min-w-0">
          <span class="material-symbols-outlined text-[20px] text-on-error-container">error</span>
          <div>
            <p class="font-title text-title-sm text-on-error-container">${escapeHtml(file.name)}</p>
            <p class="font-body text-body-sm text-on-error-container">Failed: Exceeds 20 MB maximum file size</p>
          </div>
        </div>`;
        queueEl.appendChild(row);
        return;
      }

      row.className = "flex flex-wrap items-center justify-between gap-md p-md rounded bg-surface-container-low border border-outline-variant";
      row.innerHTML = `<div class="flex items-center gap-md min-w-0 flex-1">
        <span class="material-symbols-outlined text-[20px] text-primary animate-spin">progress_activity</span>
        <div class="flex-1 min-w-0">
          <div class="flex items-center justify-between gap-sm">
            <span class="font-title text-title-sm text-navy truncate">${escapeHtml(file.name)}</span>
            <span class="font-mono text-mono-sm text-primary tabular-nums">Processing...</span>
          </div>
          <div class="w-full h-2 bg-surface-container rounded-full overflow-hidden mt-xs">
            <div class="h-full bg-primary rounded-full" style="width: 70%"></div>
          </div>
        </div>
      </div>`;
      queueEl.appendChild(row);

      try {
        const res = await api.uploadDocument(file);
        row.className = "flex flex-wrap items-center justify-between gap-md p-md rounded bg-success-container border border-success/30";
        row.innerHTML = `<div class="flex items-center gap-md min-w-0">
          <span class="material-symbols-outlined text-[20px] text-on-success-container">check_circle</span>
          <div>
            <p class="font-title text-title-sm text-on-success-container">${escapeHtml(res.fileName)}</p>
            <p class="font-body text-body-sm text-on-success-container">${res.duplicate ? "Duplicate file — linked existing index" : `Ready (${res.pageCount} pages)`}</p>
          </div>
        </div>`;
        await reloadAll();
      } catch (err) {
        row.className = "flex flex-wrap items-center justify-between gap-md p-md rounded bg-error-container border border-error/30";
        row.innerHTML = `<div class="flex items-center gap-md min-w-0">
          <span class="material-symbols-outlined text-[20px] text-on-error-container">error</span>
          <div>
            <p class="font-title text-title-sm text-on-error-container">${escapeHtml(file.name)}</p>
            <p class="font-body text-body-sm text-on-error-container">Failed: ${escapeHtml(err.message)}</p>
          </div>
        </div>
        <button type="button" class="retry-upload-btn inline-flex items-center gap-xs px-md py-xs rounded bg-surface text-on-error-container border border-error/40 font-label text-label-md">Retry</button>`;
        row.querySelector(".retry-upload-btn")?.addEventListener("click", () => {
          row.remove();
          uploadSingleFile(file);
        });
        await reloadAll();
      }
    }

    if (cancelBtn) cancelBtn.addEventListener("click", closeDeleteDialog);
    if (confirmBtn) {
      confirmBtn.addEventListener("click", async () => {
        if (!pendingDocId) return;
        const id = pendingDocId;
        const name = pendingFileName;
        closeDeleteDialog();
        try {
          await api.deleteDocument(id);
          showToast(`Deleted ${name}`);
          await reloadAll();
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    bindUploadInputs(uploadSingleFile);
    await reloadAll();
  }

  // ---------------- EVALUATION SCREEN ----------------
  async function initEvaluationScreen() {
    const runBtn = document.getElementById("run-eval-btn");
    const progressEl = document.getElementById("eval-progress");
    const hitCard = document.getElementById("metric-hit-rate");
    const latencyCard = document.getElementById("metric-latency");
    const costCard = document.getElementById("metric-cost");
    const refusalCard = document.getElementById("metric-refusal");
    const chartEl = document.getElementById("chunk-chart");
    const rowsEl = document.getElementById("eval-rows");
    const mobileListEl = document.getElementById("eval-mobile-list");
    const summaryNoteEl = document.getElementById("eval-summary-note");

    function renderEvaluation(payload) {
      if (!payload || !payload.hasResults && !payload.has_results) {
        if (hitCard) hitCard.textContent = "—";
        if (latencyCard) latencyCard.textContent = "—";
        if (costCard) costCard.textContent = "—";
        if (refusalCard) refusalCard.textContent = "—";
        if (rowsEl) {
          rowsEl.innerHTML = `<tr><td colspan="5" class="px-lg py-xl text-center font-body text-body-md text-on-surface-muted">${escapeHtml(payload?.message || "No evaluation run recorded yet. Click Run evaluation once sample PDFs are added.")}</td></tr>`;
        }
        if (mobileListEl) {
          mobileListEl.innerHTML = `<p class="p-md font-body text-body-sm text-on-surface-muted">${escapeHtml(payload?.message || "No evaluation run recorded yet.")}</p>`;
        }
        return;
      }

      const summary = payload.summary || [];
      const detailed = payload.detailed || [];
      const best =
        summary.find((s) => Number(s.chunk_size_tokens) === 500) ||
        summary[0] ||
        {};
      const chunkRows = detailed.filter(
        (d) => Number(d.chunk_size_tokens) === Number(best.chunk_size_tokens)
      );

      if (hitCard) hitCard.textContent = `${(Number(best.hit_rate_at_5 || 0) * 100).toFixed(1)}%`;
      if (latencyCard) latencyCard.textContent = `${(Number(best.avg_latency_ms || 0) / 1000).toFixed(2)} s`;
      if (costCard) costCard.textContent = `$${Number(best.avg_cost_usd || 0).toFixed(4)}`;
      const refusedCount = chunkRows.filter((r) => r.refused === true || r.refused === "True").length;
      const refusalRate = chunkRows.length ? (refusedCount / chunkRows.length) * 100 : 0;
      if (refusalCard) refusalCard.textContent = `${refusalRate.toFixed(1)}%`;

      if (chartEl && summary.length) {
        chartEl.innerHTML = summary
          .map((s) => {
            const hitPct = Math.round(Number(s.hit_rate_at_5 || 0) * 100);
            const faith = s.faithfulness_rate !== "" && s.faithfulness_rate !== null && s.faithfulness_rate !== undefined
              ? Number(s.faithfulness_rate)
              : null;
            const faithPct = faith !== null ? Math.round(faith * 100) : 0;
            return `<div class="flex flex-col items-center gap-sm h-full justify-end">
              <div class="flex items-end gap-sm h-40 w-full justify-center">
                <div class="flex flex-col items-center gap-xs h-full justify-end">
                  <span class="font-mono text-mono-sm text-navy tabular-nums">${hitPct}%</span>
                  <div class="w-10 bg-primary rounded-t" style="height: ${Math.max(8, hitPct)}%"></div>
                </div>
                ${
                  faith !== null
                    ? `<div class="flex flex-col items-center gap-xs h-full justify-end">
                        <span class="font-mono text-mono-sm text-navy tabular-nums">${faith.toFixed(2)}</span>
                        <div class="w-10 bg-success rounded-t" style="height: ${Math.max(8, faithPct)}%"></div>
                      </div>`
                    : ""
                }
              </div>
              <span class="font-title text-title-sm text-navy tabular-nums">${s.chunk_size_tokens} tokens</span>
            </div>`;
          })
          .join("");
      }

      if (summaryNoteEl) {
        const hits = chunkRows.filter((r) => r.hit === true || r.hit === "True").length;
        summaryNoteEl.textContent = `${hits} Hit · ${chunkRows.length - hits} Other/Miss`;
      }

      if (rowsEl) {
        rowsEl.innerHTML = chunkRows
          .map((r, i) => {
            const isHit = r.hit === true || r.hit === "True";
            const isUnanswerable = !r.expected_file;
            const badge = isUnanswerable
              ? `<span class="inline-flex items-center px-sm py-0.5 rounded-full bg-warning-container text-on-warning-container font-label text-label-sm">${r.refusal_correct ? "Refused" : "Leak"}</span>`
              : isHit
              ? '<span class="inline-flex items-center px-sm py-0.5 rounded-full bg-success-container text-on-success-container font-label text-label-sm">Hit</span>'
              : '<span class="inline-flex items-center px-sm py-0.5 rounded-full bg-error-container text-on-error-container font-label text-label-sm">Miss</span>';
            const expectedLoc = r.expected_file
              ? `${r.expected_file}, p. ${r.expected_page}`
              : "N/A (Refusal)";
            const faithfulStr = r.faithful || "—";
            return `<tr class="hover:bg-surface-container-low/50">
              <td class="px-lg py-sm font-mono text-mono-sm text-on-surface-muted tabular-nums">${i + 1}</td>
              <td class="px-lg py-sm text-navy">${escapeHtml(r.question)}</td>
              <td class="px-lg py-sm font-mono text-mono-sm text-on-surface-variant tabular-nums">${escapeHtml(expectedLoc)}</td>
              <td class="px-lg py-sm">${badge}</td>
              <td class="px-lg py-sm text-right font-mono text-mono-sm text-navy tabular-nums">${escapeHtml(faithfulStr)}</td>
            </tr>`;
          })
          .join("");
      }

      if (mobileListEl) {
        mobileListEl.innerHTML = chunkRows
          .map(
            (r, i) => `<div class="p-md flex flex-col gap-xs">
              <div class="flex items-start justify-between gap-sm">
                <span class="font-title text-title-sm text-navy">${i + 1}. ${escapeHtml(r.question)}</span>
                <span class="px-sm py-0.5 rounded-full font-label text-label-sm shrink-0 ${r.hit ? "bg-success-container text-on-success-container" : "bg-warning-container text-on-warning-container"}">${r.expected_file ? (r.hit ? "Hit" : "Miss") : "Refusal"}</span>
              </div>
              <div class="flex items-center justify-between font-mono text-mono-sm text-on-surface-muted tabular-nums">
                <span>${escapeHtml(r.expected_file ? `${r.expected_file}, p. ${r.expected_page}` : "N/A")}</span>
                <span>${r.latency_ms} ms</span>
              </div>
            </div>`
          )
          .join("");
      }
    }

    if (runBtn) {
      runBtn.addEventListener("click", async () => {
        if (progressEl) progressEl.removeAttribute("hidden");
        runBtn.disabled = true;
        try {
          const data = await api.runEvaluation(false);
          renderEvaluation(data);
          showToast("Evaluation complete");
        } catch (err) {
          showToast(err.message, true);
        } finally {
          runBtn.disabled = false;
          if (progressEl) progressEl.setAttribute("hidden", "");
        }
      });
    }

    await refreshDocuments((id, name) => handleSidebarDelete(id, name, () => refreshDocuments()));
    try {
      const data = await api.getEvaluation();
      renderEvaluation(data);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // ---------------- SETTINGS SCREEN ----------------
  async function initSettingsScreen() {
    const topkSlider = document.getElementById("topk-slider") || document.getElementById("m-topk");
    const topkVal = document.getElementById("topk-value") || document.getElementById("m-topk-val");
    const threshSlider = document.getElementById("threshold-slider") || document.getElementById("m-thresh");
    const threshVal = document.getElementById("threshold-value") || document.getElementById("m-thresh-val");
    const modelSelect = document.getElementById("model-select");
    const metaToggle = document.getElementById("show-metadata-toggle");
    const chunkButtons = Array.from(document.querySelectorAll(".chunk-btn"));
    const clearOpenBtn = document.getElementById("clear-data-open-btn");
    const clearDialog = document.getElementById("clear-dialog");
    const clearCancelBtn = document.getElementById("clear-cancel-btn");
    const clearConfirmBtn = document.getElementById("clear-confirm-btn");

    function applyChunkSelection(tokens) {
      chunkButtons.forEach((btn) => {
        const val = Number(btn.getAttribute("data-chunk-tokens"));
        if (val === Number(tokens)) {
          btn.setAttribute("aria-pressed", "true");
          btn.className = "chunk-btn p-md rounded border-2 border-primary bg-primary-container text-center font-label text-label-lg text-on-primary-container focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue";
        } else {
          btn.setAttribute("aria-pressed", "false");
          btn.className = "chunk-btn p-md rounded border border-outline bg-surface hover:bg-surface-container-low text-center font-label text-label-lg text-navy focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-bright-blue";
        }
      });
    }

    async function saveSetting(patch) {
      try {
        const updated = await api.updateSettings(patch);
        global.localStorage.setItem(SHOW_META_STORAGE_KEY, String(updated.showMetadata));
        showToast("Settings saved");
      } catch (err) {
        showToast(err.message, true);
      }
    }

    try {
      const cfg = await api.getSettings();
      if (topkSlider) topkSlider.value = String(cfg.topK);
      if (topkVal) topkVal.textContent = String(cfg.topK);
      if (threshSlider) threshSlider.value = String(cfg.scoreThreshold);
      if (threshVal) threshVal.textContent = cfg.scoreThreshold.toFixed(2);
      if (metaToggle) metaToggle.checked = cfg.showMetadata;
      applyChunkSelection(cfg.chunkSizeTokens);
      if (modelSelect && cfg.availableModels.length) {
        modelSelect.innerHTML = cfg.availableModels
          .map(
            (m) =>
              `<option value="${escapeHtml(m.id)}" ${m.id === cfg.modelName ? "selected" : ""}>${escapeHtml(m.label)}</option>`
          )
          .join("");
      }
    } catch (err) {
      showToast(err.message, true);
    }

    if (topkSlider) {
      topkSlider.addEventListener("input", () => {
        if (topkVal) topkVal.textContent = topkSlider.value;
      });
      topkSlider.addEventListener("change", () => saveSetting({ topK: Number(topkSlider.value) }));
    }

    if (threshSlider) {
      threshSlider.addEventListener("input", () => {
        if (threshVal) threshVal.textContent = parseFloat(threshSlider.value).toFixed(2);
      });
      threshSlider.addEventListener("change", () =>
        saveSetting({ scoreThreshold: Number(threshSlider.value) })
      );
    }

    chunkButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const tokens = Number(btn.getAttribute("data-chunk-tokens"));
        applyChunkSelection(tokens);
        saveSetting({ chunkSizeTokens: tokens });
      });
    });

    if (modelSelect) {
      modelSelect.addEventListener("change", () => saveSetting({ modelName: modelSelect.value }));
    }

    if (metaToggle) {
      metaToggle.addEventListener("change", () => saveSetting({ showMetadata: metaToggle.checked }));
    }

    if (clearOpenBtn && clearDialog) {
      clearOpenBtn.addEventListener("click", () => clearDialog.removeAttribute("hidden"));
    }
    if (clearCancelBtn && clearDialog) {
      clearCancelBtn.addEventListener("click", () => clearDialog.setAttribute("hidden", ""));
    }
    if (clearConfirmBtn && clearDialog) {
      clearConfirmBtn.addEventListener("click", async () => {
        clearDialog.setAttribute("hidden", "");
        try {
          await api.clearAllData();
          global.localStorage.removeItem(SESSION_STORAGE_KEY);
          showToast("All workspace data cleared");
          await refreshDocuments();
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    await refreshDocuments((id, name) => handleSidebarDelete(id, name, () => refreshDocuments()));
  }

  global.showToast = showToast;

  document.addEventListener("DOMContentLoaded", () => {
    setupMobileDrawer();
    const screen = document.body?.getAttribute("data-screen") || "";
    if (screen === "chat") initChatScreen();
    else if (screen === "documents") initDocumentsScreen();
    else if (screen === "evaluation") initEvaluationScreen();
    else if (screen === "settings") initSettingsScreen();
  });
})(window);
