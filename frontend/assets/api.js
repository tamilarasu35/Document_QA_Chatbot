/**
 * Thin client-side API adapter connecting the Stitch DocQA HTML frontend
 * to the FastAPI backend and normalizing payloads for UI components.
 */
(function (global) {
  "use strict";

  function getApiBaseUrl() {
    try {
      const apiParam = new URLSearchParams(global.location.search).get("api");
      if (apiParam) {
        const cleaned = apiParam.replace(/\/+$/, "");
        global.localStorage.setItem("docqa_api_url", cleaned);
        return cleaned;
      }
    } catch (_err) {
      // Ignore URL/storage errors
    }
    if (global.DOCQA_API_URL) {
      return String(global.DOCQA_API_URL).replace(/\/+$/, "");
    }
    try {
      const saved = global.localStorage.getItem("docqa_api_url");
      if (saved) return saved.replace(/\/+$/, "");
    } catch (_err) {
      // Ignore storage restrictions
    }
    return "http://localhost:8000";
  }

  async function requestJson(path, options) {
    const url = `${getApiBaseUrl()}${path}`;
    let response;
    try {
      response = await fetch(url, options);
    } catch (networkErr) {
      throw new Error(`Cannot reach API at ${getApiBaseUrl()}: ${networkErr.message}`);
    }

    let payload = null;
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      payload = await response.json();
    } else {
      const text = await response.text();
      payload = text ? { detail: text } : null;
    }

    if (!response.ok) {
      const detail =
        (payload && typeof payload === "object" && payload.detail) ||
        `Request failed (${response.status})`;
      const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      err.status = response.status;
      throw err;
    }
    return payload;
  }

  function normalizeStatus(status) {
    const s = String(status || "processing").toLowerCase();
    if (s === "ready") return "Ready";
    if (s === "failed") return "Failed";
    return "Processing";
  }

  function formatDate(isoString) {
    if (!isoString) return "—";
    const d = new Date(isoString);
    if (Number.isNaN(d.getTime())) return String(isoString);
    return d.toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
      year: "numeric",
    });
  }

  function adaptDocument(doc) {
    return {
      docId: doc.doc_id,
      fileName: doc.file_name,
      status: String(doc.status || "").toLowerCase(),
      statusLabel: normalizeStatus(doc.status),
      pageCount: Number(doc.page_count || 0),
      chunkCount: doc.chunk_count === undefined || doc.chunk_count === null ? null : Number(doc.chunk_count),
      errorMessage: doc.error_message || null,
      uploadedAt: doc.uploaded_at || null,
      uploadedDateLabel: formatDate(doc.uploaded_at),
      duplicate: Boolean(doc.duplicate),
    };
  }

  function adaptAskResponse(data) {
    const latencyMs = Number(data.latency_ms || 0);
    const totalTokens = Number(
      data.total_tokens !== undefined
        ? data.total_tokens
        : Number(data.input_tokens || 0) + Number(data.output_tokens || 0)
    );
    const costUsd = Number(data.cost_usd || 0);
    const latencyStr = `${(latencyMs / 1000).toFixed(2)} s`;
    const tokensStr = `${totalTokens.toLocaleString()} tokens`;
    const costStr = `$${costUsd.toFixed(4)}`;

    return {
      messageId: data.message_id,
      answer: data.answer || "",
      refused: Boolean(data.refused),
      citations: (data.citations || []).map((c) => ({
        fileName: c.file_name,
        pageNumber: Number(c.page_number),
      })),
      sources: (data.sources || []).map((s, idx) => ({
        rank: Number(s.rank || idx + 1),
        fileName: s.file_name,
        pageNumber: Number(s.page_number),
        score: Number(s.score || 0),
        text: s.text || "",
      })),
      bestScore: Number(data.best_score || 0),
      latencyMs,
      totalTokens,
      costUsd,
      metaLabel: `${latencyStr}, ${tokensStr}, ${costStr}`,
      compactMetaLabel: `${latencyStr} · ${totalTokens.toLocaleString()} tok · ${costStr}`,
    };
  }

  const DocQaApi = {
    getApiBaseUrl,
    adaptDocument,
    adaptAskResponse,

    async getHealth() {
      return requestJson("/health");
    },

    async getDocuments() {
      const rows = await requestJson("/documents");
      return (rows || []).map(adaptDocument);
    },

    async uploadDocument(file) {
      const formData = new FormData();
      formData.append("file", file, file.name);
      const data = await requestJson("/documents", {
        method: "POST",
        body: formData,
      });
      return adaptDocument(data);
    },

    async deleteDocument(docId) {
      return requestJson(`/documents/${encodeURIComponent(docId)}`, {
        method: "DELETE",
      });
    },

    async reindexDocument(docId) {
      const data = await requestJson(`/documents/${encodeURIComponent(docId)}/reindex`, {
        method: "POST",
      });
      return adaptDocument(data);
    },

    getDocumentFileUrl(docId, pageNumber) {
      const base = `${getApiBaseUrl()}/documents/${encodeURIComponent(docId)}/file`;
      return pageNumber ? `${base}#page=${Number(pageNumber)}` : base;
    },

    async createSession(title) {
      const data = await requestJson("/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: title || "New chat" }),
      });
      return {
        sessionId: data.session_id,
        title: data.title,
        createdAt: data.created_at,
      };
    },

    async getSession(sessionId) {
      const data = await requestJson(`/sessions/${encodeURIComponent(sessionId)}`);
      return {
        sessionId: data.session_id,
        title: data.title,
        createdAt: data.created_at,
      };
    },

    async renameSession(sessionId, title) {
      const data = await requestJson(`/sessions/${encodeURIComponent(sessionId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      });
      return {
        sessionId: data.session_id,
        title: data.title,
        createdAt: data.created_at,
      };
    },

    async getSessionMessages(sessionId) {
      const rows = await requestJson(`/sessions/${encodeURIComponent(sessionId)}/messages`);
      return (rows || []).map((m) => ({
        messageId: m.message_id,
        sessionId: m.session_id,
        role: m.role,
        content: m.content,
        feedback: m.feedback || "none",
        createdAt: m.created_at,
      }));
    },

    async askQuestion({ sessionId, question, fileName, topK, scoreThreshold }) {
      const body = {
        session_id: sessionId,
        question,
      };
      if (fileName) body.file_name = fileName;
      if (topK !== undefined && topK !== null) body.top_k = Number(topK);
      if (scoreThreshold !== undefined && scoreThreshold !== null) {
        body.score_threshold = Number(scoreThreshold);
      }

      const data = await requestJson("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      return adaptAskResponse(data);
    },

    async sendFeedback(messageId, feedback) {
      return requestJson(`/messages/${encodeURIComponent(messageId)}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ feedback }),
      });
    },

    async getSettings() {
      const data = await requestJson("/settings");
      return {
        topK: Number(data.top_k ?? 5),
        scoreThreshold: Number(data.score_threshold ?? 0.35),
        chunkSizeTokens: Number(data.chunk_size_tokens ?? 500),
        modelName: String(data.model_name || ""),
        showMetadata: data.show_metadata !== false,
        availableModels: data.available_models || [],
      };
    },

    async updateSettings(settings) {
      const body = {};
      if (settings.topK !== undefined) body.top_k = Number(settings.topK);
      if (settings.scoreThreshold !== undefined) {
        body.score_threshold = Number(settings.scoreThreshold);
      }
      if (settings.chunkSizeTokens !== undefined) {
        body.chunk_size_tokens = Number(settings.chunkSizeTokens);
      }
      if (settings.modelName !== undefined) body.model_name = String(settings.modelName);
      if (settings.showMetadata !== undefined) {
        body.show_metadata = Boolean(settings.showMetadata);
      }
      const data = await requestJson("/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      return {
        topK: Number(data.top_k ?? 5),
        scoreThreshold: Number(data.score_threshold ?? 0.35),
        chunkSizeTokens: Number(data.chunk_size_tokens ?? 500),
        modelName: String(data.model_name || ""),
        showMetadata: data.show_metadata !== false,
        availableModels: data.available_models || [],
      };
    },

    async clearAllData() {
      return requestJson("/data/clear", { method: "POST" });
    },

    async getEvaluation() {
      return requestJson("/evaluation");
    },

    async runEvaluation(useJudge) {
      return requestJson("/evaluation/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_judge: Boolean(useJudge) }),
      });
    },
  };

  global.DocQaApi = DocQaApi;
})(typeof window !== "undefined" ? window : globalThis);
