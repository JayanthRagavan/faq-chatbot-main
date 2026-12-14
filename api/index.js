import path from "node:path";
import {
  addQueryCommunication,
  buildFallbackResponse,
  buildVercelEvalPdf,
  clearUnknownQuestions,
  contextualizeQuery,
  correctQuerySpelling,
  createVercelGuest,
  deleteFaqFromPinecone,
  ensurePineconeSeeded,
  generateGeminiRag,
  getAdminEvaluationMetrics,
  getAdminKbSuggestions,
  getAdminUserActivity,
  getAnalyticsDomainQueries,
  getAnalyticsDomains,
  getAnalyticsKeywordQueries,
  getAnalyticsKeywords,
  getAnalyticsSummary,
  getAnalyticsTrends,
  getAnalyticsUnanswered,
  getCachedResponse,
  getConfig,
  getQueryCommunications,
  getSessionFromReq,
  getUnknownQuestions,
  getUserAnalytics,
  handleGreeting,
  isGreeting,
  loadLocalCsvFaqs,
  logUnknownQuestion,
  loginVercelUser,
  markAdminKbResolved,
  nextFaqId,
  parseCsv,
  polaritySafeAnswer,
  queryPinecone,
  queryPineconeBatch,
  rateAdminQuery,
  recordAnalyticsQuery,
  registerVercelUser,
  requireAuth,
  scoreTfidfCosine,
  setCachedResponse,
  upsertFaqsToPinecone,
  upsertPdfToPinecone,
} from "./_lib/store.js";

function parseBody(req) {
  if (!req.body) return {};
  if (typeof req.body === "string") {
    try {
      return JSON.parse(req.body || "{}");
    } catch {
      return {};
    }
  }
  return req.body;
}

let pineconeSeedChecked = false;

export default async function handler(req, res) {
  const url = new URL(req.url, `http://${req.headers.host || "localhost"}`);
  const pathname = url.pathname;
  const qs = Object.fromEntries(url.searchParams.entries());
  const method = req.method || "GET";

  // Health & Status
  if (pathname === "/api/health") {
    return res.status(200).json({ status: "ok", runtime: "vercel" });
  }

  if (pathname === "/api/status" || pathname === "/api/settings" || pathname === "/api/reload") {
    const { pineconeApiKey, pineconeIndex, geminiApiKey } = getConfig();
    const faqs = loadLocalCsvFaqs(true);
    const categories = [...new Set(faqs.map((f) => f.category))].sort();
    return res.status(200).json({
      method: "pinecone",
      requested_method: "pinecone",
      threshold: 0.28,
      default_thresholds: { pinecone: 0.28, auto: 0.28, hybrid: 0.45, embeddings: 0.5, tfidf: 0.5 },
      faq_count: faqs.length,
      categories,
      include_smu: true,
      smu_available: true,
      use_pinecone: Boolean(pineconeApiKey),
      pinecone_active: Boolean(pineconeApiKey),
      pinecone_index: pineconeIndex,
      use_gemini: Boolean(geminiApiKey),
      gemini_active: Boolean(geminiApiKey),
      fallback_reason: pineconeApiKey ? null : "Set PINECONE_API_KEY in Vercel Environment Variables.",
    });
  }

  // Auth
  if (pathname === "/api/auth/login" && method === "POST") {
    const body = parseBody(req);
    try {
      return res.status(200).json(loginVercelUser(body.username, body.password));
    } catch (err) {
      return res.status(401).json({ error: err.message });
    }
  }

  if (pathname === "/api/auth/register" && method === "POST") {
    const body = parseBody(req);
    try {
      return res.status(201).json(registerVercelUser(body.username, body.password, body.display_name));
    } catch (err) {
      return res.status(400).json({ error: err.message });
    }
  }

  if (pathname === "/api/auth/guest" && method === "POST") {
    const body = parseBody(req);
    return res.status(200).json(createVercelGuest(body.display_name || "Guest Student"));
  }

  if (pathname === "/api/auth/me") {
    const sess = getSessionFromReq(req);
    if (!sess) return res.status(401).json({ error: "Not signed in." });
    return res.status(200).json(sess);
  }

  // User Analytics
  if (pathname === "/api/user/analytics") {
    const sess = requireAuth(req, res, false);
    if (!sess) return;
    return res.status(200).json(getUserAnalytics(sess.user_id));
  }

  // Linked Query Communications (User <-> Admin)
  if (pathname === "/api/query/communications" && method === "GET") {
    const sess = requireAuth(req, res, false);
    if (!sess) return;
    const uid = sess.role === "Staff / Admin" ? null : sess.user_id;
    return res.status(200).json({ threads: getQueryCommunications(uid) });
  }

  if (pathname === "/api/query/communicate" && method === "POST") {
    const sess = requireAuth(req, res, false);
    if (!sess) return;
    const body = parseBody(req);
    try {
      const comm = addQueryCommunication(
        String(body.query_id || ""),
        sess.user_id,
        sess.role || "Student",
        sess.display_name || sess.username || "User",
        String(body.message || "")
      );
      return res.status(201).json(comm);
    } catch (err) {
      return res.status(err.status || 400).json({ error: err.message });
    }
  }

  // Ask
  if (pathname === "/api/ask" && method === "POST") {
    const tStart = Date.now();
    const body = parseBody(req);
    const question = (body.question || "").trim();
    if (!question) return res.status(400).json({ error: "Question is required." });

    const threshold = body.threshold != null ? Number(body.threshold) : 0.28;
    const topK = Number(body.top_k || 4);
    const history = Array.isArray(body.history) ? body.history : null;
    const sessionId = String(body.session_id || "");
    const requestId = String(body.request_id || "");
    const sess = getSessionFromReq(req);
    const userId = sess?.user_id || String(body.user_id || "guest");
    const { pineconeApiKey, pineconeIndex, geminiApiKey } = getConfig(body);

    if (isGreeting(question)) {
      const greetingRes = await handleGreeting(question, geminiApiKey);
      recordAnalyticsQuery(question, greetingRes, threshold, sessionId, requestId, userId);
      return res.status(200).json({ ...greetingRes, cache_hit: false, latency_ms: Date.now() - tStart });
    }
    if (!pineconeApiKey) {
      return res.status(400).json({ error: "PINECONE_API_KEY is not configured in Vercel Environment Variables." });
    }

    try {
      const effectiveQuery = contextualizeQuery(question, history);
      const { corrected, corrections } = correctQuerySpelling(effectiveQuery);
      const cacheKey = `${corrected.toLowerCase()}|${threshold.toFixed(2)}|${topK}|${Boolean(geminiApiKey)}`;
      if (!history) {
        const cached = getCachedResponse(cacheKey);
        if (cached) {
          const cachedOut = { ...cached, cache_hit: true, latency_ms: Date.now() - tStart };
          recordAnalyticsQuery(question, cachedOut, threshold, sessionId, requestId, userId);
          return res.status(200).json(cachedOut);
        }
      }

      const tfidfMap = scoreTfidfCosine(corrected);
      let semanticMatches = [];
      try {
        semanticMatches = await queryPinecone(corrected, pineconeApiKey, pineconeIndex, Math.max(topK, 10));
        if (semanticMatches.length === 0 && !pineconeSeedChecked) {
          pineconeSeedChecked = true;
          await ensurePineconeSeeded(pineconeApiKey, pineconeIndex);
          semanticMatches = await queryPinecone(corrected, pineconeApiKey, pineconeIndex, Math.max(topK, 10));
        } else if (semanticMatches.length > 0) {
          pineconeSeedChecked = true;
        }
      } catch {
        semanticMatches = [];
      }

      const candidateMap = new Map();
      for (const m of semanticMatches) {
        candidateMap.set(m.id, { ...m, sem: Math.max(0, Math.min(1, Number(m.score || 0))) });
      }
      const topLexIds = [...tfidfMap.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6);
      if (topLexIds.length > 0) {
        const allFaqs = new Map(loadLocalCsvFaqs(true).map((f) => [f.id, f]));
        for (const [id] of topLexIds) {
          if (!candidateMap.has(id) && allFaqs.has(id)) {
            candidateMap.set(id, { ...allFaqs.get(id), sem: 0 });
          }
        }
      }

      const candidates = [...candidateMap.values()];
      const maxSem = candidates.reduce((acc, c) => Math.max(acc, c.sem), 0);
      const maxLex = candidates.reduce((acc, c) => Math.max(acc, Number(tfidfMap.get(c.id) || 0)), 0);
      const dynamicAlpha = Math.min(0.85, Math.max(0.45, 0.68 + 0.25 * (maxSem - maxLex)));
      const semRankMap = new Map([...candidates].sort((a, b) => b.sem - a.sem).map((c, i) => [c.id, i + 1]));
      const lexRankMap = new Map(
        [...candidates].sort((a, b) => (tfidfMap.get(b.id) || 0) - (tfidfMap.get(a.id) || 0)).map((c, i) => [c.id, i + 1])
      );
      const rrfMax = 2 / 61;

      const sorted = candidates
        .map((m) => {
          const sem = m.sem;
          const lex = Math.max(0, Math.min(1, Number(tfidfMap.get(m.id) || 0)));
          const linear = lex > 0 && sem > 0 ? dynamicAlpha * sem + (1 - dynamicAlpha) * lex : Math.max(sem, lex * 0.85);
          const rrf = (1 / (60 + (semRankMap.get(m.id) || 99)) + 1 / (60 + (lexRankMap.get(m.id) || 99))) / rrfMax;
          const hybrid = 0.92 * linear + 0.08 * (linear * rrf);
          return {
            id: m.id,
            category: m.category,
            question: m.question,
            answer: m.answer,
            score: Number(hybrid.toFixed(4)),
            semantic_score: Number(sem.toFixed(4)),
            tfidf_score: Number(lex.toFixed(4)),
          };
        })
        .sort((a, b) => b.score - a.score);

      const matches = [];
      const seenAnswers = new Set();
      for (const item of sorted) {
        const key = item.answer.trim().toLowerCase();
        if (seenAnswers.has(key)) continue;
        seenAnswers.add(key);
        matches.push(item);
        if (matches.length >= topK) break;
      }

      const best = matches[0];
      const bestScore = best?.score ?? 0;
      const confident = Boolean(best) && bestScore >= threshold && bestScore > 0;
      const ambiguous = confident && matches.length > 1 && bestScore - matches[1].score < 0.05;

      if (!confident) {
        logUnknownQuestion(question, bestScore);
        const fb = buildFallbackResponse(matches, threshold);
        fb.corrections = corrections;
        fb.cache_hit = false;
        fb.latency_ms = Date.now() - tStart;
        recordAnalyticsQuery(question, fb, threshold, sessionId, requestId, userId);
        return res.status(200).json(fb);
      }

      let answer = polaritySafeAnswer(question, best.question, best.answer);
      let ragUsed = false;
      if (geminiApiKey) {
        try {
          const synthesized = await generateGeminiRag(corrected, matches.slice(0, 2), geminiApiKey);
          if (synthesized) {
            answer = synthesized;
            ragUsed = true;
          }
        } catch {
          // fallback
        }
      }

      const payload = {
        answer,
        score: Number(bestScore.toFixed(4)),
        semantic_score: best.semantic_score,
        tfidf_score: best.tfidf_score,
        category: best.category,
        matched_question: best.question,
        confident: true,
        ambiguous,
        corrections,
        method: "hybrid",
        rag_used: ragUsed,
        cache_hit: false,
        latency_ms: Date.now() - tStart,
        top_matches: matches,
      };
      if (!history) setCachedResponse(cacheKey, payload);
      recordAnalyticsQuery(question, payload, threshold, sessionId, requestId, userId);
      return res.status(200).json(payload);
    } catch (err) {
      return res.status(500).json({ error: err.message || "Query failed" });
    }
  }

  // Upload PDF
  if (pathname === "/api/upload-pdf" && method === "POST") {
    const body = parseBody(req);
    const filename = (body.filename || "document.pdf").trim();
    const dataBase64 = (body.dataBase64 || "").trim();
    if (!dataBase64) return res.status(400).json({ error: "PDF file content is required." });
    const { pineconeApiKey, pineconeIndex } = getConfig(body);
    if (!pineconeApiKey) return res.status(400).json({ error: "PINECONE_API_KEY is not configured." });
    try {
      const cleanB64 = dataBase64.includes(",") ? dataBase64.split(",").pop() : dataBase64;
      const result = await upsertPdfToPinecone(filename, Buffer.from(cleanB64, "base64"), pineconeApiKey, pineconeIndex);
      return res.status(200).json({ ...result, index: pineconeIndex });
    } catch (err) {
      return res.status(400).json({ error: err.message || "PDF upload failed." });
    }
  }

  // FAQs CRUD
  if (pathname === "/api/faqs") {
    const { pineconeApiKey, pineconeIndex } = getConfig();
    const faqs = loadLocalCsvFaqs(false);
    if (method === "GET") return res.status(200).json({ faqs });
    const body = parseBody(req);
    if (!pineconeApiKey) return res.status(400).json({ error: "PINECONE_API_KEY is required." });
    try {
      if (method === "POST") {
        const category = (body.category || "").trim();
        const question = (body.question || "").trim();
        const answer = (body.answer || "").trim();
        if (!category || !question || !answer) return res.status(400).json({ error: "All fields are required." });
        const newId = nextFaqId(faqs, category);
        await upsertFaqsToPinecone([{ id: newId, category, question, answer }], pineconeApiKey, pineconeIndex);
        return res.status(201).json({ id: newId });
      }
      if (method === "PUT") {
        const id = (body.id || "").trim();
        const category = (body.category || "").trim();
        const question = (body.question || "").trim();
        const answer = (body.answer || "").trim();
        if (!id || !category || !question || !answer) return res.status(400).json({ error: "All fields are required." });
        await upsertFaqsToPinecone([{ id, category, question, answer }], pineconeApiKey, pineconeIndex);
        return res.status(200).json({ ok: true });
      }
      if (method === "DELETE") {
        const id = (qs.id || "").trim();
        if (!id) return res.status(400).json({ error: "FAQ ID is required." });
        await deleteFaqFromPinecone(id, pineconeApiKey, pineconeIndex);
        return res.status(200).json({ ok: true });
      }
    } catch (err) {
      return res.status(400).json({ error: err.message });
    }
  }

  // Pinecone Sync
  if (pathname === "/api/pinecone/sync" && method === "POST") {
    const body = parseBody(req);
    const { pineconeApiKey, pineconeIndex } = getConfig(body);
    if (!pineconeApiKey) return res.status(400).json({ error: "PINECONE_API_KEY is required." });
    try {
      const synced = await upsertFaqsToPinecone(loadLocalCsvFaqs(true), pineconeApiKey, pineconeIndex);
      return res.status(200).json({ synced, index: pineconeIndex });
    } catch (err) {
      return res.status(400).json({ error: err.message });
    }
  }

  // Unknown Log
  if (pathname === "/api/unknown") {
    if (method === "DELETE") {
      clearUnknownQuestions();
      return res.status(200).json({ ok: true });
    }
    return res.status(200).json({ rows: getUnknownQuestions() });
  }

  // Staff Test-Set Evaluation
  if (pathname === "/api/evaluate" && method === "POST") {
    const body = parseBody(req);
    const threshold = Number(body.threshold ?? 0.28);
    const { pineconeApiKey, pineconeIndex } = getConfig(body);
    if (!pineconeApiKey) return res.status(400).json({ error: "PINECONE_API_KEY is required." });
    try {
      const rows = parseCsv(path.join(process.cwd(), "evaluation", "test_set.csv"));
      const detailed = [];
      const errors = [];
      const metrics = { ins: 0, oos: 0, top1: 0, top3: 0, correct: 0, wrong: 0, false_fb: 0, oos_ok: 0, decisions_ok: 0, n: rows.length };
      const byType = { paraphrase: [0, 0], spelling: [0, 0], ambiguous: [0, 0], out_of_scope: [0, 0] };
      const batchMatches = await queryPineconeBatch(
        rows.map((r) => r.query),
        pineconeApiKey,
        pineconeIndex,
        3
      );
      for (let i = 0; i < rows.length; i++) {
        const r = rows[i];
        const expected = new Set((r.expected || "").split("|"));
        const matches = batchMatches[i] || [];
        const t1 = matches[0] || { id: "-", question: "-", score: 0 };
        const answered = t1.score >= threshold && t1.score > 0;
        let outcome;
        if (expected.has("OUT")) {
          metrics.oos++;
          outcome = !answered ? "refused (correct)" : "answered out-of-scope (wrong)";
          if (!answered) metrics.oos_ok++;
        } else {
          metrics.ins++;
          if (expected.has(t1.id)) metrics.top1++;
          if (matches.some((m) => expected.has(m.id))) metrics.top3++;
          if (!answered) {
            outcome = "false fallback";
            metrics.false_fb++;
          } else if (expected.has(t1.id)) {
            outcome = "correct";
            metrics.correct++;
          } else {
            outcome = "wrong answer";
            metrics.wrong++;
          }
        }
        const ok = outcome === "correct" || outcome === "refused (correct)";
        if (byType[r.type]) {
          byType[r.type][0]++;
          if (ok) byType[r.type][1]++;
        }
        const item = { query: r.query, type: r.type, expected: [...expected].sort().join("/"), best_match: `${t1.id} - ${t1.question}`, score: Number(t1.score.toFixed(2)), outcome };
        detailed.push(item);
        if (!ok) errors.push(item);
      }
      metrics.decisions_ok = metrics.correct + metrics.oos_ok;
      return res.status(200).json({
        method: "pinecone",
        threshold,
        metrics,
        breakdown: Object.entries(byType).map(([type, [total, correct]]) => ({ type, total, correct })),
        errors,
        detailed,
      });
    } catch (err) {
      return res.status(500).json({ error: err.message });
    }
  }

  // Admin Analytics, Evaluation & KB Improvement (Auth required)
  if (pathname.startsWith("/api/admin/")) {
    if (!requireAuth(req, res, true)) return;
    const range = qs.range || "all";
    const start = qs.start || "";
    const end = qs.end || "";

    if (pathname === "/api/admin/analytics/summary") return res.status(200).json(getAnalyticsSummary(range, start, end));
    if (pathname === "/api/admin/analytics/domains") return res.status(200).json({ domains: getAnalyticsDomains(range, start, end) });
    if (pathname === "/api/admin/analytics/users") return res.status(200).json({ users: getAdminUserActivity(range, start, end) });
    if (pathname.startsWith("/api/admin/analytics/domain/")) {
      const dom = decodeURIComponent(pathname.slice("/api/admin/analytics/domain/".length));
      return res.status(200).json(getAnalyticsDomainQueries(dom, qs.sort || "recent", Number(qs.page || 1), Number(qs.page_size || 25), range, start, end));
    }
    if (pathname === "/api/admin/analytics/keywords") {
      return res.status(200).json({ keywords: getAnalyticsKeywords(qs.domain || "All", range, start, end, Number(qs.limit || 10)) });
    }
    if (pathname.startsWith("/api/admin/analytics/keyword/")) {
      const kw = decodeURIComponent(pathname.slice("/api/admin/analytics/keyword/".length));
      return res.status(200).json(getAnalyticsKeywordQueries(kw, range, start, end));
    }
    if (pathname === "/api/admin/analytics/trends") return res.status(200).json(getAnalyticsTrends(range, start, end));
    if (pathname === "/api/admin/analytics/unanswered") return res.status(200).json({ domains: getAnalyticsUnanswered(range, start, end) });
    if (pathname === "/api/admin/evaluation/metrics") return res.status(200).json(getAdminEvaluationMetrics(range, start, end));
    if (pathname === "/api/admin/evaluation/rate" && method === "POST") {
      const body = parseBody(req);
      const ok = rateAdminQuery(body.query_id, body.rating, body.notes || "");
      return res.status(ok ? 200 : 404).json({ ok });
    }
    if (pathname === "/api/admin/evaluation/report.pdf" || pathname === "/api/admin/evaluation/report") {
      const pdf = buildVercelEvalPdf(
        getAnalyticsSummary(range, start, end),
        getAnalyticsDomains(range, start, end),
        getAdminEvaluationMetrics(range, start, end),
        getAdminKbSuggestions()
      );
      res.setHeader("Content-Type", "application/pdf");
      res.setHeader("Content-Disposition", 'attachment; filename="rag_evaluation_report.pdf"');
      return res.status(200).send(pdf);
    }
    if (pathname === "/api/admin/kb/suggestions") return res.status(200).json({ suggestions: getAdminKbSuggestions() });
    if (pathname === "/api/admin/communications") return res.status(200).json({ threads: getQueryCommunications() });
    if (pathname === "/api/admin/kb/resolve" && method === "POST") {
      const body = parseBody(req);
      const category = (body.category || "").trim();
      const question = (body.question || "").trim();
      const answer = (body.answer || "").trim();
      if (!category || !question || !answer) return res.status(400).json({ error: "All fields are required." });
      const { pineconeApiKey, pineconeIndex } = getConfig();
      const newId = nextFaqId(loadLocalCsvFaqs(false), category);
      if (pineconeApiKey) {
        await upsertFaqsToPinecone([{ id: newId, category, question, answer }], pineconeApiKey, pineconeIndex);
      }
      if (body.query_id) markAdminKbResolved(body.query_id);
      return res.status(201).json({ id: newId });
    }
  }

  return res.status(404).json({ error: `Unknown API route: ${pathname}` });
}
