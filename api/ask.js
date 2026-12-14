import {
  buildFallbackResponse,
  contextualizeQuery,
  correctQuerySpelling,
  ensurePineconeSeeded,
  generateGeminiRag,
  getCachedResponse,
  getConfig,
  getSessionFromReq,
  handleGreeting,
  isGreeting,
  loadLocalCsvFaqs,
  logUnknownQuestion,
  polaritySafeAnswer,
  queryPinecone,
  recordAnalyticsQuery,
  scoreTfidfCosine,
  setCachedResponse,
} from "./_lib/store.js";

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const tStart = Date.now();
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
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

    // Run Pinecone semantic query + local TF-IDF cosine scoring
    const tfidfMap = scoreTfidfCosine(corrected);
    let semanticMatches = await queryPinecone(corrected, pineconeApiKey, pineconeIndex, Math.max(topK, 10));
    if (semanticMatches.length === 0) {
      await ensurePineconeSeeded(pineconeApiKey, pineconeIndex);
      semanticMatches = await queryPinecone(corrected, pineconeApiKey, pineconeIndex, Math.max(topK, 10));
    }

    // Merge Pinecone semantic candidates + top TF-IDF lexical candidates
    const candidateMap = new Map();
    for (const m of semanticMatches) {
      candidateMap.set(m.id, { ...m, sem: Math.max(0, Math.min(1, Number(m.score || 0))) });
    }
    const topLexIds = [...tfidfMap.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6);
    if (topLexIds.length > 0) {
      const allFaqs = new Map(loadLocalCsvFaqs(true).map((f) => [f.id, f]));
      for (const [id] of topLexIds) {
        if (!candidateMap.has(id) && allFaqs.has(id)) {
          const f = allFaqs.get(id);
          candidateMap.set(id, { ...f, sem: 0 });
        }
      }
    }

    const candidates = [...candidateMap.values()];
    const maxSem = candidates.reduce((acc, c) => Math.max(acc, c.sem), 0);
    const maxLex = candidates.reduce((acc, c) => Math.max(acc, Number(tfidfMap.get(c.id) || 0)), 0);
    const dynamicAlpha = Math.min(0.85, Math.max(0.45, 0.68 + 0.25 * (maxSem - maxLex)));

    // Compute Reciprocal Rank Fusion (RRF) across semantic & lexical rankings
    const semRankMap = new Map(
      [...candidates].sort((a, b) => b.sem - a.sem).map((c, idx) => [c.id, idx + 1])
    );
    const lexRankMap = new Map(
      [...candidates]
        .sort((a, b) => (tfidfMap.get(b.id) || 0) - (tfidfMap.get(a.id) || 0))
        .map((c, idx) => [c.id, idx + 1])
    );
    const rrfMax = 2 / 61;

    const sortedCandidates = candidates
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

    // Eliminate duplicate answers
    const matches = [];
    const seenAnswers = new Set();
    for (const item of sortedCandidates) {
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
        // Fallback to polarity-safe shortened retrieved FAQ answer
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
    if (!history) {
      setCachedResponse(cacheKey, payload);
    }
    recordAnalyticsQuery(question, payload, threshold, sessionId, requestId, userId);
    return res.status(200).json(payload);
  } catch (err) {
    return res.status(500).json({ error: err.message || "Query failed" });
  }
}
