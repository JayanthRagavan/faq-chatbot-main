import {
  buildFallbackResponse,
  correctQuerySpelling,
  ensurePineconeSeeded,
  generateGeminiRag,
  getConfig,
  handleGreeting,
  isGreeting,
  logUnknownQuestion,
  queryPinecone,
  scoreTfidfCosine,
  shortenAnswer,
} from "./_lib/store.js";

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const question = (body.question || "").trim();
  if (!question) return res.status(400).json({ error: "Question is required." });

  const threshold = body.threshold != null ? Number(body.threshold) : 0.28;
  const topK = Number(body.top_k || 4);
  const { pineconeApiKey, pineconeIndex, geminiApiKey } = getConfig(body);

  if (isGreeting(question)) {
    const greetingRes = await handleGreeting(question, geminiApiKey);
    return res.status(200).json(greetingRes);
  }

  if (!pineconeApiKey) {
    return res.status(400).json({ error: "PINECONE_API_KEY is not configured in Vercel Environment Variables." });
  }

  try {
    const { corrected, corrections } = correctQuerySpelling(question);
    let semanticMatches = await queryPinecone(corrected, pineconeApiKey, pineconeIndex, Math.max(topK, 6));
    if (semanticMatches.length === 0) {
      await ensurePineconeSeeded(pineconeApiKey, pineconeIndex);
      semanticMatches = await queryPinecone(corrected, pineconeApiKey, pineconeIndex, Math.max(topK, 6));
    }

    // Hybrid re-ranking: combine Pinecone semantic similarity with fast TF-IDF cosine similarity
    const tfidfMap = scoreTfidfCosine(corrected);
    const matches = semanticMatches
      .map((m) => {
        const sem = Math.max(0, Math.min(1, Number(m.score || 0)));
        const lex = Math.max(0, Math.min(1, Number(tfidfMap.get(m.id) || 0)));
        const hybrid = lex > 0 ? 0.72 * sem + 0.28 * lex : sem;
        return { ...m, score: Number(hybrid.toFixed(4)), semantic_score: Number(sem.toFixed(4)), tfidf_score: Number(lex.toFixed(4)) };
      })
      .sort((a, b) => b.score - a.score)
      .slice(0, topK);

    const best = matches[0];
    const bestScore = best?.score ?? 0;
    const confident = Boolean(best) && bestScore >= threshold && bestScore > 0;
    const ambiguous = confident && matches.length > 1 && bestScore - matches[1].score < 0.05;

    if (!confident) {
      logUnknownQuestion(question, bestScore);
      const fb = buildFallbackResponse(matches, threshold);
      fb.corrections = corrections;
      return res.status(200).json(fb);
    }

    let answer = shortenAnswer(best.answer);
    let ragUsed = false;
    if (geminiApiKey) {
      try {
        const synthesized = await generateGeminiRag(corrected, matches.slice(0, 3), geminiApiKey);
        if (synthesized) {
          answer = synthesized;
          ragUsed = true;
        }
      } catch {
        // Fallback to shortened retrieved FAQ answer
      }
    }

    return res.status(200).json({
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
      top_matches: matches,
    });
  } catch (err) {
    return res.status(500).json({ error: err.message || "Query failed" });
  }
}
