import {
  buildFallbackResponse,
  ensurePineconeSeeded,
  generateGeminiRag,
  getConfig,
  handleGreeting,
  isGreeting,
  logUnknownQuestion,
  queryPinecone,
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
    let matches = await queryPinecone(question, pineconeApiKey, pineconeIndex, topK);
    if (matches.length === 0) {
      await ensurePineconeSeeded(pineconeApiKey, pineconeIndex);
      matches = await queryPinecone(question, pineconeApiKey, pineconeIndex, topK);
    }

    const best = matches[0];
    const bestScore = best?.score ?? 0;
    const confident = Boolean(best) && bestScore >= threshold && bestScore > 0;
    const ambiguous = confident && matches.length > 1 && bestScore - matches[1].score < 0.05;

    if (!confident) {
      logUnknownQuestion(question, bestScore);
      return res.status(200).json(buildFallbackResponse(matches, threshold));
    }

    let answer = shortenAnswer(best.answer);
    let ragUsed = false;
    if (geminiApiKey) {
      try {
        const synthesized = await generateGeminiRag(question, matches.slice(0, 3), geminiApiKey);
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
      category: best.category,
      matched_question: best.question,
      confident: true,
      ambiguous,
      corrections: {},
      method: "pinecone",
      rag_used: ragUsed,
      top_matches: matches,
    });
  } catch (err) {
    return res.status(500).json({ error: err.message || "Query failed" });
  }
}
