import path from "node:path";
import { getConfig, parseCsv, queryPinecone } from "./_lib/store.js";

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const threshold = Number(body.threshold ?? 0.45);
  const { pineconeApiKey, pineconeIndex } = getConfig(body);
  if (!pineconeApiKey) {
    return res.status(400).json({ error: "PINECONE_API_KEY is required to run evaluation." });
  }

  try {
    const rows = parseCsv(path.join(process.cwd(), "evaluation", "test_set.csv"));
    const detailed = [];
    const errors = [];
    const metrics = { ins: 0, oos: 0, top1: 0, top3: 0, correct: 0, wrong: 0, false_fb: 0, oos_ok: 0, decisions_ok: 0, n: rows.length };
    const byType = { paraphrase: [0, 0], spelling: [0, 0], ambiguous: [0, 0], out_of_scope: [0, 0] };

    for (const r of rows) {
      const expected = new Set((r.expected || "").split("|"));
      const matches = await queryPinecone(r.query, pineconeApiKey, pineconeIndex, 3);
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
      const item = {
        query: r.query,
        type: r.type,
        expected: [...expected].sort().join("/"),
        best_match: `${t1.id} - ${t1.question}`,
        score: Number(t1.score.toFixed(2)),
        outcome,
      };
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
