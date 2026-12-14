import {
  getConfig,
  loadLocalCsvFaqs,
  markAdminKbResolved,
  nextFaqId,
  requireAuth,
  upsertFaqsToPinecone,
} from "../../_lib/store.js";

export default async function handler(req, res) {
  if (!requireAuth(req, res, true)) return;
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const category = (body.category || "").trim();
  const question = (body.question || "").trim();
  const answer = (body.answer || "").trim();
  if (!category || !question || !answer) {
    return res.status(400).json({ error: "Category, question and answer are required." });
  }
  const { pineconeApiKey, pineconeIndex } = getConfig();
  const newId = nextFaqId(loadLocalCsvFaqs(false), category);
  if (pineconeApiKey) {
    await upsertFaqsToPinecone([{ id: newId, category, question, answer }], pineconeApiKey, pineconeIndex);
  }
  if (body.query_id) markAdminKbResolved(body.query_id);
  return res.status(201).json({ id: newId });
}
