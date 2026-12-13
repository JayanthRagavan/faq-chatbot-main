import {
  deleteFaqFromPinecone,
  getConfig,
  loadLocalCsvFaqs,
  nextFaqId,
  upsertFaqsToPinecone,
} from "./_lib/store.js";

export default async function handler(req, res) {
  const { pineconeApiKey, pineconeIndex } = getConfig();
  const faqs = loadLocalCsvFaqs(false);

  if (req.method === "GET") {
    return res.status(200).json({ faqs });
  }

  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  if (!pineconeApiKey) {
    return res.status(400).json({ error: "PINECONE_API_KEY is required." });
  }

  try {
    if (req.method === "POST") {
      const category = (body.category || "").trim();
      const question = (body.question || "").trim();
      const answer = (body.answer || "").trim();
      if (!category || !question || !answer) {
        return res.status(400).json({ error: "Category, question and answer are all required." });
      }
      const newId = nextFaqId(faqs, category);
      await upsertFaqsToPinecone([{ id: newId, category, question, answer }], pineconeApiKey, pineconeIndex);
      return res.status(201).json({ id: newId });
    }

    if (req.method === "PUT") {
      const id = (body.id || "").trim();
      const category = (body.category || "").trim();
      const question = (body.question || "").trim();
      const answer = (body.answer || "").trim();
      if (!id || !category || !question || !answer) {
        return res.status(400).json({ error: "ID, category, question and answer are all required." });
      }
      await upsertFaqsToPinecone([{ id, category, question, answer }], pineconeApiKey, pineconeIndex);
      return res.status(200).json({ ok: true });
    }

    if (req.method === "DELETE") {
      const id = (req.query?.id || "").trim();
      if (!id) return res.status(400).json({ error: "FAQ ID is required." });
      await deleteFaqFromPinecone(id, pineconeApiKey, pineconeIndex);
      return res.status(200).json({ ok: true });
    }

    return res.status(405).json({ error: "Method not allowed" });
  } catch (err) {
    return res.status(400).json({ error: err.message });
  }
}
