import { getConfig, loadLocalCsvFaqs, upsertFaqsToPinecone } from "../_lib/store.js";

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const { pineconeApiKey, pineconeIndex } = getConfig(body);
  if (!pineconeApiKey) {
    return res.status(400).json({ error: "PINECONE_API_KEY is required to sync FAQs to Pinecone." });
  }
  try {
    const faqs = loadLocalCsvFaqs(true);
    const synced = await upsertFaqsToPinecone(faqs, pineconeApiKey, pineconeIndex);
    return res.status(200).json({ synced, index: pineconeIndex });
  } catch (err) {
    return res.status(400).json({ error: err.message });
  }
}
