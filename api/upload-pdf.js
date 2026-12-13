import { getConfig, upsertPdfToPinecone } from "./_lib/store.js";

export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const filename = (body.filename || "document.pdf").trim();
  const dataBase64 = (body.dataBase64 || "").trim();
  if (!dataBase64) {
    return res.status(400).json({ error: "PDF file content is required." });
  }
  const { pineconeApiKey, pineconeIndex } = getConfig(body);
  if (!pineconeApiKey) {
    return res.status(400).json({ error: "PINECONE_API_KEY is not configured in Vercel Environment Variables." });
  }

  try {
    const cleanB64 = dataBase64.includes(",") ? dataBase64.split(",").pop() : dataBase64;
    const buffer = Buffer.from(cleanB64, "base64");
    const result = await upsertPdfToPinecone(filename, buffer, pineconeApiKey, pineconeIndex);
    return res.status(200).json({ ...result, index: pineconeIndex });
  } catch (err) {
    return res.status(400).json({ error: err.message || "PDF upload failed." });
  }
}
