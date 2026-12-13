import { getConfig, loadLocalCsvFaqs } from "./_lib/store.js";

export default async function handler(req, res) {
  const { pineconeApiKey, pineconeIndex, geminiApiKey } = getConfig();
  const faqs = loadLocalCsvFaqs(true);
  const categories = [...new Set(faqs.map((f) => f.category))].sort();
  res.status(200).json({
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
    fallback_reason: pineconeApiKey ? null : "Set PINECONE_API_KEY in Vercel Environment Variables (or sidebar) and click Sync FAQs to Pinecone.",
  });
}
