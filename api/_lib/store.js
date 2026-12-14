import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

const DEFAULT_INDEX = process.env.PINECONE_INDEX_NAME || "college-faq-chatbot";
const DEFAULT_CLOUD = process.env.PINECONE_CLOUD || "aws";
const DEFAULT_REGION = process.env.PINECONE_REGION || "us-east-1";
const EMBED_MODEL = process.env.PINECONE_EMBED_MODEL || "llama-text-embed-v2";
const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-4-hydrogen";
const NAMESPACE = "faqs";

const FALLBACK_MESSAGE =
  "I am unable to answer this question. Please ask a question related to college services, or contact the college office.";

const CATEGORY_PREFIX = {
  Admissions: "ADM",
  Academics: "ACA",
  Placements: "PLC",
  Scholarships: "SCH",
  Examinations: "EXM",
  "Campus Facilities": "CMP",
};

const unknownLogMemory = [];
const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
  "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "the", "there", "this",
  "to", "was", "what", "when", "where", "which", "who", "will", "with", "you", "your",
]);

const SYNONYMS = {
  tuition: "fee",
  fees: "fee",
  course: "program",
  courses: "program",
  programme: "program",
  programmes: "program",
  degree: "program",
  degrees: "program",
  college: "university",
  uni: "university",
  dorm: "housing",
  dormitory: "housing",
  hostel: "housing",
  accommodation: "housing",
  bursary: "scholarship",
  bursaries: "scholarship",
  grant: "scholarship",
  stipend: "scholarship",
  exam: "examination",
  exams: "examination",
  test: "examination",
  marks: "result",
  grade: "result",
  grades: "result",
  job: "placement",
  jobs: "placement",
  recruit: "placement",
  recruiters: "placement",
  recruiter: "placement",
  firms: "company",
  firm: "company",
  companies: "company",
  canteen: "cafeteria",
  mess: "cafeteria",
  food: "cafeteria",
  internet: "wifi",
  "wi-fi": "wifi",
  gim: "gym",
  gymnasium: "gym",
  workout: "gym",
  doctor: "medical",
  clinic: "medical",
  recheck: "revaluation",
  rechecking: "revaluation",
};

let cachedHost = null;
let cachedDimension = 1024;
let cachedLexical = null;
const embedCache = new Map();
const responseCache = new Map();

function editDistance(a, b) {
  const m = a.length;
  const n = b.length;
  const dp = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return dp[m][n];
}

export function preprocessTokens(text) {
  const cleaned = String(text || "")
    .toLowerCase()
    .replace(/\bwi-fi\b/g, "wifi")
    .replace(/[^a-z\s]/g, " ");
  return cleaned
    .split(/\s+/)
    .filter((t) => t && !STOP_WORDS.has(t))
    .map((t) => SYNONYMS[t] || t);
}

function getLexicalIndex() {
  if (cachedLexical) return cachedLexical;
  const faqs = loadLocalCsvFaqs(true);
  const df = new Map();
  const vocab = new Set();
  const docTokens = faqs.map((f) => {
    const toks = preprocessTokens(`${f.category} ${f.question}`);
    for (const t of new Set(toks)) {
      df.set(t, (df.get(t) || 0) + 1);
      vocab.add(t);
    }
    return toks;
  });
  const N = faqs.length || 1;
  const idf = new Map();
  for (const [term, count] of df.entries()) {
    idf.set(term, Math.log((N + 1) / (count + 1)) + 1);
  }
  const docVecs = docTokens.map((toks) => {
    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    const vec = new Map();
    let normSq = 0;
    for (const [t, c] of tf.entries()) {
      const w = (1 + Math.log(c)) * (idf.get(t) || 1);
      vec.set(t, w);
      normSq += w * w;
    }
    return { vec, norm: Math.sqrt(normSq) || 1 };
  });
  cachedLexical = { faqs, idf, docVecs, vocab: [...vocab] };
  return cachedLexical;
}

export function correctQuerySpelling(query) {
  const { vocab } = getLexicalIndex();
  const corrections = {};
  const corrected = String(query || "").replace(/[A-Za-z]+/g, (orig) => {
    const low = orig.toLowerCase();
    if (low.length < 3 || STOP_WORDS.has(low) || SYNONYMS[low] || vocab.includes(low)) {
      return orig;
    }
    const maxDist = low.length <= 4 ? 1 : 2;
    let bestWord = null;
    let bestDist = maxDist + 1;
    for (const cand of vocab) {
      if (cand[0] !== low[0] || Math.abs(cand.length - low.length) > maxDist) continue;
      const d = editDistance(low, cand);
      if (d < bestDist) {
        bestDist = d;
        bestWord = cand;
      }
    }
    if (bestWord && bestDist <= maxDist) {
      corrections[orig] = bestWord;
      return bestWord;
    }
    return orig;
  });
  return { corrected, corrections };
}

export function scoreTfidfCosine(query) {
  const { faqs, idf, docVecs } = getLexicalIndex();
  const toks = preprocessTokens(query);
  if (!toks.length) return new Map();
  const tf = new Map();
  for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
  const qVec = new Map();
  let qNormSq = 0;
  for (const [t, c] of tf.entries()) {
    const w = (1 + Math.log(c)) * (idf.get(t) || 0);
    if (w > 0) {
      qVec.set(t, w);
      qNormSq += w * w;
    }
  }
  const qNorm = Math.sqrt(qNormSq);
  const scores = new Map();
  if (!qNorm) return scores;
  for (let i = 0; i < faqs.length; i++) {
    let dot = 0;
    for (const [t, qw] of qVec.entries()) {
      const dw = docVecs[i].vec.get(t);
      if (dw) dot += qw * dw;
    }
    if (dot > 0) {
      scores.set(faqs[i].id, dot / (qNorm * docVecs[i].norm));
    }
  }
  return scores;
}

export function getConfig(overrides = {}) {
  const pineconeApiKey = (overrides.pinecone_api_key || process.env.PINECONE_API_KEY || "").trim();
  const pineconeIndex = (overrides.pinecone_index || process.env.PINECONE_INDEX_NAME || DEFAULT_INDEX).trim();
  const geminiApiKey = (overrides.gemini_api_key || process.env.GEMINI_API_KEY || "").trim();
  return { pineconeApiKey, pineconeIndex, geminiApiKey };
}

export function parseCsv(filePath) {
  if (!fs.existsSync(filePath)) return [];
  const raw = fs.readFileSync(filePath, "utf-8");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    const next = raw[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && next === "\n") i++;
      row.push(field);
      if (row.some((c) => c.trim() !== "")) rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    if (row.some((c) => c.trim() !== "")) rows.push(row);
  }
  if (rows.length < 2) return [];
  const headers = rows[0].map((h) => h.trim());
  return rows.slice(1).map((cols) => {
    const obj = {};
    headers.forEach((h, idx) => {
      obj[h] = (cols[idx] ?? "").trim();
    });
    return obj;
  });
}

export function loadLocalCsvFaqs(includeSmu = true) {
  const root = process.cwd();
  const core = parseCsv(path.join(root, "data", "faqs.csv"));
  const smuPath = path.join(root, "data", "smu_faqs_preprocessed.csv");
  const smu = includeSmu && fs.existsSync(smuPath) ? parseCsv(smuPath) : [];
  const seen = new Set();
  const out = [];
  for (const r of [...core, ...smu]) {
    if (!r.question || !r.answer) continue;
    const key = r.question.trim().toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({
      id: r.id || `Q${out.length + 1}`,
      category: r.category || "General",
      question: r.question,
      answer: r.answer,
    });
  }
  return out;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 4000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function pineconeControl(pathUrl, apiKey, options = {}) {
  const res = await fetchWithTimeout(
    `https://api.pinecone.io${pathUrl}`,
    {
      ...options,
      headers: {
        "Api-Key": apiKey,
        "Content-Type": "application/json",
        "X-Pinecone-API-Version": "2025-01",
        ...(options.headers || {}),
      },
    },
    4500
  );
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    throw new Error(data.error?.message || data.message || `Pinecone error (${res.status})`);
  }
  return data;
}

export async function ensurePineconeIndex(apiKey, indexName) {
  if (!apiKey) throw new Error("PINECONE_API_KEY is not configured.");
  if (cachedHost) return { host: cachedHost, dimension: cachedDimension };

  try {
    const desc = await pineconeControl(`/indexes/${encodeURIComponent(indexName)}`, apiKey);
    cachedHost = desc.host;
    cachedDimension = desc.dimension || 1024;
    return { host: cachedHost, dimension: cachedDimension };
  } catch {
    await pineconeControl("/indexes", apiKey, {
      method: "POST",
      body: JSON.stringify({
        name: indexName,
        dimension: 1024,
        metric: "cosine",
        spec: {
          serverless: {
            cloud: DEFAULT_CLOUD,
            region: DEFAULT_REGION,
          },
        },
      }),
    });
    for (let attempt = 0; attempt < 15; attempt++) {
      await new Promise((r) => setTimeout(r, 1500));
      const desc = await pineconeControl(`/indexes/${encodeURIComponent(indexName)}`, apiKey);
      if (desc.status?.ready && desc.host) {
        cachedHost = desc.host;
        cachedDimension = desc.dimension || 1024;
        return { host: cachedHost, dimension: cachedDimension };
      }
    }
    throw new Error("Pinecone index creation timed out. Please retry in a few seconds.");
  }
}

export async function embedTexts(texts, apiKey, inputType = "passage", dimension = 1024) {
  if (inputType === "query" && texts.length === 1) {
    const cacheKey = `${dimension}:${texts[0]}`;
    if (embedCache.has(cacheKey)) {
      return [embedCache.get(cacheKey)];
    }
  }
  const model = dimension === 1024 ? EMBED_MODEL : "multilingual-e5-large";
  const payload = {
    model,
    parameters: {
      input_type: inputType,
      truncate: "END",
      ...(model === "llama-text-embed-v2" ? { dimension } : {}),
    },
    inputs: texts.map((t) => ({ text: String(t || "") })),
  };
  const data = await pineconeControl("/embed", apiKey, {
    method: "POST",
    body: JSON.stringify(payload),
  });
  const vectors = (data.data || []).map((item) => item.values);
  if (inputType === "query" && texts.length === 1 && vectors[0]) {
    const cacheKey = `${dimension}:${texts[0]}`;
    embedCache.set(cacheKey, vectors[0]);
    if (embedCache.size > 512) {
      const firstKey = embedCache.keys().next().value;
      embedCache.delete(firstKey);
    }
  }
  return vectors;
}

export function getCachedResponse(key) {
  return responseCache.get(key) || null;
}

export function setCachedResponse(key, value) {
  responseCache.set(key, value);
  if (responseCache.size > 256) {
    const firstKey = responseCache.keys().next().value;
    responseCache.delete(firstKey);
  }
}

export function contextualizeQuery(question, history) {
  if (!Array.isArray(history) || !history.length || !question) return question;
  const words = question.toLowerCase().split(/\s+/);
  const pronouns = new Set(["it", "that", "this", "they", "them", "those", "there", "more", "details", "when", "where"]);
  if (words.length <= 6 && words.some((w) => pronouns.has(w.replace(/[^a-z]/g, "")))) {
    for (let i = history.length - 1; i >= 0; i--) {
      const msg = history[i];
      if (msg?.role === "bot" && msg?.result?.matched_question) {
        return `${msg.result.matched_question} ${question}`;
      }
      if (msg?.role === "user" && msg?.content) {
        return `${msg.content} ${question}`;
      }
    }
  }
  return question;
}

export async function upsertFaqsToPinecone(faqs, apiKey, indexName) {
  const { host, dimension } = await ensurePineconeIndex(apiKey, indexName);
  const batchSize = 50;
  let total = 0;

  for (let i = 0; i < faqs.length; i += batchSize) {
    const batch = faqs.slice(i, i + batchSize);
    const texts = batch.map((f) => `${f.category}: ${f.question}`);
    const vectors = await embedTexts(texts, apiKey, "passage", dimension);
    const records = batch.map((f, idx) => ({
      id: String(f.id),
      values: vectors[idx],
      metadata: {
        category: String(f.category || "General"),
        question: String(f.question),
        answer: String(f.answer),
      },
    }));

    const res = await fetch(`https://${host}/vectors/upsert`, {
      method: "POST",
      headers: { "Api-Key": apiKey, "Content-Type": "application/json" },
      body: JSON.stringify({ vectors: records, namespace: NAMESPACE }),
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`Pinecone upsert failed: ${err}`);
    }
    total += batch.length;
  }
  return total;
}

export async function queryPinecone(question, apiKey, indexName, topK = 4) {
  const { host, dimension } = await ensurePineconeIndex(apiKey, indexName);
  const [queryVec] = await embedTexts([question], apiKey, "query", dimension);
  const res = await fetchWithTimeout(
    `https://${host}/query`,
    {
      method: "POST",
      headers: { "Api-Key": apiKey, "Content-Type": "application/json" },
      body: JSON.stringify({
        vector: queryVec,
        topK,
        includeMetadata: true,
        namespace: NAMESPACE,
      }),
    },
    4000
  );
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.message || `Pinecone query failed (${res.status})`);
  }
  return (data.matches || []).map((m) => ({
    id: String(m.id),
    score: Number(m.score || 0),
    category: String(m.metadata?.category || "General"),
    question: String(m.metadata?.question || ""),
    answer: String(m.metadata?.answer || ""),
  }));
}

export async function queryPineconeBatch(questions, apiKey, indexName, topK = 3) {
  const { host, dimension } = await ensurePineconeIndex(apiKey, indexName);
  const allVectors = [];
  for (let i = 0; i < questions.length; i += 50) {
    const chunk = questions.slice(i, i + 50);
    const vecs = await embedTexts(chunk, apiKey, "query", dimension);
    allVectors.push(...vecs);
  }
  const results = new Array(questions.length).fill(null).map(() => []);
  const concurrency = 10;
  for (let i = 0; i < allVectors.length; i += concurrency) {
    const slice = allVectors.slice(i, i + concurrency);
    const batchMatches = await Promise.all(
      slice.map(async (vec) => {
        if (!vec) return [];
        const res = await fetchWithTimeout(
          `https://${host}/query`,
          {
            method: "POST",
            headers: { "Api-Key": apiKey, "Content-Type": "application/json" },
            body: JSON.stringify({ vector: vec, topK, includeMetadata: true, namespace: NAMESPACE }),
          },
          4000
        );
        if (!res.ok) return [];
        const data = await res.json();
        return (data.matches || []).map((m) => ({
          id: String(m.id),
          score: Number(m.score || 0),
          category: String(m.metadata?.category || "General"),
          question: String(m.metadata?.question || ""),
          answer: String(m.metadata?.answer || ""),
        }));
      })
    );
    batchMatches.forEach((m, offset) => {
      results[i + offset] = m;
    });
  }
  return results;
}

export async function deleteFaqFromPinecone(faqId, apiKey, indexName) {
  const { host } = await ensurePineconeIndex(apiKey, indexName);
  const res = await fetch(`https://${host}/vectors/delete`, {
    method: "POST",
    headers: { "Api-Key": apiKey, "Content-Type": "application/json" },
    body: JSON.stringify({ ids: [String(faqId)], namespace: NAMESPACE }),
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Pinecone delete failed: ${err}`);
  }
}

export function shortenAnswer(text, maxSentences = 2, maxChars = 260) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return "";
  const sentences = clean.match(/[^.!?]+[.!?]+/g) || [clean];
  let out = sentences.slice(0, maxSentences).join(" ").trim();
  if (out.length > maxChars) {
    out = out.slice(0, maxChars - 1).trimEnd() + "…";
  }
  return out;
}

export function polaritySafeAnswer(question, matchedQuestion, rawAnswer) {
  let ans = shortenAnswer(rawAnswer);
  const hasNegation = /\b(without|no|not|never|exempt|skip|waive|dont|don't)\b/i.test(question || "");
  if (hasNegation && /^(yes|no)[.,!:\s]/i.test(ans)) {
    const stripped = ans.replace(/^(yes|no)[.,!:\s]+/i, "").trim();
    ans = matchedQuestion ? `Regarding "${matchedQuestion}": ${stripped}` : stripped;
  }
  return ans;
}

export async function ensurePineconeSeeded(apiKey, indexName) {
  const { host } = await ensurePineconeIndex(apiKey, indexName);
  const statsRes = await fetch(`https://${host}/describe_index_stats`, {
    method: "POST",
    headers: { "Api-Key": apiKey, "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  if (statsRes.ok) {
    const stats = await statsRes.json();
    const nsCount = stats.namespaces?.[NAMESPACE]?.vectorCount ?? stats.totalVectorCount ?? 0;
    if (nsCount > 0) return { seeded: false, count: nsCount };
  }
  const faqs = loadLocalCsvFaqs(true);
  const count = await upsertFaqsToPinecone(faqs, apiKey, indexName);
  return { seeded: true, count };
}

export function chunkText(text, chunkSize = 700, overlap = 100) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return [];
  const chunks = [];
  let start = 0;
  while (start < clean.length) {
    const end = Math.min(start + chunkSize, clean.length);
    chunks.push(clean.slice(start, end).trim());
    if (end >= clean.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return chunks.filter(Boolean);
}

export async function upsertPdfToPinecone(filename, buffer, apiKey, indexName) {
  const { default: pdfParse } = await import("pdf-parse/lib/pdf-parse.js");
  const parsed = await pdfParse(buffer);
  const chunks = chunkText(parsed.text || "", 700, 100);
  if (!chunks.length) {
    throw new Error("No readable text found in this PDF.");
  }
  const safeName = String(filename || "document.pdf").replace(/[^a-zA-Z0-9._-]/g, "_");
  const faqs = chunks.map((chunk, idx) => ({
    id: `doc-${safeName}-${Date.now()}-${idx + 1}`,
    category: "Uploaded Document",
    question: `Document "${filename}" (part ${idx + 1}/${chunks.length})`,
    answer: chunk,
  }));
  const count = await upsertFaqsToPinecone(faqs, apiKey, indexName);
  return { filename, chunks: count };
}

export function isGreeting(text) {
  const clean = String(text || "")
    .toLowerCase()
    .replace(/[^a-z\s]/g, "")
    .trim();
  return new Set([
    "hi",
    "hello",
    "hey",
    "hii",
    "helo",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "bye",
    "goodbye",
    "help",
    "who are you",
  ]).has(clean);
}

let cachedGeminiRoute = null;

async function tryGeminiOnce(mode, model, prompt, apiKey, timeoutMs = 2500) {
  if (mode === "interactions") {
    const res = await fetchWithTimeout(
      `https://generativelanguage.googleapis.com/v1beta/interactions?key=${encodeURIComponent(apiKey)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
        body: JSON.stringify({ model, input: prompt }),
      },
      timeoutMs
    );
    if (!res.ok) return null;
    const data = await res.json();
    const text =
      data.output_text ||
      data.outputs?.find((o) => o.text)?.text ||
      data.candidates?.[0]?.content?.parts?.[0]?.text;
    return text && text.trim() ? text.trim() : null;
  }
  const res = await fetchWithTimeout(
    `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": apiKey },
      body: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }] }),
    },
    timeoutMs
  );
  if (!res.ok) return null;
  const data = await res.json();
  const text = data.candidates?.[0]?.content?.parts?.[0]?.text?.trim();
  return text || null;
}

export async function callGeminiPrompt(prompt, apiKey) {
  if (!apiKey) return null;
  const deadline = Date.now() + 3400;

  if (cachedGeminiRoute) {
    try {
      const hit = await tryGeminiOnce(cachedGeminiRoute.mode, cachedGeminiRoute.model, prompt, apiKey, 2800);
      if (hit) return hit;
    } catch {
      cachedGeminiRoute = null;
    }
  }

  const candidates = [
    { mode: "interactions", model: GEMINI_MODEL },
    { mode: "generateContent", model: "gemini-2.5-flash" },
    { mode: "generateContent", model: "gemini-2.0-flash" },
  ];

  for (const cand of candidates) {
    const remaining = deadline - Date.now();
    if (remaining < 600) break;
    try {
      const text = await tryGeminiOnce(cand.mode, cand.model, prompt, apiKey, Math.min(2200, remaining));
      if (text) {
        cachedGeminiRoute = cand;
        return text;
      }
    } catch {
      // try next candidate
    }
  }
  return null;
}

export async function handleGreeting(question, _apiKey) {
  return {
    answer:
      "Hello! I am Vani AI, your College Helpdesk Assistant. Ask me about admissions, academics, placements, scholarships, exams, campus facilities, or upload a PDF to ask questions from it.",
    score: 1.0,
    category: "General",
    matched_question: null,
    confident: true,
    ambiguous: false,
    corrections: {},
    method: "pinecone",
    rag_used: false,
    top_matches: [],
  };
}

export async function generateGeminiRag(question, retrievedFaqs, apiKey) {
  if (!apiKey || !retrievedFaqs.length) return null;
  // Send only top-2 highest-scoring chunks (capped at 360 chars) to minimize prompt tokens & latency
  const context = retrievedFaqs
    .slice(0, 2)
    .map((item, idx) => `[${idx + 1}] (${item.category}) Q: ${item.question}\nA: ${String(item.answer || "").slice(0, 360)}`)
    .join("\n\n");

  const prompt =
    "You are an intelligent College Helpdesk Assistant. " +
    "Reply in 1 to 2 short, crisp, direct sentences using ONLY the retrieved context below. " +
    "Pay strict attention to negations (such as 'without', 'no', 'not'): if the context says a requirement is mandatory and the student asks if they can skip it, answer 'No, ...' directly. " +
    "Do not add filler, greetings, or unverified facts.\n\n" +
    `Retrieved Context:\n${context}\n\n` +
    `Student Question: ${question}\n\nShort Answer:`;

  return callGeminiPrompt(prompt, apiKey);
}

export function nextFaqId(faqs, category) {
  const prefix = CATEGORY_PREFIX[category] || "GEN";
  let maxNum = 0;
  for (const r of faqs) {
    if ((r.id || "").startsWith(prefix + "-")) {
      const n = parseInt(r.id.split("-").pop(), 10);
      if (!Number.isNaN(n) && n > maxNum) maxNum = n;
    }
  }
  return `${prefix}-${String(maxNum + 1).padStart(2, "0")}`;
}

export function logUnknownQuestion(question, score) {
  unknownLogMemory.push({
    timestamp: new Date().toISOString().slice(0, 19).replace("T", " "),
    question,
    best_score: Number(score.toFixed(4)),
  });
}

export function getUnknownQuestions() {
  return [...unknownLogMemory];
}

export function clearUnknownQuestions() {
  unknownLogMemory.length = 0;
}

export function buildFallbackResponse(matches, threshold) {
  const bestScore = matches[0]?.score ?? 0;
  return {
    answer: FALLBACK_MESSAGE,
    score: Number(bestScore.toFixed(4)),
    category: null,
    matched_question: matches[0]?.question || null,
    confident: false,
    ambiguous: false,
    corrections: {},
    method: "pinecone",
    rag_used: false,
    top_matches: bestScore >= 0.5 * threshold ? matches.slice(0, 3) : [],
  };
}

export function sendJson(res, status, payload) {
  res.status(status).json(payload);
}

// ---------------------------------------------------------------------------
// Domain-Wise Query Analytics (Serverless Store)
// ---------------------------------------------------------------------------
export const ANALYTICS_DOMAINS = [
  "Admissions",
  "Academics",
  "Placements",
  "Scholarships",
  "Examinations",
  "Campus Facilities",
  "Fees and Payments",
  "Other / Unsupported Queries",
];

const FEES_TERMS = new Set([
  "fee", "fees", "tuition", "payment", "pay", "refund", "installment",
  "dues", "receipt", "upi", "challan", "cost", "charges",
]);

const ANALYTICS_TMP_FILE = "/tmp/vani_analytics_state.json";
const analyticsRecords = [];
const queryCommunications = [];
const seenRequestIds = new Set();
const usersMap = new Map();

function loadAnalyticsState() {
  try {
    if (fs.existsSync(ANALYTICS_TMP_FILE)) {
      const raw = JSON.parse(fs.readFileSync(ANALYTICS_TMP_FILE, "utf8"));
      if (Array.isArray(raw.records)) {
        analyticsRecords.splice(0, analyticsRecords.length, ...raw.records);
      }
      if (Array.isArray(raw.comms)) {
        queryCommunications.splice(0, queryCommunications.length, ...raw.comms);
      }
    }
  } catch {
    // ignore /tmp read errors
  }
}

function saveAnalyticsState() {
  try {
    fs.writeFileSync(
      ANALYTICS_TMP_FILE,
      JSON.stringify({ records: analyticsRecords.slice(-500), comms: queryCommunications.slice(-500) }),
      "utf8"
    );
  } catch {
    // ignore /tmp write errors
  }
}

loadAnalyticsState();

const AUTH_SECRET = process.env.AUTH_SECRET || process.env.PINECONE_API_KEY || "vidhya-college-faq-secret-key";

function hashPassword(password, salt = null) {
  const s = salt || crypto.randomBytes(16).toString("hex");
  const digest = crypto.pbkdf2Sync(String(password), s, 100000, 32, "sha256").toString("hex");
  return `${s}$${digest}`;
}

function verifyPassword(password, stored) {
  if (!stored || !stored.includes("$")) return false;
  const [salt] = stored.split("$");
  return hashPassword(password, salt) === stored;
}

function ensureDefaultAdmin() {
  if (!usersMap.has("admin")) {
    const adminPass = process.env.ADMIN_PASSWORD || "admin123";
    usersMap.set("admin", {
      user_id: "usr-admin",
      username: "admin",
      display_name: "Administrator",
      role: "Staff / Admin",
      password_hash: hashPassword(adminPass),
    });
  }
}

export function signSessionToken(user) {
  const payload = Buffer.from(
    JSON.stringify({
      user_id: user.user_id,
      username: user.username,
      display_name: user.display_name,
      role: user.role,
      exp: Date.now() + 7 * 86400000,
    })
  ).toString("base64url");
  const sig = crypto.createHmac("sha256", AUTH_SECRET).update(payload).digest("base64url");
  return `${payload}.${sig}`;
}

export function verifySessionToken(token) {
  if (!token || !token.includes(".")) return null;
  const [payload, sig] = token.split(".");
  const expected = crypto.createHmac("sha256", AUTH_SECRET).update(payload).digest("base64url");
  if (sig !== expected) return null;
  try {
    const data = JSON.parse(Buffer.from(payload, "base64url").toString("utf-8"));
    if (data.exp && Date.now() > data.exp) return null;
    return data;
  } catch {
    return null;
  }
}

export function getSessionFromReq(req) {
  const auth = req.headers?.authorization || "";
  const token = auth.toLowerCase().startsWith("bearer ")
    ? auth.slice(7).trim()
    : String(req.headers?.["x-session-token"] || "").trim();
  return verifySessionToken(token);
}

export function requireAuth(req, res, adminOnly = false) {
  const sess = getSessionFromReq(req);
  if (!sess) {
    res.status(401).json({ error: "Authentication required." });
    return null;
  }
  if (adminOnly && sess.role !== "Staff / Admin") {
    res.status(403).json({ error: "Administrator access required." });
    return null;
  }
  return sess;
}

export function registerVercelUser(username, password, displayName = "") {
  ensureDefaultAdmin();
  const uname = String(username || "").trim().toLowerCase();
  if (!uname || !password) throw new Error("Username and password are required.");
  if (usersMap.has(uname)) throw new Error("Username already exists. Please sign in.");
  const user = {
    user_id: `usr-${crypto.randomBytes(5).toString("hex")}`,
    username: uname,
    display_name: String(displayName || uname).trim(),
    role: "Student",
    password_hash: hashPassword(password),
  };
  usersMap.set(uname, user);
  const out = { user_id: user.user_id, username: user.username, display_name: user.display_name, role: user.role };
  return { ...out, token: signSessionToken(out) };
}

export function loginVercelUser(username, password) {
  ensureDefaultAdmin();
  const uname = String(username || "").trim().toLowerCase();
  const user = usersMap.get(uname);
  if (!user || !verifyPassword(password, user.password_hash)) {
    throw new Error("Invalid username or password.");
  }
  const out = { user_id: user.user_id, username: user.username, display_name: user.display_name, role: user.role };
  return { ...out, token: signSessionToken(out) };
}

export function createVercelGuest(displayName = "Guest Student") {
  const uid = `guest-${crypto.randomBytes(4).toString("hex")}`;
  const out = { user_id: uid, username: uid, display_name: displayName, role: "Student" };
  return { ...out, token: signSessionToken(out) };
}

export function classifyAnalyticsDomain(question, category, confident) {
  const toks = new Set(preprocessTokens(question));
  const raw = new Set((String(question || "").toLowerCase().match(/[a-z]+/g) || []));
  for (const t of FEES_TERMS) {
    if (toks.has(t) || raw.has(t)) return "Fees and Payments";
  }
  if (confident && ANALYTICS_DOMAINS.includes(category)) return category;
  return "Other / Unsupported Queries";
}

export function extractAnalyticsKeywords(question, maxKeywords = 6) {
  const lower = String(question || "").toLowerCase();
  const keywords = [];
  const seen = new Set();
  for (const phrase of [
    "campus placements", "campus recruitment", "average package", "salary package",
    "eligibility criteria", "tuition fees", "application fee", "hall ticket",
    "admit card", "student accommodation", "medical centre", "entrance exam",
  ]) {
    if (lower.includes(phrase)) {
      keywords.push(phrase.replace(/\b\w/g, (c) => c.toUpperCase()));
      seen.add(phrase);
      for (const p of phrase.split(" ")) seen.add(SYNONYMS[p] || p);
    }
  }
  for (const tok of preprocessTokens(question)) {
    if (tok.length < 3 || seen.has(tok)) continue;
    seen.add(tok);
    keywords.push(tok.replace(/\b\w/g, (c) => c.toUpperCase()));
    if (keywords.length >= maxKeywords) break;
  }
  return keywords.slice(0, maxKeywords);
}

export function recordAnalyticsQuery(question, result, threshold = 0.28, sessionId = "", requestId = "", userId = "guest") {
  const q = String(question || "").trim();
  if (!q) return null;
  if (requestId && seenRequestIds.has(requestId)) return null;
  if (requestId) seenRequestIds.add(requestId);
  const score = Number(result?.score || 0);
  const confident = Boolean(result?.confident);
  const domain = classifyAnalyticsDomain(q, result?.category, confident);
  const keywords = extractAnalyticsKeywords(q);
  const answer_status =
    !confident ? "Unanswered" : score >= threshold + 0.1 ? "Answered" : "Low Confidence";
  const genAnswer = String(result?.answer || "");
  const qToks = new Set(preprocessTokens(q));
  const aToks = new Set(preprocessTokens(genAnswer));
  let overlap = 0;
  for (const t of qToks) if (aToks.has(t)) overlap++;
  const relevance = confident ? Number((overlap / Math.max(qToks.size, 1)).toFixed(4)) : 0;
  const rec = {
    query_id: `${Date.now()}-${analyticsRecords.length + 1}`,
    user_id: userId || "guest",
    original_query: q,
    normalized_query: preprocessTokens(q).join(" ") || q.toLowerCase(),
    domain,
    keywords,
    timestamp: new Date().toISOString().slice(0, 19).replace("T", " "),
    confidence_score: Number(score.toFixed(4)),
    answer_status,
    generated_answer: genAnswer,
    latency_ms: Number(result?.latency_ms || 0),
    answer_relevance: relevance,
    faithfulness: confident ? 1.0 : 0.0,
    manual_eval: "",
    eval_notes: "",
    kb_resolved: false,
    session_id: sessionId || "",
  };
  analyticsRecords.push(rec);
  saveAnalyticsState();
  return rec;
}

function filterByDate(records, range = "all", start = "", end = "") {
  const now = new Date();
  const r = String(range || "all").toLowerCase();
  if (r === "today") {
    const day = now.toISOString().slice(0, 10);
    return records.filter((x) => x.timestamp.startsWith(day));
  }
  if (r === "7d" || r === "last_7_days") {
    const cutoff = new Date(now.getTime() - 7 * 86400000).toISOString().slice(0, 10);
    return records.filter((x) => x.timestamp.slice(0, 10) >= cutoff);
  }
  if (r === "30d" || r === "last_30_days") {
    const cutoff = new Date(now.getTime() - 30 * 86400000).toISOString().slice(0, 10);
    return records.filter((x) => x.timestamp.slice(0, 10) >= cutoff);
  }
  if (r === "custom" && start && end) {
    return records.filter((x) => x.timestamp.slice(0, 10) >= start && x.timestamp.slice(0, 10) <= end);
  }
  return records;
}

export function getAnalyticsSummary(range, start, end) {
  const recs = filterByDate(analyticsRecords, range, start, end);
  const todayPrefix = new Date().toISOString().slice(0, 10);
  const domCounts = new Map();
  const kwCounts = new Map();
  let unanswered = 0;
  let lowConf = 0;
  for (const r of recs) {
    domCounts.set(r.domain, (domCounts.get(r.domain) || 0) + 1);
    for (const k of r.keywords) kwCounts.set(k, (kwCounts.get(k) || 0) + 1);
    if (r.answer_status === "Unanswered") unanswered++;
    if (r.answer_status === "Low Confidence") lowConf++;
  }
  const topDom = [...domCounts.entries()].sort((a, b) => b[1] - a[1])[0];
  const topKw = [...kwCounts.entries()].sort((a, b) => b[1] - a[1])[0];
  return {
    total_queries: recs.length,
    most_asked_domain: topDom?.[0] || "N/A",
    most_asked_domain_count: topDom?.[1] || 0,
    most_frequent_keyword: topKw?.[0] || "N/A",
    most_frequent_keyword_count: topKw?.[1] || 0,
    unanswered_queries: unanswered,
    low_confidence_queries: lowConf,
    queries_today: analyticsRecords.filter((x) => x.timestamp.startsWith(todayPrefix)).length,
  };
}

export function getAnalyticsDomains(range, start, end) {
  const recs = filterByDate(analyticsRecords, range, start, end);
  const counts = new Map();
  for (const r of recs) counts.set(r.domain, (counts.get(r.domain) || 0) + 1);
  const total = recs.length || 1;
  return ANALYTICS_DOMAINS.map((d) => ({
    domain: d,
    count: counts.get(d) || 0,
    percentage: recs.length ? Number(((100 * (counts.get(d) || 0)) / total).toFixed(1)) : 0,
  }));
}

export function getAnalyticsDomainQueries(domain, sort = "recent", page = 1, pageSize = 25, range, start, end) {
  const recs = filterByDate(analyticsRecords, range, start, end).filter((r) => r.domain === domain);
  const freqMap = new Map();
  for (const r of analyticsRecords) freqMap.set(r.normalized_query, (freqMap.get(r.normalized_query) || 0) + 1);
  const enriched = recs.map((r) => ({ ...r, query_frequency: freqMap.get(r.normalized_query) || 1 }));
  if (sort === "lowest_confidence") enriched.sort((a, b) => a.confidence_score - b.confidence_score);
  else if (sort === "frequent") enriched.sort((a, b) => b.query_frequency - a.query_frequency);
  else enriched.sort((a, b) => b.timestamp.localeCompare(a.timestamp));
  const offset = Math.max(0, (page - 1) * pageSize);
  return { domain, total: enriched.length, page, page_size: pageSize, queries: enriched.slice(offset, offset + pageSize) };
}

export function getAnalyticsKeywords(domain = "All", range, start, end, limit = 10) {
  const recs = filterByDate(analyticsRecords, range, start, end).filter((r) => domain === "All" || r.domain === domain);
  const counts = new Map();
  for (const r of recs) for (const k of r.keywords) counts.set(k, (counts.get(k) || 0) + 1);
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([keyword, count]) => ({ keyword, count }));
}

export function getAnalyticsKeywordQueries(keyword, range, start, end) {
  const kwLower = String(keyword || "").toLowerCase();
  const recs = filterByDate(analyticsRecords, range, start, end)
    .filter((r) => r.keywords.some((k) => k.toLowerCase() === kwLower))
    .sort((a, b) => b.timestamp.localeCompare(a.timestamp));
  return { keyword, total: recs.length, queries: recs };
}

export function getAnalyticsTrends(range, start, end) {
  const recs = filterByDate(analyticsRecords, range, start, end);
  const byDay = new Map();
  const kwCounts = new Map();
  for (const r of recs) {
    const day = r.timestamp.slice(0, 10);
    const cur = byDay.get(day) || { date: day, total: 0, issues: 0 };
    cur.total++;
    if (r.answer_status !== "Answered") cur.issues++;
    byDay.set(day, cur);
    for (const k of r.keywords) kwCounts.set(k, (kwCounts.get(k) || 0) + 1);
  }
  return {
    daily: [...byDay.values()].sort((a, b) => a.date.localeCompare(b.date)),
    top_keywords: [...kwCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([keyword, count]) => ({ keyword, count })),
  };
}

export function getAnalyticsUnanswered(range, start, end) {
  const recs = filterByDate(analyticsRecords, range, start, end);
  const map = new Map();
  for (const r of recs) {
    if (r.answer_status === "Answered") continue;
    const cur = map.get(r.domain) || { domain: r.domain, unanswered: 0, low_confidence: 0 };
    if (r.answer_status === "Unanswered") cur.unanswered++;
    else cur.low_confidence++;
    map.set(r.domain, cur);
  }
  return [...map.values()].sort((a, b) => b.unanswered + b.low_confidence - (a.unanswered + a.low_confidence));
}

export function getUserAnalytics(userId) {
  const recs = analyticsRecords.filter((r) => r.user_id === userId).slice().reverse();
  const domCounts = new Map();
  const kwCounts = new Map();
  const unanswered = [];
  let answeredCount = 0;
  let lowConfCount = 0;
  let sumConf = 0;
  let sumRel = 0;
  let sumFaith = 0;
  let sumLat = 0;
  let adminRepliesCount = 0;

  const commsByQid = new Map();
  for (const c of queryCommunications) {
    if (c.user_id !== userId) continue;
    if (!commsByQid.has(c.query_id)) commsByQid.set(c.query_id, []);
    commsByQid.get(c.query_id).push(c);
    if (c.sender_role === "Staff / Admin") adminRepliesCount++;
  }

  const enriched = recs.map((r) => {
    domCounts.set(r.domain, (domCounts.get(r.domain) || 0) + 1);
    for (const k of r.keywords) kwCounts.set(k, (kwCounts.get(k) || 0) + 1);
    if (r.answer_status === "Answered") answeredCount++;
    else if (r.answer_status === "Low Confidence") lowConfCount++;
    if (r.answer_status !== "Answered") unanswered.push(r);
    sumConf += Number(r.confidence_score || 0);
    sumRel += Number(r.answer_relevance || 0);
    sumFaith += Number(r.faithfulness || 0);
    sumLat += Number(r.latency_ms || 0);
    return { ...r, communications: commsByQid.get(r.query_id) || [] };
  });

  const total = enriched.length;
  return {
    user_id: userId,
    total_queries: total,
    answered_count: answeredCount,
    low_confidence_count: lowConfCount,
    unanswered_count: unanswered.length,
    answered_rate: total ? Number(((100 * answeredCount) / total).toFixed(1)) : 0,
    avg_confidence: total ? Number((sumConf / total).toFixed(3)) : 0,
    avg_relevance: total ? Number((sumRel / total).toFixed(3)) : 0,
    avg_faithfulness: total ? Number((sumFaith / total).toFixed(3)) : 0,
    avg_latency_ms: total ? Number((sumLat / total).toFixed(2)) : 0,
    admin_replies_count: adminRepliesCount,
    top_domains: [...domCounts.entries()].sort((a, b) => b[1] - a[1]).map(([domain, count]) => ({ domain, count })),
    domain_breakdown: ANALYTICS_DOMAINS.map((d) => ({
      domain: d,
      count: domCounts.get(d) || 0,
      percentage: total ? Number(((100 * (domCounts.get(d) || 0)) / total).toFixed(1)) : 0,
    })),
    top_keywords: [...kwCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10).map(([keyword, count]) => ({ keyword, count })),
    unanswered_queries: unanswered,
    history: enriched.slice(0, 100),
  };
}

export function getAdminUserActivity(range, start, end) {
  const recs = filterByDate(analyticsRecords, range, start, end);
  const byUser = new Map();
  for (const r of recs) {
    const cur = byUser.get(r.user_id) || {
      user_id: r.user_id,
      display_name: r.user_id,
      role: "Student",
      total_queries: 0,
      answered: 0,
      unanswered_or_low: 0,
      last_active: r.timestamp,
    };
    cur.total_queries++;
    if (r.answer_status === "Answered") cur.answered++;
    else cur.unanswered_or_low++;
    if (r.timestamp > cur.last_active) cur.last_active = r.timestamp;
    byUser.set(r.user_id, cur);
  }
  return [...byUser.values()].sort((a, b) => b.total_queries - a.total_queries);
}

export function getAdminEvaluationMetrics(range, start, end) {
  const recs = filterByDate(analyticsRecords, range, start, end).slice().reverse();
  const total = recs.length;
  if (!total) {
    return {
      total_queries: 0,
      answered_rate: 0,
      avg_confidence: 0,
      avg_relevance: 0,
      avg_faithfulness: 0,
      avg_latency_ms: 0,
      p95_latency_ms: 0,
      manual_counts: { Correct: 0, "Partially Correct": 0, Incorrect: 0, Unrated: 0 },
      queries: [],
    };
  }
  const latencies = recs.map((r) => r.latency_ms || 0).sort((a, b) => a - b);
  const p95Idx = Math.min(total - 1, Math.floor(0.95 * (total - 1)));
  const manual_counts = { Correct: 0, "Partially Correct": 0, Incorrect: 0, Unrated: 0 };
  let answered = 0;
  for (const r of recs) {
    if (r.answer_status === "Answered") answered++;
    const key = r.manual_eval || "Unrated";
    manual_counts[key] = (manual_counts[key] || 0) + 1;
  }
  return {
    total_queries: total,
    answered_rate: Number(((100 * answered) / total).toFixed(1)),
    avg_confidence: Number((recs.reduce((s, r) => s + r.confidence_score, 0) / total).toFixed(3)),
    avg_relevance: Number((recs.reduce((s, r) => s + (r.answer_relevance || 0), 0) / total).toFixed(3)),
    avg_faithfulness: Number((recs.reduce((s, r) => s + (r.faithfulness || 0), 0) / total).toFixed(3)),
    avg_latency_ms: Number((latencies.reduce((s, x) => s + x, 0) / total).toFixed(2)),
    p95_latency_ms: Number(latencies[p95Idx].toFixed(2)),
    manual_counts,
    queries: recs.slice(0, 100),
  };
}

export function rateAdminQuery(queryId, rating, notes = "") {
  const rec = analyticsRecords.find((r) => r.query_id === queryId);
  if (!rec) return false;
  rec.manual_eval = rating;
  rec.eval_notes = notes;
  saveAnalyticsState();
  return true;
}

export function getAdminKbSuggestions() {
  const map = new Map();
  for (const r of analyticsRecords) {
    if (r.kb_resolved) continue;
    if (r.answer_status === "Answered" && r.manual_eval !== "Incorrect" && r.manual_eval !== "Partially Correct") continue;
    const cur = map.get(r.normalized_query) || { ...r, frequency: 0 };
    cur.frequency++;
    map.set(r.normalized_query, cur);
  }
  return [...map.values()].sort((a, b) => b.frequency - a.frequency).slice(0, 50);
}

export function markAdminKbResolved(queryId, adminName = "Administrator") {
  const target = analyticsRecords.find((r) => r.query_id === queryId);
  if (!target) return;
  for (const r of analyticsRecords) {
    if (r.normalized_query === target.normalized_query) r.kb_resolved = true;
  }
  queryCommunications.push({
    comm_id: `comm-${Date.now()}-${queryCommunications.length + 1}`,
    query_id: target.query_id,
    user_id: target.user_id,
    sender_role: "Staff / Admin",
    sender_name: adminName,
    message: "Verified answer added to the Knowledge Base by Admin.",
    timestamp: new Date().toISOString().slice(0, 19).replace("T", " "),
  });
  saveAnalyticsState();
}

export function addQueryCommunication(queryId, senderUserId, senderRole, senderName, message) {
  const msg = String(message || "").trim();
  if (!queryId || !msg) throw new Error("query_id and message are required.");
  const target = analyticsRecords.find((r) => r.query_id === queryId);
  if (!target) throw new Error("Query record not found.");
  if (senderRole !== "Staff / Admin" && target.user_id !== senderUserId) {
    const err = new Error("You can only communicate on your own queries.");
    err.status = 403;
    throw err;
  }
  const entry = {
    comm_id: `comm-${Date.now()}-${queryCommunications.length + 1}`,
    query_id: queryId,
    user_id: target.user_id,
    sender_role: senderRole,
    sender_name: senderName,
    message: msg,
    timestamp: new Date().toISOString().slice(0, 19).replace("T", " "),
  };
  queryCommunications.push(entry);
  saveAnalyticsState();
  return entry;
}

export function getQueryCommunications(userId = null) {
  const byQid = new Map();
  for (const c of queryCommunications) {
    if (userId && c.user_id !== userId) continue;
    const rec = analyticsRecords.find((r) => r.query_id === c.query_id);
    if (!rec) continue;
    if (!byQid.has(c.query_id)) {
      byQid.set(c.query_id, {
        query_id: rec.query_id,
        user_id: rec.user_id,
        display_name: rec.user_id,
        original_query: rec.original_query,
        domain: rec.domain,
        answer_status: rec.answer_status,
        confidence_score: rec.confidence_score,
        manual_eval: rec.manual_eval || "",
        kb_resolved: Boolean(rec.kb_resolved),
        messages: [],
        needs_admin_reply: false,
      });
    }
    const thread = byQid.get(c.query_id);
    thread.messages.push(c);
    thread.needs_admin_reply = c.sender_role === "Student" && !Boolean(rec.kb_resolved);
  }
  return [...byQid.values()].sort((a, b) => {
    const ta = a.messages[a.messages.length - 1]?.timestamp || "";
    const tb = b.messages[b.messages.length - 1]?.timestamp || "";
    return tb.localeCompare(ta);
  });
}

export function buildVercelEvalPdf(summary, domains, evalMetrics, suggestions) {
  const esc = (s) => String(s || "").replace(/[^\x20-\x7e]/g, "?").replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  const lines = [
    "Vani AI - College Helpdesk RAG Evaluation Report",
    `Generated: ${new Date().toISOString().slice(0, 19).replace("T", " ")}`,
    "--------------------------------------------------------------------------",
    `Total Queries: ${evalMetrics.total_queries} | Answered Rate: ${evalMetrics.answered_rate}%`,
    `Avg Confidence: ${evalMetrics.avg_confidence} | Avg Relevance: ${evalMetrics.avg_relevance} | Faithfulness: ${evalMetrics.avg_faithfulness}`,
    `Avg Latency: ${evalMetrics.avg_latency_ms} ms | P95 Latency: ${evalMetrics.p95_latency_ms} ms`,
    `Manual Eval -> Correct: ${evalMetrics.manual_counts.Correct}, Partially Correct: ${evalMetrics.manual_counts["Partially Correct"]}, Incorrect: ${evalMetrics.manual_counts.Incorrect}`,
    "",
    "Domain Breakdown:",
    ...domains.map((d) => `  - ${d.domain}: ${d.count} (${d.percentage}%)`),
    "",
    "Unresolved / Incorrect Queries:",
    ...(suggestions.length ? suggestions.slice(0, 15).map((s, i) => `  ${i + 1}. [${s.domain}] ${s.original_query.slice(0, 65)}`) : ["  None"]),
  ];
  const cmds = ["BT", "/F1 10 Tf", "50 755 Td", "14 TL", ...lines.map((l, i) => (i === 0 ? `(${esc(l)}) Tj` : `T* (${esc(l)}) Tj`)), "ET"].join("\n");
  const objs = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [4 0 R] /Count 1 >>\nendobj\n",
    "3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    `4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>\nendobj\n`,
    `5 0 obj\n<< /Length ${cmds.length} >>\nstream\n${cmds}\nendstream\nendobj\n`,
  ];
  let pdf = "%PDF-1.4\n";
  const offsets = [0];
  for (const o of objs) {
    offsets.push(pdf.length);
    pdf += o;
  }
  const xref = pdf.length;
  pdf += `xref\n0 ${offsets.length}\n0000000000 65535 f \n`;
  for (const off of offsets.slice(1)) pdf += `${String(off).padStart(10, "0")} 00000 n \n`;
  pdf += `trailer\n<< /Size ${offsets.length} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(pdf, "latin1");
}
