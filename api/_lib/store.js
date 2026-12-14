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

async function pineconeControl(pathUrl, apiKey, options = {}) {
  const res = await fetch(`https://api.pinecone.io${pathUrl}`, {
    ...options,
    headers: {
      "Api-Key": apiKey,
      "Content-Type": "application/json",
      "X-Pinecone-API-Version": "2025-01",
      ...(options.headers || {}),
    },
  });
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
  const res = await fetch(`https://${host}/query`, {
    method: "POST",
    headers: { "Api-Key": apiKey, "Content-Type": "application/json" },
    body: JSON.stringify({
      vector: queryVec,
      topK,
      includeMetadata: true,
      namespace: NAMESPACE,
    }),
  });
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

export async function callGeminiPrompt(prompt, apiKey) {
  if (!apiKey) return null;
  // 1. Try Gemini Interactions API (as used with gemini-4-hydrogen)
  for (const model of [GEMINI_MODEL, "gemini-2.5-flash"]) {
    try {
      const res = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/interactions?key=${encodeURIComponent(apiKey)}`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-goog-api-key": apiKey,
          },
          body: JSON.stringify({ model, input: prompt }),
        }
      );
      if (res.ok) {
        const data = await res.json();
        const text =
          data.output_text ||
          data.outputs?.find((o) => o.text)?.text ||
          data.candidates?.[0]?.content?.parts?.[0]?.text;
        if (text && text.trim()) return text.trim();
      }
    } catch {
      // try next endpoint
    }
  }
  // 2. Try standard generateContent API
  for (const model of [GEMINI_MODEL, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]) {
    try {
      const res = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-goog-api-key": apiKey,
          },
          body: JSON.stringify({
            contents: [{ parts: [{ text: prompt }] }],
          }),
        }
      );
      if (res.ok) {
        const data = await res.json();
        const text = data.candidates?.[0]?.content?.parts?.[0]?.text?.trim();
        if (text) return text;
      }
    } catch {
      // try next model
    }
  }
  return null;
}

export async function handleGreeting(question, apiKey) {
  const prompt =
    "You are a friendly College Helpdesk Assistant. Reply in 1 short, warm sentence to this greeting and invite the student to ask about college services or an uploaded PDF.\n" +
    `Student: ${question}\nReply:`;
  const reply = await callGeminiPrompt(prompt, apiKey);
  return {
    answer:
      reply ||
      "Hello! I am your College Helpdesk Assistant. Ask me about admissions, academics, placements, scholarships, exams, campus facilities, or upload a PDF to ask questions from it.",
    score: 1.0,
    category: "General",
    matched_question: null,
    confident: true,
    ambiguous: false,
    corrections: {},
    method: "pinecone",
    rag_used: Boolean(reply),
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
