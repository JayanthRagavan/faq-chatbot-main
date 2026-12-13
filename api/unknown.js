import { clearUnknownQuestions, getUnknownQuestions } from "./_lib/store.js";

export default function handler(req, res) {
  if (req.method === "DELETE") {
    clearUnknownQuestions();
    return res.status(200).json({ ok: true });
  }
  return res.status(200).json({ rows: getUnknownQuestions() });
}
