import { rateAdminQuery, requireAuth } from "../../_lib/store.js";

export default function handler(req, res) {
  if (!requireAuth(req, res, true)) return;
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  const ok = rateAdminQuery(body.query_id, body.rating, body.notes || "");
  return res.status(ok ? 200 : 404).json({ ok });
}
