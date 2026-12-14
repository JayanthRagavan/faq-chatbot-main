import { getAnalyticsDomains, requireAuth } from "../../_lib/store.js";

export default function handler(req, res) {
  if (!requireAuth(req, res, true)) return;
  const { range = "all", start = "", end = "" } = req.query || {};
  return res.status(200).json({ domains: getAnalyticsDomains(range, start, end) });
}
