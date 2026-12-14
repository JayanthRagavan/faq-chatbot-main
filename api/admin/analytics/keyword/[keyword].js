import { getAnalyticsKeywordQueries, requireAuth } from "../../../_lib/store.js";

export default function handler(req, res) {
  if (!requireAuth(req, res, true)) return;
  const { keyword = "", range = "all", start = "", end = "" } = req.query || {};
  return res.status(200).json(getAnalyticsKeywordQueries(decodeURIComponent(keyword), range, start, end));
}
