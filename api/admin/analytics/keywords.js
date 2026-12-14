import { getAnalyticsKeywords } from "../../_lib/store.js";

export default function handler(req, res) {
  const { domain = "All", range = "all", start = "", end = "", limit = "10" } = req.query || {};
  return res.status(200).json({ keywords: getAnalyticsKeywords(domain, range, start, end, Number(limit)) });
}
