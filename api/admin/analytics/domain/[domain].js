import { getAnalyticsDomainQueries, requireAuth } from "../../../_lib/store.js";

export default function handler(req, res) {
  if (!requireAuth(req, res, true)) return;
  const { domain = "", sort = "recent", page = "1", page_size = "25", range = "all", start = "", end = "" } =
    req.query || {};
  return res
    .status(200)
    .json(getAnalyticsDomainQueries(decodeURIComponent(domain), sort, Number(page), Number(page_size), range, start, end));
}
