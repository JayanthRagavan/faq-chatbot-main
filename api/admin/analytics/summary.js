import { getAnalyticsSummary } from "../../_lib/store.js";

export default function handler(req, res) {
  const { range = "all", start = "", end = "" } = req.query || {};
  return res.status(200).json(getAnalyticsSummary(range, start, end));
}
