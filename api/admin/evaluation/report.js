import {
  buildVercelEvalPdf,
  getAdminEvaluationMetrics,
  getAdminKbSuggestions,
  getAnalyticsDomains,
  getAnalyticsSummary,
  requireAuth,
} from "../../_lib/store.js";

export default function handler(req, res) {
  if (!requireAuth(req, res, true)) return;
  const { range = "all", start = "", end = "" } = req.query || {};
  const pdf = buildVercelEvalPdf(
    getAnalyticsSummary(range, start, end),
    getAnalyticsDomains(range, start, end),
    getAdminEvaluationMetrics(range, start, end),
    getAdminKbSuggestions()
  );
  res.setHeader("Content-Type", "application/pdf");
  res.setHeader("Content-Disposition", 'attachment; filename="rag_evaluation_report.pdf"');
  return res.status(200).send(pdf);
}
