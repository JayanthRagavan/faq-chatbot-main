import { getAdminKbSuggestions, requireAuth } from "../../_lib/store.js";

export default function handler(req, res) {
  if (!requireAuth(req, res, true)) return;
  return res.status(200).json({ suggestions: getAdminKbSuggestions() });
}
