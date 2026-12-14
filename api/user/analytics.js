import { getUserAnalytics, requireAuth } from "../_lib/store.js";

export default function handler(req, res) {
  const sess = requireAuth(req, res, false);
  if (!sess) return;
  return res.status(200).json(getUserAnalytics(sess.user_id));
}
