import { getSessionFromReq } from "../_lib/store.js";

export default function handler(req, res) {
  const sess = getSessionFromReq(req);
  if (!sess) return res.status(401).json({ error: "Not signed in." });
  return res.status(200).json(sess);
}
