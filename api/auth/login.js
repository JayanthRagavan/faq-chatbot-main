import { loginVercelUser } from "../_lib/store.js";

export default function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  try {
    return res.status(200).json(loginVercelUser(body.username, body.password));
  } catch (err) {
    return res.status(401).json({ error: err.message });
  }
}
