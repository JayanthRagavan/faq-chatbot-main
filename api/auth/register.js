import { registerVercelUser } from "../_lib/store.js";

export default function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  try {
    return res.status(201).json(registerVercelUser(body.username, body.password, body.display_name));
  } catch (err) {
    return res.status(400).json({ error: err.message });
  }
}
