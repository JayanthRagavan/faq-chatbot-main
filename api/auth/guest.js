import { createVercelGuest } from "../_lib/store.js";

export default function handler(req, res) {
  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });
  const body = typeof req.body === "string" ? JSON.parse(req.body || "{}") : req.body || {};
  return res.status(200).json(createVercelGuest(body.display_name || "Guest Student"));
}
