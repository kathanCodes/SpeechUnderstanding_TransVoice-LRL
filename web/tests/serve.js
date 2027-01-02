// Serves the page with the headers from vercel.json, so that tests see the same rules as visitors.
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const TYPES = {
  ".css": "text/css",
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".json": "application/json",
  ".mp3": "audio/mpeg",
  ".svg": "image/svg+xml",
};
const PORT = Number(process.env.PORT ?? 4190);

const config = JSON.parse(await readFile(join(ROOT, "vercel.json"), "utf8"));
const headers = Object.fromEntries(config.headers[0].headers.map(({ key, value }) => [key, value]));

createServer(async (request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  const path = join(ROOT, normalize(pathname === "/" ? "/index.html" : pathname));
  const type = TYPES[extname(path)];
  try {
    const content = type && path.startsWith(ROOT) ? await readFile(path) : null;
    if (!content) throw new Error("not served");
    response.writeHead(200, { ...headers, "Content-Type": type }).end(content);
  } catch {
    response.writeHead(404, headers).end("Not found");
  }
}).listen(PORT, () => console.log(`http://localhost:${PORT}`));
