"""Tiny local demo server for ToolScout.

Serves demo.html and proxies /api/shortlist to the live Cloud Run service,
adding the API key server-side (so the key is not exposed in the page and
there is no browser CORS problem). Standard library only.

The API key is read from the API_KEY env var, or from the local
deploy/.deploy_demo_env file (which is gitignored); it is not stored here.

Run:  python deploy/demo/demo_server.py
Then open:  http://localhost:8080
"""
import http.server
import json
import os
import urllib.request
import urllib.error

LIVE = os.environ.get(
    "LIVE_URL",
    "https://toolscout-579014486308.europe-west1.run.app",
).rstrip("/") + "/v1/shortlist"
HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "8080"))


def _load_key():
    """API key from the API_KEY env var, else the local (gitignored)
    deploy/.deploy_demo_env file. Never hardcode a key here."""
    k = os.environ.get("API_KEY")
    if k:
        return k
    env_file = os.path.join(os.path.dirname(HERE), ".deploy_demo_env")
    if os.path.exists(env_file):
        for line in open(env_file, encoding="utf-8"):
            if line.strip().startswith("API_KEY="):
                return line.strip().split("=", 1)[1].strip()
    return ""


KEY = _load_key()


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "demo.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/ready":
            base = LIVE.rsplit("/v1/shortlist", 1)[0]
            try:
                with urllib.request.urlopen(base + "/readyz", timeout=15) as r:
                    self._send(r.status, r.read())
            except Exception as e:  # noqa: BLE001
                self._send(502, json.dumps({"error": str(e)}))
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/shortlist":
            self._send(404, '{"error":"not found"}')
            return
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        req = urllib.request.Request(
            LIVE, data=raw, method="POST",
            headers={"Content-Type": "application/json", "X-API-Key": KEY},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())
        except Exception as e:  # noqa: BLE001
            self._send(502, json.dumps({"error": str(e)}))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"ToolScout demo -> http://localhost:{PORT}")
    print(f"Proxying live service: {LIVE}")
    if not KEY:
        print("WARNING: no API key (set API_KEY env var or deploy/.deploy_demo_env)")
    http.server.HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
