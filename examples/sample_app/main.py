"""Tiny sample web app used to exercise the CI/CD agent (standard library only)."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

APP_VERSION = os.environ.get("APP_VERSION", "dev")


def handle(path: str) -> tuple[int, dict]:
    if path in ("/", "/health"):
        return 200, {"status": "ok", "version": APP_VERSION}
    if path == "/hello":
        return 200, {"message": "Hello from the sample app"}
    return 404, {"error": "not found"}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        code, body = handle(self.path)
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
