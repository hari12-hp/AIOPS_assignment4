"""Tiny local webhook sink for demonstrating the Prometheus -> Alertmanager pipeline."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = {"unparsed_body": body.decode("utf-8", errors="replace")[:2000]}
        print(json.dumps({"path": self.path, "alertmanager_payload": payload}, indent=2), flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"received":true}')

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Local alert webhook sink is running. POST /alerts to deliver a test alert.\n")

    def log_message(self, fmt, *args):
        print("alert-sink: " + (fmt % args), flush=True)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 5001), Handler).serve_forever()
