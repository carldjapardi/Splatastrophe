import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re

root = Path(__file__).resolve().parent

class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        match = re.fullmatch(r"/out/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+\.(?:png|json))", self.path)
        if not match or match[1] in {".", ".."}:
            self.send_error(400)
            return
        out = root / "out" / match[1] / match[2]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(201)
        self.end_headers()

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=4175)
args = parser.parse_args()
Handler.extensions_map = {**Handler.extensions_map, ".mjs": "text/javascript", ".sog": "application/octet-stream"}
ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=root)).serve_forever()
