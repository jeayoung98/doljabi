"""Serve this folder on 127.0.0.1:8765; POST /save writes holds_route.json here."""
import http.server, json, pathlib, functools

ROOT = pathlib.Path(__file__).parent   # videos.json + images from holdclick_prep.py go here


class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/save":
            return self.send_error(404)
        body = self.rfile.read(int(self.headers["Content-Length"]))
        json.loads(body)                                  # reject anything that is not JSON
        (ROOT / "holds_route.json").write_bytes(body)
        self.send_response(204); self.end_headers()


http.server.ThreadingHTTPServer(("127.0.0.1", 8765), functools.partial(H, directory=str(ROOT))).serve_forever()
