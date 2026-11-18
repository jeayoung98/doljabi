"""Serves the viewer folder read-only and saves POSTed GIFs.
usage: python3 gifsrv.py <viewer dir> <scratch dir with gifcap.js> <out dir> <port>"""
import http.server, os, sys, urllib.parse

VIEW, SCR, OUT, PORT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(OUT, exist_ok=True)


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=VIEW, **k)

    def translate_path(self, path):
        p = urllib.parse.urlparse(path).path
        if p == "/gifcap.js":
            return os.path.join(SCR, "gifcap.js")
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        name = os.path.basename(q["name"][0])
        n = int(self.headers["Content-Length"])
        body = self.rfile.read(n)
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(body)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(f"saved {name} {n}".encode())


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
