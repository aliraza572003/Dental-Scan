import io, json, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).parent
model = YOLO(str(HERE / "best.pt"))
MIN = {"Caries": 0.20}  # other classes use 0.25


class App(BaseHTTPRequestHandler):
    def send(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        try:
            data = self.rfile.read(int(self.headers["Content-Length"]))
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
            img = ImageOps.grayscale(img).convert("RGB")
            res = model.predict(img, imgsz=1280, conf=0.2, verbose=False)[0]
            found = [{"cls": model.names[int(b.cls)], "score": float(b.conf),
                      "box": b.xyxy[0].tolist()} for b in res.boxes]
            found = [f for f in found if f["score"] >= MIN.get(f["cls"], 0.25)]
            self.send(json.dumps(found).encode(), "application/json")
        except Exception as e:
            self.send_error(500, str(e))


print("Open http://127.0.0.1:8000  (band karne ke liye Ctrl+C)")
server = ThreadingHTTPServer(("127.0.0.1", 8000), App)
webbrowser.open("http://127.0.0.1:8000")
server.serve_forever()
