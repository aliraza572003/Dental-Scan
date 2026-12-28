import base64, io, json, tempfile, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MAIN = {"Caries": 0.20, "Broken Down Teeth": 0.25, "Missing Teeth": 0.25,
        "Wisdom Teeth": 0.25, "Root Canal": 0.25, "Dental Crown": 0.25}
EXTRA = {"Malaligned": 0.25, "Bone Loss": 0.25, "impacted tooth": 0.25,
         "Periapical lesion": 0.25, "Fracture teeth": 0.25}


def load(name):
    path = HERE / name
    if not path.exists():
        print("Model nahi mila (skip):", name)
        return None
    print("Model load:", name)
    return YOLO(str(path))


main, extra, teeth = load("best.pt"), load("align.pt"), load("yolo26s-seg-teeth.pt")
if main is None:
    raise SystemExit("best.pt is folder mein honi chahiye.")

try:
    import matlab.engine
    print("MATLAB start ho raha hai...")
    engine = matlab.engine.start_matlab()
    engine.addpath(str(HERE), nargout=0)
except Exception as e:
    engine = None
    print("MATLAB ke baghair chalega:", e)


def enhance(img):
    """MATLAB filtering for the picture on screen."""
    if engine is None:
        return img, False
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = str(Path(tmp) / "in.png"), str(Path(tmp) / "out.png")
        img.save(src)
        try:
            engine.enhance_xray(src, dst, nargout=0)
            return Image.open(dst).convert("RGB"), True
        except Exception as e:
            print("MATLAB error:", e)
            return img, False


def predict(model, wanted, img, **opts):
    if model is None:
        return []
    found = []
    for b in model.predict(img, conf=0.2, verbose=False, **opts)[0].boxes:
        cls, score = model.names[int(b.cls)], float(b.conf)
        if cls in wanted and score >= wanted[cls]:
            found.append({"cls": cls, "score": score, "box": b.xyxy[0].tolist()})
    return found


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / small if small else 0


def analyze(img):
    # models get the plain grayscale image, not the filtered one
    found = predict(main, MAIN, img, imgsz=1280) + predict(extra, EXTRA, img)
    numbers, masks = {}, {}
    if teeth is not None:
        res = teeth.predict(img, imgsz=1024, conf=0.25, verbose=False)[0]
        polys = res.masks.xy if res.masks is not None else []
        for i in sorted(range(len(res.boxes)), key=lambda i: -float(res.boxes[i].conf)):
            b = res.boxes[i]
            n = str(teeth.names[int(b.cls)])
            if n not in numbers:
                numbers[n] = b.xyxy[0].tolist()
                if i < len(polys):
                    masks[n] = polys[i].tolist()
    for f in found:
        if numbers and f["cls"] not in ("Missing Teeth", "Bone Loss"):
            n, share = max(((n, overlap(f["box"], box)) for n, box in numbers.items()),
                           key=lambda x: x[1])
            if share > 0.5:
                f["tooth"] = n
    return found, numbers, masks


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
            found, numbers, masks = analyze(img)
            shown, used = enhance(img)
            buf = io.BytesIO()
            shown.save(buf, format="PNG")
            self.send(json.dumps({
                "found": found, "teeth": numbers, "masks": masks, "matlab": used,
                "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            }).encode(), "application/json")
        except Exception as e:
            print("Error:", e)
            self.send_error(500, str(e).encode("ascii", "replace").decode())


print("Open http://127.0.0.1:8000  (band karne ke liye Ctrl+C)")
server = ThreadingHTTPServer(("127.0.0.1", 8000), App)
webbrowser.open("http://127.0.0.1:8000")
server.serve_forever()
