import base64, io, json, re, shutil, tempfile, time, urllib.parse, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
HISTORY = HERE / "history"  # past analyses, stays on this PC (ignored by git)
MAIN = {"Caries": 0.20, "Broken Down Teeth": 0.25, "Missing Teeth": 0.25,
        "Wisdom Teeth": 0.25, "Root Canal": 0.25, "Dental Crown": 0.25}
EXTRA = {"Malaligned": 0.25, "Bone Loss": 0.25, "impacted tooth": 0.25,
         "Periapical lesion": 0.25, "Fracture teeth": 0.25}

# model class name (lowercase, letters/digits only) -> app finding name
ALIAS = {
    "apicalperiodontitis": "Periapical lesion", "periapicallesion": "Periapical lesion",
    "decay": "Caries", "caries": "Caries",
    "wisdomtooth": "Wisdom Teeth", "wisdomteeth": "Wisdom Teeth",
    "missingtooth": "Missing Teeth", "missingteeth": "Missing Teeth",
    "rootcanalfilling": "Root Canal", "rootcanal": "Root Canal",
    "porcelaincrown": "Dental Crown", "dentalcrown": "Dental Crown",
    "impactedtooth": "impacted tooth", "brokendownteeth": "Broken Down Teeth",
    "malaligned": "Malaligned", "boneloss": "Bone Loss", "fractureteeth": "Fracture teeth",
    "dentalfilling": "Filling", "implant": "Implant", "ceramicbridge": "Bridge",
    "rootpiece": "Broken Down Teeth", "retainedroot": "Broken Down Teeth",  # align.pt: only a root left
}


def norm(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def load(name):
    path = HERE / name
    if not path.exists():
        print("Model nahi mila (skip):", name)
        return None
    print("Model load:", name)
    try:
        return YOLO(str(path))
    except Exception as e:  # e.g. align.pt needs the "dill" package
        print("Model load nahi hua (skip):", name, "-", e)
        return None


# Which model gives each finding, and its minimum score. Only the FIRST model in the
# list that is present in the folder is used (the rest are fallbacks), so one finding
# never comes from two models. Chosen from precision/recall on the labelled X-rays
# (Roboflow test set, 200 images). Cut-offs are set high on purpose: the owner prefers
# showing fewer findings over showing wrong ones (precision over recall).
SOURCE = {
    "Caries":            [("dental9.pt", 0.60), ("best.pt", 0.50)],
    "Periapical lesion": [("align.pt", 0.60), ("dental9.pt", 0.70)],
    "Wisdom Teeth":      [("dental9.pt", 0.50), ("best.pt", 0.50)],
    "Missing Teeth":     [("best.pt", 0.50), ("dental9.pt", 0.50)],
    "Root Canal":        [("best.pt", 0.50), ("dental9.pt", 0.50)],
    "Dental Crown":      [("dental9.pt", 0.50), ("best.pt", 0.50)],  # dental9 more precise on outside tests
    "Broken Down Teeth": [("best.pt", 0.50), ("align.pt", 0.50)],
    "Filling":           [("dental9.pt", 0.50)],
    "Implant":           [("dental9.pt", 0.50)],
    "Bridge":            [("dental9.pt", 0.50)],
    "impacted tooth":    [("dental3.pt", 0.50), ("align.pt", 0.60)],
    "Malaligned":        [("align.pt", 0.60)],
    "Bone Loss":         [("align.pt", 0.60)],
    "Fracture teeth":    [("align.pt", 0.60)],
}
ALL_SOURCES = {"Broken Down Teeth"}  # findings taken from every listed model, not just the first
MISSING_PROOF = 0.30  # a model "Missing" box this strong is needed to show a numbering gap
OPTS = {"dental9.pt": {"imgsz": 1280}, "best.pt": {"imgsz": 1280}, "dental3.pt": {"imgsz": 640}, "align.pt": {}}
LOADED = {f: load(f) for f in OPTS}
CUT = {}  # file -> {finding: min score}
for finding, choices in SOURCE.items():
    for file, cut in choices:
        m = LOADED[file]
        if m is not None and finding in {ALIAS.get(norm(n)) for n in m.names.values()}:
            CUT.setdefault(file, {})[finding] = cut
            if finding not in ALL_SOURCES:
                break
MODELS = []
for file, cuts in CUT.items():
    print("   ", file, "->", ", ".join(f"{k} {v:.2f}" for k, v in sorted(cuts.items())))
    MODELS.append((LOADED[file], OPTS[file], cuts, set(cuts)))
teeth = load("yolo26s-seg-teeth.pt")
if not MODELS:
    raise SystemExit("Koi detection model (dental9.pt / best.pt / dental3.pt / align.pt) folder mein nahi.")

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


def predict(model, opts, minimum, own, img):
    """Findings above their cut-off, plus weaker "Missing" boxes kept only as proof for gaps()."""
    found, proof = [], []
    for b in model.predict(img, conf=0.2, verbose=False, **opts)[0].boxes:
        cls, score = ALIAS.get(norm(model.names[int(b.cls)])), float(b.conf)
        need = minimum.get(cls, minimum.get("*", 0.25)) if isinstance(minimum, dict) else minimum
        if cls in own and score >= need:
            found.append({"cls": cls, "score": score, "box": b.xyxy[0].tolist(),
                          "src": Path(model.ckpt_path).name})
        if cls == "Missing Teeth" and score >= MISSING_PROOF:
            proof.append({"score": score, "box": b.xyxy[0].tolist(), "src": Path(model.ckpt_path).name})
    return found, proof


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / small if small else 0


def merge_same(found):
    """One spot found by two models (same finding, boxes overlap) is kept once, higher score."""
    kept = []
    for f in sorted(found, key=lambda f: -(f["score"] or 0)):
        if not any(k["cls"] == f["cls"] and overlap(k["box"], f["box"]) > 0.5 for k in kept):
            kept.append(f)
    return kept


USE_GAPS = True
OTHER_SIDE = {"1": "2", "2": "1", "3": "4", "4": "3"}


def gaps(numbers, found, proof):
    """Possible missing teeth: a hole in the tooth numbering (wisdom teeth skipped) AND a
    model "Missing" box at that spot. Both are needed, so one weak signal shows nothing."""
    if len(numbers) < 20:  # too few teeth found: probably not a usable panoramic
        return []
    covers = [f["box"] for f in found if f["cls"] in ("Implant", "Bridge")]
    out = []
    for q in "1234":
        # image left is the patient's right: quadrants 1 and 4 run toward -x, 2 and 3 toward +x
        back = -1 if q in "14" else 1
        for t in range(1, 8):
            n = q + str(t)
            if n in numbers:
                continue
            front = OTHER_SIDE[q] + "1" if t == 1 else q + str(t - 1)
            behind = q + str(t + 1)
            if t == 7:
                if front not in numbers:
                    continue
                a = numbers[front]
                w = a[2] - a[0]
                if behind in numbers:
                    b = numbers[behind]
                    box = [min(a[2], b[2]), min(a[1], b[1]), max(a[0], b[0]), max(a[3], b[3])]
                elif back < 0:
                    box = [a[0] - w, a[1], a[0], a[3]]
                else:
                    box = [a[2], a[1], a[2] + w, a[3]]
            else:
                if front not in numbers or behind not in numbers:
                    continue
                a, b = numbers[front], numbers[behind]
                left, right = (a, b) if a[0] < b[0] else (b, a)
                m = 0.25 * ((a[2] - a[0]) + (b[2] - b[0])) / 2  # neighbours may lean into the gap
                box = [left[2] - m, min(a[1], b[1]), right[0] + m, max(a[3], b[3])]
            if box[2] <= box[0] or any(overlap(box, c) > 0.3 for c in covers):
                continue
            here = [p for p in proof if overlap(box, p["box"]) > 0.3]
            if here:
                p = max(here, key=lambda p: p["score"])
                out.append({"cls": "Missing Teeth", "score": p["score"], "box": p["box"], "tooth": n,
                            "gap": True, "src": p["src"] + " + numbering"})
    return out


def analyze(img):
    # models get the plain grayscale image, not the filtered one
    runs = [predict(*m, img) for m in MODELS]
    found = merge_same([f for r in runs for f in r[0]])
    proof = [p for r in runs for p in r[1]]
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
        if numbers and f["cls"] not in ("Missing Teeth", "Bone Loss", "Bridge"):
            n, share = max(((n, overlap(f["box"], box)) for n, box in numbers.items()),
                           key=lambda x: x[1])
            if share > 0.5:
                f["tooth"] = n
    # one row per finding per tooth (e.g. two roots of one molar marked separately)
    seen, kept = set(), []
    for f in sorted(found, key=lambda f: -f["score"]):
        # a Crown and a Filling on one tooth (from different models): keep the stronger one
        kind = "Crown/Filling" if f["cls"] in ("Dental Crown", "Filling") else f["cls"]
        key = (kind, f.get("tooth"))
        if key[1] is None:
            # no tooth number: skip it if the same finding already sits on that spot
            if any(k["cls"] == f["cls"] and overlap(k["box"], f["box"]) > 0.3 for k in kept):
                continue
            kept.append(f)
        elif key not in seen:
            seen.add(key)
            kept.append(f)
    found = kept
    holes = gaps(numbers, found, proof) if USE_GAPS else []
    # model "Missing" boxes stay as a backup, unless a numbering gap already marks that spot
    found = [f for f in found if not (f["cls"] == "Missing Teeth" and
                                      any(overlap(f["box"], h["box"]) > 0.3 for h in holes))]
    return found + holes, numbers, masks


class App(BaseHTTPRequestHandler):
    def send(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def entry(self):
        """history/<id> folder from a /history/<id>[/...] path, or None"""
        parts = urllib.parse.urlparse(self.path).path.strip("/").split("/")
        if len(parts) >= 2 and parts[0] == "history" and re.fullmatch(r"[0-9-]+", parts[1]):
            d = HISTORY / parts[1]
            if d.is_dir():
                return d, parts[2:]
        return None, None

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/history":
            items = []
            for d in sorted(HISTORY.glob("*"), reverse=True):
                try:
                    meta = json.loads((d / "result.json").read_text(encoding="utf-8"))
                    items.append({"id": d.name, "date": meta["date"], "name": meta["name"],
                                  "count": len(meta["found"])})
                except Exception:
                    pass
            return self.send(json.dumps(items).encode(), "application/json")
        d, rest = self.entry()
        if d is not None:
            if rest == ["image.png"]:
                return self.send((d / "image.png").read_bytes(), "image/png")
            meta = json.loads((d / "result.json").read_text(encoding="utf-8"))
            meta["image"] = "data:image/png;base64," + base64.b64encode((d / "image.png").read_bytes()).decode()
            return self.send(json.dumps(meta).encode(), "application/json")
        self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_DELETE(self):
        d, _ = self.entry()
        if d is None:
            return self.send_error(404)
        shutil.rmtree(d)
        self.send(b"{}", "application/json")

    def do_POST(self):
        try:
            data = self.rfile.read(int(self.headers["Content-Length"]))
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
            img = ImageOps.grayscale(img).convert("RGB")
            found, numbers, masks = analyze(img)
            shown, used = enhance(img)
            buf = io.BytesIO()
            shown.save(buf, format="PNG")
            result = {"found": found, "teeth": numbers, "masks": masks, "matlab": used,
                      "name": urllib.parse.unquote(self.headers.get("X-Filename", "x-ray")),
                      "date": time.strftime("%Y-%m-%d %H:%M")}
            # keep every analysis on this PC only: history/<time>/image.png + result.json
            d = HISTORY / (time.strftime("%Y%m%d-%H%M%S-") + str(time.time_ns() % 1000000))
            d.mkdir(parents=True)
            (d / "image.png").write_bytes(buf.getvalue())
            (d / "result.json").write_text(json.dumps(result), encoding="utf-8")
            result["id"] = d.name
            result["image"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            self.send(json.dumps(result).encode(), "application/json")
        except Exception as e:
            print("Error:", e)
            self.send_error(500, str(e).encode("ascii", "replace").decode())


print("Open http://127.0.0.1:8000  (band karne ke liye Ctrl+C)")
server = ThreadingHTTPServer(("127.0.0.1", 8000), App)
webbrowser.open("http://127.0.0.1:8000")
server.serve_forever()
