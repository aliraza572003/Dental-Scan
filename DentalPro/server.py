import base64, io, json, os, re, shutil, tempfile, threading, time, unicodedata, urllib.parse, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
HISTORY = Path(os.environ.get("DENTAL_HISTORY") or HERE / "history")  # saved analyses, stays on this PC (ignored by git)
PENDING = HERE / "history" / "_unsaved"  # analysed but not saved yet (Save button moves it to HISTORY)
CONDITIONS = ("Normal", "Needs attention", "Critical")
PORT = int(os.environ.get("DENTAL_PORT", "8000"))
COUNTER = HISTORY / "_last_patient_number.txt"
# Save also copies the X-ray here: Patients/<ID>/<date> <file>/X-ray.png
PATIENTS = Path(os.environ.get("DENTAL_PATIENTS") or HERE / "Patients")


def safe(text, n=50):
    """text usable as a Windows folder name"""
    t = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(text)).strip().rstrip(".")
    return t[:n].strip() or "x"


def entry_folder(meta):
    """Patients/<ID>/<date time> <x-ray name> for one saved analysis (ID only, so a name change moves nothing)"""
    p = meta.get("patient") or {}
    stamp = str(meta.get("date", "")).replace(":", "-")
    return PATIENTS / safe(p.get("id", "") or "no-id") / safe(f"{stamp} {Path(meta.get('name', 'x-ray')).stem}", 70)


def remove_folder(rel):
    """delete a saved Patients/... folder (only inside PATIENTS) and its patient folder if now empty"""
    if not rel:
        return
    f = (PATIENTS / rel).resolve()
    if PATIENTS.resolve() not in f.parents:
        return
    shutil.rmtree(f, ignore_errors=True)
    try:
        f.parent.rmdir()  # only works when empty
    except OSError:
        pass
PID_LOCK = threading.Lock()  # two Saves at once must not get the same patient ID


def saved_entries():
    """(folder, result.json dict) of every saved analysis, oldest first"""
    out = []
    for d in sorted(HISTORY.glob("[0-9]*")):
        try:
            out.append((d, json.loads((d / "result.json").read_text(encoding="utf-8"))))
        except Exception:
            pass
    return out


def patient_id(name, contact, wanted, entries):
    """Patient ID like P-0001. Kept if given (follow-up / editing); the same name + contact
    as an earlier patient gets that patient's ID; otherwise the next free number."""
    ids = [m.get("patient", {}).get("id", "") for _, m in entries if isinstance(m.get("patient"), dict)]
    if re.fullmatch(r"P-\d{4,}", wanted or "") and wanted in ids:
        return wanted
    if contact:
        for _, m in entries:
            p = m.get("patient") or {}
            if p.get("id") and p.get("contact") == contact and p.get("name", "").lower() == name.lower():
                return p["id"]
    numbers = [int(i[2:]) for i in ids if re.fullmatch(r"P-\d{4,}", i)]
    try:  # counter on disk: a deleted patient's number is never given again
        last = int(COUNTER.read_text().strip())
    except Exception:
        last = 0
    n = max(last, max(numbers, default=0)) + 1
    HISTORY.mkdir(exist_ok=True)
    COUNTER.write_text(str(n))
    return "P-%04d" % n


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
            for d in sorted(HISTORY.glob("[0-9]*"), reverse=True):
                try:
                    meta = json.loads((d / "result.json").read_text(encoding="utf-8"))
                    items.append({"id": d.name, "date": meta["date"], "name": meta["name"],
                                  "count": len(meta["found"]), "teeth": len(meta.get("teeth") or {}),
                                  "follow_up_of": meta.get("follow_up_of"), "patient": meta.get("patient"),
                                  "folder": meta.get("folder")})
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
        m = re.fullmatch(r"/unsaved/([0-9-]+)", urllib.parse.urlparse(self.path).path)
        if m:  # Discard: an analysis that was never saved leaves nothing on disk
            shutil.rmtree(PENDING / m.group(1), ignore_errors=True)
            return self.send(b"{}", "application/json")
        d, _ = self.entry()
        if d is None:
            return self.send_error(404)
        try:
            remove_folder(json.loads((d / "result.json").read_text(encoding="utf-8")).get("folder"))
        except Exception as e:
            print("Folder delete error:", e)
        shutil.rmtree(d)
        self.send(b"{}", "application/json")

    def save(self, key):
        """Save button: patient details + move the analysis from _unsaved into History
        (or update the details of one already in History)."""
        info = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        patient = {k: str(info.get(k, "")).strip()[:120] for k in ("name", "contact", "condition", "note")}
        patient["name"] = " ".join(patient["name"].split())  # no extra spaces
        letters = [ch for ch in patient["name"] if ch != " "]
        # letters only (any script, e.g. Urdu), with the marks that belong to them; at least 2
        if len(letters) < 2 or not all(ch.isalpha() or unicodedata.category(ch).startswith("M") for ch in letters):
            return self.send_error(400, "Name can only contain letters and spaces")
        if patient["condition"] not in CONDITIONS:
            return self.send_error(400, "Condition must be one of " + ", ".join(CONDITIONS))
        if patient["contact"] and not re.fullmatch(r"\d{11}", patient["contact"]):
            return self.send_error(400, "Contact number must be 11 digits, like 03001234567")
        with PID_LOCK:
            d = HISTORY / key
            if not d.is_dir():
                if not (PENDING / key).is_dir():
                    return self.send_error(404, "Analysis not found")
                shutil.move(str(PENDING / key), str(d))
            meta = json.loads((d / "result.json").read_text(encoding="utf-8"))
            own = (meta.get("patient") or {}).get("id")  # editing a saved entry keeps its ID
            others = [(e, m) for e, m in saved_entries() if e != d]
            patient["id"] = own or patient_id(patient["name"], patient["contact"], str(info.get("id", "")), others)
            meta["patient"] = patient
            meta["saved"] = meta.get("saved") or time.strftime("%Y-%m-%d %H:%M")
            (d / "result.json").write_text(json.dumps(meta), encoding="utf-8")
        self.send(json.dumps({"id": key, "patient": patient}).encode(), "application/json")

    def report(self, key):
        """Save: copy the X-ray to Patients/<ID>/<date> <file>/X-ray.png (no PDF here;
        PDFs come from the PDF Report / Comparison PDF buttons)"""
        d = HISTORY / key
        if not d.is_dir():
            return self.send_error(404, "Save the analysis first")
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        meta = json.loads((d / "result.json").read_text(encoding="utf-8"))
        if not (meta.get("patient") or {}).get("id"):
            return self.send_error(400, "No patient details yet")
        folder = entry_folder(meta)
        old = (PATIENTS / meta["folder"]) if meta.get("folder") else None
        if old and old.resolve() != folder.resolve() and old.is_dir() and not folder.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(folder))  # older layout (ID + name): move it to the ID-only folder
            try:
                old.parent.rmdir()
            except OSError:
                pass
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(d / "image.png", folder / "X-ray.png")
        meta["folder"] = str(folder.relative_to(PATIENTS))
        (d / "result.json").write_text(json.dumps(meta), encoding="utf-8")
        self.send(json.dumps({"folder": str(folder), "file": "X-ray.png"}).encode(), "application/json")

    def open_folder(self):
        """open Patients (or one saved X-ray's folder) in Windows Explorer"""
        info = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        f = PATIENTS
        key = str(info.get("id", ""))
        if re.fullmatch(r"[0-9-]+", key) and (HISTORY / key / "result.json").exists():
            rel = json.loads((HISTORY / key / "result.json").read_text(encoding="utf-8")).get("folder")
            if rel and (PATIENTS / rel).is_dir():
                f = PATIENTS / rel
        f.mkdir(parents=True, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(str(f))
        self.send(json.dumps({"folder": str(f)}).encode(), "application/json")

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        m = re.fullmatch(r"/report/([0-9-]+)", path)
        try:
            if m:
                return self.report(m.group(1))
            if path == "/open-folder":
                return self.open_folder()
        except Exception as e:
            print("Error:", e)
            return self.send_error(500, str(e).encode("ascii", "replace").decode())
        m = re.fullmatch(r"/save/([0-9-]+)", path)
        if m:
            try:
                return self.save(m.group(1))
            except Exception as e:
                print("Save error:", e)
                return self.send_error(500, str(e).encode("ascii", "replace").decode())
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
            # Follow-up Review: id of the earlier X-ray this one is compared with
            follow = self.headers.get("X-Follow-Up", "")
            if re.fullmatch(r"[0-9-]+", follow):
                result["follow_up_of"] = follow
            # kept in history/_unsaved/<time> until the Save button is pressed (this PC only)
            d = PENDING / (time.strftime("%Y%m%d-%H%M%S-") + str(time.time_ns() % 1000000))
            d.mkdir(parents=True)
            (d / "image.png").write_bytes(buf.getvalue())
            (d / "result.json").write_text(json.dumps(result), encoding="utf-8")
            result["id"] = d.name
            result["unsaved"] = True
            result["image"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            self.send(json.dumps(result).encode(), "application/json")
        except Exception as e:
            print("Error:", e)
            self.send_error(500, str(e).encode("ascii", "replace").decode())


# saved patients from before patient IDs existed get one now (oldest first)
done = []
for d, meta in saved_entries():
    p = meta.get("patient")
    if isinstance(p, dict) and p.get("name") and not p.get("id"):
        # a follow-up shares the ID of the X-ray it was compared with
        parent = next((m for e, m in done if e.name == meta.get("follow_up_of")), {})
        p["id"] = patient_id(p["name"], p.get("contact", ""), (parent.get("patient") or {}).get("id", ""), done)
        (d / "result.json").write_text(json.dumps(meta), encoding="utf-8")
        print("Patient ID", p["id"], "->", p["name"])
    done.append((d, meta))
# unsaved analyses older than a day are thrown away
for d in PENDING.glob("*"):
    if d.is_dir() and time.time() - d.stat().st_mtime > 86400:
        shutil.rmtree(d, ignore_errors=True)
print(f"Open http://127.0.0.1:{PORT}  (band karne ke liye Ctrl+C)")
server = ThreadingHTTPServer(("127.0.0.1", PORT), App)
if not os.environ.get("DENTAL_NO_BROWSER"):
    webbrowser.open(f"http://127.0.0.1:{PORT}")
server.serve_forever()
