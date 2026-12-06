"""Apple Counter desktop app.

Orchard (YOLO11n)        : full orchard photo -> one box per detected apple, count = boxes kept.
Patch (YOLO11n-cls, 0-6) : small apple-cluster crop -> count 0-6. A classifier has no
                           localisation, so it reports the count and class probabilities only.
Drop an image on the window (or Open Image); the selected model runs automatically.
"""
from pathlib import Path
import hashlib
import json
import os
import queue
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
for key, rel in {"YOLO_CONFIG_DIR": "cache/ultralytics", "TORCH_HOME": "cache/torch",
                 "MPLCONFIGDIR": "cache/matplotlib"}.items():
    (ROOT / rel).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(key, str(ROOT / rel))
os.environ.setdefault("YOLO_OFFLINE", "true")  # Ultralytics only accepts the string "true"

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except Exception:
    DND_AVAILABLE = False

import tkinter as tk
from tkinter import filedialog, ttk
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
CONFIG = json.loads((ROOT / "models" / "config.json").read_text(encoding="utf-8"))
MODELS = {CONFIG[k]["label"]: k for k in ("orchard", "patch")}
BOX_COLOR = (255, 214, 0)


def _font(size):
    for name in ("segoeuib.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Engine:
    """Loads each model once (lazily) and runs inference in-process."""

    def __init__(self):
        self._models = {}
        self._lock = threading.Lock()

    def _load(self, key):
        with self._lock:
            if key not in self._models:
                spec = CONFIG[key]
                path = ROOT / "models" / spec["weights"]
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != spec["weights_sha256"]:
                    raise RuntimeError(f"{path.name}: SHA256 mismatch, weights do not match frozen config")
                from ultralytics import YOLO
                self._models[key] = YOLO(str(path))
            return self._models[key]

    def run(self, key, image, device):
        return self._orchard(image, device) if key == "orchard" else self._patch(image, device)

    def _orchard(self, image, device):
        spec = CONFIG["orchard"]
        model = self._load("orchard")
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        # Same as evaluation: low-confidence NMS output, then inclusive frozen threshold.
        res = model.predict(bgr, imgsz=spec["imgsz"], conf=spec["candidate_confidence"],
                            iou=spec["nms_iou"], max_det=spec["max_det"], device=device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        keep = scores >= spec["confidence"]
        boxes, scores = boxes[keep], scores[keep]
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        w, h = annotated.size
        lw = max(2, round(max(w, h) / 500))
        fnt = _font(max(10, round(max(w, h) / 90)))
        for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
            draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=lw)
            draw.text((x1 + lw, y1 + lw), str(i), fill=BOX_COLOR, font=fnt,
                      stroke_width=max(1, lw // 2), stroke_fill=(0, 0, 0))
        self._banner(annotated, f"Apples: {len(boxes)}")
        return {"count": len(boxes), "annotated": annotated,
                "boxes": [[float(v) for v in b] + [float(s)] for b, s in zip(boxes, scores)],
                "detail": f"Detected boxes: {len(boxes)}\nConfidence ≥ {spec['confidence']}, imgsz {spec['imgsz']}"}

    def _patch(self, image, device):
        spec = CONFIG["patch"]
        model = self._load("patch")
        if [model.names[i] for i in range(7)] != [str(i) for i in range(7)]:
            raise RuntimeError("Classifier class order is not 0..6")
        import cv2  # same cv2 INTER_LINEAR square resize as the training data (no crop)
        sq = cv2.resize(np.ascontiguousarray(np.asarray(image)[:, :, ::-1]), (spec["imgsz"], spec["imgsz"]))
        batch = [sq, np.ascontiguousarray(sq[:, ::-1])] if spec["tta_hflip"] else [sq]
        res = model.predict(batch, imgsz=spec["imgsz"], device=device, verbose=False)
        prob = np.mean([r.probs.data.cpu().numpy() for r in res], axis=0).astype(float)
        prob /= prob.sum()
        expected = float(prob @ np.arange(7))
        count = int(np.rint(expected))  # rounded_mean, frozen on validation
        # Enlarge small crops for display, then draw the result banner.
        scale = max(1, round(480 / max(image.size)))
        annotated = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
        self._banner(annotated, f"Apples: {count}")
        probs = "\n".join(f"{k} {p * 100:5.1f}%" for k, p in enumerate(prob))
        return {"count": count, "annotated": annotated, "probabilities": prob.tolist(),
                "detail": f"Expected: {expected:.2f} (range 0-6)\nClassifier: count only, no boxes.\n"
                          f"Probability per count:\n{probs}"}

    @staticmethod
    def _banner(img, text):
        draw = ImageDraw.Draw(img)
        size = max(14, round(img.width / 22))
        fnt = _font(size)
        draw.rectangle([0, 0, img.width, int(size * 1.6)], fill=(20, 20, 20))
        draw.text((10, int(size * 0.25)), text, fill=(255, 255, 255), font=fnt)


class AppleCounterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Apple Counter")
        self.root.geometry("1120x760")
        self.root.minsize(1000, 700)
        self.root.configure(bg="#eef2f6")
        self.engine = Engine()
        self.closed = False
        self.busy = False
        self.image_path = None
        self.source_image = None
        self.current_image = None
        self.photo = None
        self.queue = queue.Queue()
        self.model_var = tk.StringVar(value=next(iter(MODELS)))
        self.gpu_var = tk.BooleanVar(value=self._cuda_available())
        self.count_var = tk.StringVar(value="—")
        self.detail_var = tk.StringVar(value="No image loaded.")
        self.status_var = tk.StringVar(value="Ready.")
        self._build_ui()
        self._configure_dnd()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    @staticmethod
    def _cuda_available():
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 6))

        header = tk.Frame(self.root, bg="#0f172a", height=66)
        header.pack(fill="x")
        tk.Label(header, text="Apple Counter", bg="#0f172a", fg="white",
                 font=("Segoe UI", 20, "bold")).pack(side="left", padx=20, pady=16)
        tk.Label(header, text="Drop an image to count and mark apples", bg="#0f172a", fg="#94a3b8",
                 font=("Segoe UI", 10)).pack(side="left", padx=6)
        tk.Button(header, text="Close", command=self.close, bg="#dc2626", fg="white",
                  activebackground="#b91c1c", activeforeground="white", relief="flat",
                  font=("Segoe UI", 10, "bold"), padx=16, pady=6, cursor="hand2").pack(side="right", padx=20, pady=16)

        # Footer is packed before the body so the model selector is never squeezed off-screen.
        footer = tk.Frame(self.root, bg="#eef2f6")
        footer.pack(side="bottom", fill="x", padx=18, pady=(0, 16))
        body = tk.Frame(self.root, bg="#eef2f6")
        body.pack(fill="both", expand=True, padx=18, pady=14)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0, minsize=340)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="#eef2f6")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(left, bg="#111827", highlightthickness=2,
                                highlightbackground="#334155", highlightcolor="#0ea5e9")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._render_preview())
        self.hint_var = tk.StringVar()
        tk.Label(left, textvariable=self.hint_var, bg="#eef2f6", fg="#64748b",
                 font=("Segoe UI", 9)).grid(row=1, column=0, sticky="w", pady=(8, 0))

        result = tk.Frame(body, bg="white", highlightbackground="#d7dee7", highlightthickness=1)
        result.grid(row=0, column=1, sticky="nsew")
        tk.Label(result, text="RESULT", bg="white", fg="#64748b",
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=20, pady=(18, 4))
        tk.Label(result, textvariable=self.count_var, bg="white", fg="#0f766e",
                 font=("Segoe UI", 52, "bold")).pack(anchor="w", padx=18)
        tk.Label(result, text="apples", bg="white", fg="#64748b",
                 font=("Segoe UI", 10)).pack(anchor="w", padx=21, pady=(0, 10))
        ttk.Separator(result, orient="horizontal").pack(fill="x", padx=20, pady=8)
        tk.Label(result, textvariable=self.detail_var, bg="white", fg="#334155", justify="left",
                 anchor="nw", wraplength=310, font=("Consolas", 9)).pack(fill="x", padx=20, pady=(4, 8))
        tk.Label(result, textvariable=self.status_var, bg="white", fg="#0369a1", justify="left",
                 anchor="w", wraplength=280, font=("Segoe UI", 9, "bold")).pack(fill="x", padx=20, pady=(0, 18))

        tk.Label(footer, text="Model", bg="#eef2f6", fg="#334155", font=("Segoe UI", 10)).pack(side="left")
        self.model_combo = ttk.Combobox(footer, textvariable=self.model_var, values=list(MODELS),
                                        state="readonly", width=26)
        self.model_combo.pack(side="left", padx=(8, 10))
        self.model_combo.bind("<<ComboboxSelected>>", self._model_changed)
        self.detect_button = ttk.Button(footer, text="Detect", command=self.detect_current, state="disabled")
        self.detect_button.pack(side="left", padx=4)
        self.open_button = ttk.Button(footer, text="Open Image...", command=self.choose_file)
        self.open_button.pack(side="left", padx=4)
        self.clear_button = ttk.Button(footer, text="Clear", command=self.clear, state="disabled")
        self.clear_button.pack(side="left", padx=4)
        self.gpu_check = ttk.Checkbutton(footer, text="Use GPU", variable=self.gpu_var)
        self.gpu_check.pack(side="right", padx=4)
        self._update_hint()

    def _update_hint(self):
        if MODELS[self.model_var.get()] == "orchard":
            self.hint_var.set("Orchard: use a full orchard photo. Each yellow box is one detected apple.")
        else:
            self.hint_var.set("Patch: use a small crop of one apple cluster (0-6 apples). Count only, no boxes.")

    def _configure_dnd(self):
        if not DND_AVAILABLE:
            self.status_var.set("Drag-and-drop unavailable; use Open Image.")
            return
        try:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", self._on_drop)
            self.root.dnd_bind("<<DropEnter>>", lambda e: (self.canvas.configure(highlightbackground="#0ea5e9"), e.action)[1])
            self.root.dnd_bind("<<DropLeave>>", lambda e: (self.canvas.configure(highlightbackground="#334155"), e.action)[1])
        except Exception as exc:
            self.status_var.set(f"Drag-and-drop unavailable: {exc}")

    def _on_drop(self, event):
        self.canvas.configure(highlightbackground="#334155")
        if self.busy:
            self.status_var.set("Please wait for the current detection.")
            return event.action
        paths = [str(p) for p in self.root.tk.splitlist(event.data) if str(p).strip()]
        if not paths:
            self._fail("No file was dropped.")
            return event.action
        if len(paths) > 1:
            self.status_var.set("Only the first dropped image is used.")
        self.load_path(paths[0])
        return event.action

    # ---------------------------------------------------------------- actions
    def choose_file(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(parent=self.root, title="Open image", initialdir=str(ROOT / "demo"),
                                          filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All files", "*.*")])
        if path:
            self.load_path(path)

    def load_path(self, value):
        path = Path(value)
        if not path.is_file():
            self._fail("Please choose an image file, not a folder.")
            return
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            self._fail("Unsupported image type. Use PNG, JPG, JPEG, BMP or WEBP.")
            return
        try:
            with Image.open(path) as im:
                im.load()
                image = im.convert("RGB")
        except Exception as exc:
            self._fail(f"Cannot open image: {exc}")
            return
        self.image_path, self.source_image, self.current_image = path, image, image
        self._render_preview()
        self.detect_button.configure(state="normal")
        self.clear_button.configure(state="normal")
        self._start_detection()

    def detect_current(self):
        if not self.busy and self.image_path is not None:
            self._start_detection()

    def clear(self):
        if self.busy:
            return
        self.image_path = self.source_image = self.current_image = self.photo = None
        self.count_var.set("—")
        self.detail_var.set("No image loaded.")
        self.status_var.set("Ready.")
        self.detect_button.configure(state="disabled")
        self.clear_button.configure(state="disabled")
        self._render_preview()

    def _model_changed(self, _event=None):
        self._update_hint()
        if not self.busy and self.image_path is not None:
            self._start_detection()

    # -------------------------------------------------------------- detection
    def _start_detection(self):
        if self.busy or self.source_image is None:
            return
        self.busy = True
        self._set_controls(False)
        self.count_var.set("—")
        label = self.model_var.get()
        self.detail_var.set(f"Model: {label}\nFile: {self.image_path.name}")
        self.status_var.set("Detecting... (first run loads the model)")
        args = (self.image_path, self.source_image, label, "0" if self.gpu_var.get() else "cpu")
        threading.Thread(target=self._worker, args=args, daemon=True).start()
        self.root.after(100, self._poll_queue)

    def _worker(self, path, image, label, device):
        start = time.perf_counter()
        try:
            out = self.engine.run(MODELS[label], image, device)
            out["elapsed"] = time.perf_counter() - start
            out["folder"] = self._save(path, label, out)
            out["label"], out["path"] = label, path
            self.queue.put(("result", out))
        except Exception as exc:
            self.queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _save(self, path, label, out):
        folder = ROOT / "gui_output" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
        folder.mkdir(parents=True)
        out["annotated"].save(folder / f"{path.stem}_annotated.jpg", quality=92)
        record = {"image": str(path), "model": label, "count": out["count"]}
        for k in ("boxes", "probabilities"):
            if k in out:
                record[k] = out[k]
        if "boxes" in out:
            record["box_format"] = "x1, y1, x2, y2, confidence (pixels)"
        (folder / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return folder

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                (self._show_result if kind == "result" else self._show_error)(payload)
        except queue.Empty:
            pass
        if self.busy and not self.closed:
            self.root.after(100, self._poll_queue)

    # ---------------------------------------------------------------- display
    def _show_result(self, r):
        self.busy = False
        self._set_controls(True)
        self.count_var.set(str(r["count"]))
        self.detail_var.set(f"Model: {r['label']}\nFile: {r['path'].name}\n{r['detail']}\n\n"
                            f"Time: {r['elapsed']:.2f} s\nSaved: gui_output/{r['folder'].name}")
        self.status_var.set("Done.")
        self.current_image = r["annotated"]
        self._render_preview()

    def _show_error(self, message):
        self.busy = False
        self._set_controls(True)
        self._fail(message[-1500:])

    def _fail(self, message):
        self.count_var.set("—")
        self.detail_var.set(message)
        self.status_var.set("Error")

    def _set_controls(self, enabled):
        self.model_combo.configure(state="readonly" if enabled else "disabled")
        state = "normal" if enabled else "disabled"
        for b in (self.detect_button, self.open_button, self.clear_button, self.gpu_check):
            b.configure(state=state)

    def _render_preview(self):
        width, height = max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2)
        self.canvas.delete("all")
        if self.current_image is None:
            self.canvas.create_text(width / 2, height / 2, text="Drag & drop an image here\n\nor click Open Image",
                                    fill="#94a3b8", font=("Segoe UI", 16), justify="center")
            return
        img = self.current_image
        scale = min((width - 24) / img.width, (height - 24) / img.height)
        size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
        resample = Image.NEAREST if scale > 2 else Image.LANCZOS
        self.photo = ImageTk.PhotoImage(img.resize(size, resample))
        self.canvas.create_image(width / 2, height / 2, image=self.photo)

    def close(self):
        self.closed = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def main():
    root = TkinterDnD.Tk() if DND_AVAILABLE else tk.Tk()
    AppleCounterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
