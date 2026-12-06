"""Invoke script"""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from apple_counter.common import count_metrics, save_json
from apple_counter.counting import decode
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]; BASE = ROOT / "datasets/20261126_091625_yolo_cls"
WEIGHTS = ROOT / "models/20261126_193023_yolo11n_cls/weights/best.pt"
OUT = ROOT / "results/20261126_193651_yolo_cls"; SEL = OUT / "selection.json"


def load_split(split):
    d = BASE / ("cls/val" if split == "val" else "test_official")
    items = sorted((p, int(p.parent.name)) for p in d.glob("*/*.png"))
    return [p for p, _ in items], np.array([y for _, y in items])


@torch.inference_mode()
def probs(model, paths, tta, batch=512):
    out = []
    for i in range(0, len(paths), batch):
        ims = [cv2.imread(str(p)) for p in paths[i:i + batch]]
        p = np.stack([r.probs.data.cpu().numpy() for r in model.predict(ims, imgsz=96, verbose=False)])
        if tta:
            pf = np.stack([r.probs.data.cpu().numpy() for r in model.predict([im[:, ::-1].copy() for im in ims], imgsz=96, verbose=False)])
            p = (p + pf) / 2
        out.append(p)
    p = np.concatenate(out).astype(np.float64)
    return p / p.sum(1, keepdims=True)


def class_order_check(model):
    names = model.names
    if [names[i] for i in range(7)] != [str(i) for i in range(7)]:
        raise RuntimeError(f"class index != count: {names}")


def select():
    model = YOLO(str(WEIGHTS)); class_order_check(model)
    paths, y = load_split("val"); options = {}
    for tta in (False, True):
        p = probs(model, paths, tta)
        for m in ("mode", "median", "rounded_mean"):
            options[f"{m}_tta{int(tta)}"] = count_metrics(y, decode(p, m))
    chosen = min(options, key=lambda k: options[k]["mae"])
    method, t = chosen.rsplit("_tta", 1)
    sel = {"weights": str(WEIGHTS), "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
           "decode": method, "tta": t == "1", "chosen_on": "cleaned validation (3381) only",
           "validation_options": options}
    if SEL.exists(): sys.exit("selection already frozen; refusing to overwrite")
    save_json(SEL, sel); print(json.dumps({k: v["mae"] for k, v in options.items()}, indent=1), "\nchosen:", chosen)


def test():
    sel = json.loads(SEL.read_text())
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != sel["weights_sha256"]: sys.exit("weights changed after selection")
    model = YOLO(str(WEIGHTS)); class_order_check(model)
    paths, y = load_split("test")
    t0 = time.perf_counter(); p = probs(model, paths, sel["tta"]); el = time.perf_counter() - t0
    pred = decode(p, sel["decode"]); m = count_metrics(y, pred)
    m.update(seconds=el, images_per_second=len(y) / el, decode=sel["decode"], tta=sel["tta"])
    m["per_count"] = {str(i): count_metrics(y[y == i], pred[y == i]) for i in np.unique(y)}
    m["macro_mae"] = float(np.mean([v["mae"] for v in m["per_count"].values()]))
    m["macro_exact_accuracy"] = float(np.mean([v["exact_accuracy"] for v in m["per_count"].values()]))
    m["confusion"] = [[int(((y == a) & (pred == b)).sum()) for b in range(7)] for a in range(7)]
    # strict subset: map stem back to original file name (stems are unique, checked here)
    gt = json.loads((ROOT / "Apple Dataset/test_data/counting/ground_truth.json").read_text())
    stem2name = {Path(n).stem: n for n in gt}; assert len(stem2name) == len(gt)
    names = [stem2name[pp.stem] for pp in paths]
    inc = set(json.loads((ROOT / "annotations/audit_counting_split_policy.json").read_text())["test_clean_include"])
    clean = np.array([n in inc for n in names]); assert clean.sum() == 2590
    m["strict_clean_subset"] = count_metrics(y[clean], pred[clean])
    save_json(OUT / "test_metrics.json", m)
    with (OUT / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["image", "true_count", "predicted_count", "expected_count", "absolute_error"])
        for n, a, b, pr in zip(names, y, pred, p): w.writerow([n, int(a), int(b), float(pr @ np.arange(7)), int(abs(a - b))])
    print(json.dumps({k: m[k] for k in ("mae", "rmse", "exact_accuracy", "within_one", "bias", "macro_mae", "images_per_second")}, indent=1))
    print("strict:", json.dumps(m["strict_clean_subset"]))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd", choices=["select", "test"])
    {"select": select, "test": test}[a.parse_args().cmd]()
