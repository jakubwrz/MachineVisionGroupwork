"""Build 96x96 class-folder data for YOLO11n-cls, applying the frozen cleaning policy.
Images are resized to a square (no crop), same as the ResNet18 pipeline, so no apple is cut off."""
import csv, json, sys
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"datasets/20261126_091625_yolo_cls"; SIZE=96
policy=json.loads((ROOT/"annotations/audit_counting_split_policy.json").read_text())
def rows(split):
    if split=="test":
        base=ROOT/"Apple Dataset/test_data/counting"; lab=json.loads((base/"ground_truth.json").read_text())
        return [(base/"images"/n,int(y)) for n,y in sorted(lab.items())]
    base=ROOT/"Apple Dataset/counting"/split
    with (base/f"{split}_ground_truth.txt").open(newline="") as f:
        r=[(base/"images"/d["Image"],int(d["count"])) for d in csv.DictReader(f)]
    ex=set(policy[f"{split}_exclude"]); return [(p,y) for p,y in r if p.name not in ex]
manifest={}
for split,dest in (("train",OUT/"cls/train"),("val",OUT/"cls/val"),("test",OUT/"test_official")):
    if dest.exists() and any(dest.iterdir()): sys.exit(f"refusing to overwrite {dest}")
    rs=rows(split); hist=[0]*7
    for p,y in rs:
        im=cv2.imread(str(p)); assert im is not None, p
        d=dest/str(y); d.mkdir(parents=True,exist_ok=True)
        cv2.imwrite(str(d/(p.stem+".png")), cv2.resize(im,(SIZE,SIZE)))  # PNG keeps names unique per split
        hist[y]+=1
    manifest[split]={"n":len(rs),"hist":hist}; print(split,manifest[split],flush=True)
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
