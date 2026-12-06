"""compare 960 & 1280"""
from pathlib import Path
import json,shutil,subprocess,sys
root=Path(__file__).resolve().parents[1]

def run(*args):
    subprocess.run([sys.executable,'-u','-m',*args],cwd=root,check=True)

# Preserve original 960 validation, then independently validate higher resolution.
base=root/'results/20261114_030046_detection'
archive=root/'results/20261114_025127_detection_validation_960'
if archive.exists():raise FileExistsError('Refuse to overwrite prior validation comparison')
shutil.copytree(base,archive)
run('apple_counter.detection','select','--size','1280','--out','results/20261114_025932_detection_validation_1280')
a=json.loads((archive/'selection.json').read_text());b=json.loads((root/'results/20261114_025932_detection_validation_1280/selection.json').read_text())
selected=min([a,b],key=lambda x:(x['validation']['mae'],x['validation']['rmse'],x['imgsz']))
source=archive if selected['imgsz']==960 else root/'results/20261114_025932_detection_validation_1280'
for path in source.iterdir():
    target=base/path.name
    if path.is_dir():shutil.copytree(path,target,dirs_exist_ok=True)
    else:shutil.copy2(path,target)
selected['resolution_comparison']=[{'imgsz':s['imgsz'],'confidence':s['confidence'],'val_mae':s['validation']['mae'],'val_rmse':s['validation']['rmse']} for s in [a,b]]
(base/'selection.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
print('Frozen final detector selection:',selected['imgsz'],selected['confidence'],flush=True)
# No model/threshold updates after this point.
run('apple_counter.detection','evaluate','--split','official_test')
run('apple_counter.detection','evaluate','--split','test')
run('apple_counter.counting','evaluate','--split','val')
run('apple_counter.counting','evaluate','--split','test')
run('apple_counter.visualize')
