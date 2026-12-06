from pathlib import Path
import json, tarfile, zipfile, importlib.util
from docx import Document
root=Path(__file__).resolve().parents[1]
for p in root.glob('*.docx'):
    d=Document(p)
    text='\n'.join([x.text for x in d.paragraphs]+[' | '.join(c.text for c in r.cells) for t in d.tables for r in t.rows])
    (root/'docs/assessment_extracted.txt').write_text(text,encoding='utf-8')
    print('Extracted',p.name)
for p in list(root.glob('*.gz'))+list(root.glob('*.zip')):
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z: names=z.namelist()
    else:
        with tarfile.open(p) as t: names=t.getnames()
    print(p.name,'entries',len(names),'sample',names[:18])
    (root/(p.name+'.inventory.json')).write_text(json.dumps(names,indent=2),encoding='utf-8')
for m in ['torch','torchvision','cv2','scipy','sklearn','ultralytics']:
    print(m, bool(importlib.util.find_spec(m)))
