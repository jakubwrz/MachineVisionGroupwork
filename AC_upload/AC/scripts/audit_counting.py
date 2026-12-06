from pathlib import Path
from PIL import Image,ImageDraw
import tarfile,zipfile,json,collections,io
root=Path(__file__).resolve().parents[1]
with tarfile.open(root/'Apple Dataset/archives/counting.tar.gz') as t:
    labels={}; samples=[]
    for m in t:
        if m.name.endswith('.txt'):
            text=t.extractfile(m).read().decode(); labels[m.name]=text
            print(m.name,repr(text[:1200]),flush=True)
        elif len(samples)<36 and m.isfile() and m.name.endswith('.png'):
            im=Image.open(io.BytesIO(t.extractfile(m).read())).convert('RGB'); samples.append((m.name,im.copy()))
    for name,text in labels.items():
        (root/('audit_'+Path(name).name)).write_text(text,encoding='utf-8')
        lines=text.splitlines();print(name,'lines',len(lines),'last',lines[-3:])
    canvas=Image.new('RGB',(900,600),'white');d=ImageDraw.Draw(canvas)
    for i,(name,im) in enumerate(samples):
        print(name,im.size)
        im.thumbnail((145,75)); x=(i%6)*150;y=(i//6)*100;canvas.paste(im,(x,y)); d.text((x,y+76),Path(name).stem,fill='black')
    canvas.save(root/'results/20261113_213506_audit/counting_samples.jpg')
with zipfile.ZipFile(root/'Apple Dataset/archives/test_data.zip') as z:
    for name in z.namelist():
        if name.endswith('.json'):
            obj=json.loads(z.read(name)); print(name,type(obj),str(obj)[:1500])
