import tarfile, zipfile, json, collections, os, io, re, time
from PIL import Image
import numpy as np
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1])
report={}
for fn in ['Apple Dataset/archives/detection.tar.gz','Apple Dataset/archives/test_data.zip']:
    path=os.path.join(ROOT,fn)
    print('inventory',fn,flush=True)
    if fn.endswith('.zip'):
        z=zipfile.ZipFile(path)
        entries=[(x.filename,x.file_size) for x in z.infolist() if not x.is_dir()]
        read=lambda name:z.read(name)
    else:
        z=tarfile.open(path,'r:gz')
        entries=[(x.name,x.size) for x in z.getmembers() if x.isfile()]
        read=lambda name:z.extractfile(name).read()
    counts=collections.Counter(os.path.splitext(n)[1].lower() for n,s in entries)
    folders=collections.Counter(n.rsplit('/',1)[0] if '/' in n else '' for n,s in entries)
    data={'file_count':len(entries),'extensions':dict(counts),'folders':dict(folders),'samples':entries[:15],'last_samples':entries[-10:]}
    open(os.path.join(ROOT,'results/20261113_213506_audit','audit_'+fn.replace('.','_')+'_inventory.json'),'w',encoding='utf-8').write(json.dumps(entries,indent=2))
    text=[(n,s) for n,s in entries if n.lower().endswith(('.json','.txt','.csv','.xml','.yaml','.yml'))]
    data['text_members']=text
    data['text_samples']={n:read(n)[:30000].decode('utf-8',errors='replace') for n,s in text[:3]}
    images=[n for n,s in entries if n.lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff','.bmp'))]
    # Inspect representative first/last and explicitly named annotation images.
    selected=list(dict.fromkeys(images[:2]+[n for n in images if any(t in n.lower() for t in ['mask','label','annot'])][:4]+images[-2:]))
    data['image_samples']={}
    for n in selected:
        a=np.array(Image.open(io.BytesIO(read(n))))
        rec={'shape':list(a.shape),'dtype':str(a.dtype),'min':int(a.min()),'max':int(a.max())}
        if a.ndim==2:
            vals,cnt=np.unique(a,return_counts=True);rec['unique_count']=len(vals);rec['unique_first_30']=vals[:30].tolist();rec['pixel_counts_first_30']=cnt[:30].tolist()
        data['image_samples'][n]=rec
    report[fn]=data
    z.close()
    with open(os.path.join(ROOT,'results/20261113_213506_audit/audit_archive_overview.json'),'w',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(data,indent=2)[:18000],flush=True)
