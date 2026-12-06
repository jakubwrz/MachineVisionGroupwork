from pathlib import Path
import tarfile,zipfile
root=Path(__file__).resolve().parents[1]
out=root/'Apple Dataset'
out.mkdir(exist_ok=True)
for name in ['Apple Dataset/archives/detection.tar.gz','Apple Dataset/archives/counting.tar.gz','Apple Dataset/archives/test_data.zip']:
    print('Extracting',name,flush=True)
    if name.endswith('.zip'):
        with zipfile.ZipFile(root/name) as z: z.extractall(out)
    else:
        with tarfile.open(root/name) as t: t.extractall(out,filter='data')
    print('Done',name,flush=True)
