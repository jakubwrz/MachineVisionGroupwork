"""Verify archive hashes and run the delivered code from an isolated extraction."""
from pathlib import Path
import csv,hashlib,json,subprocess,sys,tempfile,zipfile
root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(root/'results/20261114_080155_delivery_baseline/apple_counting_delivery.zip') as z:
    manifest=json.loads(z.read('results/20261114_080155_delivery_baseline/DELIVERY_MANIFEST.json'))
    for name,digest in manifest['files'].items():
        assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
    with tempfile.TemporaryDirectory(prefix='delivery_check_',dir=root) as temporary:
        folder=Path(temporary);z.extractall(folder)
        commands=[['-B','-m','unittest','discover','-s','eval_apples/tests','-v'],
                  ['-m','apple_counter.predict','eval_apples/demo/orchard','--mode','orchard','--device','cpu','--out','smoke/orchard'],
                  ['-m','apple_counter.predict','eval_apples/demo/patch','--mode','patch','--device','cpu','--out','smoke/patch']]
        for command in commands:
            print('Smoke command:',command,flush=True)
            subprocess.run([sys.executable,*command],cwd=folder,check=True)
        report={'archive_hashes_verified':len(manifest['files']),'isolated_archive_execution':True,
                'device':'cpu','commands':commands,'models':{}}
        for mode,reference in [('orchard','results/20261114_030046_detection/official_test_predictions.csv'),('patch','results/20261114_030139_counting/test_predictions.csv')]:
            with (folder/'smoke'/mode/'counts.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
            with (root/reference).open(newline='',encoding='utf-8') as f:expected={r['image']:int(r['predicted_count']) for r in csv.DictReader(f)}
            mismatches=[{'image':Path(r['image']).name,'cpu_demo':int(r['predicted_count']),'gpu_batch':expected[Path(r['image']).name]}
                        for r in rows if int(r['predicted_count'])!=expected[Path(r['image']).name]]
            report['models'][mode]={'images_predicted':len(rows),'cpu_vs_gpu_count_mismatches':mismatches}
        (root/'results/20261114_080151_final/delivery_smoke_test.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
