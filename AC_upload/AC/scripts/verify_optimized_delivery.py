"""Verify optimized archive in isolation without retraining or parameter selection."""
from pathlib import Path
import csv,hashlib,json,subprocess,sys,tempfile,zipfile
root=Path(__file__).resolve().parents[1]
archive=root/'results/20261115_082506_delivery_optimized/apple_counting_optimized.zip'
with zipfile.ZipFile(archive) as z:
    manifest=json.loads(z.read('results/20261114_080155_delivery_baseline/DELIVERY_MANIFEST.json'))
    for name,h in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
    with tempfile.TemporaryDirectory(prefix='optimized_check_',dir=root) as tmp:
        folder=Path(tmp);z.extractall(folder)
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','eval_apples/tests','-v'],cwd=folder,check=True)
        selection=json.loads((folder/'results/20261115_082319_optimization/selection.json').read_text())
        configs=[('default',selection['id'],None),('experimental','s_tiled','results/20261115_082319_optimization/s_tiled/selection.json')]
        report={'verified_files':len(manifest['files']),'isolated_archive':True,'device':'cpu','models':{}}
        for tag,identifier,selection_path in configs:
            command=[sys.executable,'-m','apple_counter.predict','eval_apples/demo/orchard','--mode','orchard','--device','cpu','--out',f'smoke/{tag}']
            if selection_path:command+=['--selection',selection_path]
            subprocess.run(command,cwd=folder,check=True)
            ref=folder/f'results/20261115_082319_optimization/evaluation/{identifier}/official_test_predictions.csv'
            with ref.open(newline='',encoding='utf-8') as f:expected={r['image']:int(r['predicted_count']) for r in csv.DictReader(f)}
            with (folder/f'smoke/{tag}/counts.csv').open(newline='',encoding='utf-8') as f:pred=list(csv.DictReader(f))
            mismatches=[{'image':Path(r['image']).name,'cpu':int(r['predicted_count']),'gpu':expected[Path(r['image']).name]}
                        for r in pred if int(r['predicted_count'])!=expected[Path(r['image']).name]]
            report['models'][tag]={'candidate':identifier,'images':len(pred),'cpu_gpu_count_mismatches':mismatches}
        (root/'results/20261115_082319_optimization/delivery_smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
