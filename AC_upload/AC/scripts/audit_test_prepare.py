import importlib.util, sys, tempfile, json
from pathlib import Path
import numpy as np
from PIL import Image
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('prepare_detection',Path(__file__).resolve().parents[1]/'apple_counter/prepare_detection.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
a=np.zeros((8,12),np.uint16);a[0,0]=1;a[2:4,3:6]=7;a[7,11]=7
b=p.instance_boxes(a)
assert b==[{'instance_id':1,'xyxy':[0,0,1,1],'area_pixels':1},{'instance_id':7,'xyxy':[3,2,12,8],'area_pixels':7}],b
assert p.instance_boxes(np.zeros((2,2),dtype=np.uint8))==[]
try:p.instance_boxes(np.zeros((2,2,3),dtype=np.uint8));raise AssertionError('accepted RGB mask')
except ValueError:pass
try:p.assign_groups({'day1':1,'day2':2});raise AssertionError('accepted two groups')
except ValueError:pass
sizes={'20150919_174151':66,'20150919_174730':100,'20150921_131234':59,'20150921_131346':88,'20150921_131453':81,'20150921_131625':52,'20150921_131729':34,'20150921_131833':84,'20150921_132038':83,'20150921_132245':23}
assignment=p.assign_groups(sizes);assert assignment==p.assign_groups(dict(reversed(list(sizes.items()))))
print('Real-data default grouping:',json.dumps({s:{'groups':[g for g in assignment if assignment[g]==s],'images':sum(sizes[g] for g in assignment if assignment[g]==s)} for s in p.SPLITS},indent=2))
with tempfile.TemporaryDirectory(prefix='audit_prepare_fixture_',dir=Path(__file__).resolve().parents[1]) as d:
 d=Path(d);root=d/'source';out=d/'out'
 for sub in ['images','masks']:(root/'train'/sub).mkdir(parents=True)
 for i in range(6):
  name=f'2025010{1+i//2}_{120000+i:06}_image1.png'
  Image.fromarray(np.full((8,12,3),i,np.uint8)).save(root/'train/images'/name)
  Image.fromarray(a).save(root/'train/masks'/name)
 result=p.prepare(root,out,image_mode='copy')
 assert len(result['records'])==6
 for r in result['records']:
  assert r['count']==2 and r['width']==12 and r['height']==8
  lines=(out/r['label']).read_text().splitlines();assert len(lines)==2
  first=list(map(float,lines[0].split()[1:]));np.testing.assert_allclose(first,[1/24,1/16,1/12,1/8],atol=1e-9)
  assert (out/r['image']).read_bytes()==Path(r['source_image']).read_bytes()
 assert sum(x['instances'] for x in result['summary'].values())==12
 assert all(x['images'] for x in result['summary'].values())
 assert (out/'data.yaml').exists()
 try:p.prepare(root,out);raise AssertionError('accepted nonempty output')
 except FileExistsError:pass
 date_result=p.prepare(root,d/'date_out',group_by='date',image_mode='auto')
 assert len(date_result['group_assignments'])==3
 # Exact byte duplicates must fail before output creation when crossing groups.
 for f in (root/'train/images').glob('*.png'):Image.fromarray(np.zeros((8,12,3),np.uint8)).save(f)
 try:p.prepare(root,d/'duplicate_out');raise AssertionError('accepted cross-split duplicates')
 except ValueError as e:assert 'duplicate' in str(e)
 assert not (d/'duplicate_out').exists()
print('PASS: instance-ID holes/disconnections/one-pixel boxes, empty/invalid masks, deterministic grouping, >=3 groups, paired end-to-end labels/manifests, date groups, copy/auto, overwrite refusal, duplicate leakage refusal.')
