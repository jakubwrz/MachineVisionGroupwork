import tarfile,zipfile,json,collections,os,re,io,hashlib
import numpy as np
from PIL import Image
from pathlib import Path
ROOT=str(Path(__file__).resolve().parents[1])
def stats(v):
 a=np.array(v);return {'n':len(v),'sum':int(a.sum()),'min':int(a.min()),'max':int(a.max()),'mean':float(a.mean()),'median':float(np.median(a))}
def group(n):return re.sub(r'_image\d+$','',os.path.splitext(os.path.basename(n))[0])
def schema(o):
 if isinstance(o,dict):return {'type':'dict','length':len(o),'keys_sample':list(o)[:8],'values_sample':[o[k] for k in list(o)[:2]]}
 if isinstance(o,list):return {'type':'list','length':len(o),'sample':o[:2]}
 return str(type(o))
r={};z=zipfile.ZipFile(ROOT+'/Apple Dataset/archives/test_data.zip')
for fn in ['counting/ground_truth.json','detection/ground_truth.json','detection/mapping.json']:
 o=json.loads(z.read('test_data/'+fn));r[fn]=schema(o)
 if fn.startswith('counting'):
  r[fn]['histogram']=dict(collections.Counter(o.values()));r[fn]['sum']=sum(map(int,o.values()))
  imgs={os.path.basename(n) for n in z.namelist() if '/counting/images/' in n and not n.endswith('/')};r[fn]['unlabeled']=sorted(imgs-set(o));r[fn]['missing_images']=sorted(set(o)-imgs)
zip_names={os.path.basename(n) for n in z.namelist() if '/detection/images/' in n and not n.endswith('/')}
r['zip_test_groups']=dict(collections.Counter(re.sub(r'_\d+\.png$','',n) for n in zip_names))
r['zip_detection_segmentation_identical_compressed_crc']=all(z.getinfo('test_data/detection/images/'+n).CRC==z.getinfo('test_data/segmentation/images/'+n).CRC for n in zip_names)
seg=[]
for n in z.namelist():
 if '/segmentation/masks/' in n and n.endswith('.png'):
  a=np.array(Image.open(io.BytesIO(z.read(n))));seg.append({'name':os.path.basename(n),'shape':list(a.shape),'dtype':str(a.dtype),'values':np.unique(a).tolist()})
r['segmentation_masks']={'n':len(seg),'shapes':dict(collections.Counter(str(x['shape']) for x in seg)),'value_sets':dict(collections.Counter(str(x['values']) for x in seg))}
with open(ROOT+'/results/20261113_213506_audit/audit_deep_report.json','w') as f:json.dump(r,f,indent=2)
print('ZIP audit saved',flush=True)
records=[];train_images={};test_hashes={};shapes=collections.Counter()
with tarfile.open(ROOT+'/Apple Dataset/archives/detection.tar.gz','r|gz') as t:
 for m in t:
  if not m.isfile():continue
  data=t.extractfile(m).read()
  if '/masks/' in m.name:
   im=Image.open(io.BytesIO(data));a=np.array(im);vals,cnt=np.unique(a,return_counts=True);ids=vals[vals!=0]
   records.append({'name':os.path.basename(m.name),'group':group(m.name),'shape':list(a.shape),'dtype':str(a.dtype),'count':len(ids),'max_id':int(a.max()),'contiguous':np.array_equal(ids,np.arange(1,len(ids)+1)),'min_area':int(cnt[vals!=0].min()) if len(ids) else 0,'total_area':int(cnt[vals!=0].sum())})
  elif '/train/images/' in m.name:
   im=Image.open(io.BytesIO(data));shapes[str(im.size)]+=1;train_images[os.path.basename(m.name)]=hashlib.sha256(data).hexdigest()
  elif '/test/images/' in m.name:test_hashes[os.path.basename(m.name)]=hashlib.sha256(data).hexdigest()
  if len(records) and len(records)%100==0:print('masks seen',len(records),flush=True)
r['training']={'masks':len(records),'image_count':len(train_images),'groups':dict(collections.Counter(x['group'] for x in records)),'image_sizes_wh':dict(shapes),'mask_shapes':dict(collections.Counter(str(x['shape']) for x in records)),'dtypes':dict(collections.Counter(x['dtype'] for x in records)),'objects':stats([x['count'] for x in records]),'noncontiguous':[x for x in records if not x['contiguous']],'min_object_area':min(x['min_area'] for x in records),'unmatched_images':sorted(set(train_images)-{x['name'] for x in records}),'unmatched_masks':sorted({x['name'] for x in records}-set(train_images)),'duplicate_file_hashes':len(train_images)-len(set(train_images.values()))}
r['training']['group_details']={g:{'frames':stats([int(re.search(r'_image(\d+)',x['name']).group(1)) for x in records if x['group']==g]),'objects':stats([x['count'] for x in records if x['group']==g])} for g in sorted(r['training']['groups'])}
r['test_duplicate_audit']={'tar_zip_name_match':set(test_hashes)==zip_names,'tar_zip_sha256_matches':sum(hashlib.sha256(z.read('test_data/detection/images/'+n)).hexdigest()==h for n,h in test_hashes.items()),'n':len(test_hashes),'train_test_hash_overlap':len(set(train_images.values())&set(test_hashes.values()))}
with open(ROOT+'/results/20261113_213506_audit/audit_masks.json','w') as f:json.dump(records,f,indent=2)
with open(ROOT+'/results/20261113_213506_audit/audit_deep_report.json','w') as f:json.dump(r,f,indent=2)
print(json.dumps({k:v for k,v in r.items() if k not in ['detection/ground_truth.json']},indent=2),flush=True)
