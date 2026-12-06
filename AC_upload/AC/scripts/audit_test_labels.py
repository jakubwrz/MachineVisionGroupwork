import json,zipfile,collections,re,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
z=zipfile.ZipFile(ROOT/'Apple Dataset/archives/test_data.zip');g=json.loads(z.read('test_data/detection/ground_truth.json'));m=json.loads(z.read('test_data/detection/mapping.json'))
images=g['images'];anns=g['annotations'];counts=collections.Counter(a['image_id'] for a in anns)
r={'coco_keys':list(g),'images':len(images),'annotations':len(anns),'categories':g['categories'],'image_example':images[0],'annotation_examples':anns[:2],'mapping_type':type(m).__name__,'mapping_length':len(m),'mapping_examples':list(m.items())[:5] if isinstance(m,dict) else m[:5],'counts':{'min':min(counts.get(x['id'],0) for x in images),'max':max(counts.get(x['id'],0) for x in images),'mean':len(anns)/len(images)},'annotation_keys':list(anns[0]),'category_histogram':dict(collections.Counter(a['category_id'] for a in anns)),'segmentation_types':dict(collections.Counter(type(a.get('segmentation')).__name__ for a in anns))}
r['invalid_xywh_boxes']=[a for a in anns if len(a['bbox'])!=4 or a['bbox'][2]<=0 or a['bbox'][3]<=0]
lookup={x['id']:x for x in images}
r['out_of_bounds']=sum(a['bbox'][0]<0 or a['bbox'][1]<0 or a['bbox'][0]+a['bbox'][2]>lookup[a['image_id']]['width'] or a['bbox'][1]+a['bbox'][3]>lookup[a['image_id']]['height'] for a in anns)
r['duplicate_image_ids']=len(images)-len(lookup);r['duplicate_annotation_ids']=len(anns)-len({a['id'] for a in anns})
r['image_name_set_matches']=set(x['filename'] for x in images)=={os.path.basename(n) for n in z.namelist() if '/detection/images/' in n and n.endswith('.png')}
r['mapping_matches_images']=all(m.get(x['filename'])==x['id'] for x in images)
r['empty_segmentation_annotations']=sum(a.get('segmentation')==[] for a in anns)
from PIL import Image
import io
ann_by_image=collections.defaultdict(list)
for a in anns:ann_by_image[a['image_id']].append(a)
comparisons=[]
for x in images:
 mask=np.array(Image.open(io.BytesIO(z.read('test_data/segmentation/masks/'+x['filename']))))
 ids=np.unique(mask);ids=ids[ids!=0];plus0=[];plus1=[]
 for ident in ids:
  yy,xx=np.nonzero(mask==ident);x0,y0,x1,y1=int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())
  plus0.append((x0,y0,x1-x0,y1-y0));plus1.append((x0,y0,x1-x0+1,y1-y0+1))
 boxes=sorted(tuple(a['bbox']) for a in ann_by_image[x['id']])
 comparisons.append({'name':x['filename'],'n_mask_ids':len(ids),'n_boxes':len(boxes),'equal_plus0':sorted(plus0)==boxes,'equal_plus1':sorted(plus1)==boxes})
r['segmentation_count_comparison']={'total_mask_ids':sum(c['n_mask_ids'] for c in comparisons),'count_mismatches':[c for c in comparisons if c['n_mask_ids']!=c['n_boxes']],'box_equal_extent_max_minus_min_images':sum(c['equal_plus0'] for c in comparisons),'box_equal_extent_max_minus_min_plus1_images':sum(c['equal_plus1'] for c in comparisons)}
with open(ROOT/'results/20261113_213506_audit/audit_test_labels_report.json','w') as f:json.dump(r,f,indent=2)
print(json.dumps(r,indent=2))
