"""CPU-only optimization contracts using synthetic boxes/counts and mocked YOLO.
No held-out image, label, prediction or real checkpoint is opened by this suite.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock
import numpy as np
from apple_counter import optimize, tiled
from apple_counter.prepare_tiled import tile_windows


def records_counts(counts=(1,1,2,2)):
    names=['20300101_000001_image1.png','20300101_000001_image2.png',
           '20300101_000002_image1.png','20300101_000002_image2.png']
    return [(Path(name),np.tile([0.,0.,4.,4.],(n,1))) for name,n in zip(names,counts)]


def predictions_for(records, scores):
    return [{'image':p.name,'boxes':[[0.,0.,4.,4.] for _ in s],'scores':list(s)}
            for (p,_),s in zip(records,scores)]


class ArrayAdapter:
    def __init__(self,value):self.value=np.asarray(value,dtype=np.float32)
    def cpu(self):return self
    def numpy(self):return self.value


class FakeModel:
    names={0:'apple'}
    def __init__(self, outputs):self.outputs=iter(outputs);self.calls=[]
    def predict(self,image,**kwargs):
        self.calls.append((np.asarray(image).shape,kwargs))
        boxes,scores=next(self.outputs)
        return [SimpleNamespace(boxes=SimpleNamespace(
            xyxy=ArrayAdapter(np.asarray(boxes).reshape(-1,4)),conf=ArrayAdapter(scores)))]


class GeometryTests(unittest.TestCase):
    def test_native_and_small_image_grid(self):
        self.assertEqual(tile_windows(720,1280,720,.22),[(0,0,720,720),(0,560,720,1280)])
        self.assertEqual(tile_windows(100,80,720,.22),[(0,0,100,80)])
        windows=tile_windows(1280,720,720,.22)
        self.assertEqual(windows,[(0,0,720,720),(560,0,1280,720)])
        self.assertEqual(len(windows),len(set(windows)))

    def test_global_nms_stable_duplicate_and_real_neighbour(self):
        boxes=[[0,0,10,10],[0,0,10,10],[11,0,21,10]]
        self.assertEqual(tiled.global_nms(boxes,[.8,.8,.7],.5).tolist(),[0,2])
        self.assertEqual(tiled.global_nms(boxes,[.8,.9,.7],.5).tolist(),[1,2])
        self.assertEqual(tiled.global_nms(boxes[:2],[.8,.9],1).tolist(),[1,0])
        self.assertEqual(tiled.global_nms([],[]).shape,(0,))

    def test_nms_invalid_arrays_are_rejected(self):
        cases=[([[0,0,0,3]],[.5],.5),([[0,0,3,3]],[],.5),
               ([[0,0,3,3]],[float('nan')],.5),([[0,0,3,3]],[.5],1.1),
               ([[0,0,3,3]],[.5],-.1)]
        for boxes,scores,iou in cases:
            with self.subTest(boxes=boxes,scores=scores,iou=iou):
                with self.assertRaises(ValueError):tiled.global_nms(boxes,scores,iou)

    def test_translate_clip_outer_edges_and_flag_internal_fragments(self):
        b,s,e=tiled.map_tile_boxes([[-3,0,10,10],[20,707,30,720],[40,600,60,630]],
                                  [.9,.8,.7],(0,0,720,720),(720,1280),2,return_edges=True)
        np.testing.assert_array_equal(b,[[0,0,10,10],[20,707,30,720],[40,600,60,630]])
        np.testing.assert_allclose(s,[.9,.8,.7]);np.testing.assert_array_equal(e,[False,True,False])
        b,s,e=tiled.map_tile_boxes([[0,0,10,8],[40,40,60,70],[710,710,730,730]],
                                  [.9,.8,.7],(0,560,720,1280),(720,1280),2,return_edges=True)
        np.testing.assert_array_equal(b,[[0,560,10,568],[40,600,60,630],[710,1270,720,1280]])
        np.testing.assert_array_equal(e,[True,False,False])

    def test_internal_margin_flag_is_inclusive_without_dropping(self):
        b,s,e=tiled.map_tile_boxes([[10,2,30,20],[10,2.01,30,20]],
                                  [.8,.7],(0,560,720,1280),(720,1280),2,return_edges=True)
        self.assertEqual(len(b),2);np.testing.assert_array_equal(e,[True,False])
        ordinary=tiled.map_tile_boxes([[10,0,30,20]],[.8],(0,560,720,1280),(720,1280),2)
        self.assertEqual(len(ordinary),2);self.assertEqual(len(ordinary[0]),1)

    def test_mapping_validates_geometry_and_alignment(self):
        for window,size in [((0,0,20,20),(10,10)),((4,0,4,10),(10,10))]:
            with self.assertRaises(ValueError):tiled.map_tile_boxes([],[],window,size)
        with self.assertRaises(ValueError):tiled.map_tile_boxes([[0,0,2,2]],[],(0,0,10,10),(10,10))
        with self.assertRaises(ValueError):tiled.map_tile_boxes([[0,0,np.nan,2]],[.5],(0,0,10,10),(10,10))

    def test_large_seam_spanning_object_is_retained_once_not_dropped_twice(self):
        top,ts,te=tiled.map_tile_boxes([[10,550,30,720]],[.9],(0,0,720,720),(720,1280),2,return_edges=True)
        bottom,bs,be=tiled.map_tile_boxes([[10,0,30,170]],[.8],(0,560,720,1280),(720,1280),2,return_edges=True)
        self.assertEqual(len(top)+len(bottom),2)
        keep=tiled.global_nms(np.concatenate([top,bottom]),np.concatenate([ts,bs]),.5,
                              np.concatenate([te,be]),[0,1],.8)
        self.assertEqual(keep.tolist(),[0])

    def test_low_iou_fragment_merge_requires_cross_tile_and_edge(self):
        boxes=[[10,715,30,720],[10,715,30,760]];scores=[.7,.9]
        self.assertEqual(tiled.global_nms(boxes,scores,.5).tolist(),[1,0])
        self.assertEqual(tiled.global_nms(boxes,scores,.5,[True,False],[0,1],.8).tolist(),[1])
        self.assertEqual(tiled.global_nms(boxes,scores,.5,[True,False],[0,0],.8).tolist(),[1,0])
        self.assertEqual(tiled.global_nms(boxes,scores,.5,[False,False],[0,1],.8).tolist(),[1,0])
        # Higher score still wins, even if it is the fragment; no score penalty is applied.
        self.assertEqual(tiled.global_nms(boxes,[.95,.9],.5,[True,False],[0,1],.8).tolist(),[0])

    def test_edge_ios_threshold_is_inclusive_and_invalid_metadata_rejected(self):
        boxes=[[0,0,10,10],[2,0,22,20]]
        self.assertEqual(tiled.global_nms(boxes,[.9,.8],.5,[True,False],[0,1],.8).tolist(),[0])
        self.assertEqual(tiled.global_nms(boxes,[.9,.8],.5,[True,False],[0,1],.80001).tolist(),[0,1])
        for kwargs in [{'edge_flags':[True]}, {'tile_ids':[0]}, {'edge_ios':-.1}, {'edge_ios':np.nan}]:
            with self.assertRaises(ValueError):tiled.global_nms(boxes,[.9,.8],**kwargs)
        for margin in [-1.,np.nan,np.inf]:
            with self.assertRaises(ValueError):tiled.map_tile_boxes([],[],(0,0,10,10),(10,10),margin)

    def test_inference_propagates_edge_flags_for_low_iou_fragments(self):
        model=FakeModel([([[10,715,30,720]],[.7]),([[10,155,30,200]],[.9])])
        boxes,scores=tiled.infer_image(model,np.zeros((1280,720,3),np.uint8),
                                      {'inference_mode':'tiled','imgsz':768},'cpu')
        np.testing.assert_array_equal(boxes,[[10,715,30,760]])
        self.assertEqual(len(scores),1)

    def test_tiled_inference_maps_then_deduplicates_and_preserves_other_view(self):
        model=FakeModel([([[10,600,30,630],[100,710,120,720]],[.9,.7]),
                         ([[10,40,30,70],[100,150,120,160]],[.8,.75])])
        cfg={'inference_mode':'tiled','imgsz':768,'tile_size':720,'overlap':.22,
             'iou':.6,'global_iou':.5,'border_margin':2}
        boxes,scores=tiled.infer_image(model,np.zeros((1280,720,3),np.uint8),cfg,'cpu')
        np.testing.assert_array_equal(boxes,[[10,600,30,630],[100,710,120,720]])
        self.assertEqual(len(model.calls),2)
        for shape,kwargs in model.calls:
            self.assertEqual(shape,(720,720,3));self.assertEqual(kwargs['conf'],.01)
            self.assertEqual(kwargs['device'],'cpu');self.assertEqual(kwargs['imgsz'],768)
            self.assertEqual(kwargs['iou'],.6);self.assertEqual(kwargs['max_det'],500)

    def test_small_image_tiled_has_one_view_and_empty_is_safe(self):
        model=FakeModel([([],[])])
        boxes,scores=tiled.infer_image(model,np.zeros((80,100,3),np.uint8),{'inference_mode':'tiled','imgsz':768},'cpu')
        self.assertEqual(boxes.shape,(0,4));self.assertEqual(scores.shape,(0,));self.assertEqual(len(model.calls),1)

    def test_full_mode_does_not_tile_and_uses_fixed_low_confidence(self):
        model=FakeModel([([[0,0,5,5]],[.02])])
        with patch('apple_counter.prepare_tiled.tile_windows',side_effect=AssertionError('full must not tile')):
            boxes,scores=tiled.infer_image(model,np.zeros((30,20,3),np.uint8),{'inference_mode':'full','imgsz':960},'cpu')
        self.assertEqual(len(boxes),1);self.assertEqual(model.calls[0][1]['conf'],.01)

    def test_rejects_unknown_mode_image_and_nonapple_model(self):
        with self.assertRaises(ValueError):tiled.infer_image(FakeModel([]),np.zeros((4,4)),{'imgsz':960},'cpu')
        with self.assertRaises(ValueError):tiled.infer_image(FakeModel([]),np.zeros((4,4,3)),{'imgsz':960,'inference_mode':'bad'},'cpu')
        model=FakeModel([]);model.names={0:'apple',1:'person'}
        with self.assertRaises(ValueError):tiled.infer_image(model,np.zeros((4,4,3)),{'imgsz':960},'cpu')


class CalibrationTests(unittest.TestCase):
    def test_crossfit_fits_other_sequence_not_held_sequence(self):
        records=records_counts();pred=predictions_for(records,[[.9,.3]]*4)
        cal=optimize.calibrate(records,pred,[.25,.35])
        folds=cal['crossfit_folds']
        self.assertEqual([(f['fit_sequence'],f['held_sequence'],f['confidence']) for f in folds],
                         [('20300101_000001','20300101_000002',.35),('20300101_000002','20300101_000001',.25)])
        self.assertEqual(cal['crossfit_macro_mae'],1);self.assertEqual(cal['crossfit_aggregate']['mae'],1)
        self.assertEqual(cal['chosen']['confidence'],.35)
        self.assertEqual(cal['chosen']['sequence_macro_mae'],.5)

    def test_held_labels_do_not_influence_that_folds_calibration(self):
        a=records_counts();b=records_counts((1,1,4,4))
        original=optimize.calibrate(a,predictions_for(a,[[.9,.3]]*4),[.25,.35])
        perturbed=optimize.calibrate(b,predictions_for(b,[[.9,.3]]*4),[.25,.35])
        self.assertEqual(original['crossfit_folds'][0]['confidence'],perturbed['crossfit_folds'][0]['confidence'])
        self.assertNotEqual(original['crossfit_folds'][0]['held_mae'],perturbed['crossfit_folds'][0]['held_mae'])

    def test_macro_is_equal_sequence_not_frame_weighted(self):
        records=records_counts((0,0,0,4))[:3]
        records[2]=(Path('20300101_000002_image1.png'),np.tile([0.,0.,4.,4.],(4,1)))
        pred=predictions_for(records,[[],[],[]]);s=optimize.score_threshold(records,pred,.35)
        self.assertEqual(s['sequence_macro_mae'],2);self.assertAlmostEqual(s['aggregate']['mae'],4/3)

    def test_inclusive_threshold_and_float32_value_semantics(self):
        records=records_counts((1,1,1,1));pred=predictions_for(records,[[.35]]*4)
        self.assertEqual(optimize.score_threshold(records,pred,.35)['aggregate']['mae'],0)
        pred=predictions_for(records,[[float(np.float32(.35))]]*4)
        self.assertEqual(optimize.score_threshold(records,pred,.35)['aggregate']['mae'],1)

    def test_two_groups_and_prediction_alignment_are_enforced(self):
        records=records_counts();pred=predictions_for(records,[[]]*4)
        with self.assertRaises(ValueError):optimize.group_indices(records[:2])
        with self.assertRaises(ValueError):optimize.calibrate(records,pred[:-1],[.35])
        pred[0]['image']='wrong.png'
        with self.assertRaises(ValueError):optimize.calibrate(records,pred,[.35])

    def test_exact_ties_prefer_higher_confidence_without_held_out_lookup(self):
        records=records_counts((1,1,1,1));pred=predictions_for(records,[[.9]]*4)
        cal=optimize.calibrate(records,pred,[.15,.25,.35,.45,.55])
        self.assertEqual(cal['chosen']['confidence'],.55)
        self.assertEqual([f['confidence'] for f in cal['crossfit_folds']],[.55,.55])


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.base={'aggregate':{'mae':10.,'rmse':12.},'per_sequence':{'A':{'mae':10.},'B':{'mae':10.}}}
        self.cross={'crossfit_macro_mae':10.,'crossfit_aggregate':{'mae':10.,'rmse':12.},
                    'crossfit_per_sequence':{'A':{'mae':10.},'B':{'mae':10.}}}
        self.candidate={'calibration':{'chosen':{'aggregate':{'mae':9.,'rmse':12.},
                        'per_sequence':{'A':{'mae':10.},'B':{'mae':10.}}},
                        'crossfit_macro_mae':9.,'crossfit_aggregate':{'mae':9.,'rmse':12.},
                        'crossfit_per_sequence':{'A':{'mae':9.5},'B':{'mae':8.5}}}}

    def test_boundary_gates_accept_exact_required_improvements(self):
        self.assertEqual(optimize.promotion_reasons(self.candidate,self.base,self.cross),[])

    def test_each_gate_independently_rejects(self):
        failures=[(('crossfit_macro_mae',),9.001,'macro'),
                  (('crossfit_aggregate','mae'),9.001,'aggregate'),
                  (('crossfit_aggregate','rmse'),12.001,'RMSE'),
                  (('crossfit_per_sequence','A','mae'),9.501,'sequence'),
                  (('chosen','aggregate','mae'),9.001,'deployment aggregate'),
                  (('chosen','aggregate','rmse'),12.001,'deployment RMSE'),
                  (('chosen','per_sequence','A','mae'),10.001,'deployment sequence')]
        for path,value,fragment in failures:
            candidate=copy.deepcopy(self.candidate);cursor=candidate['calibration']
            for key in path[:-1]:cursor=cursor[key]
            cursor[path[-1]]=value
            reasons=optimize.promotion_reasons(candidate,self.base,self.cross)
            self.assertTrue(any(fragment in reason for reason in reasons),(path,reasons))

    def test_one_group_gain_cannot_hide_other_groups_regression(self):
        c=copy.deepcopy(self.candidate)
        c['calibration']['crossfit_per_sequence']={'A':{'mae':0.},'B':{'mae':10.}}
        c['calibration']['crossfit_macro_mae']=5.
        self.assertTrue(any('sequence' in r for r in optimize.promotion_reasons(c,self.base,self.cross)))


class ValidationBoundaryTests(unittest.TestCase):
    def test_changed_protocol_or_manifests_are_rejected_before_data_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'protocol.json';p.write_text(json.dumps({'split_manifest':'never_read_parent'}))
            for key in ['protocol_sha256','parent_manifest_sha256','tile_manifest_sha256']:
                lock={k:'a'*64 for k in ['protocol_sha256','parent_manifest_sha256','tile_manifest_sha256']};lock[key]='b'*64
                (root/'protocol_lock.json').write_text(json.dumps(lock))
                args=SimpleNamespace(protocol=str(p),out=str(root),yaml='never_read_tiles/data.yaml')
                with self.subTest(key=key),patch.dict('sys.modules',{'ultralytics':SimpleNamespace(YOLO=Mock())}), \
                     patch.object(optimize,'seed_everything'),patch.object(optimize,'checkpoint_sha256',return_value='a'*64), \
                     patch.object(optimize,'load_records') as loader:
                    with self.assertRaises(ValueError):optimize.validate(args)
                    loader.assert_not_called()

    def test_validate_only_requests_validation_then_freezes_selection(self):
        records=records_counts();baseline=predictions_for(records,[[.9,.3]]*4)
        candidate=predictions_for(records,[[.9],[.9],[.9,.9],[.9,.9]])
        protocol={'training':{},'split_manifest':'never_read_manifest.json','fixed_inference':{'iou':.6,'global_iou':.5,'tile_size':720,'overlap':.22},
                  'confidence_grid':[.15,.25,.35,.45,.55],
                  'candidates':[{'id':'baseline_full','weights':'baseline.pt','inference_mode':'full','imgsz':960},
                                {'id':'s_tiled','weights':'candidate.pt','inference_mode':'tiled','imgsz':768}]}
        previous=Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp);p=Path('protocol.json');p.write_text(json.dumps(protocol))
                folder=Path('results/20261114_030046_detection');folder.mkdir(parents=True)
                (folder/'selection.json').write_text(json.dumps({'imgsz':960,'iou':.6}))
                (folder/'val_detections.json').write_text(json.dumps(baseline))
                Path('optimization').mkdir()
                Path('optimization/protocol_lock.json').write_text(json.dumps({
                    'protocol_sha256':'a'*64,'parent_manifest_sha256':'a'*64,'tile_manifest_sha256':'a'*64}))
                args=SimpleNamespace(protocol=str(p),out='optimization',data='NEVER_READ_DATA',prepared='NEVER_READ_PREPARED',
                                     yaml='never_read_tiles/data.yaml',device='cpu')
                loader=Mock(return_value=records)
                with patch.dict('sys.modules',{'ultralytics':SimpleNamespace(YOLO=Mock())}), \
                     patch.object(optimize,'seed_everything'),patch.object(optimize,'load_records',loader), \
                     patch.object(optimize,'checkpoint_sha256',return_value='a'*64), \
                     patch.object(optimize,'verify_selection_checkpoint'),patch.object(optimize,'write_results'), \
                     patch.object(optimize,'run_tiled_predictions',return_value=(candidate,.1)) as infer:
                    optimize.validate(args)
                    loader.assert_called_once_with('NEVER_READ_DATA','NEVER_READ_PREPARED','val')
                    infer.assert_called_once()
                    selection=json.loads(Path('optimization/selection.json').read_text())
                    self.assertTrue(selection['promoted']);self.assertEqual(selection['id'],'s_tiled')
                    self.assertEqual(selection['protocol_sha256'],'a'*64)
                    with self.assertRaises(FileExistsError):optimize.validate(args)
                    self.assertEqual(loader.call_count,1)
            finally:os.chdir(previous)


if __name__=='__main__':unittest.main()
