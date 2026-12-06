"""Build a reproducible deliverable from existing measured results; never train/tune."""
from pathlib import Path
import csv,json,hashlib,shutil,zipfile
from datetime import datetime,timezone
root=Path(__file__).resolve().parents[1]

def load(name):return json.loads((root/name).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table_row(label,m):
    return f"| {label} | {m['n_images']} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['exact_accuracy']*100:.2f}% | {m['within_one']*100:.2f}% | {m['bias']:+.4f} |"

count=load('results/20261114_030139_counting/test_metrics.json');cv=load('results/20261114_030139_counting/val_metrics.json')
det=load('results/20261114_030046_detection/official_test_metrics.json');dv=load('results/20261114_030046_detection/val_metrics.json');di=load('results/20261114_030046_detection/test_metrics.json')
base=load('results/20261114_025155_baseline/test_metrics.json');policy=load('annotations/audit_counting_split_policy.json');env=load('results/20261114_080151_final/environment.json')
selection=load('results/20261114_030046_detection/selection.json');history=load('models/20261114_025857_counting/history.json')
summary={'counting_official_test':count,'counting_validation':cv,'detection_official_test':det,
         'detection_validation':dv,'detection_internal_test':di,'baseline_official_test':base,
         'dataset_hygiene':policy['counts'],'environment':env}
(root/'results/20261114_080151_final/summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
rows=['| 场景 / 方法 / 集合 | 图数 | MAE ↓ | RMSE ↓ | 完全正确率 ↑ | 误差≤1 ↑ | 偏差 |',
      '|---|---:|---:|---:|---:|---:|---:|',
      table_row('小图 / ResNet18 / 清理后验证',cv),table_row('小图 / ResNet18 / 官方测试原样',count),
      table_row('小图 / ResNet18 / 预先固定严格测试子集',count['strict_clean_subset']),
      table_row('小图 / HSV基线 / 官方测试原样',base['hsv']),
      table_row('小图 / 训练中位数常数基线 / 官方测试原样',base['constant_median']),
      table_row('果园 / YOLO11n / 序列验证',dv),table_row('果园 / YOLO11n / 内部序列测试',di),
      table_row('果园 / YOLO11n / 官方测试',det)]
report=f'''# 苹果计数实测结果

以下指标来自实际执行保存的逐图预测，不是目标值或示例数据。仅完成苹果任务。模型测试前冻结参数，未根据测试表现再选 checkpoint 或阈值。

## 1. 核心指标

{chr(10).join(rows)}

MAE/RMSE 单位是“苹果/图”，偏差=预测−真值。完整果园图与苹果簇小图不是同一任务难度，不能直接比较两者 MAE。完全正确率按逐图相等统计，不是检测 mAP。

**重要失败案例：内部高密度序列测试 MAE 为 {di['mae']:.2f}、召回率仅 {di['localization']['recall']*100:.2f}%，存在严重漏检；当前模型不能称为通用或高密度果园可靠计数器。** 小图6苹果类别也全部少计1个（仅4张），需更多独立样本验证。保留这些结果而不只展示较好的官方平均值。

- 果园官方测试总计标注 **{det['true_total']:,}** 个、预测 **{int(det['predicted_total']):,}** 个；总量相对误差 **{det['aggregate_relative_error']*100:.2f}%**。正负误差可能抵消，应以逐图 MAE 为主。
- 果园 IoU≥0.5 一对一定位匹配：Precision **{det['localization']['precision']*100:.2f}%**、Recall **{det['localization']['recall']*100:.2f}%**、F1 **{det['localization']['f1']*100:.2f}%**。这不是 AP 或 COCO mAP。
- 小图官方测试类别极不均衡：0–6 的数量为 [39, 2084, 570, 148, 28, 2, 4]；逐类别平均 MAE **{count['macro_mae']:.4f}**，宏平均完全正确率 **{count['macro_exact_accuracy']*100:.2f}%**。高数量样本很少，不能将整体正确率解释为各数量均可靠。

## 2. 数据完整性与评估边界

原始计数训练/验证/测试分别 64,595 / 3,395 / 2,875。解码像素哈希识别 189 张测试图与原训练/验证完全相同，测试内部 47 个像素组的标签互相矛盾（95 张）。仅文件字节哈希会漏掉部分重复，文件名 `_count0` 也不是标签。

在任何学习模型测试之前，冻结 [数据清理规则](<audit_counting_split_policy.json>)：训练去除 206 张，验证去除 14 张，实际训练 **64,389**、验证 **3,381**。初次 10 epoch 试跑停止并隔离，不用于最终权重。最终模型从 ImageNet 初始化重新训练。未修改原始图像或标签。

官方测试保留全部 2,875 张原标签，因此仍含相互矛盾的标注；额外报告预先固定的 **2,590 张**严格子集：排除与原开发集重叠及内部冲突，再按哈希取字典序首个代表。此筛选不依赖模型误差。并不等价于人工清洗真值，也不能排除近重复/相邻帧或跨场景重叠。

果园训练图按完整拍摄序列分成 466 / 104 / 100，另用 331 张官方测试。两份测试包的果园图字节相同，只算一次。内部测试共有 7,539 个苹果、密度明显更高，误差与官方测试的差异应作为泛化限制讨论。只有两个日期，不能宣称三方日期或树木独立。

## 3. 冻结模型与配置

- 小图：ResNet18，96×96，15 epochs；最优 checkpoint 第 **{count['checkpoint_epoch']}** epoch；解码 **{count['decode']}**，水平翻转 TTA **{count['tta']}**。验证集选择，不根据测试成绩更改。
- 果园：YOLO11n，960 训练输入，40 epochs；Ultralytics 验证检测 fitness 选 best；验证集比较 960/1280 后选择 **{selection['imgsz']}** 推理输入，置信度 **{selection['confidence']}**，NMS IoU **{selection['iou']}**，max_det=500。
- 传统对照：HSV/形态学/距离峰值，参数 {base['parameters']}，仅用清理后的验证集选择。
- 硬件：{env['gpu']}，PyTorch {env['torch']}，Ultralytics {env['ultralytics']}。
- 小图官方测试吞吐约 **{count['images_per_second']:.1f} 图/秒**；果园约 **{det['images_per_second']:.1f} 图/秒**。这是此次批量运行观测，包含读取/初始化等开销，不保证部署延迟或多用户吞吐。

## 4. 可视化

### 苹果簇混淆矩阵与对照

![小图混淆矩阵](<results/figures/patch_confusion.png>)

![模型与传统基线对比](<results/figures/patch_comparison.png>)

![固定抽样的苹果簇示例](<results/figures/patch_examples.jpg>)

### 果园图误差与固定抽样

![果园计数误差](<results/figures/orchard_errors.png>)

![果园预测框与真值计数](<results/figures/orchard_examples.jpg>)

示例按排序位置固定抽取，不按误差挑选好图。黄色框为预测，不是标注框；GT 文本来自官方标注。

## 5. 交付与限制

质量检查：完整数据环境下 **66/66 自动化测试通过**；交付包隔离解压后 **60 项通过、6 项需完整数据的集成测试按设计跳过**。CPU 实际推理 3 张果园图和 14 张小图，计数与 GPU 批量评估一致；包内文件逐项 SHA256 核验通过。见 [隔离运行记录](<results/delivery_smoke_test.json>)。

[使用说明](<README.md>)、[Colab notebook](<Apple_Counting_Colab.ipynb>)、[机器可读汇总](<results/summary.json>)。每张测试图的预测保存在 [小图 CSV](<results/counting/test_predictions.csv>) 与 [果园 CSV](<results/detection/official_test_predictions.csv>)，可自行复算指标。

Colab 入口已生成并做本地语法/等效命令检查，未实际在云端执行。小图仅支持0–6且不定位；果园模型存在遮挡漏检、叶片误检、极小目标定位不准等风险。评估范围是数据集标注的目标，不等于对背景、落地果堆或被完全遮挡苹果的完整盘点。未实现跨帧跟踪，不能把重叠视野照片相加当作唯一苹果总量。本结果不证明新果园、不同相机或新光照条件下同样可靠。代码与说明为 AI 辅助成果，课程提交合规性由用户核实。
'''
(root/'results/20261114_080155_delivery_baseline/RESULTS.md').write_text(report,encoding='utf-8')
# Fixed demonstration images: evenly spaced orchard frames and first two per count.
for mode in ['orchard','patch']:(root/'eval_apples/demo'/mode).mkdir(parents=True,exist_ok=True)
orchard=sorted((root/'Apple Dataset/test_data/detection/images').glob('*.png'))
indices=[0,len(orchard)//2,len(orchard)-1]
labels={'orchard':{},'patch':{}}
with (root/'results/20261114_030046_detection/official_test_predictions.csv').open(newline='',encoding='utf-8') as f:gt={r['image']:int(r['true_count']) for r in csv.DictReader(f)}
for i in indices:
    p=orchard[i];shutil.copy2(p,root/'eval_apples/demo/orchard'/p.name);labels['orchard'][p.name]=gt[p.name]
patch=load('Apple Dataset/test_data/counting/ground_truth.json')
for c in range(7):
    names=sorted(n for n,y in patch.items() if int(y)==c)
    for name in names[:2]:
        shutil.copy2(root/'Apple Dataset/test_data/counting/images'/name,root/'eval_apples/demo/patch'/name);labels['patch'][name]=c
(root/'eval_apples/demo/ground_truth.json').write_text(json.dumps(labels,indent=2),encoding='utf-8')
# Keep audit evidence outside datasets/yolo so fresh preparation is not blocked.
(root/'results/20261113_213506_audit/detection').mkdir(parents=True,exist_ok=True)
for name in ['summary.json','manifest.json']:
    shutil.copy2(root/'datasets/20261113_213340_yolo'/name,root/'results/20261113_213506_audit/detection'/name)
# Only final checkpoints/results are included; exploratory pre-audit run is excluded.
files=[]
for folder in ['apple_counter','eval_apples/demo','results/20261114_030139_counting','results/20261114_030046_detection','results/20261114_025127_detection_validation_960','results/20261114_025932_detection_validation_1280','results/20261114_025155_baseline','results/20261114_030141_figures']:
    files.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
files.extend((root/'eval_apples/tests').glob('test_*.py'))
for name in ['README.md','results/20261114_080155_delivery_baseline/RESULTS.md','notebooks/Apple_Counting_Colab.ipynb','requirements.txt','run_demo.ps1','scripts/prepare_archives.py',
             'scripts/make_notebook.py','scripts/build_delivery.py','eval_apples/evaluate_final.py','scripts/verify_delivery.py','annotations/audit_counting_split_policy.json','results/20261113_213506_audit/audit_counting_integrity.json','results/20261113_213506_audit/audit_findings.md',
             'results/20261114_080151_final/summary.json','results/20261114_080151_final/environment.json','results/20261114_080151_final/test_report.txt','results/20261114_080151_final/delivery_smoke_test.json','results/20261114_080151_final/delivery_smoke_test.log','models/20261114_025857_counting/best.pt','models/20261114_025857_counting/config.json',
             'models/20261114_025857_counting/history.json','models/20261114_025857_counting/validation_selection.json','models/20261113_215225_detector/weights/best.pt',
             'models/20261113_215225_detector/args.yaml','models/20261113_215225_detector/results.csv','results/20261113_213506_audit/detection/summary.json','results/20261113_213506_audit/detection/manifest.json']:
    p=root/name
    if not p.is_file():raise FileNotFoundError(p)
    files.append(p)
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'files':{p.relative_to(root).as_posix():sha(p) for p in sorted(set(files))}}
(root/'results/20261114_080155_delivery_baseline/DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');files.append(root/'results/20261114_080155_delivery_baseline/DELIVERY_MANIFEST.json')
archive=root/'results/20261114_080155_delivery_baseline/apple_counting_delivery.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(set(files)):z.write(p,p.relative_to(root))
with zipfile.ZipFile(archive) as z:
    bad=z.testzip()
    if bad:raise ValueError(f'ZIP integrity failure: {bad}')
print('Package:',archive,'bytes:',archive.stat().st_size,'files:',len(set(files)))
print('Key metrics:',json.dumps({'patch_mae':count['mae'],'patch_clean_mae':count['strict_clean_subset']['mae'],'orchard_mae':det['mae']},indent=2))
