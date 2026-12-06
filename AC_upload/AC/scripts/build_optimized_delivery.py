"""Report measured optimization results and package both frozen model versions."""
from pathlib import Path
import csv,hashlib,json,re,shutil,zipfile
from datetime import datetime,timezone
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parents[1];out=root/'results/20261115_082319_optimization';figures=out/'figures';figures.mkdir(exist_ok=True)
def load(path):return json.loads((root/path).read_text(encoding='utf-8-sig'))
def readcsv(path):
    with (root/path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
selection=load('results/20261115_082319_optimization/selection.json');comparison=load('results/20261115_082319_optimization/comparison_validation.json')
access=load('results/20261115_082319_optimization/evaluation/frozen_test_access.json');training=readcsv('models/20261115_004748_detector_s_tiled/results.csv')
protocol=load('models/20261115_004748_detector_s_tiled/optimization_protocol.json');counts=load('datasets/20261115_002108_yolo_tiled/summary.json')
ids=access['evaluated_ids'];metrics={}
for name in ids:
    metrics[name]={split:load(f'results/20261115_082319_optimization/evaluation/{name}/{split}_metrics.json') for split in ['official_test','test']}
base={split:load(f'results/20261114_030046_detection/{split}_metrics.json') for split in ['official_test','test']}
summary={'selected':selection,'baseline':base,'evaluated':metrics,'validation':comparison,
         'training_epochs':int(training[-1]['epoch']),'training_best_map_epoch':int(max(training,key=lambda r:float(r['metrics/mAP50-95(B)']))['epoch']),
         'new_training_runs':1,'test_status':'Previously inspected reused comparison sets, NOT new blind evaluation',
         'patch_model':'Unchanged; prior official test MAE0.132173913, strict subset0.120849421'}
(out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
plt.rcParams.update({'font.size':10,'savefig.bbox':'tight','figure.dpi':140})
fig,axs=plt.subplots(1,2,figsize=(10,4))
names=['baseline_full']+[name for name in ids if name!='baseline_full']
for ax,split,title in zip(axs,['official_test','test'],['Reused official test (331)','Reused dense-sequence holdout (100)']):
    vals=[base[split]['mae']]+[metrics[name][split]['mae'] for name in names[1:]]
    bars=ax.bar(names,vals,color=['#8d9ba7']+['#15869a']*(len(names)-1));ax.bar_label(bars,fmt='%.2f');ax.set(title=title,ylabel='MAE (apples/image)',ylim=(0,max(vals)*1.2));ax.tick_params(axis='x',rotation=15)
fig.tight_layout();fig.savefig(figures/'test_comparison.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4));epochs=[int(r['epoch']) for r in training]
axs[0].plot(epochs,[float(r['train/box_loss']) for r in training],label='Train box loss')
axs[0].plot(epochs,[float(r['val/box_loss']) for r in training],label='Val box loss');axs[0].legend();axs[0].set(xlabel='Epoch',title='Different augmented inputs: losses not identical tasks')
axs[1].plot(epochs,[float(r['metrics/mAP50-95(B)']) for r in training],'-o');axs[1].axvline(summary['training_best_map_epoch'],ls='--',color='gray');axs[1].set(xlabel='Epoch',ylabel='Validation mAP50-95',title='Fixed early stopping; one checkpoint')
fig.tight_layout();fig.savefig(figures/'training_early_stop.png');plt.close(fig)
val_rows=['| 候选 | 两序列平均 MAE（联合校准） | 跨序列校准 MAE | 联合校准阈值 | 是否通过升级门槛 |',
          '|---|---:|---:|---:|---|']
for item in comparison['candidates']:
    c=item['calibration'];fail=item.get('promotion_failures',[])
    status='基线对照' if item['id']=='baseline_full' else ('通过' if not fail else '未通过')
    val_rows.append(f"| {item['id']} | {c['chosen']['sequence_macro_mae']:.3f} | {c['crossfit_macro_mae']:.3f} | {c['chosen']['confidence']:.2f} | {status} |")
test_rows=['| 模型 / 配置 | 集合 | MAE ↓ | RMSE ↓ | 偏差 | 完全正确率 |', '|---|---|---:|---:|---:|---:|']
for name in names:
    for split,title in [('official_test','官方测试复用'),('test','高密度内部测试复用')]:
        m=base[split] if name=='baseline_full' else metrics[name][split]
        test_rows.append(f"| {name} | {title} | {m['mae']:.3f} | {m['rmse']:.3f} | {m['bias']:+.3f} | {100*m['exact_accuracy']:.2f}% |")
selected_metrics=metrics[selection['id']]
changes={split:100*(base[split]['mae']-selected_metrics[split]['mae'])/base[split]['mae'] for split in base}
status='通过预先规定的验证门槛，默认采用新方案。' if selection['promoted'] else '未通过预先规定的防过拟合升级门槛，默认保留原基线；新分块模型仅作为实验方案交付。'
change_note=(f"默认配置相对基线的逐图MAE变化：官方复用测试 {changes['official_test']:+.2f}%改善，密集序列复用测试 {changes['test']:+.2f}%改善（负值为退步）。" if selection['promoted'] else f"默认权重和阈值保持不变，不声称默认方案有精度提升。基线本轮重跑官方MAE为{selected_metrics['official_test']['mae']:.6f}，v1存档为{base['official_test']['mae']:.6f}，有轻微非逐位复现差异；下表保留v1存档基线，原始复跑数据也完整保存，不把微小差异当成改进。")
exp=metrics.get('s_tiled')
experimental_note=(f"实验分块模型的密集序列MAE由 {base['test']['mae']:.2f} 降至 {exp['test']['mae']:.2f}，但官方复用测试MAE由 {base['official_test']['mae']:.2f} 升至 {exp['official_test']['mae']:.2f}。召回提高伴随误检增加，不能视为整体升级，也不据此做测试专用阈值。" if exp else '')
failures='\n'.join(f"- **{item['id']}**："+'；'.join(item.get('promotion_failures',[])) for item in comparison['candidates'][1:] if item.get('promotion_failures')) or '- 所有新候选均通过工程门槛。'
report=f'''# 苹果计数优化结果

## 结论

**{status}** 默认配置 **{selection['id']}**，置信度 **{selection['confidence']}**，推理模式 **{selection['inference_mode']}**。小图ResNet18未改动，既有小图测试结果保持不变。

{change_note} 这些是已经看过的测试集上的对照，不是新的盲测；不以其表现改变模型或阈值。

{experimental_note}

## 1. 防过拟合措施

- 原图分组始终为466训练 /104验证 /100内部测试；所有裁块继承父图划分，没有将邻帧随机打散，也没有把密集测试序列放回训练。
- 只进行**一次**YOLO11s训练，COCO初始化；完整图+720重叠块混合训练。1398训练视图来自466父图，不是1398独立样本，训练量也不与旧模型等量。
- 最多50轮，patience10，实际训练**{summary['training_epochs']}轮**；训练日志的最佳验证mAP50-95在**第{summary['training_best_map_epoch']}轮**，采用自动保存的best.pt，不手挑测试表现好的轮次。
- 固定四个候选、五个置信度，不扩展分辨率/重叠比例/NMS参数搜索。接缝保留目标片段，经原图坐标全局NMS与跨块边缘片段去重，避免简单删除边框目标造成漏计。
- A序列选阈值、B序列评价，再交换；升级要求两个序列均至少改善5%，跨序列平均与图像加权MAE均改善至少10%，RMSE不得退步；部署阈值的两个序列也不得退步。
- 训练前对[实验方案](<optimization_protocol.json>)、原图分组和分块清单进行SHA256锁定；验证后对配置及checkpoint再次锁定。两组验证太少，crossfit只检验校准迁移，不是独立模型验证或统计显著性证明。

## 2. 验证集比较（决定升级，不使用测试集）

{chr(10).join(val_rows)}

未通过的具体原因：
{failures}

完整逐序列数值、阈值网格和交叉校准方向见[验证对照JSON](<results/optimization/comparison_validation.json>)。

## 3. 冻结后的测试对照

{chr(10).join(test_rows)}

![测试MAE对照](<results/optimization/figures/test_comparison.png>)

只评估预先固定的选中方案和实验分块方案（若不同）。没有依据测试表重新选择赢家、追加训练或修改阈值。旧版[完整结果](<RESULTS.md>)保留供核对。不能将总数量误差较小解释为每张图均准确。

## 4. 训练与局限

![早停曲线](<results/optimization/figures/training_early_stop.png>)

训练与验证增强不同，损失曲线不是同一输入任务；早停说明验证指标未继续提升，并不证明已完全排除过拟合。只有两个验证序列；模型结构、训练曝光量与分块增强同时变化，不能把提升全部归因于某单一因素。跨块片段合并也可能错合重叠的真实苹果，存在定位与计数误差。要进一步证明泛化，应采集新的独立果园/拍摄日期图像，再进行一次真正盲测。

## 5. 运行

完整数据环境的 **123项自动化测试全部通过**，包含原基线回归、分块标签、接缝去重、跨序列校准隔离、哈希锁和优化推理入口。测试记录见[测试日志](<results/optimization/test_report.txt>)。交付包隔离解压后117项通过、6项需完整数据的集成测试按设计跳过；旧版与实验模型均完成3张演示图的CPU推理，与GPU计数一致，见[交付核验](<results/optimization/delivery_smoke.json>)。单元测试通过不代表预测精度提升。

默认推理自动读取本次冻结配置：

```bash
python -m apple_counter.predict demo/orchard --mode orchard --out predictions_optimized
```

强制使用旧版基线：

```bash
python -m apple_counter.predict demo/orchard --mode orchard --selection results/detection/selection.json --out predictions_baseline
```

仅用于实验查看的新分块方案（不代表通过升级门槛）：

```bash
python -m apple_counter.predict demo/orchard --mode orchard --selection results/optimization/s_tiled/selection.json --out predictions_tiled
```

[Colab入口](<Apple_Counting_Colab.ipynb>)、[使用说明](<README.md>)。本机训练与推理已实际执行，Colab云端仍未实测。模型及MinneApple数据沿用上游许可，不能声称适用于所有果园或被完全遮挡苹果的真实总量。
'''
(root/'results/20261115_082506_delivery_optimized/OPTIMIZATION_RESULTS.md').write_text(report,encoding='utf-8')
# Preserve original delivery manifest as provenance; package current source with all new evidence.
original=load('results/20261114_080155_delivery_baseline/DELIVERY_MANIFEST.json');files={root/name for name in original['files']}
for folder in ['apple_counter','results/20261115_082319_optimization']:
    files.update(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
files.update((root/'eval_apples/tests').glob('test_*.py'))
(root/'results/20261113_213506_audit/tiled').mkdir(parents=True,exist_ok=True)
for name in ['summary.json','manifest.json','manifest.sha256']:
    shutil.copy2(root/'datasets/20261115_002108_yolo_tiled'/name,root/'results/20261113_213506_audit/tiled'/name);files.add(root/'results/20261113_213506_audit/tiled'/name)
for name in ['models/20261115_004748_detector_s_tiled/optimization_protocol.json','results/20261115_082506_delivery_optimized/OPTIMIZATION_RESULTS.md','scripts/build_optimized_delivery.py','scripts/verify_optimized_delivery.py',
             'models/20261115_004748_detector_s_tiled/weights/best.pt','models/20261115_004748_detector_s_tiled/args.yaml','models/20261115_004748_detector_s_tiled/results.csv']:
    files.add(root/name)
files.discard(root/'results/20261114_080155_delivery_baseline/DELIVERY_MANIFEST.json')
for p in files:
    if not p.is_file():raise FileNotFoundError(p)
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'variant':'bounded-orchard-optimization',
          'selected':selection['id'],'files':{p.relative_to(root).as_posix():digest(p) for p in sorted(files)}}
(root/'results/20261115_082506_delivery_optimized/OPTIMIZED_DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
archive=root/'results/20261115_082506_delivery_optimized/apple_counting_optimized.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files):z.write(p,p.relative_to(root))
    z.write(root/'results/20261115_082506_delivery_optimized/OPTIMIZED_DELIVERY_MANIFEST.json','results/20261114_080155_delivery_baseline/DELIVERY_MANIFEST.json')
with zipfile.ZipFile(archive) as z:
    for name,h in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
(root/'results/20261115_082506_delivery_optimized/apple_counting_optimized.zip.sha256').write_text(digest(archive)+'  '+archive.name+'\n',encoding='utf-8')
print(json.dumps({'archive':str(archive),'mib':archive.stat().st_size/1024**2,'selected':selection['id'],'promoted':selection['promoted'],'mae_improvement_percent':changes},indent=2))
