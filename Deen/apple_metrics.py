import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont




def load_truth(label_file, width, height):
    """YOLO label file (class cx cy w h, normalised) -> (N, 4) array of xyxy pixel boxes."""
    boxes = []
    for line in Path(label_file).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        _, cx, cy, w, h = map(float, line.split()[:5])
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height])
    return np.array(boxes, dtype=float).reshape(-1, 4)


def iou_matrix(a, b):
    """IoU of every box in a (N,4) with every box in b (M,4); boxes are xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def match(pred, scores, truth, thr):

    ious = iou_matrix(pred, truth)
    order = np.argsort(-np.asarray(scores, dtype=float)) if len(pred) else []
    taken = np.zeros(len(truth), dtype=bool)
    matches, fp = [], []
    for i in order:
        if len(truth) == 0:
            fp.append(int(i))
            continue
        row = np.where(taken, -1.0, ious[i])      # ignore true boxes that are already used
        j = int(row.argmax())
        if row[j] >= thr:
            taken[j] = True
            matches.append((int(i), j, float(row[j])))
        else:
            fp.append(int(i))
    fn = [j for j in range(len(truth)) if not taken[j]]
    return matches, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f



def evaluate_run(run, data_dir, thresholds):
    run = Path(run)
    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    dataset = Path(data_dir or summary['dataset'])
    if not dataset.is_dir():
        raise SystemExit(f'Dataset folder not found: {dataset}\n'
                         'summary.json stores the path from the machine that made the run (E:/... on Deen\'s PC). '
                         'Pass your own copy with --data path/to/apple_yolo (the folder containing images/ and labels/).')
    split = summary.get('split', 'val')
    predictions = json.loads((run / 'predictions.json').read_text(encoding='utf-8'))
    rows, details = [], {}
    for p in predictions:
        name = p['image']
        with Image.open(dataset / 'images' / split / name) as im:
            width, height = im.size
        truth = load_truth(dataset / 'labels' / split / Path(name).with_suffix('.txt').name, width, height)
        boxes = np.array(p['boxes_xyxy'], dtype=float).reshape(-1, 4)
        scores = p['confidence']
        details[name] = (boxes, scores, truth)
        row = dict(image=name, n_true=len(truth), n_pred=len(boxes), count_error=len(boxes) - len(truth))
        for t in thresholds:
            k = int(round(t * 100))
            m, fp, fn = match(boxes, scores, truth, t)
            row.update({f'tp_{k}': len(m), f'fp_{k}': len(fp), f'fn_{k}': len(fn),
                        f'iou_sum_{k}': sum(x[2] for x in m)})
        rows.append(row)
    return summary, rows, details, dataset, split


def summarise(rows, thresholds):
    err = np.array([r['count_error'] for r in rows], dtype=float)
    out = dict(images=len(rows), MAE=float(np.abs(err).mean()),
               RMSE=float(np.sqrt((err ** 2).mean())), bias=float(err.mean()))
    for t in thresholds:
        k = int(round(t * 100))
        tp = sum(r[f'tp_{k}'] for r in rows)
        fp = sum(r[f'fp_{k}'] for r in rows)
        fn = sum(r[f'fn_{k}'] for r in rows)
        p, r_, f = prf(tp, fp, fn)          
        out.update({f'TP_{k}': tp, f'FP_{k}': fp, f'FN_{k}': fn,
                    f'precision_{k}': p, f'recall_{k}': r_, f'F1_{k}': f,
                    f'mean_matched_iou_{k}': sum(r[f'iou_sum_{k}'] for r in rows) / tp if tp else 0.0})
    return out


def bootstrap_mae_diff(base_abs, other_abs, n=5000, seed=0):
    """95% interval for MAE(other) - MAE(base), resampling images with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(base_abs), size=(n, len(base_abs)))
    diff = other_abs[idx].mean(axis=1) - base_abs[idx].mean(axis=1)
    return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))



def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                         
        return ImageFont.load_default()


def draw_failures(rows, details, dataset, split, out_dir, top, thr):
    """Worst images ranked by FP+FN (box-level), so equal-count-but-wrong images are not hidden."""
    k = int(round(thr * 100))
    worst = sorted(rows, key=lambda r: r[f'fp_{k}'] + r[f'fn_{k}'], reverse=True)[:top]
    out_dir.mkdir(parents=True, exist_ok=True)
    header = 80
    for r in worst:
        boxes, scores, truth = details[r['image']]
        matches, fp, fn = match(boxes, scores, truth, thr)
        with Image.open(dataset / 'images' / split / r['image']) as src:
            image = src.convert('RGB')
        canvas = Image.new('RGB', (image.width, image.height + header), 'black')
        canvas.paste(image, (0, header))
        d = ImageDraw.Draw(canvas)
        d.text((10, 8), f"{r['image']}  true={r['n_true']} pred={r['n_pred']}  "
                        f"TP={len(matches)} FP={len(fp)} FN={len(fn)}  (match IoU {thr})",
               fill='white', font=_font(20))
        d.text((10, 44), 'GREEN = correct detection   RED = false positive   YELLOW = missed apple',
               fill='white', font=_font(16))

        def box(b, colour):
            d.rectangle((b[0], b[1] + header, b[2], b[3] + header), outline=colour, width=2)
        for i, _, _ in matches:
            box(boxes[i], 'lime')
        for i in fp:
            box(boxes[i], 'red')
        for j in fn:
            box(truth[j], 'yellow')
        canvas.save(out_dir / r['image'])


def count_scatter(label, rows, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed - skipping count scatter plot')
        return
    true = [r['n_true'] for r in rows]
    pred = [r['n_pred'] for r in rows]
    top = max(true + pred + [1])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(true, pred, s=14, alpha=0.6)
    ax.plot([0, top], [0, top], 'k--', lw=1, label='perfect count')
    ax.set_xlabel('annotated apples per image')
    ax.set_ylabel('predicted apples per image')
    ax.set_title(f'Count agreement: {label}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, metavar='LABEL=DIR',
                    help='a runs/counting/<exp>/<run> folder; repeat for several runs')
    ap.add_argument('--data', type=Path, help='dataset root with images/<split> and labels/<split> '
                                              '(default: path stored in summary.json, which is E:/... on Deen\'s PC)')
    ap.add_argument('--out', type=Path, default=Path('eval_apples'))
    ap.add_argument('--match-iou', type=float, nargs='+', default=[0.5, 0.75])
    ap.add_argument('--plots', type=int, default=0, metavar='N', help='draw the worst N images per run')
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    thresholds = args.match_iou
    results = {}
    for spec in args.run:
        label, _, path = spec.partition('=')
        if not path:
            label, path = Path(spec).name, spec
        summary, rows, details, dataset, split = evaluate_run(path, args.data, thresholds)
        stats = summarise(rows, thresholds)
        if 'MAE' in summary and abs(summary['MAE'] - stats['MAE']) > 1e-9:
            print(f'WARNING {label}: recomputed MAE {stats["MAE"]:.4f} != summary.json MAE {summary["MAE"]:.4f}')
        folder = args.out / label
        folder.mkdir(exist_ok=True)
        with (folder / 'per_image.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (folder / 'metrics.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
        count_scatter(label, rows, folder / 'count_scatter.png')
        if args.plots:
            draw_failures(rows, details, dataset, split, folder / 'failures', args.plots, thresholds[0])
        results[label] = (stats, rows)
        print(f'{label}: {len(rows)} images, MAE {stats["MAE"]:.3f}, '
              f'F1@{thresholds[0]} {stats[f"F1_{int(round(thresholds[0]*100))}"]:.3f}')


    head = ['Run', 'MAE', 'RMSE', 'Bias']
    for t in thresholds:
        head += [f'P@{t:g}', f'R@{t:g}', f'F1@{t:g}']
    head.append(f'Mean IoU of hits @{thresholds[0]:g}')
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for label, (s, _) in results.items():
        cells = [label, f'{s["MAE"]:.3f}', f'{s["RMSE"]:.3f}', f'{s["bias"]:+.3f}']
        for t in thresholds:
            k = int(round(t * 100))
            cells += [f'{s[f"precision_{k}"]:.3f}', f'{s[f"recall_{k}"]:.3f}', f'{s[f"F1_{k}"]:.3f}']
        cells.append(f'{s[f"mean_matched_iou_{int(round(thresholds[0]*100))}"]:.3f}')
        lines.append('| ' + ' | '.join(cells) + ' |')


    labels = list(results)
    if len(labels) > 1:
        base = labels[0]
        base_rows = {r['image']: r for r in results[base][1]}
        lines += ['', f'Paired comparison against baseline `{base}` (same images, 95% bootstrap interval over images):', '',
                  '| Run | MAE change | 95% interval | Images better | Images worse | Same |', '|---|---|---|---|---|---|']
        for label in labels[1:]:
            other_rows = {r['image']: r for r in results[label][1]}
            if set(other_rows) != set(base_rows):
                lines.append(f'| {label} | image sets differ - not comparable | | | | |')
                continue
            names = sorted(base_rows)
            b = np.array([abs(base_rows[n]['count_error']) for n in names], dtype=float)
            o = np.array([abs(other_rows[n]['count_error']) for n in names], dtype=float)
            lo, hi = bootstrap_mae_diff(b, o)
            lines.append(f'| {label} | {o.mean() - b.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | '
                         f'{int((o < b).sum())} | {int((o > b).sum())} | {int((o == b).sum())} |')
        lines.append('')
        lines.append('If the interval contains 0, the MAE difference could be noise.')

    (args.out / 'apple_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + '\n'.join(lines))
    print(f'\nSaved to {args.out}/')


if __name__ == '__main__':
    main()