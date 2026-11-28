import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

COLORS = "black brown red orange yellow green blue violet grey white gold silver".split()
MISSING = '<missing>'
EXTRA = '<extra>'


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def match_bodies(gt, pred, threshold=.5):
    if not gt or not pred:
        return []
    overlaps = [[box_iou(a['box'], b['box']) for b in pred] for a in gt]
    owner = {}

    def assign(i, seen):
        for j in sorted(range(len(pred)), key=lambda j: overlaps[i][j], reverse=True):
            if overlaps[i][j] < threshold or j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(gt)):
        assign(i, set())
    return sorted((i, j) for j, i in owner.items())


def band_points(band):
    x1, y1, x2, y2 = band['box']
    return np.asarray(band.get('polygon') or [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def match_bands(labels, predictions, threshold=.5):
    candidates = []
    for i, label in enumerate(labels):
        a = cv2.convexHull(band_points(label))
        for j, prediction in enumerate(predictions):
            b = cv2.convexHull(band_points(prediction))
            inter, _ = cv2.intersectConvexConvex(a, b)
            union = cv2.contourArea(a) + cv2.contourArea(b) - inter
            iou = inter / union if union > 0 else 0
            if iou >= threshold:
                candidates.append((iou, i, j))
    used_l, used_p, pairs = set(), set(), []
    for iou, i, j in sorted(candidates, reverse=True):
        if i not in used_l and j not in used_p:
            pairs.append((i, j, iou))
            used_l.add(i)
            used_p.add(j)
    return pairs


def reading_axis(bands):
    centres = np.array([band_points(b).mean(axis=0) for b in bands], dtype=float)
    if len(centres) < 2:
        return np.array([1.0, 0.0])
    axis = np.linalg.svd(centres - centres.mean(axis=0), full_matrices=False)[2][0]
    return -axis if axis[np.abs(axis).argmax()] < 0 else axis


def ordered_colours(bands, axis):
    return [b['color'] for b in sorted(bands, key=lambda b: float(band_points(b).mean(axis=0) @ axis))]


def failure_type(true_seq, pred_seq, found):
    if not found:
        return 'resistor_missed'
    if Counter(pred_seq) == Counter(true_seq):
        return 'correct'
    if len(pred_seq) != len(true_seq):
        return 'wrong_total_band_count'
    return 'wrong_colour_count'


def evaluate_run(run, project):
    run = Path(run)
    metrics_file = run / 'metrics.json'
    if not metrics_file.is_file():
        raise SystemExit(f'{metrics_file} not found. Notebook 04 only writes it when the test split was run against annotations.')
    notebook = json.loads(metrics_file.read_text(encoding='utf-8-sig'))
    predictions = json.loads((run / 'predictions.json').read_text(encoding='utf-8-sig'))
    dataset = project / 'datasets' / notebook['evaluation_dataset']
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8-sig'))
    test_rows = {r['original']: r for r in manifest if r['split'] == 'test'}

    cm = {t: {p: 0 for p in COLORS + [MISSING]} for t in COLORS + [EXTRA]}
    count, rows = Counter(), []
    for item in predictions:
        record = test_rows.get(item['image'])
        if record is None:
            print(f"  note: {item['image']} is not a test image of dataset {notebook['evaluation_dataset']} - skipped")
            continue
        truth = json.loads((dataset / 'snapshot' / f"{record['key']}.json").read_text(encoding='utf-8-sig'))['resistors']
        pred = item['resistors']
        pairs = dict(match_bodies(truth, pred))
        count.update(reference=len(truth), predicted=len(pred), matched=len(pairs))
        for body in pred:
            count['bands_predicted'] += len(body['bands'])
        for j, body in enumerate(pred):
            if j not in pairs.values():
                for b in body['bands']:
                    cm[EXTRA][b['color']] += 1
        for i, gt in enumerate(truth):
            axis = reading_axis(gt['bands'])
            true_seq = ordered_colours(gt['bands'], axis)
            count['bands_labelled'] += len(gt['bands'])
            j = pairs.get(i)
            if j is None:
                pred_bands, pred_seq = [], []
                for b in gt['bands']:
                    cm[b['color']][MISSING] += 1
            else:
                pred_bands = pred[j]['bands']
                pred_seq = ordered_colours(pred_bands, axis)
                hits = match_bands(gt['bands'], pred_bands)
                for k, l, _ in hits:
                    t, p = gt['bands'][k]['color'], pred_bands[l]['color']
                    cm[t][p] += 1
                    count['bands_matched'] += 1
                    count['bands_correct'] += int(t == p)
                hit_l, hit_p = {k for k, _, _ in hits}, {l for _, l, _ in hits}
                for k, b in enumerate(gt['bands']):
                    if k not in hit_l:
                        cm[b['color']][MISSING] += 1
                for l, b in enumerate(pred_bands):
                    if l not in hit_p:
                        cm[EXTRA][b['color']] += 1
            rows.append(dict(image=item['image'], resistor=i + 1, found=j is not None,
                             true_bands=len(true_seq), pred_bands=len(pred_seq),
                             total_count_match=len(true_seq) == len(pred_seq),
                             colour_count_match=Counter(true_seq) == Counter(pred_seq),
                             true_colours=' '.join(true_seq), pred_colours=' '.join(pred_seq),
                             failure_type=failure_type(true_seq, pred_seq, j is not None),
                             _true=true_seq, _pred=pred_seq, _gt_box=gt['box'],
                             _gt_bands=gt['bands'], _pred_bands=pred_bands))
    return notebook, rows, cm, count


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def summarise(rows, cm, count):
    n, found = len(rows), [r for r in rows if r['found']]
    tot_ok = lambda r: len(r['_true']) == len(r['_pred'])
    cnt_ok = lambda r: Counter(r['_true']) == Counter(r['_pred'])
    err = lambda r, c: abs(r['_pred'].count(c) - r['_true'].count(c))
    frac = lambda k, d: k / d if d else None
    labelled, predicted = count['bands_labelled'], count['bands_predicted']
    matched, correct = count['bands_matched'], count['bands_correct']

    per_colour = {}
    for c in COLORS:
        tp = cm[c][c]
        fn = sum(cm[c].values()) - tp
        fp = sum(cm[t][c] for t in cm) - tp
        p, r = frac(tp, tp + fp), frac(tp, tp + fn)
        per_colour[c] = dict(precision=p, recall=r, support=tp + fn,
                             f1=(2 * p * r / (p + r)) if p and r else (0.0 if p is not None and r is not None else None))
    return dict(
        resistors=n, bodies_found=len(found), bodies_missed=n - len(found),
        extra_bodies=count['predicted'] - count['matched'],
        body_recall=frac(len(found), n), body_precision=frac(count['matched'], count['predicted']),
        exact_total_bands_all=frac(sum(map(tot_ok, rows)), n),
        exact_total_bands_found_only=frac(sum(map(tot_ok, found)), len(found)),
        exact_counts_all=frac(sum(map(cnt_ok, rows)), n),
        exact_counts_found_only=frac(sum(map(cnt_ok, found)), len(found)),
        band_count_MAE_all=mean(abs(len(r['_pred']) - len(r['_true'])) for r in rows),
        band_count_MAE_found_only=mean(abs(len(r['_pred']) - len(r['_true'])) for r in found),
        per_colour_band_count_MAE_all={c: mean(err(r, c) for r in rows) for c in COLORS},
        per_colour_band_count_MAE_found_only={c: mean(err(r, c) for r in found) for c in COLORS},
        band_level=dict(labelled=labelled, predicted=predicted, matched=matched, correct=correct,
                        missed=labelled - matched, extra=predicted - matched, wrong_colour=matched - correct,
                        colour_accuracy_on_matched=frac(correct, matched), correct_colour_recall=frac(correct, labelled)),
        per_colour_precision_recall=per_colour,
        failure_types=dict(Counter(r['failure_type'] for r in rows)),
        _raw=dict(exact=sum(map(cnt_ok, found)),
                  manual_bands=sum(len(r['_true']) for r in found),
                  absolute_error=sum(err(r, c) for r in found for c in COLORS)))


def cross_check(label, m, notebook, count):
    sb = notebook.get('single_band', {})
    bl, raw = m['band_level'], m['_raw']
    pairs = [('resistors in annotations', m['resistors'], notebook.get('reference')),
             ('predicted bodies', count['predicted'], notebook.get('predicted')),
             ('matched bodies', m['bodies_found'], notebook.get('matched')),
             ('exact colour counts (matched)', raw['exact'], notebook.get('exact', 0)),
             ('bands labelled', bl['labelled'], sb.get('labelled')),
             ('bands predicted', bl['predicted'], sb.get('predicted')),
             ('bands matched', bl['matched'], sb.get('matched')),
             ('bands correct colour', bl['correct'], sb.get('correct'))]
    if notebook.get('band_count_mae') is not None and m['band_count_MAE_found_only'] is not None:
        pairs.append(('band-count MAE (matched)', m['band_count_MAE_found_only'], notebook['band_count_mae']))
    if notebook.get('colour_wape') is not None and raw['manual_bands']:
        pairs.append(('colour WAPE', raw['absolute_error'] / raw['manual_bands'], notebook['colour_wape']))
    bad = [(name, mine, theirs) for name, mine, theirs in pairs
           if theirs is None or abs(float(mine) - float(theirs)) > 1e-9]
    if bad:
        print(f'  WARNING {label}: differs from the notebook metrics.json:')
        for name, mine, theirs in bad:
            print(f'     {name}: mine {mine} | notebook {theirs}')
    else:
        print(f'  {label}: matches the notebook metrics.json on all {len(pairs)} checked numbers')


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def load_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def draw_failures(rows, photos, out_dir, limit):
    severity = {'resistor_missed': 0, 'wrong_total_band_count': 1, 'wrong_colour_count': 2}
    bad = sorted((r for r in rows if r['failure_type'] != 'correct'), key=lambda r: severity[r['failure_type']])[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}
    for r in bad:
        path = photos / r['image']
        if not path.is_file():
            print(f'  cannot draw {r["image"]}: photo not found in {photos}')
            continue
        if r['image'] not in cache:
            cache[r['image']] = load_rgb(path)
        image = cache[r['image']]
        x1, y1, x2, y2 = r['_gt_box']
        w, h = x2 - x1, y2 - y1
        left, top = max(0, int(x1 - .25 * w)), max(0, int(y1 - .25 * h))
        right, bottom = min(image.width, int(x2 + .25 * w)), min(image.height, int(y2 + .25 * h))
        scale = max(.25, min(3.0, 700 / (right - left)))
        crop = image.crop((left, top, right, bottom))
        crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
        header, gap = 96, 10
        canvas = Image.new('RGB', (max(2 * crop.width + gap, 760), crop.height + header), 'black')
        canvas.paste(crop, (0, header))
        canvas.paste(crop, (crop.width + gap, header))
        d = ImageDraw.Draw(canvas)
        d.text((10, 6), f"{r['image']}  resistor {r['resistor']}  |  {r['failure_type']}", fill='white', font=_font(20))
        d.text((10, 36), f"annotated ({r['true_bands']}): " + r['true_colours'], fill='lime', font=_font(16))
        d.text((10, 62), f"predicted ({r['pred_bands']}): " + (r['pred_colours'] or '(resistor not detected)'), fill='red', font=_font(16))

        def outline(band, dx, colour):
            pts = [((x - left) * scale + dx, (y - top) * scale + header) for x, y in band_points(band)]
            d.line(pts + [pts[0]], fill=colour, width=2)
            d.text((pts[0][0], max(header, pts[0][1] - 16)), band['color'], fill=colour, font=_font(14))
        for band in r['_gt_bands']:
            outline(band, 0, 'lime')
        for band in r['_pred_bands']:
            outline(band, crop.width + gap, 'red')
        if not r['found']:
            bx = [(x1 - left) * scale + crop.width + gap, (y1 - top) * scale + header,
                  (x2 - left) * scale + crop.width + gap, (y2 - top) * scale + header]
            d.rectangle(bx, outline='yellow', width=3)
            d.text((bx[0], max(header, bx[1] - 18)), 'NOT DETECTED', fill='yellow', font=_font(14))
        canvas.save(out_dir / f"{Path(r['image']).stem}_R{r['resistor']}.png")


def write_confusion(cm, csv_path, png_path, title):
    cols, rows = COLORS + [MISSING], COLORS + [EXTRA]
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['true \\ predicted'] + cols)
        for t in rows:
            w.writerow([t] + [cm[t][p] for p in cols])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('  matplotlib not installed - skipping confusion matrix image')
        return
    grid = [[cm[t][p] for p in cols] for t in rows]
    fig, ax = plt.subplots(figsize=(1 + .7 * len(cols), 1 + .6 * len(rows)))
    ax.imshow(grid, cmap='Blues')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60, ha='right')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel('predicted')
    ax.set_ylabel('annotated')
    ax.set_title(title)
    top = max(max(r) for r in grid) or 1
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, v, ha='center', va='center', color='white' if v > top / 2 else 'black')
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def pct(v):
    return 'n/a' if v is None else f'{v:.3f}'


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, metavar='LABEL=DIR',
                    help='a Resistor/results/<timestamp> folder written by notebook 04; repeat for several runs')
    ap.add_argument('--project', type=Path, help='the Resistor folder (default: two levels above the run folder)')
    ap.add_argument('--photos', type=Path, help='original photos (default: <project>/"Resistor Dataset")')
    ap.add_argument('--out', type=Path, default=Path('eval_resistors'))
    ap.add_argument('--plots', type=int, default=0, metavar='N', help='draw the N worst failures per run')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = {}
    for spec in args.run:
        label, _, path = spec.partition('=')
        if not path:
            label, path = Path(spec).name, spec
        project = args.project or Path(path).resolve().parent.parent
        print(f'{label}: {path}')
        notebook, rows, cm, count = evaluate_run(path, project)
        if not rows:
            raise SystemExit(f'{label}: no test resistors found')
        m = summarise(rows, cm, count)
        cross_check(label, m, notebook, count)
        if notebook.get('previously_seen_test_images'):
            print(f'  WARNING {label}: {len(notebook["previously_seen_test_images"])} test photos were also used to train/validate this model')
        folder = args.out / label
        folder.mkdir(exist_ok=True)
        with (folder / 'resistors.csv').open('w', newline='', encoding='utf-8') as f:
            fields = [k for k in rows[0] if not k.startswith('_')]
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        public = {k: v for k, v in m.items() if not k.startswith('_')}
        public.update(model=notebook.get('model'), training_dataset=notebook.get('training_dataset'),
                      evaluation_dataset=notebook.get('evaluation_dataset'),
                      test_photos=len({r['image'] for r in rows}))
        (folder / 'metrics.json').write_text(json.dumps(public, indent=2), encoding='utf-8')
        write_confusion(cm, folder / 'confusion_matrix.csv', folder / 'confusion_matrix.png',
                        f'Band colour confusion (by position): {label}')
        if args.plots:
            draw_failures(rows, args.photos or project / 'Resistor Dataset', folder / 'failures', args.plots)
        results[label] = (public, rows)

    labels = list(results)
    sets = {lab: {r['image'] for r in results[lab][1]} for lab in labels}
    lines = ['| Run | Test photos | Resistors | Found | Extra boxes | Exact total bands (all) | Exact total bands (found) '
             '| Exact colour counts (all) | Exact colour counts (found) | Band-count MAE (all) |',
             '|' + '---|' * 10]
    for lab, (m, _) in results.items():
        lines.append(f"| {lab} | {m['test_photos']} | {m['resistors']} | {m['bodies_found']} | {m['extra_bodies']} | "
                     f"{pct(m['exact_total_bands_all'])} | {pct(m['exact_total_bands_found_only'])} | "
                     f"{pct(m['exact_counts_all'])} | {pct(m['exact_counts_found_only'])} | {pct(m['band_count_MAE_all'])} |")
    lines += ['', '"all" counts every annotated resistor, so one the pipeline never found counts as wrong. '
              '"found" uses just the matched resistors, which is how notebook 04 reports it.',
              'Exact total bands checks whether the total band count matches; exact colour counts checks all 12 per-colour counts.']
    if len({frozenset(s) for s in sets.values()}) > 1:
        lines += ['', '**WARNING: the runs were evaluated on different test photos, so they are not directly comparable.**']
    lines += ['', 'Per-colour band-count MAE (mean |predicted - annotated| per resistor, all annotated resistors):', '',
              '| Colour | ' + ' | '.join(labels) + ' |', '|---|' + '---|' * len(labels)]
    for c in COLORS:
        lines.append(f'| {c} | ' + ' | '.join(pct(results[lab][0]['per_colour_band_count_MAE_all'][c]) for lab in labels) + ' |')
    lines += ['', 'Per-colour band precision / recall (by position; see confusion matrices):', '',
              '| Colour | ' + ' | '.join(labels) + ' |', '|---|' + '---|' * len(labels)]
    for c in COLORS:
        cells = []
        for lab in labels:
            pr = results[lab][0]['per_colour_precision_recall'][c]
            cells.append('-' if not pr['support'] and pr['precision'] is None else f"{pct(pr['precision'])} / {pct(pr['recall'])}")
        lines.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Failure types (number of annotated resistors):', '',
              '| Type | ' + ' | '.join(labels) + ' |', '|---|' + '---|' * len(labels)]
    for t in ['correct', 'resistor_missed', 'wrong_total_band_count', 'wrong_colour_count']:
        lines.append(f'| {t} | ' + ' | '.join(str(results[lab][0]['failure_types'].get(t, 0)) for lab in labels) + ' |')
    lines += ['', 'Runs:', ''] + [f"- {lab}: model `{m['model']}`, trained on `{m['training_dataset']}`, evaluated on `{m['evaluation_dataset']}`"
                                  for lab, (m, _) in results.items()]
    (args.out / 'resistor_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + '\n'.join(lines))
    print(f'\nSaved to {args.out}/')


if __name__ == '__main__':
    main()