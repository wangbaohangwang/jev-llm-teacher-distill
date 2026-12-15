"""Seven independent labels, with explicit unknown-reference coverage."""
import math
from protocol import EMOTIONS


def compute(scores, labels, threshold=0.5, _subset=True):
    if len(scores) != len(labels):
        raise ValueError('Score/reference row mismatch')
    if not 0 <= threshold <= 1:
        raise ValueError('Invalid threshold')
    names = list(EMOTIONS)
    counts = {name: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0, 'unknown': 0} for name in names}
    exact = exact_n = full_exact = full_n = 0
    multi_indices = []
    for index, (ps, ys) in enumerate(zip(scores, labels)):
        if len(ps) != 7 or len(ys) != 7 or not set(ys) <= {0, 1, 2}:
            raise ValueError('Expected seven true/false/unknown references')
        if not all(math.isfinite(p) and 0 <= p <= 1 for p in ps):
            raise ValueError('Invalid probability score')
        predicted = [p >= threshold for p in ps]
        known = [i for i, y in enumerate(ys) if y != 2]
        for i, name in enumerate(names):
            cell = counts[name]
            if ys[i] == 2:
                cell['unknown'] += 1
                continue
            positive = ys[i] == 0
            cell['tp'] += int(positive and predicted[i])
            cell['fn'] += int(positive and not predicted[i])
            cell['fp'] += int(not positive and predicted[i])
            cell['tn'] += int(not positive and not predicted[i])
        matched = all(predicted[i] == (ys[i] == 0) for i in known)
        if known:
            exact_n += 1
            exact += int(matched)
        if len(known) == 7:
            full_n += 1
            full_exact += int(matched)
        if sum(y == 0 for y in ys) >= 2:
            multi_indices.append(index)
    for cell in counts.values():
        cell['support'] = cell['tp'] + cell['fn']
        cell['known'] = cell['tp'] + cell['fp'] + cell['fn'] + cell['tn']
        denominator = 2 * cell['tp'] + cell['fp'] + cell['fn']
        cell['f1'] = 2 * cell['tp'] / denominator if denominator else None
        cell['precision'] = cell['tp'] / (cell['tp'] + cell['fp']) if cell['tp'] + cell['fp'] else None
        cell['recall'] = cell['tp'] / cell['support'] if cell['support'] else None
    tp, fp, fn, tn = (sum(cell[name] for cell in counts.values()) for name in ('tp', 'fp', 'fn', 'tn'))
    known_total = tp + fp + fn + tn
    result = {
        'report_title': '训练后模型检验',
        'reference': 'API silver',
        'texts': len(scores),
        'macro_f1': sum(cell['f1'] or 0 for cell in counts.values()) / 7,
        'macro_recall': sum(cell['recall'] or 0 for cell in counts.values()) / 7,
        'micro_f1': 2 * tp / max(1, 2 * tp + fp + fn),
        'micro_precision': tp / max(1, tp + fp),
        'micro_recall': tp / max(1, tp + fn),
        'known_label_binary_accuracy': (tp + tn) / known_total if known_total else None,
        'known_label_coverage': known_total / (7 * len(scores)) if scores else 0,
        'known_label_exact_match': exact / exact_n if exact_n else None,
        'fully_known_exact_match': full_exact / full_n if full_n else None,
        'fully_known_texts': full_n,
        'unknown_items': 7 * len(scores) - known_total,
        'per_emotion': counts,
        'undefined_f1_classes': [name for name, cell in counts.items() if cell['f1'] is None],
        'support_under_five': [name for name, cell in counts.items() if cell['support'] < 5],
        'threshold': threshold,
        'multilabel_subset_texts': len(multi_indices),
    }
    if _subset:
        result['multilabel_subset_macro_f1'] = compute([scores[i] for i in multi_indices], [labels[i] for i in multi_indices], threshold, False)['macro_f1'] if multi_indices else None
    return result
