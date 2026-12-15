#!/usr/bin/env python3
"""Dataset v3m: M3ED-only student data with whole-dialogue context (options A+B; user instruction 2026-10-15).

  train.jsonl     M3ED train (m3ed_student/train.jsonl, 17,018; rule-test utterances already excluded)
  dev_m3ed.jsonl  M3ED official val (2,821)  -> checkpoint selection
M3ED test is not included. Context = the whole dialogue as "A：..." lines with the target line marked "←本句";
when a dialogue is long, a window around the target is kept (previous lines preferred), at most CHARS characters,
so it fits next to the target inside 512 tokens. Labels: M3ED human final_mul_emo (0 present / 1 absent).
p_true is null here (human labels only); option C adds a mixed soft target in a separate dataset. Refuses to overwrite.
"""
import hashlib, json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / 'datasets/v3m'
CHARS = 420
ZH = ('高兴', '中性', '悲伤', '厌恶', '愤怒', '恐惧', '惊讶')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def window(lines, k):
    """Lines around index k (target marked), previous lines preferred 2:1, within CHARS characters."""
    tag = lambda i: lines[i] + ('    ←本句' if i == k else '')
    keep = {k}; used = len(tag(k)); lo, hi = k - 1, k + 1; turn = 0
    while lo >= 0 or hi < len(lines):
        take_prev = (turn % 3 != 2 and lo >= 0) or hi >= len(lines)
        i = lo if take_prev else hi
        if used + len(lines[i]) + 1 > CHARS:
            break
        keep.add(i); used += len(lines[i]) + 1
        if take_prev:
            lo -= 1
        else:
            hi += 1
        turn += 1
    return '\n'.join(tag(i) for i in sorted(keep)), len(keep) == len(lines)


def main():
    assert not (OUT / 'manifest.json').exists(), 'already built; refusing to overwrite'
    OUT.mkdir(parents=True, exist_ok=True)
    ann = json.loads((ROOT / '语料/datasets_raw/M3ED/official/annotation.json').read_text(encoding='utf-8'))
    dlg = {}
    for series in ann.values():
        for dk, dialog in series.items():
            items = list(dialog['Dialog'].items())
            lines = [f'{d["Speaker"]}：{d["Text"].strip()}' for _, d in items]
            for k, (uid, _) in enumerate(items):
                dlg[uid] = (lines, k)
    ms = HERE / 'm3ed_student'
    mman = json.loads((ms / 'manifest.json').read_text())
    stats = {}
    for src, dst in (('train', 'train'), ('val', 'dev_m3ed')):
        assert sha(ms / f'{src}.jsonl') == mman['output_sha256'][f'{src}.jsonl']
        rows, whole = [], 0
        for r in (json.loads(l) for l in open(ms / f'{src}.jsonl', encoding='utf-8')):
            lines, k = dlg[r['id'][len('m3ed_'):]]
            ctx, full = window(lines, k); whole += full
            rows.append({'id': r['id'], 'text': r['text'], 'context': ctx, 'hard': r['labels'], 'p_true': None, 'neutral_fallback': False, 'source': r['source']})
        (OUT / f'{dst}.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
        stats[dst] = {'texts': len(rows), 'whole_dialogue_fits': whole, 'positives': {e: sum(x['hard'][i] == 0 for x in rows) for i, e in enumerate(ZH)}}
    train = [json.loads(l) for l in open(OUT / 'train.jsonl', encoding='utf-8')]
    pos = [sum(r['hard'][i] == 0 for r in train) for i in range(7)]; neg = [sum(r['hard'][i] == 1 for r in train) for i in range(7)]
    w = {e: min(6., max(1., (neg[i] / max(1, pos[i])) ** .5)) for i, e in enumerate(ZH)}
    (OUT / 'train_statistics.json').write_text(json.dumps({'fit_split': 'datasets/v3m/train.jsonl only', 'positive_counts': dict(zip(ZH, pos)),
                                                            'negative_counts': dict(zip(ZH, neg)), 'positive_weights': w}, ensure_ascii=False, indent=2))
    # counts key kept compatible with the trainer launch summary
    man = {'built': datetime.now(timezone.utc).isoformat(), 'context': f'whole dialogue window <= {CHARS} chars, target marked',
           'counts': {k: v['texts'] for k, v in stats.items()}, 'stats': stats, 'm3ed_test_included': False,
           'sha256': {n: sha(OUT / n) for n in ('train.jsonl', 'dev_m3ed.jsonl', 'train_statistics.json')}}
    (OUT / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=1)); print('weights', {e: round(v, 2) for e, v in w.items()})


if __name__ == '__main__':
    main()
