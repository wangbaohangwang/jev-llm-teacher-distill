#!/usr/bin/env python3
"""Dataset v3mcf = v3mc with a Fear fix (user instruction 2026-10-16: 准备恐惧修正版).

Diagnosis (M3ED train): the v3 teacher marks Fear on 1,598 utterances vs 282 by humans (5.7x); with class weight 6.0
the v3mc students over-predict Fear (val: 45 hits, 256 false positives at 0.5; false positives are mostly human Sad).
Two changes only, everything else identical to v3mc:
  1. Fear soft target = human label only (1.0 present / 0.0 absent); the other six keep 0.5 human + 0.5 teacher.
  2. Fear positive class weight 6.0 -> 3.0 (other weights unchanged).
dev_m3ed copied unchanged (human labels, selection only). Refuses to overwrite.
"""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / 'datasets/v3mc', HERE / 'datasets/v3mcf'
FEAR, FEAR_WEIGHT = 5, 3.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not (OUT / 'manifest.json').exists(), 'already built; refusing to overwrite'
    OUT.mkdir(parents=True, exist_ok=True)
    sman = json.loads((SRC / 'manifest.json').read_text())
    for n, h in sman['sha256'].items():
        assert sha(SRC / n) == h, n
    rows, changed = [], 0
    for r in (json.loads(l) for l in open(SRC / 'train.jsonl', encoding='utf-8')):
        if r['p_true'] is not None:
            new = 1.0 if r['hard'][FEAR] == 0 else 0.0
            changed += abs(r['p_true'][FEAR] - new) > 1e-9
            r['p_true'][FEAR] = new
        rows.append(r)
    (OUT / 'train.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    (OUT / 'dev_m3ed.jsonl').write_bytes((SRC / 'dev_m3ed.jsonl').read_bytes())
    st = json.loads((SRC / 'train_statistics.json').read_text())
    old_w = st['positive_weights']['恐惧']
    st['positive_weights']['恐惧'] = FEAR_WEIGHT
    st['note'] = f'v3mcf: Fear weight {old_w} -> {FEAR_WEIGHT}; other weights as v3mc (fitted on train human labels)'
    (OUT / 'train_statistics.json').write_text(json.dumps(st, ensure_ascii=False, indent=2))
    man = {'built': datetime.now(timezone.utc).isoformat(), 'from': 'datasets/v3mc',
           'changes': ['Fear soft target = human label only', f'Fear class weight {old_w} -> {FEAR_WEIGHT}'],
           'fear_targets_changed': changed, 'fear_human_positives': sum(r['hard'][FEAR] == 0 for r in rows),
           'counts': {'train': len(rows), 'dev_m3ed': sman['counts']['dev_m3ed']},
           'test_note': 'M3ED test was already used once (v3mc ensemble 46.8%); any further test use must be reported as a second use',
           'sha256': {n: sha(OUT / n) for n in ('train.jsonl', 'dev_m3ed.jsonl', 'train_statistics.json')}}
    (OUT / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: man[k] for k in ('changes', 'fear_targets_changed', 'fear_human_positives', 'counts')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
