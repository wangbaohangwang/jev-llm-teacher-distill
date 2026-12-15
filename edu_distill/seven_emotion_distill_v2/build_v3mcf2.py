#!/usr/bin/env python3
"""Dataset v3mcf2 = v3mc with a milder Fear fix (user decision 2026-10-16, after v3mcf over-corrected: Fear F1 often 0).
Fear soft target = 0.75 human + 0.25 teacher P(true) (v3mc: 0.5/0.5; v3mcf: human only). Fear class weight stays 6.0.
Other six emotions, hard labels and dev identical to v3mc. Refuses to overwrite."""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
HERE = Path(__file__).resolve().parent; SRC, OUT = HERE / 'datasets/v3mc', HERE / 'datasets/v3mcf2'; FEAR, W = 5, 0.75
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (OUT / 'manifest.json').exists(); OUT.mkdir(parents=True, exist_ok=True)
sman = json.loads((SRC / 'manifest.json').read_text())
for n, h in sman['sha256'].items(): assert sha(SRC / n) == h, n
rows = []
for r in (json.loads(l) for l in open(SRC / 'train.jsonl', encoding='utf-8')):
    if r['p_true'] is not None:
        h = 1.0 if r['hard'][FEAR] == 0 else 0.0
        t = min(1.0, max(0.0, (r['p_true'][FEAR] - 0.5 * h) / 0.5))   # recover teacher P(true) from the v3mc mix
        r['p_true'][FEAR] = round(W * h + (1 - W) * t, 6)
    rows.append(r)
(OUT / 'train.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
for n in ('dev_m3ed.jsonl', 'train_statistics.json'): (OUT / n).write_bytes((SRC / n).read_bytes())
man = {'built': datetime.now(timezone.utc).isoformat(), 'from': 'datasets/v3mc', 'changes': ['Fear soft target = 0.75 human + 0.25 teacher; weight 6.0 unchanged'],
       'counts': {'train': len(rows), 'dev_m3ed': sman['counts']['dev_m3ed']}, 'test_note': 'M3ED test already used once',
       'sha256': {n: sha(OUT / n) for n in ('train.jsonl', 'dev_m3ed.jsonl', 'train_statistics.json')}}
(OUT / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); print(man['counts'], man['sha256']['train.jsonl'][:16])
