#!/usr/bin/env python3
"""M3ED official TEST split in the v3m input format (whole-dialogue window, target marked). Built once; used for one
final evaluation after the decision file (final_text_branch_decision.json) is frozen. Refuses to overwrite."""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_v3m import window, ROOT  # same context window as training
OUT = HERE / 'datasets/m3ed_test'
EN = ('Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise')
assert not (OUT / 'manifest.json').exists(), 'already built'
OUT.mkdir(parents=True, exist_ok=True)
ann = json.loads((ROOT / '语料/datasets_raw/M3ED/official/annotation.json').read_text(encoding='utf-8'))
split = {json.loads(l)['utterance_id']: json.loads(l)['split'] for l in open(ROOT / '语料/datasets_raw/M3ED/对齐索引.jsonl', encoding='utf-8')}
rows = []
for series in ann.values():
    for dk, dialog in series.items():
        items = list(dialog['Dialog'].items()); lines = [f'{d["Speaker"]}：{d["Text"].strip()}' for _, d in items]
        for k, (uid, d) in enumerate(items):
            if split.get(uid) != 'test' or not d['Text'].strip():
                continue
            lab = {x.strip() for x in d['EmoAnnotation']['final_mul_emo'].split(',') if x.strip()}
            assert lab <= set(EN) and lab
            rows.append({'id': f'm3ed_{uid}', 'text': d['Text'].strip(), 'context': window(lines, k)[0], 'hard': [0 if e in lab else 1 for e in EN],
                         'p_true': None, 'neutral_fallback': False, 'source': 'M3ED_test'})
(OUT / 'test_m3ed.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
h = hashlib.sha256((OUT / 'test_m3ed.jsonl').read_bytes()).hexdigest()
(OUT / 'manifest.json').write_text(json.dumps({'texts': len(rows), 'split': 'M3ED official test', 'sha256': {'test_m3ed.jsonl': h},
    'rule': 'one final evaluation only, after final_text_branch_decision.json is frozen'}, ensure_ascii=False, indent=2))
print(len(rows), h[:16])
