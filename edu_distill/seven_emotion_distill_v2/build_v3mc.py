#!/usr/bin/env python3
"""Dataset v3mc = v3m + teacher soft targets (option C; user instruction 2026-10-15).

For each M3ED train utterance the soft target per emotion is
    p_true = 0.5 * human (1 present / 0 absent)  +  0.5 * teacher P(true)
where the teacher is teacher-rules-v3-fulldialog (whole dialogue). If the teacher selected no emotion, its Neutral
probability is taken as 1.0 (adopted neutral-fallback rule). Utterances without a teacher answer (22 failed + 18
few-shot examples) keep the human label only (p_true null). hard labels stay human; dev_m3ed is copied unchanged
(human labels, selection only). Refuses to overwrite.
"""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / 'datasets/v3m', HERE / 'datasets/v3mc'
ZH = ('高兴', '中性', '悲伤', '厌恶', '愤怒', '恐惧', '惊讶')
W = 0.5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not (OUT / 'manifest.json').exists(), 'already built; refusing to overwrite'
    OUT.mkdir(parents=True, exist_ok=True)
    sman = json.loads((SRC / 'manifest.json').read_text())
    for n, h in sman['sha256'].items():
        assert sha(SRC / n) == h, n
    resp = {}
    for l in open(HERE / 'm3ed_check/m3ed_train_soft/rules_v3_fulldialog/responses.jsonl', encoding='utf-8'):
        r = json.loads(l); resp[r['id']] = r
    assert {r['raw_response']['model'] for r in resp.values()} == {'jev-1.13.0'}
    rows, mixed, diffs = [], 0, []
    for r in (json.loads(l) for l in open(SRC / 'train.jsonl', encoding='utf-8')):
        t = resp.get(r['id'])
        if t:
            sel = [t['labels'][e]['selected'] == 'true' for e in ZH]
            pt = [t['labels'][e]['probabilities']['true'] for e in ZH]
            if not any(sel):
                pt[1] = 1.0
            r['p_true'] = [round(W * (h == 0) + (1 - W) * p, 6) for h, p in zip(r['hard'], pt)]
            mixed += 1
            diffs.append(sum(abs((h == 0) - p) for h, p in zip(r['hard'], pt)) / 7)
        rows.append(r)
    (OUT / 'train.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    (OUT / 'dev_m3ed.jsonl').write_bytes((SRC / 'dev_m3ed.jsonl').read_bytes())
    (OUT / 'train_statistics.json').write_bytes((SRC / 'train_statistics.json').read_bytes())
    man = {'built': datetime.now(timezone.utc).isoformat(), 'from': 'datasets/v3m', 'soft_target': f'{W} human + {1 - W} teacher P(true) (teacher-rules-v3-fulldialog)',
           'counts': {'train': len(rows), 'dev_m3ed': sman['counts']['dev_m3ed']}, 'train_with_teacher_mix': mixed, 'train_human_only': len(rows) - mixed,
           'mean_abs_gap_human_vs_teacher': round(sum(diffs) / len(diffs), 4), 'class_weights': 'same as v3m (fitted on human hard labels of train)',
           'sha256': {n: sha(OUT / n) for n in ('train.jsonl', 'dev_m3ed.jsonl', 'train_statistics.json')}}
    (OUT / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(man, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
