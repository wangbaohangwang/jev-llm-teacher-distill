#!/usr/bin/env python3
"""Assemble student data v3 (user instruction 2026-10-15: 合并).

Sources
  * course texts relabeled with teacher-rules-v3-fulldialog (relabel_v3/responses.jsonl), neutral fallback applied
  * M3ED human labels (m3ed_student/train.jsonl, val.jsonl); M3ED test is not included

Outputs in datasets/v3/
  train.jsonl          course train + M3ED train
  dev_course.jsonl     course dev (ICRA dev reserve + MOOCCubeX dev courses)     -> checkpoint selection
  dev_m3ed.jsonl       M3ED official val                                         -> checkpoint selection
  heldout_course.jsonl independent_eval_v1 with new references                   -> evaluation only, never selection
Row: id, text, context (parent comment chain or previous dialogue lines, else null), hard (7 ints: 0 present,
1 absent, 2 insufficient -> masked), p_true (teacher P(true) per emotion; null for M3ED human labels),
neutral_fallback (bool), source. Class weights fitted on train only. Refuses to overwrite.
"""
import hashlib, json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'datasets/v3'
ZH = ('高兴', '中性', '悲伤', '厌恶', '愤怒', '恐惧', '惊讶')
ORDER = ('true', 'false', '__insufficient_evidence__')


def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not (OUT / 'manifest.json').exists(), 'already assembled; refusing to overwrite'
    OUT.mkdir(parents=True, exist_ok=True)
    rq = HERE / 'relabel_v3'
    rman = json.loads((rq / 'manifest.json').read_text())
    assert sha(rq / 'queue.jsonl') == rman['output_sha256']['queue.jsonl']
    queue = {r['id']: r for r in load(rq / 'queue.jsonl')}
    resp = load(rq / 'responses.jsonl')
    assert {r['raw_response']['model'] for r in resp} == {'jev-1.13.0'}
    sets = {'train': [], 'dev_course': [], 'dev_m3ed': [], 'heldout_course': []}
    role2set = {'train': 'train', 'dev': 'dev_course', 'heldout_eval_only': 'heldout_course'}
    for r in resp:
        q = queue[r['id']]
        assert r['text_sha256'] == hashlib.sha256(q['text'].encode()).hexdigest()
        hard = [ORDER.index(r['labels'][e]['selected']) for e in ZH]
        fb = not any(h == 0 for h in hard)
        if fb:
            hard[1] = 0
        sets[role2set[q['role']]].append({'id': q['id'], 'text': q['text'], 'context': q['parent'], 'hard': hard,
                                          'p_true': [r['labels'][e]['probabilities']['true'] for e in ZH], 'neutral_fallback': fb,
                                          'source': 'course_' + q['origin']})
    ms = HERE / 'm3ed_student'
    mman = json.loads((ms / 'manifest.json').read_text())
    for split, dst in (('train', 'train'), ('val', 'dev_m3ed')):
        assert sha(ms / f'{split}.jsonl') == mman['output_sha256'][f'{split}.jsonl']
        for r in load(ms / f'{split}.jsonl'):
            sets[dst].append({'id': r['id'], 'text': r['text'], 'context': '\n'.join(r['prev']) or None, 'hard': r['labels'],
                              'p_true': None, 'neutral_fallback': False, 'source': r['source']})
    # isolation checks
    ids = {k: {r['id'] for r in v} for k, v in sets.items()}
    for a in sets:
        for b in sets:
            if a < b:
                assert not ids[a] & ids[b], f'overlap {a}/{b}'
    norm = lambda t: ''.join(t.split())
    held_txt = {norm(r['text']) for r in sets['heldout_course']}
    assert not any(norm(r['text']) in held_txt for r in sets['train'] if r['source'].startswith('course_')), 'held-out text in train'
    for k, rows in sets.items():
        (OUT / f'{k}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    pos = [sum(r['hard'][i] == 0 for r in sets['train']) for i in range(7)]
    neg = [sum(r['hard'][i] == 1 for r in sets['train']) for i in range(7)]
    weights = {e: min(6., max(1., (neg[i] / max(1, pos[i])) ** .5)) for i, e in enumerate(ZH)}
    (OUT / 'train_statistics.json').write_text(json.dumps({'fit_split': 'datasets/v3/train.jsonl only', 'positive_counts': dict(zip(ZH, pos)),
                                                            'negative_counts': dict(zip(ZH, neg)), 'positive_weights': weights}, ensure_ascii=False, indent=2))
    stat = lambda rows: {e: sum(r['hard'][i] == 0 for r in rows) for i, e in enumerate(ZH)}
    man = {'built': datetime.now(timezone.utc).isoformat(), 'teacher_rules': rman['rules_version'], 'neutral_fallback': 'no emotion selected -> 中性 (hard); p_true kept as returned',
           'counts': {k: len(v) for k, v in sets.items()}, 'by_source': {k: dict(Counter(r['source'].split('_')[0] + ('_M3ED' if 'M3ED' in r['source'] else '') for r in v)) for k, v in sets.items()},
           'positives': {k: stat(v) for k, v in sets.items()}, 'coexisting': {k: sum(sum(h == 0 for h in r['hard']) >= 2 for r in v) for k, v in sets.items()},
           'with_context': {k: sum(bool(r['context']) for r in v) for k, v in sets.items()},
           'relabel_missing': rman['total_texts'] - len(resp), 'm3ed_test_included': False,
           'roles': {'train': 'weight updates', 'dev_course/dev_m3ed': 'checkpoint selection only', 'heldout_course': 'evaluation only'},
           'sha256': {f'{k}.jsonl': sha(OUT / f'{k}.jsonl') for k in sets} | {'train_statistics.json': sha(OUT / 'train_statistics.json')}}
    (OUT / 'manifest.json').write_text(json.dumps(man, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: man[k] for k in ('counts', 'positives', 'coexisting', 'with_context')}, ensure_ascii=False, indent=1))
    print('class weights (train only):', {e: round(w, 2) for e, w in weights.items()})


if __name__ == '__main__':
    main()
