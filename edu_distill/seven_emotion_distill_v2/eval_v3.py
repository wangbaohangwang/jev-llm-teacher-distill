"""Score an exported student-v3 model once on a frozen evaluation file (default: datasets/v3/heldout_course.jsonl).
Writes predictions and metrics next to the model. Evaluation only; never used for selection or thresholds."""
import json, sys, argparse
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_zh_v3 as t

ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--model', required=True)
ap.add_argument('--data', default='datasets/v3/heldout_course.jsonl'); ap.add_argument('--name', default='heldout_course')
a = ap.parse_args()
m = Path(a.model); man = json.loads((m / 'seven_model_manifest.json').read_text())
assert t.sha(m / 'model.safetensors') == man['weight_sha256'], 'weight hash mismatch'
model = t.SevenHeads(a.base); model.load_state_dict(load_file(str(m / 'model.safetensors')), strict=True); model.cuda().eval()
tok = AutoTokenizer.from_pretrained(str(m))
rows = t.read(a.data); sc = t.predict(model, tok, rows)
out = m.parent / f'eval_{a.name}'; out.mkdir(exist_ok=True)
(out / 'predictions.jsonl').write_text(''.join(json.dumps({'id': r['id'], 'scores': s}, ensure_ascii=False) + '\n' for r, s in zip(rows, sc)))
res = {'report_title': '训练后模型检验', 'data': a.data, 'data_sha256': t.sha(a.data), 'texts': len(rows), 'weight_sha256': man['weight_sha256'],
       'best_epoch': man['best_epoch'], 'all': t.metrics(sc, rows), 'by_source': {}}
for src in sorted({r['source'] for r in rows}):
    ix = [i for i, r in enumerate(rows) if r['source'] == src]
    res['by_source'][src] = t.metrics([sc[i] for i in ix], [rows[i] for i in ix])
json.dump(res, open(out / 'metrics.json', 'w'), ensure_ascii=False, indent=2)
f = lambda d: {e: round(v['f1'] * 100, 1) for e, v in d['per_emotion'].items()}
print(json.dumps({'all_macro_f1': round(res['all']['macro_f1'] * 100, 1), 'ece': round(res['all']['ece'], 4), 'extreme_share': round(res['all']['extreme_score_share'], 3),
                  'per_class': f(res['all']), 'by_source': {k: {'n': v['texts'], 'macro_f1': round(v['macro_f1'] * 100, 1)} for k, v in res['by_source'].items()}}, ensure_ascii=False))
