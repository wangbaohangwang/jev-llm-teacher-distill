"""Seven independent emotion presence scores with the student-v3 models (formal inference entry).

Presets
  course  课程文本模型（课程评论/讨论区回复；回复可带原评论作上下文）          models/zh_roberta_large_v3_ep3
  m3ed    M3ED 文本分支：三种子集成（对话句；上下文为整段对话，标出本句）        models/v3mc_seed2026101001..3

  python predict_v3.py --preset course --compact --text "老师讲得很清楚，但作业太多了"
  python predict_v3.py --preset m3ed --compact --text "我整个晚上" --context "A：你能告诉我…\nA：我整个晚上    ←本句"
  python predict_v3.py --preset m3ed --file rows.jsonl --output scores.jsonl      # rows: {"id","text","context"?}

Each emotion is judged independently (0-100 presence score, threshold 0.5, fixed before test evaluation).
Scores are model scores trained partly on teacher probabilities; not guaranteed calibrated probabilities.
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from seven_zh_model_v3 import EMOTIONS, load, score  # noqa: E402

PRESETS = {
    'course': {'dirs': ['models/zh_roberta_large_v3_ep3'], 'name': '课程文本模型 v3（第3轮；课程保留集 Macro-F1 75.5%，参考为新规则教师标签）'},
    'm3ed': {'dirs': [f'models/v3mc_seed{s}' for s in (2026101001, 2026101002, 2026101003)],
             'name': 'M3ED 文本分支 v3mc 三种子集成（M3ED 测试集 Macro-F1 46.8%，参考为人工标签）'},
}
THRESHOLD = 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--preset', choices=sorted(PRESETS), required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--text'); src.add_argument('--file', type=Path)
    ap.add_argument('--context', help='可选：原评论或整段对话（M3ED 建议用 ←本句 标出待判断句）')
    ap.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    ap.add_argument('--output', type=Path); ap.add_argument('--compact', action='store_true')
    a = ap.parse_args()
    rows = [{'id': None, 'text': a.text, 'context': a.context}] if a.text is not None else \
        [json.loads(l) for l in a.file.read_text(encoding='utf-8').splitlines() if l.strip()]
    rows = [r for r in rows if r['text'].strip()]
    if not rows:
        ap.error('no non-empty text')
    p = PRESETS[a.preset]
    loaded = [load(HERE / d, a.device) for d in p['dirs']]
    models = [m for m, _, _ in loaded]; tok = loaded[0][1]; hashes = [man['weight_sha256'] for _, _, man in loaded]
    probs = score(models, tok, rows, a.device)
    res = []
    for r, pr in zip(rows, probs):
        sc = {e: round(x * 100, 1) for e, x in zip(EMOTIONS, pr)}
        res.append({'id': r.get('id'), '输入': r['text'], '情绪存在评分': sc, '检出情绪': [e for e, x in zip(EMOTIONS, pr) if x >= THRESHOLD],
                    '模型': p['name'], '组件数': len(models), '权重SHA256': hashes, '阈值': THRESHOLD,
                    '评分说明': '七项各自独立，不相加为100'})
    if a.compact:
        def line(x):
            hits = sorted(((e, v) for e, v in x['情绪存在评分'].items() if v >= THRESHOLD * 100), key=lambda t: -t[1])
            body = '  '.join(f'{e}：{v / 100:.2f}' for e, v in hits) if hits else '未检出（七项均低于0.50）'
            return body if x['id'] is None else f"{x['id']}\t{body}"
        text = '\n'.join(line(x) for x in res)
    else:
        text = '\n'.join(json.dumps(x, ensure_ascii=False) for x in res)
    if a.output:
        with a.output.open('x', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text if a.file is None else f'wrote {len(res)} rows to {a.output}')


if __name__ == '__main__':
    main()
