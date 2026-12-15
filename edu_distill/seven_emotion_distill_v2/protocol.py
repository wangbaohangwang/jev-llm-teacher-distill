"""Active seven-label text task; no M3ED data or nine-class model inputs."""
from pathlib import Path
import hashlib
import json
import unicodedata

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
LABELS = ('Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise')
EMOTIONS = {
    '高兴': '开心、快乐、喜悦',
    '中性': '中性、无明显情绪色彩；缺少语境不等于中性；普通背景描述不自动增加中性',
    '悲伤': '难过、伤心、悲伤、低落',
    '厌恶': '反感、嫌弃、厌恶',
    '愤怒': '生气、恼火、愤怒',
    '恐惧': '害怕、恐惧',
    '惊讶': '意外、吃惊、惊讶',
}
ORDER = ('true', 'false', '__insufficient_evidence__')
RULES = (
    '只判断作者实际表达的情绪，排除他人、完全否定和纯假设。'
    '可以依据充分上下文判断间接表达，不凭事件猜情绪。'
    '七种情绪分别判断，可共存，不选唯一主情绪。'
    '中性不等于平和或放松，不是其他六项的补集；'
    '未覆盖的情绪或语境不明不能自动算中性。'
)


def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).lower() if c.isalnum())


def read(path):
    with Path(path).open(encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def lines(path, rows):
    Path(path).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def proposition(emotion):
    return f'作者表达了{emotion}类别（{EMOTIONS[emotion]}）。'


def context(text):
    return f'分析规则：{RULES}\n全文：\n{text}'


def prompt(text, emotion):
    statement = proposition(emotion)
    return (
        f'<<LABEL>>true: {statement}<<LABEL>>false: not {statement}'
        f'<<LABEL>>insufficient evidence<<SEP>>Context:\n{context(text)}'
        f'\n\nEvaluate proposition: {statement}'
    )


def questions():
    return {
        f'e{i:02d}': {
            'type': 'choice',
            'instructions': proposition(emotion),
            'criteria': {
                'true': '实际表达了该类别，有直接或充分上下文依据。',
                'false': '没有表达该类别；不能只凭事件推测情绪。',
                '__insufficient_evidence__': '缺少必要语境，无法判断，不把未知当成中性。',
            },
        }
        for i, emotion in enumerate(EMOTIONS)
    }
