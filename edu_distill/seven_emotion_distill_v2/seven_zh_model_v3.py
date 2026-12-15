"""Standalone inference for the student-v3 family (course model v3 and M3ED text branch v3mc).

Architecture: Chinese RoBERTa-large encoder (CLS) -> 7 independent linear heads with 3 options each.
Input exactly as in training (train_zh_v3.py / train_zh_v3m.py):
    [CLS] target text [SEP] context [SEP]   token_type 0 = target, 1 = context
the target is cut to 320 tokens (head 128 + tail) if longer; the context keeps the part closest to its end.
Softmax runs only inside each emotion's three options; emotions never compete.
"""
import hashlib, json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, BertConfig

EMOTIONS = ('高兴', '中性', '悲伤', '厌恶', '愤怒', '恐惧', '惊讶')
MAX_LEN, TEXT_MAX = 512, 320


class SevenHeads(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(.1)
        self.heads = nn.ModuleList([nn.Linear(encoder.config.hidden_size, 3) for _ in EMOTIONS])

    def forward(self, input_ids, attention_mask, token_type_ids):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state[:, 0]
        return torch.stack([head(self.dropout(cls)) for head in self.heads], dim=1)  # (B, 7, 3)


def encode(tok, rows, device):
    seqs = []
    for r in rows:
        x = tok(r['text'], add_special_tokens=False)['input_ids']
        if len(x) > TEXT_MAX:
            x = x[:128] + x[-(TEXT_MAX - 128):]
        ids = [tok.cls_token_id] + x + [tok.sep_token_id]; tt = [0] * len(ids)
        room = MAX_LEN - len(ids) - 1
        if r.get('context') and room > 8:
            c = tok(r['context'], add_special_tokens=False)['input_ids'][-room:]
            ids += c + [tok.sep_token_id]; tt += [1] * (len(c) + 1)
        seqs.append((ids, tt))
    n = max(len(s[0]) for s in seqs)
    inp = torch.full((len(seqs), n), tok.pad_token_id); att = torch.zeros((len(seqs), n), dtype=torch.long); typ = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, (ids, tt) in enumerate(seqs):
        inp[i, :len(ids)] = torch.tensor(ids); att[i, :len(ids)] = 1; typ[i, :len(ids)] = torch.tensor(tt)
    return inp.to(device), att.to(device), typ.to(device)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(model_dir, device='cpu', verify=True):
    """Build from the saved encoder config (no pretrained download); strict weight load; optional hash check."""
    d = Path(model_dir)
    manifest = json.loads((d / 'seven_model_manifest.json').read_text(encoding='utf-8'))
    if verify:
        assert sha(d / 'model.safetensors') == manifest['weight_sha256'], f'weight hash mismatch in {d}'
    model = SevenHeads(AutoModel.from_config(BertConfig.from_json_file(str(d / 'encoder_config.json')), add_pooling_layer=True))
    model.load_state_dict(load_file(str(d / 'model.safetensors')), strict=True)
    model.to(device).eval()
    return model, AutoTokenizer.from_pretrained(str(d)), manifest


@torch.no_grad()
def score(models, tok, rows, device='cpu', batch=16):
    """Average P(present) over the given models (one model = no ensemble). Returns one 7-list per row."""
    out = []
    for i in range(0, len(rows), batch):
        inp, att, typ = encode(tok, rows[i:i + batch], device)
        p = torch.stack([m(inp, att, typ).float().softmax(-1)[..., 0] for m in models]).mean(0)
        out += p.cpu().tolist()
    return out
