"""Student v3m: M3ED-only text model (options A+B, user 2026-10-15) derived from train_zh_v3.py.
Differences: --data selects datasets/<name> (v3m: M3ED with whole-dialogue context; v3mc: + teacher soft mix);
selection = dev_m3ed Macro-F1 only; no course dev. Everything else (heads, loss, probe, budget) unchanged.

Original v3 description: Chinese RoBERTa-large, seven independent 3-option heads, trained on datasets/v3
(course texts relabeled with teacher-rules-v3-fulldialog + M3ED human labels). User instruction 2026-10-15.

Changes from train_zh.py (v2 recipe R5):
  * input = [CLS] target text [SEP] context [SEP]; the target text comes first; when too long the context is cut
    from its far end (keeps the lines closest to the target). token_type 0 = target, 1 = context.
  * soft targets: course rows fit the teacher's P(true) for each emotion (neutral-fallback rows use 1.0 for
    Neutral); M3ED rows use the human 0/1 labels. Items marked insufficient (2) are masked in the binary loss.
  * selection: mean of dev_course and dev_m3ed seven-class Macro-F1 (both reported); held-out is never read.
  * calibration: expected calibration error (ECE, 10 bins) of P(true) vs the hard reference, per epoch.
Softmax only inside each emotion's three options; emotions never compete; no argmax across emotions.

  python train_zh_v3.py --base <dir> --purpose-probe
  python train_zh_v3.py --base <dir> --epochs 10 --export     # <=3600 s per command; resumes per epoch
"""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import argparse, gc, hashlib, json, math, random, signal, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from safetensors.torch import save_file

RUN = Path(__file__).resolve().parent
DATA = RUN / 'datasets/v3m'  # overridden by --data
EMOTIONS = ('高兴', '中性', '悲伤', '厌恶', '愤怒', '恐惧', '惊讶')
LABELS = ('Happy', 'Neutral', 'Sad', 'Disgust', 'Anger', 'Fear', 'Surprise')
RECIPE = 'zh_roberta_large_v3m_m3ed_dialog'
MAX_LEN, TEXT_MAX, MICRO = 512, 320, 8


def require(ok, msg):
    if not ok:
        raise ValueError('train_zh_v3 gate: ' + msg)


def read(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def dump(p, v):
    tmp = Path(str(p) + '.tmp'); tmp.write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'); tmp.replace(p)


class SevenHeads(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base, local_files_only=True)
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(.1)
        self.heads = nn.ModuleList([nn.Linear(h, 3) for _ in EMOTIONS])

    def forward(self, input_ids, attention_mask, token_type_ids):
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state[:, 0]
        return torch.stack([head(self.dropout(cls)) for head in self.heads], dim=1)  # (B,7,3)


def presence(logits):
    require(logits.shape[-2:] == (7, 3) and bool(torch.isfinite(logits).all()), 'forward must be seven independent 3-option decisions')
    return logits.float().softmax(-1)[..., 0]  # softmax within each emotion only


def encode(tok, rows, device='cuda'):
    seqs = []
    for r in rows:
        x = tok(r['text'], add_special_tokens=False)['input_ids']
        if len(x) > TEXT_MAX:
            x = x[:128] + x[-(TEXT_MAX - 128):]
        ids = [tok.cls_token_id] + x + [tok.sep_token_id]; tt = [0] * len(ids)
        room = MAX_LEN - len(ids) - 1
        if r.get('context') and room > 8:
            c = tok(r['context'], add_special_tokens=False)['input_ids'][-room:]  # keep the part closest to the target
            ids += c + [tok.sep_token_id]; tt += [1] * (len(c) + 1)
        seqs.append((ids, tt))
    n = max(len(s[0]) for s in seqs)
    inp = torch.full((len(seqs), n), tok.pad_token_id); att = torch.zeros((len(seqs), n), dtype=torch.long); typ = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, (ids, tt) in enumerate(seqs):
        inp[i, :len(ids)] = torch.tensor(ids); att[i, :len(ids)] = 1; typ[i, :len(ids)] = torch.tensor(tt)
    return inp.to(device), att.to(device), typ.to(device)


def targets(r):
    hard = torch.tensor(r['hard'], dtype=torch.long)
    if r['p_true'] is None:
        soft = (hard == 0).float()
    else:
        soft = torch.tensor(r['p_true'], dtype=torch.float)
        if r['neutral_fallback']:
            soft[1] = 1.0
    return hard, soft


def objective(logits, hard, soft, pos_weights):
    prob = logits.float().softmax(-1)[:, 0]
    known = hard != 2
    binary = logits[:, 0] - torch.logsumexp(logits[:, 1:], dim=-1)
    bce = F.binary_cross_entropy_with_logits(binary, soft, pos_weight=pos_weights, reduction='none')
    main = (bce * known).sum() / known.sum().clamp_min(1) + .1 * F.cross_entropy(logits, hard, reduction='mean')
    pos, neg = hard == 0, hard == 1
    rank = F.relu(.05 - prob[pos, None] + prob[None, neg]).mean() if pos.any() and neg.any() else logits.sum() * 0
    return main + .5 * rank


def batch_loss(model, tok, rows, weights):
    inp, att, typ = encode(tok, rows)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(inp, att, typ)
    logits = logits.float()
    out = []
    for i, r in enumerate(rows):
        hard, soft = targets(r)
        out.append(objective(logits[i], hard.cuda(), soft.cuda(), weights))
    return torch.stack(out).mean()


@torch.no_grad()
def predict(model, tok, rows, bs=32):
    model.eval(); out = []
    for i in range(0, len(rows), bs):
        inp, att, typ = encode(tok, rows[i:i + bs])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out += presence(model(inp, att, typ).float()).cpu().tolist()
    return out


def metrics(scores, rows):
    per = {}
    for k, e in enumerate(EMOTIONS):
        tp = fp = fn = 0
        for s, r in zip(scores, rows):
            if r['hard'][k] == 2:
                continue
            p, y = s[k] >= .5, r['hard'][k] == 0
            tp += p and y; fp += p and not y; fn += (not p) and y
        per[e] = {'f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0., 'support': tp + fn}
    bins = [[0, 0., 0.] for _ in range(10)]
    for s, r in zip(scores, rows):
        for k in range(7):
            if r['hard'][k] == 2:
                continue
            b = min(9, int(s[k] * 10)); bins[b][0] += 1; bins[b][1] += s[k]; bins[b][2] += r['hard'][k] == 0
    n = sum(b[0] for b in bins)
    ece = sum(abs(b[1] / b[0] - b[2] / b[0]) * b[0] / n for b in bins if b[0])
    multi = [i for i, r in enumerate(rows) if sum(h == 0 for h in r['hard']) >= 2]
    return {'macro_f1': sum(v['f1'] for v in per.values()) / 7, 'per_emotion': per, 'ece': ece, 'texts': len(rows),
            'extreme_score_share': sum(x > .98 or x < .02 for s in scores for x in s) / (7 * len(scores)), 'multilabel_texts': len(multi)}


def binding(base, seed, hp):
    return {'schema': 'seven-student-v3', 'task': 'seven_independent_emotion_decisions', 'recipe': RECIPE, 'seed': seed, 'hyperparameters': hp,
            'code_sha256': sha(RUN / 'train_zh_v3m.py'), 'data': DATA.name, 'data_manifest_sha256': sha(DATA / 'manifest.json'), 'base_weight_sha256': sha(Path(base) / 'pytorch_model.bin')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True); ap.add_argument('--seed', type=int, default=2026101001)
    ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--batch', type=int, default=32); ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--data', default='v3m'); ap.add_argument('--max-seconds', type=int); ap.add_argument('--purpose-probe', action='store_true'); ap.add_argument('--export', action='store_true')
    a = ap.parse_args()
    global DATA, RECIPE
    DATA = RUN / 'datasets' / a.data; RECIPE = f'zh_roberta_large_{a.data}_m3ed_dialog'
    limit = 600 if a.purpose_probe else 3600
    a.max_seconds = a.max_seconds or limit; require(0 < a.max_seconds <= limit, 'invalid time budget')
    man = json.loads((DATA / 'manifest.json').read_text())
    for name, h in man['sha256'].items():
        require(sha(DATA / name) == h, 'data changed: ' + name)
    train = read(DATA / 'train.jsonl'); dev_m = read(DATA / 'dev_m3ed.jsonl')
    for rows in (train, dev_m):
        for r in rows:
            require(len(r['hard']) == 7 and all(h in (0, 1, 2) for h in r['hard']), 'seven-dimensional supervision required')
    require(not ({r['id'] for r in train} & {r['id'] for r in dev_m}), 'train/dev overlap')
    require(any(sum(h == 0 for h in r['hard']) >= 2 for r in train), 'no coexisting labels')
    hp = {'lr': a.lr, 'batch': a.batch, 'micro_batch': MICRO, 'epochs_max': a.epochs, 'patience': a.patience, 'max_len': MAX_LEN, 'text_max': TEXT_MAX,
          'weight_decay': .01, 'warmup': .06, 'precision': 'bf16 autocast', 'soft_targets': 'p_true if present (v3mc: 0.5 human + 0.5 teacher), else human hard', 'selection': 'dev_m3ed Macro-F1'}
    rb = binding(a.base, a.seed, hp)
    job = RUN / 'runs/v3' / f'{RECIPE}_seed{a.seed}'; job.mkdir(parents=True, exist_ok=True)
    proof = RUN / 'purpose_checks/v3' / f'{RECIPE}_seed{a.seed}.json'
    if not a.purpose_probe:
        require(proof.is_file(), 'run --purpose-probe first')
        p = json.loads(proof.read_text())
        require(p.get('status') == 'passed' and p.get('binding') == rb and p['optimizer_steps'] > 0 and p['changed_trainable_parameters'] > 0
                and p['train_texts_updated'] <= 16 and p['elapsed_seconds'] <= 600, 'short-run evidence missing or does not match code/data/base/seed')
    print(json.dumps({'launch_task': '七类共存情绪模型 student v3m (M3ED 文本分支)', 'chinese_order': EMOTIONS, 'input': 'target text + context (no metadata)',
                      'output': '7 independent heads x 3 options', 'counts': man['counts'], 'base': a.base, 'seed': a.seed, 'hyperparameters': hp,
                      'heldout_used': False, 'purpose_probe': a.purpose_probe}, ensure_ascii=False), flush=True)
    require(torch.cuda.is_available(), 'CUDA required')
    started = time.monotonic(); deadline = started + a.max_seconds; stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    torch.manual_seed(a.seed); random.seed(a.seed)
    st = json.loads((DATA / 'train_statistics.json').read_text())['positive_weights']; weights = torch.tensor([st[e] for e in EMOTIONS], device='cuda')
    tok = AutoTokenizer.from_pretrained(a.base, local_files_only=True)
    model = SevenHeads(a.base).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.01)

    if a.purpose_probe:
        rows = [next(r for r in train if sum(h == 0 for h in r['hard']) >= 2 and r.get('context'))]
        rows += [r for r in [next((r for r in train if r['p_true'] is not None and sum(h == 0 for h in r['hard']) >= 2), None)] if r]
        for k in range(7):
            r = next((r for r in train if r['hard'][k] == 0 and r not in rows), None)
            if r:
                rows.append(r)
        rows = (rows + [r for r in train[:200] if r not in rows])[:16]
        s1 = torch.tensor([[[6., -6., -6.]] * 2 + [[-6., 6., -6.]] * 5], device='cuda'); s2 = s1.clone(); s2[0, 0] = torch.tensor([-6., 6., -6.], device='cuda')
        require(int((presence(s1) >= .5).sum()) == 2 and torch.equal(presence(s1)[0, 1:], presence(s2)[0, 1:]), 'emotions compete')
        before_scores = predict(model, tok, rows[:3]); before = {n: p.detach().clone() for n, p in model.named_parameters()}
        losses = []; steps = 0
        for s in range(0, 16, 4):
            require(time.monotonic() < deadline, 'probe timed out')
            model.train(); opt.zero_grad(set_to_none=True)
            loss = batch_loss(model, tok, rows[s:s + 4], weights); require(bool(torch.isfinite(loss)), 'non-finite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); losses.append(float(loss)); steps += 1
        changed = sum(int(torch.count_nonzero(p.detach() != before[n])) for n, p in model.named_parameters())
        after_scores = predict(model, tok, rows[:3])
        ex = [{'id': r['id'], 'text': r['text'], 'context': r.get('context'), 'reference': r['hard'], 'p_true': r['p_true'],
               'before': dict(zip(EMOTIONS, [round(x * 100, 1) for x in b])), 'after': dict(zip(EMOTIONS, [round(x * 100, 1) for x in c]))}
              for r, b, c in zip(rows[:3], before_scores, after_scores)]
        ev = {'binding': rb, 'status': 'passed' if changed > 0 else 'failed', 'device_type': 'cuda', 'optimizer_steps': steps, 'train_texts_updated': 16,
              'changed_trainable_parameters': changed, 'losses': losses, 'independent_decision_test': True, 'examples': ex, 'elapsed_seconds': time.monotonic() - started}
        proof.parent.mkdir(parents=True, exist_ok=True); dump(proof, ev)
        print(json.dumps({'purpose_probe': ev['status'], 'optimizer_steps': steps, 'changed_trainable_parameters': changed, 'losses': [round(x, 4) for x in losses],
                          'examples': [{'text': e['text'][:40], 'context': (e['context'] or '')[-30:], 'reference': e['reference'], 'before': e['before'], 'after': e['after']} for e in ex]},
                         ensure_ascii=False), flush=True)
        return

    spe = math.ceil(len(train) / a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(.06 * spe * a.epochs), spe * a.epochs)
    state = job / 'checkpoint.pt'; epoch, best, best_epoch, history, bad, steps, cursor = 1, None, 0, [], 0, 0, 0
    if state.exists():
        s = torch.load(state, map_location='cpu', weights_only=False)
        require(s['binding'] == rb, 'checkpoint belongs to different code/data/hyperparameters')
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
        epoch, best, best_epoch, history, bad, steps, cursor = s['epoch'], s['best'], s['best_epoch'], s['history'], s['bad'], s['steps'], s.get('cursor', 0)
        del s; gc.collect()

    def save():
        tmp = state.with_name('checkpoint.pt.tmp')
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': epoch, 'cursor': cursor, 'best': best,
                    'best_epoch': best_epoch, 'history': history, 'bad': bad, 'steps': steps, 'binding': rb}, tmp)
        os.replace(tmp, state)

    status = 'complete'; last_save = time.monotonic()
    while epoch <= a.epochs and bad < a.patience:
        idx = list(range(len(train))); random.Random(a.seed + epoch).shuffle(idx); model.train(); t0 = time.monotonic()
        while cursor < len(idx):
            if stop or time.monotonic() >= deadline:
                status = 'paused_at_saved_boundary'; break
            rows = [train[i] for i in idx[cursor:cursor + a.batch]]
            opt.zero_grad(set_to_none=True)
            for m0 in range(0, len(rows), MICRO):
                part = rows[m0:m0 + MICRO]
                loss = batch_loss(model, tok, part, weights); require(bool(torch.isfinite(loss)), 'non-finite loss')
                (loss * len(part) / len(rows)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); steps += 1; cursor += len(rows)
            if steps % 100 == 0:
                print(f'epoch{epoch} {cursor}/{len(idx)} steps={steps} loss={float(loss):.4f} t={time.monotonic() - started:.0f}s', flush=True)
            if time.monotonic() - last_save > 900:
                save(); last_save = time.monotonic()
        if status != 'complete':
            break
        mm = metrics(predict(model, tok, dev_m), dev_m)
        sel = mm['macro_f1']
        rec = {'epoch': epoch, 'selection_score': sel, 'dev_m3ed': mm, 'steps': steps, 'epoch_seconds': time.monotonic() - t0}
        dump(job / f'epoch{epoch}_dev_metrics.json', rec); history.append({k: rec[k] for k in ('epoch', 'selection_score', 'steps')} | {'m3ed': mm['macro_f1']})
        if best is None or sel > best['selection_score']:
            best, best_epoch, bad = rec, epoch, 0
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(job / 'best_model.safetensors'))
        else:
            bad += 1
        print('DEV epoch', epoch, json.dumps({'m3ed_macro_f1': round(mm['macro_f1'], 4), 'm3ed_ece': round(mm['ece'], 4), 'extreme_share': round(mm['extreme_score_share'], 3),
                                               'm3ed_f1': {e: round(v['f1'], 3) for e, v in mm['per_emotion'].items()}, 'epoch_seconds': round(rec['epoch_seconds'])}, ensure_ascii=False), flush=True)
        epoch += 1; cursor = 0; save(); last_save = time.monotonic()
    if status == 'complete' and bad >= a.patience:
        status = 'complete_early_stopped'
    if status != 'complete' and status != 'complete_early_stopped':
        save()
    dump(job / 'result.json', {'status': status, 'best_epoch': best_epoch, 'best': best, 'history': history, 'steps': steps, 'binding': rb,
                               'heldout_evaluated': False, 'selection_data': 'dev_m3ed', 'report_title': '训练后模型检验'})
    if a.export and status.startswith('complete') and best_epoch:
        ex = job / 'candidate_model'; ex.mkdir(exist_ok=True)
        (ex / 'model.safetensors').write_bytes((job / 'best_model.safetensors').read_bytes())
        tok.save_pretrained(str(ex)); (ex / 'encoder_config.json').write_text(model.encoder.config.to_json_string())
        dump(ex / 'seven_model_manifest.json', {'architecture': 'chinese-roberta-wwm-ext-large + 7 independent 3-option heads; input = target [SEP] whole-dialogue context (M3ED)',
                                                'label_order': list(LABELS), 'weight_sha256': sha(ex / 'model.safetensors'), 'seed': a.seed, 'best_epoch': best_epoch,
                                                'steps': steps, 'max_len': MAX_LEN, 'text_max': TEXT_MAX, 'trained_on_seven': True, 'selection_data': 'dev_m3ed', 'data': DATA.name,
                                                'heldout_used': False, 'binding': rb})
        print('exported', ex, flush=True)
    print(json.dumps({'status': status, 'best_epoch': best_epoch, 'best_selection': best and best['selection_score'], 'next_epoch': epoch}), flush=True)


if __name__ == '__main__':
    main()
