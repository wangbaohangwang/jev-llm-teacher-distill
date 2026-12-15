"""共用计分模块（2026-11-19 起，方法论文的新分析一律用它；口径见同目录 口径说明.md）。

口径（C1～C9）：
  C1 评估句：训练集折外句（每折模型只评它没训练过的句子）。预测与实际、老师与学生在同一批句子上比；
     几个系统覆盖的句子不同时，取共同句子（common_ids）。
  C2 种子：逐种子算指标，再对种子取平均，同时给出种子标准差。不把多个种子的分数先平均（那等于集成，要单列为“集成”）。
  C3 AUROC：每折、每类单独算（并列记一半），先对类平均，再对折平均。
  C4 Macro-F1：三折的判定合并后计数，再对类平均。三种判定：
       0.5           固定阈值
       按占比定阈值  每折每类取阈值，使该折折外句判“有”的比例 = π；π = 该折带人工标签训练句的正例占比
       调阈值        每折每类在该折允许的验证句上，从 0.02～0.98（步长 0.02）里选 F1 最高的阈值（只对有验证句预测的系统）
  C5 判有比例：阈值 0.5 下 学生判有数 / 人工判有数，逐类算，类间取几何平均。
  C6 区间：按对话 / 视频成对重抽样 1,000 次（RandomState(20261023)），阈值固定不动；每次抽样都逐种子算再平均。
  C7 噪声带：同数据同种子重训 AUROC 约差 0.6 个百分点；5% 档种子标准差约 1.7 个百分点。区间跨 0，或差值小于噪声带，不作结论。
  C8 老师并列参考：老师分数 + 1e-4 × H 分数（只用来拆开老师的并列），评价“学生是否超过老师”时与它比。
  C9 老师分数还原：训练目标 p = (1-w)·人工 + w·老师 ⇒ 老师 = (p - (1-w)·人工)/w；同一句跨折不同（按折校准 / 常数）时用 fold_mapped_teacher。
只依赖 numpy。不读测试集（调用方负责只传训练划分的路径）。"""
import json
from pathlib import Path
import numpy as np

V2 = Path(__file__).resolve().parent.parent
CJ = [0, 2, 3, 4, 5, 6]          # MOSEI / GoEmotions 六个主类（去掉中性）
ALL7 = list(range(7))            # M3ED 七类
N_BOOT, BOOT_SEED = 1000, 20261023
GRID = np.round(np.arange(0.02, 0.981, 0.02), 2)
NOISE = {'重训 AUROC（百分点）': 0.6, '5% 档种子标准差 AUROC（百分点）': 1.7}
EPS = 1e-6
group_video = lambda i: i.rsplit('[', 1)[0]        # MOSEI：'视频id[片段]'
group_dialogue = lambda i: i.rsplit('_', 1)[0]     # M3ED：'m3ed_剧_集_句'


def rows(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


# ---------------- 读预测 ----------------
def read_preds(path, cls):
    """path 可以是 predictions.jsonl 文件，或含 predictions.jsonl 的目录，或分块目录（*/predictions.jsonl）。"""
    p = Path(path)
    files = [p] if p.is_file() else ([p / 'predictions.jsonl'] if (p / 'predictions.jsonl').exists() else sorted(p.glob('*/predictions.jsonl')))
    assert files, f'没有预测文件：{p}'
    out = {}
    for f in files:
        for r in rows(f):
            assert r['id'] not in out, (f, r['id']); out[r['id']] = np.asarray(r['scores'], float)[cls]
    return out


# ---------------- 老师分数（C9） ----------------
def _split_teacher(d, split, cls, w):
    t = {}
    f = Path(d) / f'{split}.jsonl'
    if not f.exists(): return t
    for r in rows(f):
        if r.get('p_true') is None: continue
        hum = (np.array(r['hard']) == 0).astype(float)
        v = (np.array(r['p_true'], float) - (1 - w) * hum) / w
        assert (v > -1e-5).all() and (v < 1 + 1e-5).all(), (d, r['id'])
        t[r['id']] = np.round(np.clip(v, 0, 1), 6)[cls]
    return t


def payload_teacher(fold_dirs, cls, w=0.5):
    """合并各折 train 与 predict_oof 行还原老师分数；同一句跨折不一致则报错（改用 fold_mapped_teacher）。"""
    t = {}
    for d in fold_dirs:
        for split in ('train', 'predict_oof'):
            for i, v in _split_teacher(d, split, cls, w).items():
                assert i not in t or np.abs(t[i] - v).max() < 1e-4, ('老师分数按折不同，改用 fold_mapped_teacher', d, i)
                t[i] = v
    return t


def fold_mapped_teacher(fold_dirs, raw, oof_ids, cls, w=0.5):
    """按折不同的老师（按折校准的 Jev、按折常数）：每折每类用训练行拟合“原始老师 → 该折老师”的单调映射，作用到该折折外句；
    训练行复现误差须 < 1e-3；结果取 4 位小数（还原误差 1e-6 级且与人工标签相关，不能留下）。返回每折一个 dict。"""
    out = []
    for d, ids in zip(fold_dirs, oof_ids):
        ids = [i for i in ids if i in raw]
        tr = _split_teacher(d, 'train', cls, w); u = [i for i in tr if i in raw]
        X = np.array([raw[i] for i in u]); Yv = np.array([tr[i] for i in u]); M = np.zeros((len(ids), len(cls)))
        for c in range(len(cls)):
            o = np.argsort(X[:, c], kind='mergesort'); xs, ys = X[o, c], Yv[o, c]
            ux, inv = np.unique(xs, return_inverse=True); uy = np.bincount(inv, ys) / np.bincount(inv)
            assert np.abs(np.interp(xs, ux, uy) - ys).max() < 1e-3, ('映射不是原始老师的函数', d, c)
            M[:, c] = np.interp(np.array([raw[i][c] for i in ids]), ux, uy)
        out.append(dict(zip(ids, np.round(M, 4))))
    return out


# ---------------- 折信息 ----------------
class Fold:
    def __init__(self, d, cls, group_fn, dev_split=None):
        d = Path(d); oof = rows(d / 'predict_oof.jsonl'); tr = rows(d / 'train.jsonl')
        self.ids = [r['id'] for r in oof]; self.Y = np.array([[h == 0 for h in r['hard']] for r in oof])[:, cls]
        lab = [r for r in tr if r.get('labeled', True)]
        self.n_labeled = len(lab); self.n_train = len(tr)
        self.pi = np.array([[h == 0 for h in r['hard']] for r in lab])[:, cls].mean(0)
        st = json.loads((d / 'train_statistics.json').read_text())['positive_weights']; assert len(st) == 7
        self.a = np.array(list(st.values()), float)[cls]
        self.g = np.array([group_fn(i) for i in self.ids])
        self.dev_ids = self.dev_Y = None
        if dev_split:
            dv = rows(d / f'{dev_split}.jsonl'); self.dev_ids = [r['id'] for r in dv]; self.dev_Y = np.array([[h == 0 for h in r['hard']] for r in dv])[:, cls]


def load_folds(fold_dirs, cls, group_fn, dev_split=None):
    return [Fold(d, cls, group_fn, dev_split) for d in fold_dirs]


# ---------------- 系统 ----------------
# 系统 = {'oof': {种子: [每折 dict id→分数]}, 'dev': 同结构或 None}；不随种子变的（老师、由老师算出的量）种子记为 None。
def student(oof_path, seeds, cls, dev_path=None):
    """oof_path(k, s) / dev_path(k, s) 返回该折该种子的预测路径。"""
    return {'oof': {s: [read_preds(oof_path(k, s), cls) for k in range(3)] for s in seeds},
            'dev': {s: [read_preds(dev_path(k, s), cls) for k in range(3)] for s in seeds} if dev_path else None}


def static(per_fold_or_dict):
    pf = per_fold_or_dict if isinstance(per_fold_or_dict, list) else [per_fold_or_dict] * 3
    return {'oof': {None: pf}, 'dev': None}


def mech(h, t, a, w):
    """训练前公式（无拟合参数）：P̂ = h/(h+a(1-h))，m = (1-w)P̂ + w t，ŝ = a m/(a m + 1 - m)。"""
    h = np.clip(h, EPS, 1 - EPS); P = h / (h + a * (1 - h)); m = (1 - w) * P + w * t
    return a * m / (a * m + 1 - m)


def _teacher_at(t, k):
    return t[k] if isinstance(t, list) else t


def formula_system(folds, H, teacher, w):
    """w 可为数或每折一个数（少标签时 w_eff = 1 - f(1-0.5)）。H 的每个种子各算一份。"""
    ws = w if isinstance(w, (list, tuple)) else [w] * 3; out = {}
    for s, per in H['oof'].items():
        L = []
        for k, f in enumerate(folds):
            tk = _teacher_at(teacher, k); ids = [i for i in per[k] if i in tk]
            h = np.array([per[k][i] for i in ids]); t = np.array([tk[i] for i in ids])
            L.append(dict(zip(ids, mech(h, t, f.a, ws[k]))))
        out[s] = L
    return {'oof': out, 'dev': None}


def tiebreak_system(teacher, H):
    """C8：老师分数 + 1e-4 × H 分数（H 的每个种子各一份）。"""
    out = {}
    for s, per in H['oof'].items():
        out[s] = [{i: _teacher_at(teacher, k)[i] + 1e-4 * per[k][i] for i in per[k] if i in _teacher_at(teacher, k)} for k in range(3)]
    return {'oof': out, 'dev': None}


def common_ids(folds, systems):
    """每折所有系统都有分数的折外句。"""
    out = []
    for k, f in enumerate(folds):
        c = set(f.ids)
        for S in systems:
            for per in S['oof'].values(): c &= set(per[k])
        out.append(c)
    return out


# ---------------- 指标 ----------------
class Auc:
    """可加权、并列记一半的 AUROC。"""
    def __init__(self, s, y):
        o = np.argsort(s, kind='mergesort'); self.o = o; self.y = y[o]; ss = s[o]
        self.gid = np.cumsum(np.r_[True, ss[1:] != ss[:-1]]) - 1
    def __call__(self, w=None):
        w = np.ones(len(self.o)) if w is None else w[self.o]
        wp = w * self.y; wn = w * (~self.y); G = self.gid[-1] + 1
        gp = np.bincount(self.gid, wp, G); gn = np.bincount(self.gid, wn, G); below = np.cumsum(gn) - gn
        P, N = gp.sum(), gn.sum()
        return float((gp * (below + .5 * gn)).sum() / (P * N)) if P > 0 and N > 0 else np.nan


def pcut(S, pi):
    return S >= np.array([np.quantile(S[:, c], 1 - pi[c]) for c in range(S.shape[1])])


def tuned_thresholds(Sd, Yd):
    f1 = lambda p, y: 2 * (p & y).sum() / max(p.sum() + y.sum(), 1)
    return np.array([GRID[int(np.argmax([f1(Sd[:, c] >= t, Yd[:, c]) for t in GRID]))] for c in range(Sd.shape[1])])


def _f1w(P, Y, w=None):
    w = np.ones(len(Y)) if w is None else w
    tp = ((P & Y) * w[:, None]).sum(0); den = (P * w[:, None]).sum(0) + (Y * w[:, None]).sum(0)
    return float((200 * tp / np.maximum(den, 1e-12)).mean())


def _prepare(folds, S, common):
    """每个种子：每折每类 Auc 对象、各种判定矩阵。"""
    prep = {}
    for s, per in S['oof'].items():
        A, P05, Pq, Ptu, Ys = [], [], [], [], []
        for k, f in enumerate(folds):
            idx = [i for i, u in enumerate(f.ids) if u in common[k]]; ids = [f.ids[i] for i in idx]; Y = f.Y[idx]
            X = np.array([per[k][u] for u in ids])
            A.append([Auc(X[:, c], Y[:, c]) for c in range(Y.shape[1])]); P05.append(X >= .5); Pq.append(pcut(X, f.pi)); Ys.append(Y)
            if S.get('dev') and f.dev_ids is not None:
                dv = S['dev'][s][k]; di = [i for i, u in enumerate(f.dev_ids) if u in dv]
                th = tuned_thresholds(np.array([dv[f.dev_ids[i]] for i in di]), f.dev_Y[di]); Ptu.append(X >= th)
        prep[s] = {'auc': A, 'p05': np.concatenate(P05), 'pcut': np.concatenate(Pq), 'tuned': np.concatenate(Ptu) if len(Ptu) == 3 else None,
                   'Y': np.concatenate(Ys), 'sizes': [len(y) for y in Ys]}
    return prep


def _metrics(p, w=None):
    off = np.cumsum([0] + p['sizes'])
    ws = [None if w is None else w[off[k]:off[k + 1]] for k in range(3)]
    au = np.mean([np.nanmean([a(ws[k]) for a in p['auc'][k]]) for k in range(3)])
    Y = p['Y']; out = {'auroc': 100 * au, 'f1_05': _f1w(p['p05'], Y, w), 'f1_pcut': _f1w(p['pcut'], Y, w)}
    if p['tuned'] is not None: out['f1_tuned'] = _f1w(p['tuned'], Y, w)
    if w is None:
        out['ratio_05'] = float(np.exp(np.mean(np.log(np.maximum(p['p05'].sum(0), 1) / Y.sum(0)))))
    return out


def evaluate(folds, S, common=None):
    """返回 {'mean': 指标, 'sd': 种子标准差, 'n_seeds', 'rows'}；AUROC 以百分点给出。"""
    common = common or common_ids(folds, [S])
    prep = _prepare(folds, S, common); per = {s: _metrics(p) for s, p in prep.items()}
    keys = list(next(iter(per.values())))
    return {'mean': {m: float(np.mean([v[m] for v in per.values()])) for m in keys},
            'sd': {m: (float(np.std([v[m] for v in per.values()], ddof=1)) if len(per) > 1 else None) for m in keys},
            'n_seeds': len(per), 'rows': int(sum(len(c) for c in common))}


def paired_diff(folds, A, B, common=None, metrics=('auroc', 'f1_pcut'), n_boot=N_BOOT):
    """A − B：点估计与 95% 区间（C6）。两边各自逐种子算再平均。"""
    common = common or common_ids(folds, [A, B])
    pa, pb = _prepare(folds, A, common), _prepare(folds, B, common)
    point = {m: np.mean([_metrics(p)[m] for p in pa.values()]) - np.mean([_metrics(p)[m] for p in pb.values()]) for m in metrics}
    G = np.concatenate([np.array([f.g[i] for i, u in enumerate(f.ids) if u in common[k]]) for k, f in enumerate(folds)])
    names, inv = np.unique(G, return_inverse=True); rng = np.random.RandomState(BOOT_SEED)
    D = {m: [] for m in metrics}
    for _ in range(n_boot):
        w = np.bincount(rng.randint(len(names), size=len(names)), minlength=len(names))[inv].astype(float)
        ma = [_metrics(p, w) for p in pa.values()]; mb = [_metrics(p, w) for p in pb.values()]
        for m in metrics: D[m].append(np.mean([x[m] for x in ma]) - np.mean([x[m] for x in mb]))
    return {m: [round(float(point[m]), 2)] + np.round(np.percentile(D[m], [2.5, 97.5]), 2).tolist() for m in metrics}
