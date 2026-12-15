"""用统一口径（jev_scoring.py，C1～C9）重算方法论文常引用的关键数字。只读训练划分，不读测试集。
每个格子：只学人工的学生 H、各老师本身、老师 + H 拆并列（C8）、训练前公式、实际学生；
成对区间只给两项关键比较：学生 − H、学生 − 老师拆并列。
少标签格子里加老师的学生只有种子 2026101001，成对比较时 H 也只取这个种子；H 的三种子均值与标准差另列。
运行：edu_distill/.venv/bin/python -I recompute_key_numbers.py（M3ED 全量学生用 T042b 冻结读取器，需要 torch）。"""
import importlib.util, json, sys, time, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jev_scoring as J

V2 = J.V2; CJ, ALL7 = J.CJ, J.ALL7; SEEDS = (2026101001, 2026101002, 2026101003); S1 = 2026101001
HERE = Path(__file__).resolve().parent


def cell(folds, H, teachers, students, w, H_pair=None):
    """teachers：名 → 老师分数（dict 或每折 dict）；students：名 → 学生系统；w：公式的老师权重（数或每折）。"""
    Hp = H_pair or H
    sysd = {'H': H}
    for n, t in teachers.items():
        sysd[f'老师 {n}'] = J.static(t); sysd[f'老师 {n} + H 拆并列'] = J.tiebreak_system(t, Hp)
        sysd[f'公式 {n}'] = J.formula_system(folds, Hp, t, w)
        if n in students: sysd[f'学生 {n}'] = students[n]
    common = J.common_ids(folds, list(sysd.values()))
    res = {n: J.evaluate(folds, S, common) for n, S in sysd.items()}
    diffs = {}
    for n in teachers:
        if n not in students: continue
        diffs[f'学生 {n} − H'] = J.paired_diff(folds, students[n], Hp, common)
        diffs[f'学生 {n} − 老师 {n} 拆并列'] = J.paired_diff(folds, students[n], sysd[f'老师 {n} + H 拆并列'], common)
    return {'rows': res['H']['rows'], 'systems': res, 'diffs': diffs}


def mosei_full(mode):
    P = {'wide': ('e20_mosei_20261029', 'stage6_retrieval_20261030', 'MOSEI'), 'strict': ('e22_mosei_strict_20261030', 'stage4_retrieval_20261031', 'MOSEI')}[mode]
    folds = J.load_folds([V2 / f'{P[0]}/payload/datasets/MOSEI/fold{k}/H' for k in range(3)], CJ, J.group_video, 'dev_selection')
    def stu(root, sub, br):
        o = lambda k, s: V2 / f'{root}/results/{sub}/fold{k}/{br}/{s}/predict_oof'; d = lambda k, s: V2 / f'{root}/results/{sub}/fold{k}/{br}/{s}/dev_selection'
        return J.student(o, SEEDS, CJ, d)
    H = stu(f'{P[0]}/{P[1]}', 'MOSEI', 'H')
    TS = {'Jev': (f'{P[0]}/payload/datasets/MOSEI', f'{P[0]}/{P[1]}', 'MOSEI'),
          'flash': (f'e31_mosei_flash_teacher_20261106/payload/datasets/{mode}/MOSEI', 'e31_mosei_flash_teacher_20261106/stage4_retrieval_20261107', f'{mode}/MOSEI'),
          'Llama': (f'e33_mosei_llama_students_20261107/payload/datasets/{mode}/MOSEI', 'e33_mosei_llama_students_20261107/stage4_retrieval_20261108', f'{mode}/MOSEI'),
          'Qwen14B': (f'e44_t056_mosei_qwen14b_students_20261109/payload/datasets/{mode}/MOSEI', 'e44_t056_mosei_qwen14b_students_20261109/stage4_retrieval_20261110', f'{mode}/MOSEI')}
    T = {n: J.payload_teacher([V2 / f'{p}/fold{k}/S' for k in range(3)], CJ) for n, (p, _, _) in TS.items()}
    St = {n: stu(r, sub, 'S') for n, (_, r, sub) in TS.items()}
    return cell(folds, H, T, St, .5)


def mosei_low(L):
    E60, E62 = V2 / 'e60_lowlabel_probe_20261117', V2 / 'e62_lowlabel_teacher_20261117'
    folds = J.load_folds([E60 / f'payload/datasets/MOSEI/fold{k}/H_{L}' for k in range(3)], CJ, J.group_video, 'dev_selection')
    full = [json.loads((V2 / f'e20_mosei_20261029/payload/datasets/MOSEI/fold{k}/H/manifest.json').read_text())['rows']['train'] for k in range(3)]
    w = [1 - f.n_labeled / n * .5 for f, n in zip(folds, full)]
    H = J.student(lambda k, s: E60 / f'results/MOSEI/fold{k}/H_{L}/{s}/predict_oof', SEEDS, CJ, lambda k, s: E60 / f'results/MOSEI/fold{k}/H_{L}/{s}/dev_selection')
    H1 = {'oof': {S1: H['oof'][S1]}, 'dev': {S1: H['dev'][S1]}}
    TP = {'Jev': 'e20_mosei_20261029/payload/datasets/MOSEI', 'flash': 'e31_mosei_flash_teacher_20261106/payload/datasets/wide/MOSEI',
          'Llama': 'e33_mosei_llama_students_20261107/payload/datasets/wide/MOSEI', 'Qwen14B': 'e44_t056_mosei_qwen14b_students_20261109/payload/datasets/wide/MOSEI'}
    T = {n: J.payload_teacher([V2 / f'{p}/fold{k}/S' for k in range(3)], CJ) for n, p in TP.items()}
    St = {n: J.student(lambda k, s, n=n: E62 / f'results/{n}_{L}/MOSEI/fold{k}/S/{s}/predict_oof', [S1], CJ,
                       lambda k, s, n=n: E62 / f'results/{n}_{L}/MOSEI/fold{k}/S/{s}/dev_selection')
          for n in ('flash', 'Llama')}
    out = cell(folds, H1, T, St, w)
    out['H 三种子'] = J.evaluate(folds, H, J.common_ids(folds, [H] + [J.static(t) for t in T.values()]))
    out['w_eff'] = [round(x, 4) for x in w]
    return out


def m3ed_full():
    SM_spec = importlib.util.spec_from_file_location('k_score_t042b', V2 / 'e45_t042b_final_test_20261110/score_t042b.py')
    SM = importlib.util.module_from_spec(SM_spec); sys.modules['k_score_t042b'] = SM; SM_spec.loader.exec_module(SM)
    U, _ = SM.load_proxy_units(); ZS = SM.m3ed_systems()
    def stu(name):
        D = {}
        for key, _ in ZS[name]:
            _, _, fk, s = key.split('__'); ids, d = U[key]; D.setdefault(int(s), [None] * 3)[int(fk[4:])] = dict(zip(ids, d['p']))
        return {'oof': D, 'dev': None}
    folds = J.load_folds([V2 / f'e21_m3ed_teacher_swap_20261029/payload/datasets/v3mfold{k}' for k in range(3)], ALL7, J.group_dialogue)
    TP = {'Jev': ('cloud_pack_20261024/payload/datasets/v3mcfold{k}', 'SJ'), 'flash': ('e29_m3ed_flash_teacher_20261106/payload/datasets/v3mffold{k}', 'SF'),
          'Qwen14B': ('e21_m3ed_teacher_swap_20261029/payload/datasets/v3mqfold{k}', 'SQ'), 'Qwen7B': ('e30_m3ed_qwen7b_teacher_20261106/payload/datasets/v3m7fold{k}', 'S7')}
    T = {n: J.payload_teacher([V2 / p.format(k=k) for k in range(3)], ALL7) for n, (p, _) in TP.items()}
    St = {n: stu(s) for n, (_, s) in TP.items()}
    for n, tag in (('Jev最简', 'J'), ('flash最简', 'F')):
        T[n] = J.payload_teacher([V2 / f'e53_t068_min_prompt_students_20261114/zh/payload/datasets/v3m{tag}minfold{k}' for k in range(3)], ALL7)
        St[n] = J.student(lambda k, s, tag=tag: V2 / f'e53_t068_min_prompt_students_20261114/zh/results/v3m{tag}minfold{k}/{s}/predict_oof', SEEDS, ALL7)
    return cell(folds, stu('H38'), T, St, .5)


def goemotions(std):
    G = V2 / 'e51_t066_goemotions_20261114'
    link = {r['id']: r['link_id'] for r in J.rows(G / 'ge_rows.jsonl')}
    folds = J.load_folds([G / f'pack/payload/datasets/{std}/GE/fold{k}/H' for k in range(3)], CJ, lambda i: link[i], 'dev_selection')
    stu = lambda br: J.student(lambda k, s: G / f'retrieval_20261115/results/{std}/GE/fold{k}/{br}/{s}/predict_oof', SEEDS, CJ,
                               lambda k, s: G / f'retrieval_20261115/results/{std}/GE/fold{k}/{br}/{s}/dev_selection')
    T = {n: J.payload_teacher([G / f'pack/payload/datasets/{std}/GE/fold{k}/{br}' for k in range(3)], CJ) for n, br in (('Jev', 'SJ'), ('flash', 'SF'))}
    return cell(folds, stu('H'), T, {'Jev': stu('SJ'), 'flash': stu('SF')}, .5)


def fmt(v, sd=None):
    return '—' if v is None else (f'{v:.2f}' + (f' ±{sd:.2f}' if sd else ''))


def main():
    t0 = time.time(); cells = {}
    cells['MOSEI 全量 宽松'] = mosei_full('wide'); cells['MOSEI 全量 严格'] = mosei_full('strict')
    cells['MOSEI 5% 宽松'] = mosei_low('p05'); cells['MOSEI 10% 宽松'] = mosei_low('p10')
    cells['M3ED 全量 多数'] = m3ed_full()
    cells['GoEmotions 全量 宽松'] = goemotions('len'); cells['GoEmotions 全量 严格'] = goemotions('str')
    out = {'generated': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'module_sha256': hashlib.sha256((HERE / 'jev_scoring.py').read_bytes()).hexdigest(),
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'cells': cells}
    (HERE / 'key_numbers.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + '\n', encoding='utf-8')
    L = ['# 关键数字（统一口径）', '', f'由 `recompute_key_numbers.py` 生成（{out["generated"]}；模块 sha256 `{out["module_sha256"][:8]}…`）。口径见 `口径说明.md`。',
         'AUROC 为百分点；“±”为种子标准差（只有一个种子时不写）；调阈值只对有验证句预测的学生给出。', '']
    for cn, c in cells.items():
        L += [f'## {cn}（{c["rows"]} 句）', '', '| 系统 | 种子 | AUROC | F1@0.5 | F1 按占比 | F1 调阈值 | 判有比例 |', '|---|---|---|---|---|---|---|']
        sy = dict(c['systems']);
        if 'H 三种子' in c: sy = {'H（三种子）': c['H 三种子'], **{('H（种子 1，成对比较用）' if k == 'H' else k): v for k, v in sy.items()}}
        for n, r in sy.items():
            m, s = r['mean'], r['sd']
            L.append(f'| {n} | {'—' if (n.startswith('老师 ') and '拆并列' not in n) else r['n_seeds']} | {fmt(m["auroc"], s["auroc"])} | {fmt(m["f1_05"], s["f1_05"])} | {fmt(m["f1_pcut"], s["f1_pcut"])} | '
                     f'{fmt(m.get("f1_tuned"), s.get("f1_tuned"))} | {m["ratio_05"]:.2f} |')
        if c.get('w_eff'): L.append(f'\n公式用的有效老师权重 w_eff（各折）：{c["w_eff"]}')
        L += ['', '| 比较 | AUROC 差 [95%] | F1 按占比 差 [95%] |', '|---|---|---|']
        for n, d in c['diffs'].items():
            L.append(f'| {n} | {d["auroc"][0]:+.2f} [{d["auroc"][1]:+.2f}, {d["auroc"][2]:+.2f}] | {d["f1_pcut"][0]:+.2f} [{d["f1_pcut"][1]:+.2f}, {d["f1_pcut"][2]:+.2f}] |')
        L.append('')
    (HERE / '关键数字_统一口径.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L)); print(f'用时 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
