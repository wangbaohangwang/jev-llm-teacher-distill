"""自检：用共用模块复现已知数字（e67 MOSEI 全量宽松；e68/e69 老师与拆并列；e64 调阈值 / 按占比）。"""
import time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jev_scoring as J
V2 = J.V2; CJ = J.CJ; SEEDS = (2026101001, 2026101002, 2026101003)
t0 = time.time()
# e67：MOSEI 全量宽松，H 与 flash 学生（逐种子再平均）
F = J.load_folds([V2 / f'e20_mosei_20261029/payload/datasets/MOSEI/fold{k}/H' for k in range(3)], CJ, J.group_video, 'dev_selection')
H = J.student(lambda k, s: V2 / f'e20_mosei_20261029/stage6_retrieval_20261030/results/MOSEI/fold{k}/H/{s}/predict_oof', SEEDS, CJ,
              lambda k, s: V2 / f'e20_mosei_20261029/stage6_retrieval_20261030/results/MOSEI/fold{k}/H/{s}/dev_selection')
SF = J.student(lambda k, s: V2 / f'e31_mosei_flash_teacher_20261106/stage4_retrieval_20261107/results/wide/MOSEI/fold{k}/S/{s}/predict_oof', SEEDS, CJ)
print('e67 MOSEI 宽松 H（应 74.97 / 46.15）', {k: round(v, 2) for k, v in J.evaluate(F, H)['mean'].items()})
print('e67 MOSEI 宽松 flash 学生（应 75.30 / 46.90）', {k: round(v, 2) for k, v in J.evaluate(F, SF)['mean'].items()})
# e68/e69/e64：MOSEI 5%，种子 2026101001
S = 2026101001; E60 = V2 / 'e60_lowlabel_probe_20261117'; E62 = V2 / 'e62_lowlabel_teacher_20261117'
F5 = J.load_folds([E60 / f'payload/datasets/MOSEI/fold{k}/H_p05' for k in range(3)], CJ, J.group_video, 'dev_selection')
H5 = J.student(lambda k, s: E60 / f'results/MOSEI/fold{k}/H_p05/{s}/predict_oof', [S], CJ, lambda k, s: E60 / f'results/MOSEI/fold{k}/H_p05/{s}/dev_selection')
S5 = J.student(lambda k, s: E62 / f'results/flash_p05/MOSEI/fold{k}/S/{s}/predict_oof', [S], CJ, lambda k, s: E62 / f'results/flash_p05/MOSEI/fold{k}/S/{s}/dev_selection')
tF = J.payload_teacher([V2 / f'e31_mosei_flash_teacher_20261106/payload/datasets/wide/MOSEI/fold{k}/S' for k in range(3)], CJ)
print('e69 H 5%（应 AUROC 66.10；e64 调阈值 39.4、按占比 34.2）', {k: round(v, 2) for k, v in J.evaluate(F5, H5)['mean'].items()})
print('e69 flash 学生 5%（应 70.78；e64 调阈值 43.1、按占比 44.3）', {k: round(v, 2) for k, v in J.evaluate(F5, S5)['mean'].items()})
print('e68 flash 老师（应 68.13）', round(J.evaluate(F5, J.static(tF))['mean']['auroc'], 2))
print('e69 老师+H拆并列（应 70.15）', round(J.evaluate(F5, J.tiebreak_system(tF, H5))['mean']['auroc'], 2))
t1 = time.time(); d = J.paired_diff(F5, S5, J.tiebreak_system(tF, H5)); print('学生 − 老师拆并列', d, f'用时 {time.time() - t1:.0f}s')
print(f'总用时 {time.time() - t0:.0f}s')
