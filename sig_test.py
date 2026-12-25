"""Is the final model significantly better than the baseline? Paired repeated CV, training split only.

  python sig_test.py run [T1_a ...]   # baseline (best/ at commit 03901fc) vs current best/, 5x5 folds, seeds 301-305
  python sig_test.py report           # Nadeau-Bengio corrected paired t-test per variant

Seeds 301-305 were never used by the manual loop (seed 0), the search (0, 101-103, 201-202) or the GA,
so the comparison is not biased by model selection. The test set is never touched.
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, StratifiedKFold

AR = Path(__file__).resolve().parent
sys.path.insert(0, str(AR))
import prepare  # noqa: E402

OUT = AR / 'sig_runs'
SEEDS = [301, 302, 303, 304, 305]
VARIANTS = ['T1_a', 'T1_b', 'T2_a', 'T2_b', 'T3_a', 'T3_b']
BASELINE_COMMIT = '03901fc'


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fit_predict


def run(variants):
    OUT.mkdir(exist_ok=True)
    base_dir = Path(tempfile.mkdtemp())
    for v in variants:
        src = subprocess.run(['git', 'show', f'{BASELINE_COMMIT}:best/{v}.py'], cwd=AR, capture_output=True, check=True)
        (base_dir / f'{v}.py').write_bytes(src.stdout)
        task, var = v.split('_')
        X, y, w, *_ = prepare.load(task, var)              # 80% training split only
        kind, metric = prepare.TASKS[task]['kind'], prepare.TASKS[task]['metric']
        f_base, f_best = _load(base_dir / f'{v}.py', 'base_' + v), _load(AR / 'best' / f'{v}.py', 'best_' + v)
        rows = []
        for s in SEEDS:
            split = (StratifiedKFold(5, shuffle=True, random_state=s).split(X, y) if kind == 'clf'
                     else KFold(5, shuffle=True, random_state=s).split(X))
            for k, (tr, va) in enumerate(split):
                Xtr, Xva = X.iloc[tr].reset_index(drop=True), X.iloc[va].reset_index(drop=True)
                r = {'variant': v, 'seed': s, 'fold': k, 'n_tr': len(tr), 'n_va': len(va)}
                for tag, f in (('base', f_base), ('best', f_best)):
                    pred = np.asarray(f(task, var, Xtr, y[tr], w[tr], Xva), float).ravel()
                    r[tag] = prepare.score(task, y[va], pred, w[va])[metric]
                rows.append(r)
                print(v, s, k, round(r['base'], 4), round(r['best'], 4), flush=True)
        pd.DataFrame(rows).to_csv(OUT / f'sig_{v}.csv', index=False)


def report():
    rows = []
    for v in VARIANTS:
        f = OUT / f'sig_{v}.csv'
        if not f.exists():
            continue
        d = pd.read_csv(f)
        diff = (d.base - d.best) if v.startswith('T3') else (d.best - d.base)   # > 0 = best model better
        J, ratio = len(diff), (d.n_va / d.n_tr).mean()
        se = np.sqrt((1 / J + ratio) * diff.var(ddof=1))                      # Nadeau-Bengio correction
        t = diff.mean() / se if se > 0 else np.nan
        half = stats.t.ppf(.975, J - 1) * se
        rows.append(dict(variant=v, base=d.base.mean(), best=d.best.mean(), gain=diff.mean(),
                         ci_lo=diff.mean() - half, ci_hi=diff.mean() + half, t=t,
                         p=2 * stats.t.sf(abs(t), J - 1) if se > 0 else np.nan, wins=f'{(diff > 0).sum()}/{J}'))
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1:2] == ['run']:
        run(sys.argv[2:] or VARIANTS)
    else:
        report()
