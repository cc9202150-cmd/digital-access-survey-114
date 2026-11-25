"""Genetic-algorithm feature-group selection for all 6 task variants (runs in the background).

  python ga_select.py launch --hours 3 [--threads 2] [--runs ga_runs]   # start everything
  python ga_select.py status [--runs ga_runs]                           # progress while running
  python ga_select.py report [--runs ga_runs]                           # rebuild report.md + pareto.png

Individual = one 0/1 gene per feature GROUP (the same groups as importance.py: age, age_group, v4
... are switched on/off together). Fitness has two objectives, handled by NSGA-II (Optuna's
NSGAIISampler: tournament selection on Pareto rank + crowding distance, uniform crossover,
per-gene mutation, elitist survival):
    1. CV score of a FIXED fast model (best lgbm/hgb/xgb/linear config found by search.py)
    2. number of groups used (fewer is better)
Seeds of the first generation: all groups, and the top 3/5/8 groups by permutation importance.

Overfitting control (same idea as search.py):
  1. SEARCH   GA fitness = 5-fold CV seed 0 (the run.py splits).
  2. SELECT   Every Pareto-front subset + the full set is re-scored on 3 x 5 folds (seeds 101-103).
              "best"  = highest selection score
              "lean"  = fewest groups whose score is within 1 SE of "best"
  3. CONFIRM  The CURRENT best/<variant>.py model is refitted on the full set, "best" and "lean"
              subsets on 2 x 5 folds (seeds 201-202). Only "best" can be promoted, and only if it
              beats the full set by min_gain; it then still has to pass run.py's KEEP rule.
The test set is never touched.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import importance  # noqa: E402
import prepare  # noqa: E402
import search  # noqa: E402
from search import (CONFIRM_SEEDS, PY, SEARCH_SEEDS, SELECT_SEEDS, VARIANTS, Variant, config_fn,  # noqa: E402
                    log, make_splits, module_fn, stamp, strip, write_json)

POP = 40
FAST_ORDER = ['hgb', 'xgb', 'linear', 'lgbm']
FAST = set(FAST_ORDER)


def evaluator_cfg(key):
    """A fast single model from the earlier search run: among the lgbm/hgb/xgb/linear candidates within
    1 SE of the best of them (selection score), take the fastest family (hgb > xgb > linear > lgbm)."""
    r = json.loads((HERE / 'search_runs' / f'{key}.result.json').read_text(encoding='utf-8'))
    c = [x for x in r['candidates'] if x.get('family') in FAST and x.get('cfg')]
    sgn = 1 if r['higher'] else -1
    top = max(c, key=lambda x: sgn * x['sel']['mean'])
    ok = [x for x in c if sgn * (x['sel']['mean'] - top['sel']['mean']) >= -top['sel']['se']]
    ok.sort(key=lambda x: (FAST_ORDER.index(x['family']), -sgn * x['sel']['mean']))
    return ok[0]['name'], ok[0]['cfg']


def importance_seeds(key, names):
    p = HERE / 'importance' / 'summary.json'
    if not p.exists():
        return []
    order = [g['group'] for g in json.loads(p.read_text(encoding='utf-8')).get(key, {}).get('groups', [])]
    order = [g for g in order if g in names]
    return [set(order[:k]) for k in (3, 5, 8) if k < len(names)]


def subset_fn(V, cfg, cols):
    base = config_fn(V, cfg)
    return lambda Xtr, ytr, wtr, Xva: base(Xtr[cols], ytr, wtr, Xva[cols])


def module_subset_fn(V, path, cols):
    base = module_fn(V, path)
    return lambda Xtr, ytr, wtr, Xva: base(Xtr[cols], ytr, wtr, Xva[cols])


# ---------------------------------------------------------------- worker
def worker(task, variant, deadline, runs):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    V = Variant(task, variant)
    key = V.key
    G = importance.groups_for(V.X.columns)
    names = [g for g, _ in G]
    gcols = dict(G)
    ev_name, ev_cfg = evaluator_cfg(key)
    state_path, result_path = runs / f'{key}.state.json', runs / f'{key}.result.json'
    reserve = min(50 * 60, 0.3 * (deadline - time.time()))
    search_end = deadline - reserve
    state = {'key': key, 'phase': 'search', 'evaluator': ev_name, 'n_groups': len(G), 'started': time.time(),
             'search_end': search_end, 'deadline': deadline}
    write_json(state_path, state)
    log(key, f'{len(G)} groups, evaluator {ev_name}, search until {dt.datetime.fromtimestamp(search_end):%H:%M}')

    SEA = make_splits(V.kind, V.X, V.y, SEARCH_SEEDS)
    sampler = optuna.samplers.NSGAIISampler(population_size=POP, seed=0)
    study = optuna.create_study(study_name=key, storage=f'sqlite:///{runs / (key + ".db")}', load_if_exists=True,
                                directions=['maximize' if V.higher else 'minimize', 'minimize'], sampler=sampler)
    pk = [f'g{i:02d}' for i in range(len(G))]
    cache = {}
    for t in study.trials:
        if t.state == optuna.trial.TrialState.COMPLETE:
            cache[tuple(t.params[p] for p in pk)] = tuple(t.values)
    if not study.trials:
        study.enqueue_trial({p: 1 for p in pk})
        for s in importance_seeds(key, names):
            study.enqueue_trial({p: int(n in s) for p, n in zip(pk, names)})
    worst = 0.0 if V.higher else 10.0

    def objective(trial):
        mask = tuple(trial.suggest_categorical(p, [0, 1]) for p in pk)
        k = sum(mask)
        trial.set_user_attr('groups', [n for n, m in zip(names, mask) if m])
        if mask in cache:
            trial.set_user_attr('cached', True)
            return cache[mask]
        if k == 0:
            return worst, 0
        cols = [c for n, m in zip(names, mask) if m for c in gcols[n]]
        try:
            r = V.evaluate(subset_fn(V, ev_cfg, cols), SEA, stop_at=search_end + 30)
        except TimeoutError:
            raise optuna.TrialPruned()
        except ValueError as e:     # e.g. only 居住地: the model's own preprocessing drops every column
            log(key, f'subset {trial.user_attrs["groups"]} unusable ({e}); scored as worst')
            cache[mask] = (worst, k)
            return worst, k
        trial.set_user_attr('gap', r.get('gap'))
        cache[mask] = (r['mean'], k)
        return r['mean'], k

    def cb(study, trial):
        n = len(study.trials)
        if n % 20 == 0:
            front = sorted({(t.values[1], t.values[0]) for t in study.best_trials})
            state.update(trials=n, generation=n // POP, unique=len(cache),
                         front=[[int(a), round(b, 4)] for a, b in front])
            write_json(state_path, state)
            log(key, f'trial {n} gen {n // POP} unique {len(cache)} front ' +
                ' '.join(f'{int(a)}:{b:.4f}' for a, b in front))

    if time.time() < search_end:
        study.optimize(objective, timeout=max(1, search_end - time.time()), callbacks=[cb], gc_after_trial=False)

    # ---- select: Pareto front + full set on unseen splits
    state.update(phase='select', trials=len(study.trials), unique=len(cache))
    write_json(state_path, state)
    SEL = make_splits(V.kind, V.X, V.y, SELECT_SEEDS)
    cand = {}
    for t in study.best_trials:
        if t.values[1] > 0:
            cand[tuple(sorted(t.user_attrs['groups']))] = {'search': t.values[0], 'trial': t.number}
    full = tuple(sorted(names))
    full_search = cache.get(tuple([1] * len(pk)), (None,))[0]
    cand.setdefault(full, {'search': full_search, 'trial': None})
    evaluated = []
    stop_sel = search_end + 0.5 * reserve          # the other half is for the (slower) confirmation
    # full set first, then the Pareto subsets from small to large
    for gs, info in sorted(cand.items(), key=lambda kv: (kv[0] != full, len(kv[0]))):
        cols = [c for g in gs for c in gcols[g]]
        try:
            r = V.evaluate(subset_fn(V, ev_cfg, cols), SEL, stop_at=stop_sel)
        except TimeoutError:
            log(key, 'selection stopped at deadline')
            break
        evaluated.append({'groups': list(gs), 'n_groups': len(gs), 'n_cols': len(cols), **info, 'sel': strip(r)})
        log(key, f'select {len(gs):2d} groups: {r["mean"]:.4f} +/- {r["se"]:.4f}')
    sgn = 1 if V.higher else -1
    best = max(evaluated, key=lambda e: sgn * e['sel']['mean'])
    ok = [e for e in evaluated if V.better(e['sel']['mean'], best['sel']['mean']) >= -best['sel']['se']]
    lean = min(ok, key=lambda e: (e['n_groups'], -sgn * e['sel']['mean']))

    # ---- confirm with the current best/<variant>.py model
    state.update(phase='confirm')
    write_json(state_path, state)
    CON = make_splits(V.kind, V.X, V.y, CONFIRM_SEEDS)
    inc = HERE / 'best' / f'{key}.py'
    confirm = {}
    for name, gs in (('full', full), ('best', tuple(best['groups'])), ('lean', tuple(lean['groups']))):
        if name != 'full' and gs == full:
            confirm[name] = confirm['full']
            continue
        if name == 'lean' and gs == tuple(best['groups']):
            confirm[name] = confirm['best']
            continue
        cols = [c for g in gs for c in gcols[g]]
        try:
            confirm[name] = strip(V.evaluate(module_subset_fn(V, inc, cols), CON, stop_at=deadline + 30 * 60))
        except TimeoutError:
            log(key, f'confirm {name} timed out')
            break
        log(key, f'confirm {name} ({len(gs)} groups): {confirm[name]["mean"]:.4f}')
    for name in ('best', 'lean'):
        if name in confirm and 'full' in confirm:
            confirm[f'{name}_gain'] = V.better(confirm[name]['mean'], confirm['full']['mean'])
    confirm['gain'] = confirm.get('best_gain')          # read by search.promote()
    promote = (tuple(best['groups']) != full and confirm.get('best_gain', -1) >= V.min_gain)
    if promote:
        (runs / 'winners').mkdir(exist_ok=True)
        write_trains_file(runs / 'winners' / f'{key}.py', inc, [c for g in best['groups'] for c in gcols[g]],
                          best, confirm)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    write_json(result_path, {
        'key': key, 'winner': f'GA subset ({best["n_groups"]} groups)', 'metric': V.metric, 'higher': V.higher, 'min_gain': V.min_gain, 'evaluator': ev_name,
        'groups_all': names, 'trials': len(study.trials), 'unique': len(cache),
        'best': best, 'lean': lean, 'candidates': evaluated, 'confirm': confirm, 'promote': promote,
        'cloud': [[int(t.values[1]), float(t.values[0])] for t in complete if t.values[1] > 0],
        'gene_freq_last_gens': gene_freq(complete[-2 * POP:], names)})
    state.update(phase='done', finished=time.time())
    write_json(state_path, state)
    log(key, f'done: best {best["n_groups"]} groups, lean {lean["n_groups"]} groups, promote={promote}')


def gene_freq(trials, names):
    """How often each group is switched on in the last two generations (what the population converged to)."""
    if not trials:
        return {}
    return {n: float(np.mean([n in t.user_attrs.get('groups', []) for t in trials])) for n in names}


def write_trains_file(path, inc, cols, best, confirm):
    src = inc.read_text(encoding='utf-8')
    path.write_text(src.rstrip() + f'''


# ---- GA feature-group selection (ga_select.py, {dt.datetime.now():%Y-%m-%d %H:%M}) ----
# groups: {', '.join(best['groups'])}
# confirmation gain vs all features: {confirm['best_gain']:+.4f}
GA_COLUMNS = {json.dumps(cols, ensure_ascii=False)}
_fit_predict_all_features = fit_predict


def fit_predict(task, variant, X_train, y_train, w_train, X_valid):
    return _fit_predict_all_features(task, variant, X_train[GA_COLUMNS], y_train, w_train, X_valid[GA_COLUMNS])
''', encoding='utf-8')


# ---------------------------------------------------------------- launcher / report
def launch(hours, threads, runs, only, do_promote=True):
    runs.mkdir(exist_ok=True)
    (runs / 'logs').mkdir(exist_ok=True)
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    deadline = time.time() + hours * 3600
    write_json(runs / 'run.json', {'started': stamp(), 'hours': hours, 'threads': threads, 'deadline': deadline,
                                   'deadline_str': dt.datetime.fromtimestamp(deadline).strftime('%Y-%m-%d %H:%M'),
                                   'launcher_pid': os.getpid()})
    env = dict(os.environ, AR_THREADS=str(threads), OMP_NUM_THREADS=str(threads), PYTHONIOENCODING='utf-8')
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    procs = []
    for t, v in VARIANTS:
        if only and f'{t}_{v}' not in only:
            continue
        f = open(runs / 'logs' / f'{t}_{v}.log', 'a', encoding='utf-8')
        procs.append((f'{t}_{v}', subprocess.Popen(
            [PY, str(Path(__file__)), 'worker', t, v, '--deadline', str(deadline), '--runs', str(runs)],
            stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(HERE), creationflags=flags)))
    log('launcher', f'started {len(procs)} workers, deadline {dt.datetime.fromtimestamp(deadline):%H:%M}')
    for k, p in procs:
        p.wait()
        log('launcher', f'{k} exited with {p.returncode}')
    if do_promote:
        search.promote(runs)        # same mechanism: run.py cv KEEP rule + git commit, else restore
    report(runs)
    log('launcher', 'all done')


def report(runs):
    R = {}
    for t, v in VARIANTS:
        p = runs / f'{t}_{v}.result.json'
        if p.exists():
            R[f'{t}_{v}'] = json.loads(p.read_text(encoding='utf-8'))
    L = [f'# GA feature-group selection report ({stamp()})', '',
         'NSGA-II over feature groups (objectives: CV score of a fixed fast model, number of groups). '
         'selection = 3x5-fold CV on unseen splits; confirm = 2x5-fold with the current best/ model, '
         'subset vs all features (gain > 0 = subset better).', '']
    for key, r in R.items():
        c = r['confirm']
        L += [f'## {key} ({r["metric"]}, evaluator {r["evaluator"]})', '',
              f'- trials {r["trials"]} (unique subsets {r["unique"]}), {len(r["groups_all"])} groups',
              f'- **best** ({r["best"]["n_groups"]} groups): selection {r["best"]["sel"]["mean"]:.4f} '
              f'+/- {r["best"]["sel"]["se"]:.4f}; confirm gain {c.get("best_gain", float("nan")):+.4f}',
              f'- **lean** ({r["lean"]["n_groups"]} groups): selection {r["lean"]["sel"]["mean"]:.4f}; '
              f'confirm gain {c.get("lean_gain", float("nan")):+.4f}',
              f'  - groups: {", ".join(r["lean"]["groups"])}',
              f'- promotion candidate: {r["promote"]}' + (f'; run.py: {r["run_py"]}' if r.get('run_py') else ''),
              '', '| groups | cols | search | selection | SE |', '|---:|---:|---:|---:|---:|']
        for e in sorted(r['candidates'], key=lambda x: x['n_groups']):
            s = e['search']
            L.append(f'| {e["n_groups"]} | {e["n_cols"]} | {"-" if s is None else f"{s:.4f}"} | '
                     f'{e["sel"]["mean"]:.4f} | {e["sel"]["se"]:.4f} |')
        L.append('')
    (runs / 'report.md').write_text('\n'.join(L), encoding='utf-8')
    try:
        plot(R, runs / 'pareto.png')
    except Exception:
        traceback.print_exc()
    print(runs / 'report.md')


def plot(R, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['Microsoft JhengHei', 'Microsoft YaHei', 'sans-serif'],
                         'axes.unicode_minus': False})
    CLOUD, LINE, INK, MUTED, GRID, SURF = '#b9b8b3', '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), facecolor=SURF)
    for ax, (key, r) in zip(axes.ravel(), R.items()):
        ax.set_facecolor(SURF)
        cl = np.array(r['cloud'])
        if len(cl):
            ax.scatter(cl[:, 0], cl[:, 1], s=8, color=CLOUD, alpha=.5, lw=0, label='GA 試過的子集（搜尋分數）')
        e = sorted(r['candidates'], key=lambda x: x['n_groups'])
        ax.errorbar([x['n_groups'] for x in e], [x['sel']['mean'] for x in e], yerr=[x['sel']['se'] for x in e],
                    color=LINE, lw=2, marker='o', ms=5, capsize=0, label='Pareto 前緣（挑選分數 ± SE）')
        for tag in ('best', 'lean'):
            b = r[tag]
            ax.annotate(tag, (b['n_groups'], b['sel']['mean']), textcoords='offset points', xytext=(6, -12),
                        fontsize=9, color=INK)
        if len(cl):   # zoom to the useful range
            ys = [x['sel']['mean'] for x in e]
            lo, hi = min(ys), max(ys)
            pad = (hi - lo) * .6 + 1e-3
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f'{key}', loc='left', fontsize=11.5, color=INK, fontweight='bold')
        ax.set_xlabel('使用的特徵組數', fontsize=9, color=MUTED)
        ax.set_ylabel(r['metric'].upper().replace('_', '-') + ('（越高越好）' if r['higher'] else '（越低越好）'),
                      fontsize=9, color=MUTED)
        ax.grid(color=GRID, lw=.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc='lower right' if r['higher'] else 'upper right')
    fig.suptitle('GA（NSGA-II）特徵組選擇：特徵組數 vs 交叉驗證分數', fontsize=13, color=INK, x=.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(out, dpi=150, facecolor=SURF)


def status(runs):
    rj = runs / 'run.json'
    if rj.exists():
        r = json.loads(rj.read_text(encoding='utf-8'))
        print(f"started {r['started']}, deadline {r['deadline_str']}")
    for t, v in VARIANTS:
        p = runs / f'{t}_{v}.state.json'
        if not p.exists():
            print(f'{t}_{v}: not started')
            continue
        s = json.loads(p.read_text(encoding='utf-8'))
        front = ' '.join(f'{a}:{b}' for a, b in s.get('front', []))
        print(f"{t}_{v}: {s['phase']:7s} trials {s.get('trials', 0):5d} gen {s.get('generation', 0):3d} "
              f"unique {s.get('unique', 0):5d} | front {front}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['launch', 'worker', 'status', 'report', 'promote'])
    ap.add_argument('task', nargs='?')
    ap.add_argument('variant', nargs='?')
    ap.add_argument('--hours', type=float, default=3)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--deadline', type=float)
    ap.add_argument('--runs', default='ga_runs')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--no-promote', action='store_true')
    a = ap.parse_args()
    runs = (HERE / a.runs).resolve()
    if a.cmd == 'launch':
        launch(a.hours, a.threads, runs, a.only, not a.no_promote)
    elif a.cmd == 'worker':
        try:
            worker(a.task, a.variant, a.deadline, runs)
        except Exception:
            traceback.print_exc()
            raise
    elif a.cmd == 'status':
        status(runs)
    elif a.cmd == 'report':
        report(runs)
    elif a.cmd == 'promote':
        search.promote(runs)
