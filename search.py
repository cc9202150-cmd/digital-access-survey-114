"""Long, unattended model search for all 6 task variants (runs in the background).

  python search.py launch --hours 8 [--threads 2] [--runs search_runs]   # start everything
  python search.py status [--runs search_runs]                           # progress while running
  python search.py report [--runs search_runs]                           # rebuild report.md

Per variant (one worker process each, all 6 in parallel):
  1. SEARCH   Optuna TPE over 9 model families (round-robin time slices), scored on the SAME 5-fold
              CV as run.py (seed 0). Bad trials are pruned after each fold.
  2. SELECT   The top 3 trials of every family + the current best/<variant>.py (incumbent) are
              re-scored on a FRESH repeated CV (3 x 5 folds, seeds 101-103) that the search never saw.
              Rank-average / mean ensembles of the best families are scored on the same folds.
              Winner = simplest model within 1 standard error of the best, ties broken by the
              smallest train-valid gap.
  3. CONFIRM  Winner vs incumbent on yet another CV (2 x 5 folds, seeds 201-202). Only if the winner
              beats the incumbent by the task's min_gain is it a promotion candidate.
After all workers finish, candidates are promoted through `run.py cv` (normal KEEP rule + git commit).
The test set is never touched.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare  # noqa: E402

VARIANTS = [('T1', 'a'), ('T1', 'b'), ('T2', 'a'), ('T2', 'b'), ('T3', 'a'), ('T3', 'b')]
FAMILY_WEIGHT = {'lgbm': .18, 'xgb': .15, 'cat': .18, 'hgb': .10, 'rf': .08, 'et': .07,
                 'linear': .08, 'mlp': .11, 'knn': .05}
SEARCH_SEEDS, SELECT_SEEDS, CONFIRM_SEEDS = [0], [101, 102, 103], [201, 202]
TOP_PER_FAMILY = 3
ROUND_SECONDS = 45 * 60          # one round-robin pass over all families (shrunk for short runs)
PY = sys.executable


def stamp():
    return dt.datetime.now().strftime('%m-%d %H:%M:%S')


def log(key, msg):
    print(f'[{stamp()}] {key} {msg}', flush=True)


def write_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding='utf-8')
    os.replace(tmp, path)


def make_splits(kind, X, y, seeds, folds=5):
    from sklearn.model_selection import KFold, StratifiedKFold
    out = []
    for s in seeds:
        sp = (StratifiedKFold(folds, shuffle=True, random_state=s).split(X, y) if kind == 'clf'
              else KFold(folds, shuffle=True, random_state=s).split(X))
        out += list(sp)
    return out


class Variant:
    def __init__(self, task, variant):
        self.task, self.variant, self.key = task, variant, f'{task}_{variant}'
        t = prepare.TASKS[task]
        self.kind, self.metric, self.higher, self.min_gain = t['kind'], t['metric'], t['higher'], t['min_gain']
        self.X, self.y, self.w, *_ = prepare.load(task, variant)

    def better(self, a, b):
        """oriented difference: > 0 means a is better than b"""
        return (a - b) if self.higher else (b - a)

    def evaluate(self, fn, splits, trial=None, keep_preds=False, stop_at=None):
        """fn(Xtr, ytr, wtr, Xva) -> (pred_valid, pred_train)."""
        import optuna
        vals, trains, preds = [], [], []
        for i, (tr, va) in enumerate(splits):
            if stop_at is not None and time.time() > stop_at:   # hard time limit per fold
                raise optuna.TrialPruned() if trial is not None else TimeoutError('deadline')
            Xtr, Xva = self.X.iloc[tr].reset_index(drop=True), self.X.iloc[va].reset_index(drop=True)
            pv, pt = fn(Xtr, self.y[tr], self.w[tr], Xva)
            vals.append(prepare.score(self.task, self.y[va], prepare._check_pred(self.task, pv, len(va)),
                                      self.w[va])[self.metric])
            if pt is not None:
                trains.append(prepare.score(self.task, self.y[tr], np.asarray(pt, float), self.w[tr])[self.metric])
            if keep_preds:
                preds.append(np.asarray(pv, float))
            if trial is not None:
                trial.report(float(np.mean(vals)), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return self.summarise(vals, trains, preds)

    def summarise(self, vals, trains, preds=None):
        vals = np.asarray(vals, float)
        mean = float(vals.mean())
        out = {'mean': mean, 'std': float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
               'se': float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0,
               'folds': [float(v) for v in vals]}
        if trains:
            tm = float(np.mean(trains))
            out['train'] = tm
            out['gap'] = self.better(tm, mean)       # > 0: better on train than on valid = overfitting
        if preds:
            out['preds'] = preds
        return out


def config_fn(V, cfg):
    import models
    return lambda Xtr, ytr, wtr, Xva: models.fit_predict_config(cfg, V.task, Xtr, ytr, wtr, Xva, want_train=True)


def module_fn(V, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f'inc_{V.key}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return lambda Xtr, ytr, wtr, Xva: (mod.fit_predict(V.task, V.variant, Xtr, ytr, wtr, Xva),
                                       mod.fit_predict(V.task, V.variant, Xtr, ytr, wtr, Xtr))


def strip(r):
    return {k: v for k, v in r.items() if k != 'preds'}


# ---------------------------------------------------------------- worker
def worker(task, variant, deadline, runs):
    import optuna
    import models
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    V = Variant(task, variant)
    key = V.key
    state_path, result_path = runs / f'{key}.state.json', runs / f'{key}.result.json'
    state = {'key': key, 'phase': 'search', 'deadline': deadline, 'started': time.time()}
    write_json(state_path, state)

    start = time.time()
    total = deadline - start
    reserve = min(100 * 60, 0.2 * total)        # time kept for selection + confirmation
    search_end = deadline - reserve
    round_len = min(ROUND_SECONDS, max(60.0, (search_end - start) / 3))
    S0 = make_splits(V.kind, V.X, V.y, SEARCH_SEEDS)
    storage = f'sqlite:///{(runs / f"{key}.db").as_posix()}'
    studies = {}
    for i, fam in enumerate(FAMILY_WEIGHT):
        studies[fam] = optuna.create_study(
            study_name=fam, storage=storage, load_if_exists=True,
            direction='maximize' if V.higher else 'minimize',
            sampler=optuna.samplers.TPESampler(seed=1000 + i, multivariate=True, n_startup_trials=15),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))

    def objective_for(fam):
        def objective(trial):
            cfg = models.suggest(trial, fam, task)
            trial.set_user_attr('cfg', cfg)
            t0 = time.time()
            try:
                r = V.evaluate(config_fn(V, cfg), S0, trial=trial, stop_at=search_end + 30)
            except optuna.TrialPruned:
                log(key, f'{fam:6s} #{trial.number:<4d} pruned ({time.time() - t0:.0f}s)')
                raise
            for k in ('std', 'train', 'gap'):
                if k in r:
                    trial.set_user_attr(k, r[k])
            trial.set_user_attr('secs', time.time() - t0)
            log(key, f'{fam:6s} #{trial.number:<4d} {V.metric}={r["mean"]:.4f} gap={r.get("gap", 0):+.4f} '
                     f'({time.time() - t0:.0f}s)')
            return r['mean']
        return objective

    # 1. SEARCH: round-robin time slices so every family gets searched even if the run is cut short
    rnd = 0
    while time.time() < search_end - 20:
        rnd += 1
        for fam, wgt in FAMILY_WEIGHT.items():
            left = search_end - time.time()
            if left < 20:
                break
            state.update(phase='search', round=rnd, family=fam)
            write_json(state_path, state)
            studies[fam].optimize(objective_for(fam), timeout=min(wgt * round_len, left),
                                  catch=(Exception,), gc_after_trial=True)

    # 2. SELECT on fresh folds
    state.update(phase='select', family=None)
    write_json(state_path, state)
    SEL = make_splits(V.kind, V.X, V.y, SELECT_SEEDS)
    stop_select = deadline - min(20 * 60, 0.05 * total)
    cands = []
    inc_path = HERE / 'best' / f'{key}.py'
    if inc_path.exists():
        cands.append({'name': 'incumbent', 'family': 'incumbent', 'cfg': None, 'search': None, 'complexity': 2})
    for fam, st in studies.items():
        done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
        done.sort(key=lambda t: t.value, reverse=V.higher)
        for t in done[:TOP_PER_FAMILY]:
            cands.append({'name': f'{fam}#{t.number}', 'family': fam, 'cfg': t.user_attrs['cfg'],
                          'search': t.value, 'search_gap': t.user_attrs.get('gap'),
                          'complexity': models.complexity(t.user_attrs['cfg'])})
    singles = [c for c in cands if c['cfg'] is not None]
    singles.sort(key=lambda c: c['search'], reverse=V.higher)
    order = [c for c in cands if c['cfg'] is None] + singles
    evaluated = []
    for c in order:
        if time.time() > stop_select:
            log(key, 'selection stopped by deadline')
            break
        t0 = time.time()
        try:
            fn = module_fn(V, inc_path) if c['cfg'] is None else config_fn(V, c['cfg'])
            c['sel'] = V.evaluate(fn, SEL, keep_preds=True, stop_at=deadline - min(10 * 60, 0.02 * total))
        except Exception:
            c['error'] = traceback.format_exc(limit=3)
            log(key, f'select {c["name"]} failed')
            continue
        evaluated.append(c)
        log(key, f'select {c["name"]:12s} {V.metric}={c["sel"]["mean"]:.4f}±{c["sel"]["se"]:.4f} '
                 f'(search {c["search"]}) ({time.time() - t0:.0f}s)')
        write_json(result_path, {'key': key, 'phase': 'select', 'candidates': [
            {**{k: v for k, v in x.items() if k != 'sel'}, 'sel': strip(x['sel'])} for x in evaluated]})

    # ensembles of the best family representatives (scored on the same SELECT folds)
    best_per_fam = {}
    for c in evaluated:
        if c['cfg'] is None:
            continue
        b = best_per_fam.get(c['family'])
        if b is None or V.better(c['sel']['mean'], b['sel']['mean']) > 0:
            best_per_fam[c['family']] = c
    reps = sorted(best_per_fam.values(), key=lambda c: c['sel']['mean'], reverse=V.higher)
    for k in (2, 3, 5):
        if len(reps) < k:
            break
        members = reps[:k]
        vals = []
        for i, (tr, va) in enumerate(SEL):
            p = models._combine(V.kind, [m['sel']['preds'][i] for m in members])
            vals.append(prepare.score(V.task, V.y[va], p, V.w[va])[V.metric])
        sel = V.summarise(vals, [])
        sel['gap'] = float(np.mean([m['sel'].get('gap', 0) for m in members]))
        cfg = {'family': 'ensemble', 'members': [m['cfg'] for m in members]}
        evaluated.append({'name': 'ens(' + '+'.join(m['name'] for m in members) + ')', 'family': 'ensemble',
                          'cfg': cfg, 'search': None, 'complexity': models.complexity(cfg), 'sel': sel})
        log(key, f'select {evaluated[-1]["name"]} {V.metric}={sel["mean"]:.4f}±{sel["se"]:.4f}')

    result = {'key': key, 'metric': V.metric, 'higher': V.higher, 'min_gain': V.min_gain,
              'trials': {f: {s.name: sum(t.state == s for t in st.trials)
                             for s in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED,
                                       optuna.trial.TrialState.FAIL)} for f, st in studies.items()},
              'family_best_search': {f: (st.best_value if any(t.state == optuna.trial.TrialState.COMPLETE
                                                              for t in st.trials) else None)
                                     for f, st in studies.items()}}
    if not evaluated:
        result['error'] = 'nothing evaluated in selection'
        write_json(result_path, result)
        return

    # winner: simplest model within 1 SE of the best selection score, then smallest gap
    top = max(evaluated, key=lambda c: c['sel']['mean'] if V.higher else -c['sel']['mean'])
    ok = [c for c in evaluated if V.better(c['sel']['mean'], top['sel']['mean']) >= -top['sel']['se']]
    winner = min(ok, key=lambda c: (c['complexity'], c['sel'].get('gap', 0)))
    inc = next((c for c in evaluated if c['name'] == 'incumbent'), None)

    # 3. CONFIRM winner vs incumbent on unseen folds
    state.update(phase='confirm')
    write_json(state_path, state)
    confirm = {}
    if winner['cfg'] is not None and inc is not None:
        CON = make_splits(V.kind, V.X, V.y, CONFIRM_SEEDS)
        confirm['winner'] = strip(V.evaluate(config_fn(V, winner['cfg']), CON))
        confirm['incumbent'] = strip(V.evaluate(module_fn(V, inc_path), CON))
        confirm['gain'] = V.better(confirm['winner']['mean'], confirm['incumbent']['mean'])
        confirm['promote'] = confirm['gain'] >= V.min_gain
        log(key, f'confirm winner={confirm["winner"]["mean"]:.4f} incumbent={confirm["incumbent"]["mean"]:.4f} '
                 f'gain={confirm["gain"]:+.4f} promote={confirm["promote"]}')
    elif winner['cfg'] is not None:
        confirm['promote'] = True

    if confirm.get('promote'):
        (runs / 'winners').mkdir(exist_ok=True)
        write_trains_file(runs / 'winners' / f'{key}.py', V, winner, confirm)

    result.update(
        winner=winner['name'], top_by_selection=top['name'], confirm=confirm,
        candidates=[{**{k: v for k, v in c.items() if k not in ('sel',)}, 'sel': strip(c['sel'])} for c in evaluated])
    write_json(result_path, result)
    state.update(phase='done', finished=time.time())
    write_json(state_path, state)


def write_trains_file(path, V, winner, confirm):
    sel = winner['sel']
    txt = f'''"""{V.key} model, generated by search.py on {dt.datetime.now():%Y-%m-%d %H:%M}.

Winner: {winner['name']}
Selection CV (3x5 folds, unseen by the search): {V.metric} = {sel['mean']:.4f} +/- {sel['se']:.4f}
Confirmation CV vs previous best: gain = {confirm.get('gain', float('nan')):+.4f}
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import fit_predict_config  # noqa: E402

CONFIG = json.loads(r\'\'\'{json.dumps(winner['cfg'], indent=1)}\'\'\')


def fit_predict(task, variant, X_train, y_train, w_train, X_valid):
    return fit_predict_config(CONFIG, task, X_train, y_train, w_train, X_valid)
'''
    path.write_text(txt, encoding='utf-8')


# ---------------------------------------------------------------- launcher / promotion / report
def launch(hours, threads, runs, only, do_promote=True):
    runs.mkdir(exist_ok=True)
    (runs / 'logs').mkdir(exist_ok=True)
    if os.name == 'nt':   # keep Windows from idle-sleeping while this process lives (ES_CONTINUOUS|ES_SYSTEM_REQUIRED)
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
        promote(runs)
    report(runs)
    log('launcher', 'all done')


def promote(runs):
    git = ['git', '-c', 'user.name=autoresearch', '-c', 'user.email=autoresearch@localhost']
    for t, v in VARIANTS:
        key = f'{t}_{v}'
        res_p, win = runs / f'{key}.result.json', runs / 'winners' / f'{key}.py'
        if not (res_p.exists() and win.exists()):
            continue
        res = json.loads(res_p.read_text(encoding='utf-8'))
        if res.get('promoted') is not None:
            continue
        shutil.copy(win, HERE / 'trains' / f'{key}.py')
        g = res.get('confirm', {}).get('gain')
        desc = f"search winner {res['winner']} (confirm gain {g:+.4f})" if g is not None else \
               f"search winner {res['winner']}"
        out = subprocess.run([PY, 'run.py', 'cv', t, v, '--desc', desc], cwd=HERE, capture_output=True,
                             text=True, encoding='utf-8').stdout.strip().splitlines()
        line = out[-1] if out else 'CRASH'
        log('promote', line)
        kept = ': KEEP ' in line
        if kept:
            subprocess.run(git + ['add', '-A'], cwd=HERE, capture_output=True)
            subprocess.run(git + ['commit', '-qm', f'{key}: {desc}'], cwd=HERE, capture_output=True)
        else:
            best = HERE / 'best' / f'{key}.py'
            if best.exists():
                shutil.copy(best, HERE / 'trains' / f'{key}.py')
        res['promoted'], res['run_py'] = kept, line
        write_json(res_p, res)


def baseline_scores():
    out = {}
    p = HERE / 'results.tsv'
    if p.exists():
        for line in p.read_text(encoding='utf-8').splitlines()[1:]:
            f = line.split('\t')
            if f[1] not in out:
                out[f[1]] = float(f[4])
    return out


def report(runs):
    base = baseline_scores()
    L = [f'# Search report ({stamp()})', '',
         'Scores: search = 5-fold CV seed 0 (what Optuna optimised, optimistic); '
         'selection = 3x5-fold CV on unseen splits (honest); confirm = 2x5-fold, winner vs previous best.', '',
         '| variant | metric | baseline | previous best (sel) | winner | winner search | winner sel ± se | '
         'optimism | train-valid gap | confirm gain | promoted |', '|' + '---|' * 11]
    fam_lines = []
    for t, v in VARIANTS:
        key = f'{t}_{v}'
        p = runs / f'{key}.result.json'
        if not p.exists():
            L.append(f'| {key} | | | | (no result) | | | | | | |')
            continue
        r = json.loads(p.read_text(encoding='utf-8'))
        if 'winner' not in r:
            L.append(f'| {key} | | | | ({r.get("error", r.get("phase", "?"))}) | | | | | | |')
            continue
        c = {x['name']: x for x in r['candidates']}
        w, inc = c[r['winner']], c.get('incumbent')
        sgn = 1 if r['higher'] else -1
        opt = (sgn * (w['search'] - w['sel']['mean'])) if w.get('search') is not None else None
        cf = r.get('confirm', {})
        L.append('| ' + ' | '.join([
            key, r['metric'], f"{base.get(key, float('nan')):.4f}",
            f"{inc['sel']['mean']:.4f}" if inc else '-', r['winner'],
            f"{w['search']:.4f}" if w.get('search') is not None else '-',
            f"{w['sel']['mean']:.4f} ± {w['sel']['se']:.4f}",
            f'{opt:+.4f}' if opt is not None else '-', f"{w['sel'].get('gap', float('nan')):+.4f}",
            f"{cf['gain']:+.4f}" if 'gain' in cf else '-', str(r.get('promoted', '-'))]) + ' |')
        fam_lines += [f'### {key}', '', '| family | trials (ok/pruned/fail) | best search | best selection ± se |',
                      '|---|---|---|---|']
        for fam, cnt in r['trials'].items():
            sel = [x for x in r['candidates'] if x['family'] == fam]
            bs = max(sel, key=lambda x: sgn * x['sel']['mean']) if sel else None
            fb = r['family_best_search'].get(fam)
            fam_lines.append(f"| {fam} | {cnt.get('COMPLETE', 0)}/{cnt.get('PRUNED', 0)}/{cnt.get('FAIL', 0)} | "
                             f"{fb:.4f} | " if fb is not None else f"| {fam} | 0/0/0 | - | ")
            fam_lines[-1] += f"{bs['sel']['mean']:.4f} ± {bs['sel']['se']:.4f} |" if bs else '- |'
        for x in r['candidates']:
            if x['family'] == 'ensemble':
                fam_lines.append(f"| {x['name']} | | | {x['sel']['mean']:.4f} ± {x['sel']['se']:.4f} |")
        fam_lines.append('')
    L += ['', '## Per family', ''] + fam_lines
    (runs / 'report.md').write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L))


def status(runs):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rj = runs / 'run.json'
    if rj.exists():
        r = json.loads(rj.read_text(encoding='utf-8'))
        print(f"started {r['started']}, deadline {r['deadline_str']} "
              f"({(r['deadline'] - time.time()) / 3600:.1f} h left)")
    for t, v in VARIANTS:
        key = f'{t}_{v}'
        sp = runs / f'{key}.state.json'
        st = json.loads(sp.read_text(encoding='utf-8')) if sp.exists() else {}
        line = f"{key}: {st.get('phase', '-')}"
        if st.get('phase') == 'search':
            line += f" round {st.get('round')} ({st.get('family')})"
        db = runs / f'{key}.db'
        if db.exists():
            parts = []
            higher = prepare.TASKS[t]['higher']
            for s in optuna.get_all_study_summaries(f'sqlite:///{db.as_posix()}'):
                bv = s.best_trial.value if s.best_trial else None
                parts.append(f"{s.study_name} {s.n_trials}" + (f" best {bv:.4f}" if bv is not None else ''))
            line += '\n    ' + ', '.join(parts)
        print(line)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['launch', 'worker', 'status', 'report', 'promote'])
    ap.add_argument('task', nargs='?')
    ap.add_argument('variant', nargs='?')
    ap.add_argument('--hours', type=float, default=8)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--deadline', type=float)
    ap.add_argument('--runs', default=str(HERE / 'search_runs'))
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--no-promote', action='store_true')
    a = ap.parse_args()
    runs = Path(a.runs)
    if a.cmd == 'launch':
        launch(a.hours, a.threads, runs, a.only, not a.no_promote)
    elif a.cmd == 'worker':
        os.environ.setdefault('AR_THREADS', str(a.threads))
        worker(a.task, a.variant, a.deadline, runs)
    elif a.cmd == 'status':
        status(runs)
    elif a.cmd == 'promote':
        promote(runs)
    else:
        report(runs)
