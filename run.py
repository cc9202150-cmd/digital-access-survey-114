"""Experiment runner (FIXED, do not edit).

  python run.py cv T1 a --desc "what changed"     # 5-fold CV of trains/T1_a.py, logged
  python run.py final T1 a                       # one-shot test-set score of best/T1_a.py
  python run.py status                           # best CV score per variant

Each CV run executes in a subprocess with a hard time limit. If the primary metric beats the
current best by at least the task's min_gain, trains/<T>_<v>.py is copied to best/ and the run is
marked KEEP; otherwise it is marked DISCARD and the agent must restore trains/ from best/.
"""
import argparse
import datetime as dt
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINS, BEST = HERE / 'trains', HERE / 'best'
RESULTS, FINAL = HERE / 'results.tsv', HERE / 'final_results.tsv'
BEST_JSON = BEST / 'best.json'
TIME_LIMIT = 180
sys.path.insert(0, str(HERE))
import prepare  # noqa: E402


def _load_fit_predict(path):
    spec = importlib.util.spec_from_file_location('train_mod', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fit_predict


def _best():
    return json.loads(BEST_JSON.read_text(encoding='utf-8')) if BEST_JSON.exists() else {}


def _append(path, header, row):
    new = not path.exists()
    with path.open('a', encoding='utf-8') as f:
        if new:
            f.write('\t'.join(header) + '\n')
        f.write('\t'.join(str(x) for x in row) + '\n')


def worker(task, variant, path):
    res = prepare.cross_validate(task, variant, _load_fit_predict(path))
    print('RESULT ' + json.dumps(res))


def cmd_cv(task, variant, desc):
    key = f'{task}_{variant}'
    src = TRAINS / f'{key}.py'
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, __file__, '_worker', task, variant, str(src)],
                           capture_output=True, text=True, timeout=TIME_LIMIT, encoding='utf-8')
        line = [l for l in p.stdout.splitlines() if l.startswith('RESULT ')]
        if p.returncode != 0 or not line:
            status, res = 'CRASH', {}
            print(p.stderr[-3000:])
        else:
            res, status = json.loads(line[-1][7:]), None
    except subprocess.TimeoutExpired:
        status, res = 'TIMEOUT', {}
    secs = round(time.time() - t0, 1)

    t = prepare.TASKS[task]
    metric, best = t['metric'], _best()
    prev = best.get(key, {}).get(metric)
    if status is None:
        val = res[metric]
        if prev is None:
            improved = True
        else:
            gain = (val - prev) if t['higher'] else (prev - val)
            improved = gain >= t['min_gain']
        status = 'KEEP' if improved else 'DISCARD'
        if improved:
            BEST.mkdir(exist_ok=True)
            shutil.copy(src, BEST / f'{key}.py')
            best[key] = {**res, 'desc': desc, 'at': dt.datetime.now().isoformat(timespec='seconds')}
            BEST_JSON.write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding='utf-8')
    n = sum(1 for l in RESULTS.read_text(encoding='utf-8').splitlines()[1:] if l.split('\t')[1] == key) \
        if RESULTS.exists() else 0
    _append(RESULTS, ['time', 'variant', 'exp', 'status', 'primary', 'pr_auc|mae', 'roc_auc|rmse',
                      'f1|r2', 'cv_std', 'secs', 'desc'],
            [dt.datetime.now().isoformat(timespec='seconds'), key, n + 1, status,
             f"{res.get(metric, float('nan')):.4f}",
             f"{res.get('pr_auc', res.get('mae', float('nan'))):.4f}",
             f"{res.get('roc_auc', res.get('rmse', float('nan'))):.4f}",
             f"{res.get('f1@0.5', res.get('r2', float('nan'))):.4f}",
             f"{res.get('std', float('nan')):.4f}", secs, desc.replace('\t', ' ')])
    shown = f"{res[metric]:.4f}" if metric in res else '-'
    print(f'{key} exp {n + 1}: {status}  {metric}={shown}  best_before={prev}  ({secs}s)')


def cmd_final(task, variant):
    key = f'{task}_{variant}'
    res = prepare.final_test(task, variant, _load_fit_predict(BEST / f'{key}.py'))
    _append(FINAL, ['time', 'variant', 'scores'], [dt.datetime.now().isoformat(timespec='seconds'), key, json.dumps(res)])
    print(key, json.dumps(res))


def cmd_status():
    best = _best()
    for task, t in prepare.TASKS.items():
        for v in t['variants']:
            b = best.get(f'{task}_{v}')
            print(f"{task}_{v}  {t['metric']}={b[t['metric']]:.4f}  ({b['desc']})" if b else f'{task}_{v}  -')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '_worker':
        worker(*sys.argv[2:5])
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['cv', 'final', 'status'])
    ap.add_argument('task', nargs='?')
    ap.add_argument('variant', nargs='?')
    ap.add_argument('--desc', default='')
    a = ap.parse_args()
    if a.cmd == 'cv':
        cmd_cv(a.task, a.variant, a.desc)
    elif a.cmd == 'final':
        cmd_final(a.task, a.variant)
    else:
        cmd_status()
