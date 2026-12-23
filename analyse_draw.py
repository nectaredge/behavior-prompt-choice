"""usage: analyse_draw.py OUT_DIR (or a .csv.gz of scores). The analysis that was fixed before the run (22 December 2026): pick a demonstration on half of the
start scenes, score it on the other half, average over 500 splits; 95% intervals from resampling the drawings.
On the output of rescore.py it adds `all5`, the mean error against all five drawings of the task (the same target for every
demonstration), and `others`, the same without the demonstration's own drawing. These two were added after the first results. They are
the fairer measure: `own` moves the target with the demonstration, so an easy drawing looks like a good demonstration.
demos.json: board angle (degrees), length and mean Chamfer distance to the other four drawings of each demonstration."""
import json, os, sys
import numpy as np
from scores import read
R = read(sys.argv[1])
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demos.json')))
TRIAL = {'draw %','draw 2','draw 8','draw B','draw b','draw custom6_leftside','draw f6'}
T = sorted({r['task'] for r in R}); S = sorted({r['scene'] for r in R}); D = 5
def cube(key):
    X = np.full((len(T), len(S), D), np.nan)
    for r in R:
        if r[key] is not None: X[T.index(r['task']), S.index(r['scene']), r['demo']] = r[key]
    return X
rng = np.random.default_rng(0); H = [rng.permutation(len(S)) for _ in range(500)]
for r in R:
    if 'targets' in r: r['all5'] = float(np.mean(r['targets'])); r['others'] = float(np.mean([x for k, x in enumerate(r['targets']) if k != r['demo']]))
for key in [k for k in ('own', 'common', 'all5', 'others') if k in R[0]]:
    X = cube(key); print(key, 'runs', X.size, 'missing', int(np.isnan(X).sum()), 'mean', np.nanmean(X).round(3), 'authors subset', np.mean([[X[t, s, s % 5] for s in range(len(S))] for t in range(len(T))]).round(3))
    for nm, m in (('43 others', [t not in TRIAL for t in T]), ('7 trial', [t in TRIAL for t in T])):
        Y = X[np.array(m)]; n = len(Y); i = np.arange(n); b, w = np.zeros(n), np.zeros(n)
        for h in H:
            A, B = Y[:, h[:len(S)//2]].mean(1), Y[:, h[len(S)//2:]].mean(1); b += B[i, A.argmin(1)] / len(H); w += B[i, A.argmax(1)] / len(H)
        avg = Y.mean((1, 2)); J = rng.integers(0, n, (10000, n)); pc = lambda x: 100 * (1 - x[J].mean(1) / avg[J].mean(1))
        r = lambda x: np.round([100 * (1 - x.mean() / avg.mean()), *np.percentile(pc(x), [2.5, 97.5])], 1)
        e = Y - Y.mean(2, keepdims=True); d = e.mean(1, keepdims=True); ss_d = (d ** 2).sum() * len(S); ss_r = ((e - d) ** 2).sum(); dfd, dfr = n * (D - 1), n * (D - 1) * (len(S) - 1)
        vd = max(0, (ss_d / dfd - ss_r / dfr) / len(S)); print(' ', nm, n, 'avg', avg.mean().round(3), 'better', b.mean().round(3), 'worse', w.mean().round(3), '| better vs avg % lower', r(b), '| worse vs avg', r(w), '| share of variation from the demo', round(vd / (vd + ss_r / dfr), 3), '| drawings where better helps', int((b < avg).sum()))
        q = Y.mean(1); print('    drawing means: median % better demo gains', round(float(np.median(100 * (1 - b / avg))), 1), '| naive best', q.min(1).mean().round(3), 'naive worst', q.max(1).mean().round(3), '(naive: flattered by luck)')
        # is it chance? shuffle the demonstrations within every drawing and scene
        perm = [((lambda P: ((P - P.mean(2, keepdims=True)).mean(1) ** 2).sum())(rng.permuted(Y, axis=2))) for _ in range(2000)]; print('    p that demonstrations are interchangeable', (1 + sum(x >= (d ** 2).sum() for x in perm)) / 2001)
        G = [F[t] for t, k in zip(T, m) if k]; sc = np.array([next(r['scene_angle'] for r in R if r['scene'] == x) for x in S]); ang = np.array([g['angle'] for g in G])
        near = np.abs(ang[:, None, :] - sc[None, :, None]); P = lambda ix: np.take_along_axis(Y, np.broadcast_to(ix, (n, len(S)))[..., None], 2)[..., 0].mean(1)
        for rule, ix in (('closest board angle', near.argmin(2)), ('farthest board angle', near.argmax(2)), ('shortest', np.array([g['steps'] for g in G]).argmin(1)[:, None]), ('longest', np.array([g['steps'] for g in G]).argmax(1)[:, None]), ('most typical drawing', np.array([g['far_from_others'] for g in G]).argmin(1)[:, None]), ('least typical', np.array([g['far_from_others'] for g in G]).argmax(1)[:, None]), ('first', np.zeros((n, 1), int))): print('    rule', rule, P(ix).mean().round(3), '% lower than avg', r(P(ix)))
