"""usage: analyse_arm.py OUT_DIR (or a .csv.gz of scores). Committed on 22 December 2026 at 22:14 UTC, seven minutes after the full run
started and with only round 0 looked at. Main number: success with the better
demonstration minus average success, in percentage points, over all ten tasks, when the demonstration is picked on half of the start
states and scored on the other half (average over 500 splits); 95% interval from resampling the tasks. With ten very uneven
tasks that interval is approximate and probably too narrow. The lines without one task were added after the results."""
import sys
import numpy as np
from scores import read
R = read(sys.argv[1])
T = sorted({r['task'] for r in R}); D = max(r['demo'] for r in R) + 1; S = max(r['scene'] for r in R) + 1; X = np.full((len(T), S, D), np.nan)
for r in R: X[T.index(r['task']), r['scene'], r['demo']] = r['success']
full = [i for i in range(len(T)) if not np.isnan(X[i]).any()]; print('runs', len(R), 'complete tasks', len(full), 'of', len(T)); T = [T[i] for i in full]; X = X[full]
rng = np.random.default_rng(0); n = len(T)
def split(Y, k):
    b, w = np.zeros(len(Y)), np.zeros(len(Y)); i = np.arange(len(Y))
    for _ in range(k):
        h = rng.permutation(Y.shape[1]); m = len(h) // 2; A, B = Y[:, h[:m]].mean(1), Y[:, h[m:]].mean(1)
        A = A + rng.random(A.shape) * 1e-6  # ties are broken at random
        b += B[i, A.argmax(1)] / k; w += B[i, A.argmin(1)] / k
    return b, w
b, w = split(X, 500); avg = X.mean((1, 2))
J = rng.integers(0, n, (10000, n)); ci = lambda x: np.percentile(100 * x[J].mean(1), [2.5, 97.5]).round(1)
print('average success', (100 * avg.mean()).round(1), "authors' pairing", round(100 * float(np.mean([X[:, s, s % D] for s in range(S)])), 1))
print('better demonstration', (100 * b.mean()).round(1), 'points above average', (100 * (b - avg).mean()).round(1), ci(b - avg)); print('worse demonstration', (100 * w.mean()).round(1), 'points', (100 * (w - avg).mean()).round(1), ci(w - avg))
for x, nm in ((b, 'better'), (w, 'worse')): k = int(np.abs(x - avg).argmax()); print(nm, 'without its most extreme task', T[k], (100 * np.delete(x - avg, k).mean()).round(1), 'points')
stat = lambda Y: ((Y.mean(1) - Y.mean((1, 2))[:, None]) ** 2).sum(1); s0 = stat(X); P = np.array([stat(rng.permuted(X, axis=2)) for _ in range(2000)])
print('p that demonstrations are interchangeable, all tasks', (1 + (P.sum(1) >= s0.sum()).sum()) / 2001)
for i, t in enumerate(T): print(t, 'average', (100 * avg[i]).round(1), 'better', (100 * b[i]).round(1), 'worse', (100 * w[i]).round(1), 'p', round((1 + (P[:, i] >= s0[i]).sum()) / 2001, 4), 'by demonstration', (100 * X[i].mean(0)).round().astype(int).tolist())
