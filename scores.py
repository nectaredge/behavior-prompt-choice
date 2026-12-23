"""Reads the scores of a run: a folder of JSON files as the run scripts write them, or one .csv.gz.
usage: scores.py FOLDER FILE.csv.gz packs a folder into one file."""
import csv, glob, gzip, json, sys

def read(path):
    if not path.endswith('.csv.gz'): return [r for f in sorted(glob.glob(path + '/[0-9]*.json')) for r in json.load(open(f))]
    with gzip.open(path, 'rt', newline='') as f: rows = list(csv.DictReader(f))
    for r in rows:
        t = {k: r.pop(k) for k in list(r) if k.startswith('target')}
        for k, v in r.items():
            if k != 'task': r[k] = None if v == '' else int(v) if k in ('demo', 'scene', 'success', 'steps', 'first_success', 'step_of_best') else float(v)
        if t: r['targets'] = [float(v) if v else None for v in t.values()]
    return rows

if __name__ == '__main__':
    rows = read(sys.argv[1])
    for r in rows:
        for i, v in enumerate(r.pop('targets', [])): r[f'target{i}'] = v
    with gzip.GzipFile(sys.argv[2], 'wb', mtime=0) as f:
        import io
        w = io.TextIOWrapper(f, newline=''); c = csv.DictWriter(w, rows[0].keys()); c.writeheader(); c.writerows(rows); w.flush()
    assert read(sys.argv[2]) == read(sys.argv[1]); print(len(rows), 'rows')
