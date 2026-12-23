"""usage: rescore.py REPO DATA_DIR OUT_DIR [--workers 60]. Replays the saved actions and scores every run against all five drawings
of its task, because `own` moves the target with the demonstration and `common` favours the first one.
Writes OUT_DIR/all-targets/<n>.json: the rows of <n>.json plus `targets`, the lowest error of the run against each drawing."""
import glob, json, multiprocessing as mp, os, sys
import numpy as np
import run_draw as R  # reads the arguments; its step() skips only what does not change the board

def one(job):
    import cv2; cv2.setNumThreads(1)
    from behavior_prompting.train_network.env.draw.draw_env import DrawEnv
    scene, acts, targets = job; env = DrawEnv(overlay_action_cross=False, overlay_reward=False, overlay_target_drawing=False); T = []
    for im, ang in targets: env.set_target_drawing(im.copy(), ang); T.append(env.target_drawing.copy())
    env.seed(scene); env.reset(); best = np.full(len(T), np.inf)
    for a in acts:
        a = a.astype(np.float64); R.step(env, a, False)
        if a[2] > 0.5:
            for k, t in enumerate(T): env.target_drawing = t; best[k] = min(best[k], -float(env.compute_reward()))
    return [R.num(x) for x in best]

def main():
    from behavior_prompting.common.imagecodecs_numcodecs import register_codecs; register_codecs(verbose=False)
    from behavior_prompting.common.replay_buffer import ReplayBuffer
    rb = ReplayBuffer.create_from_path(R.a.data + '/eval_handmade.zarr'); names = np.array(rb.task_names[:]); ends = rb.task_data_ends[:]
    out = R.a.out + '/all-targets'; os.makedirs(out, exist_ok=True); worst = 0
    with mp.get_context('spawn').Pool(R.a.workers) as pool:
        for f in sorted(glob.glob(R.a.out + '/[0-9]*.json')):
            g = f'{out}/{os.path.basename(f)}'
            if os.path.exists(g): continue
            rows = json.load(open(f)); acts = np.load(f[:-5] + '.npz')['actions']; idx = np.where(names == rows[0]['task'])[0]; assert len(acts) == len(rows)
            tg = [(np.array(rb.labels['drawing_image'][ends[i] - 1]), float(np.ravel(rb.labels['boundary_angle'][ends[i] - 1])[0])) for i in idx]
            res = pool.map(one, [(r['scene'], a, tg) for r, a in zip(rows, acts)], chunksize=2)
            for r, x in zip(rows, res): r['targets'] = x; worst = max(worst, abs(x[r['demo']] - r['own']), abs(x[0] - r['common']))
            json.dump(rows, open(g + '.tmp', 'w')); os.replace(g + '.tmp', g); print(rows[0]['task'], 'largest difference from the scores of the run so far', worst, flush=True)
if __name__ == '__main__': main()
