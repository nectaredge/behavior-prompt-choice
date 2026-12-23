"""Every demonstration of a drawing on the same start scenes, with the public DrawAnything-Sim checkpoint.
usage: run_draw.py REPO DATA_DIR OUT_DIR [--tasks 'draw A|draw B'] [--seeds 32] [--seed-batch 8] [--steps 400] [--workers 40]
Writes OUT_DIR/<n>.json (scores) and <n>.npz (every executed action) per drawing and skips drawings already written, so it can be restarted."""
import argparse, json, os, sys, time, importlib, multiprocessing as mp
ap = argparse.ArgumentParser(); ap.add_argument('repo'); ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--tasks'); ap.add_argument('--seeds', type=int, default=32); ap.add_argument('--seed-batch', type=int, default=8)
ap.add_argument('--steps', type=int, default=400); ap.add_argument('--workers', type=int, default=40)
a = ap.parse_args(); sys.path.insert(0, a.repo)
os.environ.update(SDL_VIDEODRIVER='dummy', WANDB_MODE='disabled', PYGAME_HIDE_SUPPORT_PROMPT='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
KEYS = ('image', 'agent_pos', 'pen_down'); H = 12  # actions executed per prediction, as in config/task/draw.yaml

def step(env, act, render):
    """DrawEnv.step without the scoring and rendering it does on every step; same physics and canvas."""
    env.compute_reward = lambda: 0.0
    if not render: env._get_obs = lambda: None
    ob = env.step(act)[0]
    del env.compute_reward; env.__dict__.pop('_get_obs', None)
    return ob

def num(v): return float(v) if np.isfinite(v) else None  # None: the pen never touched the board

def worker(pipe):
    import cv2; cv2.setNumThreads(1)
    from behavior_prompting.train_network.env.draw.draw_env import DrawEnv
    E = []
    while True:
        m, x = pipe.recv()
        if m == 'init':
            E = []
            for seed, own, common in x:
                env = DrawEnv(overlay_action_cross=False, overlay_reward=False, overlay_target_drawing=False); t = []
                for im, ang in (own, common): env.set_target_drawing(im.copy(), ang); t.append(env.target_drawing.copy())
                env.seed(seed); o = env.reset()
                E.append(dict(env=env, t=t, obs=[o, o], best=[np.inf] * 2, final=[np.inf] * 2, when=0, n=0, angle=float(np.degrees(env.boundary_angle))))
            pipe.send([e['obs'] for e in E])
        elif m == 'step':
            for e, A in zip(E, x):
                for j in range(H):
                    if e['n'] >= a.steps: break  # 400 is not a multiple of 12; the authors' wrapper stops here too
                    act = A[j].astype(np.float64); ob = step(e['env'], act, j >= H - 2); e['n'] += 1
                    if ob is not None: e['obs'] = [e['obs'][1], ob]
                    if act[2] > 0.5:  # the canvas only changes with the pen down
                        for k in (0, 1):
                            e['env'].target_drawing = e['t'][k]; v = -float(e['env'].compute_reward()); e['final'][k] = v
                            if v < e['best'][k]:
                                e['best'][k] = v
                                if k == 0: e['when'] = e['n']
            pipe.send([e['obs'] for e in E])
        elif m == 'end': pipe.send([(e['best'], e['final'], e['when'], e['angle']) for e in E])
        else: return

def load_policy(torch, device):
    import hydra, timm, numpy.dtypes as nd
    from omegaconf import OmegaConf
    from torch.serialization import get_unsafe_globals_in_checkpoint, add_safe_globals
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    with hydra.initialize_config_dir(a.repo + '/behavior_prompting/train_network/config', version_base=None): cfg = hydra.compose('draw_policy_dunetp')
    make = timm.create_model; timm.create_model = lambda *p, **k: make(*p, **{**k, 'pretrained': False})  # weights come from the checkpoint
    pol = hydra.utils.instantiate(cfg.model); ck = a.data + '/drawanything_sim_behavior_prompting.ckpt'
    names = get_unsafe_globals_in_checkpoint(ck)
    allowed = {'numpy.core.multiarray.scalar', 'numpy._core.multiarray.scalar', 'numpy.dtype', 'collections.defaultdict', 'typing.Any', 'dill._dill._load_type'}
    assert all(n in allowed or n.startswith('omegaconf.') for n in names), names
    add_safe_globals([getattr(importlib.import_module(n.rsplit('.', 1)[0]), n.rsplit('.', 1)[1]) for n in names])
    add_safe_globals([getattr(nd, x) for x in dir(nd) if x.endswith('DType')])
    pol.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True)['state_dicts']['model'])
    return pol.eval().to(device), cfg

def main():
    ctx = mp.get_context('spawn'); W = []
    for _ in range(a.workers):
        p, c = ctx.Pipe(); q = ctx.Process(target=worker, args=(c,), daemon=True); q.start(); W.append(p)
    import torch
    from behavior_prompting.train_network.dataset.draw_image_dataset import DrawImageDataset
    from behavior_prompting.train_network.utils.prompt_util import collate_prompts
    from behavior_prompting.common.replay_buffer import ReplayBuffer
    from behavior_prompting.train_network.common.sampler import get_training_task_names_from_training_split_info
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; pol, cfg = load_policy(torch, dev); os.makedirs(a.out, exist_ok=True)
    rb = ReplayBuffer.create_from_path(a.data + '/eval_handmade.zarr'); allt = sorted(set(rb.task_names[:]))
    trained = set(get_training_task_names_from_training_split_info(pol.get_training_split_info())); assert trained, 'no training record in the checkpoint'
    def ask(m, chunks):
        for p, x in zip(W, chunks): p.send((m, x))
        r = [p.recv() for p, _ in zip(W, chunks)]
        return [y for x in r for y in x]
    for t in (a.tasks.split('|') if a.tasks else allt):
        f = f'{a.out}/{allt.index(t):02d}.json'
        if os.path.exists(f): continue
        assert t not in trained, f'{t} was in the training data'
        t0 = time.time(); rows = []; acts = []; tp = 0
        ds = DrawImageDataset(shape_meta=cfg.task.shape_meta, replay_buffer=rb, seed=0, sample_type='task', only_prompt=True, val_ratio=0, only_task_names=[t]); n = len(ds)
        for s0 in range(0, a.seeds, a.seed_batch):
            S = range(s0, min(a.seeds, s0 + a.seed_batch)); pr = collate_prompts([ds[d] for s in S for d in range(n)])['obs']['prompt']
            idx = [int(x) for x in pr['metadata']['task_indices']]; ref = min(idx); img = {}
            for i in set(idx): im, ang = ds.get_target_drawing_image_for_task_idx(i); img[i] = (np.array(im), float(ang))
            spec = [(10000 + s, img[idx[k * n + d]], img[ref]) for k, s in enumerate(S) for d in range(n)]
            parts = [list(x) for x in np.array_split(np.arange(len(spec)), min(len(W), len(spec)))]
            torch.manual_seed(1000 * allt.index(t) + s0); pol.reset(action_exec_horizon=H); pol.prompt(move_batch_to_device(pr, device=dev))
            obs = ask('init', [[spec[i] for i in p] for p in parts]); done = []
            for _ in range(-(-a.steps // H)):
                o = {k: torch.from_numpy(np.stack([np.stack([x[k] for x in h]) for h in obs]).astype(np.float32)).to(dev) for k in KEYS}; q = time.time()
                with torch.inference_mode(): A = pol.predict_action(o)['action'].float().cpu().numpy()[:, :H]; done.append(A)
                tp += time.time() - q; obs = ask('step', [[A[i] for i in p] for p in parts])
            acts.append(np.concatenate(done, 1)[:, :a.steps])
            for i, (b, fi, w, ang) in enumerate(ask('end', [[None] * len(p) for p in parts])):
                rows.append(dict(task=t, demo=idx[i] - ref, scene=10000 + S[i // n], own=num(b[0]), common=num(b[1]), own_final=num(fi[0]), common_final=num(fi[1]), step_of_best=w, scene_angle=ang))
        np.savez_compressed(f[:-5] + '.npz', actions=np.concatenate(acts).astype(np.float32))  # same order as the rows, so any other score can be computed later
        json.dump(rows, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
        m = np.array([np.nan if r['own'] is None else r['own'] for r in rows]); z = int(np.isnan(m).sum()); print(t, len(rows), 'runs', round(time.time() - t0), 's, policy', round(tp), 's, mean error', np.nanmean(m).round(2), 'by demo', [round(float(np.nanmean(m[d::n])), 2) for d in range(n)], 'never drew', z, flush=True)
    for p in W: p.send(('quit', None))
if __name__ == '__main__': main()
