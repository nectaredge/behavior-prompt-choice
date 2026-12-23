"""Ten demonstrations of each unseen LIBERO-Gen Combination task on the same 50 start states, with the public checkpoint.
usage: run_arm.py REPO DATA_DIR OUT_DIR [--tasks 0,3] [--demos 10] [--scenes 50] [--rounds 0]
DATA_DIR holds liberogen_spatial_combination_behavior_prompting.ckpt and libero/libero_spatial_selected_combinations_view/*.hdf5.
Uses the authors' own runner. The change to it: it runs --demos times per task, and in round k start state i gets demonstration
(i + k) % demos. Round 0 follows the authors' evaluation (they give start state i demonstration i % 10), with other random noise,
and with 50 simulators at once where they use five batches of 10.
Writes OUT_DIR/<task>-<round>.json and skips rounds already written, so it can be restarted. Needs MUJOCO_GL=egl."""
import argparse, glob, importlib, json, os, sys, time, types
ap = argparse.ArgumentParser(); ap.add_argument('repo'); ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--tasks'); ap.add_argument('--demos', type=int, default=10); ap.add_argument('--scenes', type=int, default=50); ap.add_argument('--rounds', default='')
SPLIT = 'libero_spatial_selected_combinations_view'

def load_policy(torch, cfg, ck):
    import hydra, timm, numpy.dtypes as nd
    from torch.serialization import get_unsafe_globals_in_checkpoint, add_safe_globals
    make = timm.create_model; timm.create_model = lambda *p, **k: make(*p, **{**k, 'pretrained': False})  # weights come from the checkpoint
    pol = hydra.utils.instantiate(cfg.model); names = get_unsafe_globals_in_checkpoint(ck)
    allowed = {'numpy.core.multiarray.scalar', 'numpy._core.multiarray.scalar', 'numpy.dtype', 'collections.defaultdict', 'typing.Any', 'dill._dill._load_type'}
    assert all(n in allowed or n.startswith('omegaconf.') for n in names), names
    add_safe_globals([getattr(importlib.import_module(n.rsplit('.', 1)[0]), n.rsplit('.', 1)[1]) for n in names])
    add_safe_globals([getattr(nd, x) for x in dir(nd) if x.endswith('DType')])
    pol.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True, mmap=True)['state_dicts']['model'])
    return pol.eval().to('cuda')

def main():
    a = ap.parse_args(); a.repo, a.data, a.out = map(os.path.abspath, (a.repo, a.data, a.out)); os.makedirs(a.out, exist_ok=True)
    env = a.repo + '/behavior_prompting/train_network/env/libero'; lib = a.repo + '/deps/LIBERO/libero/libero'; conf = a.out + '/libero-config'
    os.makedirs(conf, exist_ok=True); json.dump(dict(benchmark_root=lib, assets=lib + '/assets', bddl_files=env + '/bddl_files', init_states=env + '/init_files', datasets=a.data + '/libero'), open(conf + '/config.yaml', 'w'))
    os.environ.update(LIBERO_CONFIG_PATH=conf, WANDB_MODE='disabled', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    sys.path[:0] = [a.repo, a.repo + '/deps/LIBERO']
    sys.modules.setdefault('open3d', types.ModuleType('open3d'))  # only used for drawings that are switched off here
    import hydra, numpy as np, torch
    from omegaconf import OmegaConf
    from torch.utils.data import Subset
    from behavior_prompting.train_network.utils import libero_util
    libero_util.discover_and_register_benchmarks()
    from behavior_prompting.train_network.env_runner import libero_image_runner as L
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    with hydra.initialize_config_dir(a.repo + '/behavior_prompting/train_network/config', version_base=None):
        cfg = hydra.compose('libero_policy_dunetp', overrides=['task=liberogen_spatial_combination', '+modifiers=libero/liberogen_spatial_combination'])
    files = libero_util.get_hdf5_files(a.data + '/libero', [SPLIT]); pick = [int(x) for x in a.tasks.split(',')] if a.tasks else range(len(files))
    shift = [0]; L.pad_dataset_to_length = lambda ds, n: Subset(ds, [(i + shift[0]) % a.demos for i in range(n)])
    pol = load_policy(torch, cfg, a.data + '/liberogen_spatial_combination_behavior_prompting.ckpt')
    trained = {k.split(':')[-1].strip().lower().rstrip('0123456789 ') for k, v in (pol.get_training_split_info() or {}).items() if v}; assert trained and all(' ' in k for k in trained), 'no training record in the checkpoint'
    # some training names end in a variant number, which is dropped above
    for t in pick:
        name = os.path.basename(files[t]).replace('_demo.hdf5', ''); assert name.replace('_', ' ').lower() not in trained, name + ' was in the training data'
        todo = [k for k in range(a.demos) if (not a.rounds or str(k) in a.rounds.split(',')) and not os.path.exists(f'{a.out}/{t:02d}-{k:02d}.json')]
        if not todo: continue
        run = hydra.utils.instantiate(cfg.task.env_runner, dataset_path=files[t], output_dir=a.out, is_seen=False, cache_dir=a.out + '/cache', n_envs=a.scenes,
                                      n_train=0, n_train_vis=0, n_test=a.scenes, n_test_vis=1, vis_attention_map=False)
        call = run.env.call; got = {}
        def spy(fn, *p, **k):
            r = call(fn, *p, **k)
            if (fn, *p) == ('get_attr', 'reward'): got['r'] = r
            return r
        run.env.call = spy
        for k in todo:
            shift[0] = k; t0 = time.time(); torch.manual_seed(1000 * t + k); np.random.seed(1000 * t + k); log = run.run(pol, False)
            # steps counts from the start of the episode, including the authors' first 12 steps that open the gripper
            rows = [dict(task=name, demo=(i + k) % a.demos, scene=i, success=int(np.max(r) >= 1), steps=len(r), first_success=int(np.argmax(np.asarray(r) >= 1)) if np.max(r) >= 1 else None) for i, r in enumerate(got.pop('r'))]
            own = [v for n, v in log.items() if n.startswith('mean_score/test')]; assert len(rows) == a.scenes and np.isclose(own[0], np.mean([x['success'] for x in rows])), (own, len(rows))
            f = f'{a.out}/{t:02d}-{k:02d}.json'; json.dump(rows, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
            print(t, name, 'round', k, 'success', own[0], round(time.time() - t0), 's', flush=True)
        run.close()
if __name__ == '__main__': main()
