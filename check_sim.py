"""usage: check_sim.py REPO DATA_DIR x. Compares run_draw.py's stepping with the unmodified simulator behind the authors' wrapper."""
import numpy as np
import run_draw as R  # reads the arguments
from behavior_prompting.train_network.env.draw.draw_env import DrawEnv
from behavior_prompting.train_network.gym_util.multistep_wrapper import MultiStepWrapper
from behavior_prompting.common.imagecodecs_numcodecs import register_codecs; register_codecs()
from behavior_prompting.common.replay_buffer import ReplayBuffer

class Pipe:
    """Runs the worker in this process: hands it one episode's messages and compares what it sends."""
    def __init__(self, env, acts, spec): self.env, self.acts, self.spec, self.i, self.same = env, acts, spec, -1, True
    def recv(self):
        self.i += 1
        if self.i == 0: return 'init', [self.spec]
        return ('step', [self.acts[self.i - 1]]) if self.i <= len(self.acts) else ('end' if self.i == len(self.acts) + 1 else 'quit', None)
    def send(self, x):
        if self.i > len(self.acts): self.result = x[0]; return
        o = self.env.reset() if self.i == 0 else self.env.step(self.acts[self.i - 1])[0]
        if self.i * R.H > R.a.steps: return  # cut short at the last step; the policy never sees these observations
        self.same &= all(np.array_equal(o[k][-2:], np.stack([h[k] for h in x[0]])) for k in R.KEYS)

rb = ReplayBuffer.create_from_path(R.a.data + '/eval_handmade.zarr'); ends = rb.task_data_ends[:]; rng = np.random.default_rng(0); ok = True
for n, ep in enumerate((3, 118, 249)):
    lo, hi = (ends[ep - 1] if ep else 0), ends[ep]; act = rb.data['action'][lo:hi]; act = np.resize(act, (408, act.shape[1]))[:, :3].astype(np.float32)
    act[:, :2] += rng.normal(0, 4, act[:, :2].shape); act = act.reshape(-1, R.H, 3)
    im = np.array(rb.labels['drawing_image'][hi - 1]); ang = float(np.ravel(rb.labels['boundary_angle'][hi - 1])[0]) if 'boundary_angle' in rb.labels else 0.0
    env = DrawEnv(overlay_action_cross=False, overlay_reward=False, overlay_target_drawing=False); env.set_target_drawing(im.copy(), ang)
    w = MultiStepWrapper(env, n_obs_steps=2, n_action_steps=R.H, max_episode_steps=R.a.steps); w.seed(10000 + n)
    p = Pipe(w, act, (10000 + n, (im, ang), (im, ang))); R.worker(p)
    best = -max(w.reward); good = p.same and best == p.result[0][0] and len(w.reward) == R.a.steps; ok &= good
    print('demo', ep, 'observations equal', p.same, 'best score', best, p.result[0][0], 'steps', len(w.reward), 'OK' if good else 'DIFFERENT')
raise SystemExit(not ok)
