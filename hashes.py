"""usage: hashes.py REPO DATA_DIR. Prints hashes of decoded pictures, to compare picture decoders between machines."""
import sys; sys.path.insert(0, sys.argv[1])
import hashlib
from behavior_prompting.common.imagecodecs_numcodecs import register_codecs; register_codecs()
from behavior_prompting.common.replay_buffer import ReplayBuffer
r = ReplayBuffer.create_from_path(sys.argv[2] + '/eval_handmade.zarr'); e = r.task_data_ends[:]
print('targets', hashlib.sha256(b''.join(r.labels['drawing_image'][i-1].tobytes() for i in e)).hexdigest())
print('frames', hashlib.sha256(b''.join(r.data['image'][i].tobytes() for i in range(0, 32000, 200))).hexdigest())
