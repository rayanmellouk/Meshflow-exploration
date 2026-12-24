"""
Exp. 7 -- parts A, B, B2, C and E of exp1_copy_diagnostics.py on training meshes.

exp1 builds its states from the 56 test meshes.  Experiment J showed that the released
model behaves very differently on meshes of its training split, so this reruns the same
code, unchanged, on 56 training meshes (drawn once with NumPy seed 0 among the training
meshes that pass the same face-count filter).  Part D is free generation and does not
depend on reference meshes, so it is not repeated.

Only the mesh loader is replaced; every metric, seed and precision setting is the one of
exp1.  The script's own log line still says "test meshes".

Run from the root of an upstream MeshFlow checkout, with exp1_copy_diagnostics.py in tools/:
  python tools/exp7_training_meshes.py --parts A,B,B2,E,C --out output/exp7
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_copy_diagnostics as e1  # noqa: E402

N_MESHES = 56


def load_training_meshes(data_path, max_faces):
    split = np.load(os.path.join(data_path, 'split', 'train.npz'), allow_pickle=True)['npz_list'].tolist()
    meshes = []
    for item in split:
        p = os.path.join(data_path, 'objaverse_occ_v5_ids', item['uid'] + '.npz')
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        if 20 < int(d['faces_num']) < max_faces:
            meshes.append(dict(uid=item['uid'], V=np.asarray(d['vertices'], np.float64),
                               F=np.asarray(d['faces'], np.int64)))
    pick = np.sort(np.random.default_rng(0).choice(len(meshes), N_MESHES, replace=False))
    print(f'training split: {len(meshes)} meshes pass the filter, using {N_MESHES} of them', flush=True)
    return [meshes[i] for i in pick]


if __name__ == '__main__':
    e1.load_test_meshes = load_training_meshes
    e1.main()
