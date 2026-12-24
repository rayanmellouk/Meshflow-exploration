"""
Exp. 8 -- parts A, B, B2, C and E of exp1_copy_diagnostics.py on another released checkpoint.

The bench checkpoint was trained on 499 meshes and reproduces them (experiments J and K).
The lamp, chair and table checkpoints are the same architecture trained on more meshes
(2,809 for chair and 4,627 for table after the face-count filter), so the same diagnostics
there say whether the train/test gap and the lack of copy selectivity depend on the size
of the training set.

Only the mesh loader is replaced: 56 meshes are drawn once (NumPy seed 0) from the chosen
split, among the meshes that pass the face-count filter of exp1.  Every metric, seed and
precision setting is the one of exp1.  The script's own log line still says "test meshes".

Run from the root of an upstream MeshFlow checkout, with exp1_copy_diagnostics.py in tools/:
  python tools/exp8_other_categories.py --split test --parts A,B,B2,E,C \
      --ckpt output/120m-ot-v-chair/checkpoints/last.pt \
      --data downloaded_data/shapenet-03001627 --out output/exp8/chair_test
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp1_copy_diagnostics as e1  # noqa: E402

N_MESHES = 56
SPLIT = 'test'


def load_meshes(data_path, max_faces):
    split = np.load(os.path.join(data_path, 'split', SPLIT + '.npz'), allow_pickle=True)['npz_list'].tolist()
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
    print(f'{SPLIT} split: {len(meshes)} meshes pass the filter, using {N_MESHES} of them', flush=True)
    return [meshes[i] for i in pick]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--split', choices=['train', 'test'], default='test')
    known, rest = ap.parse_known_args()
    SPLIT = known.split
    sys.argv = [sys.argv[0]] + rest
    e1.load_test_meshes = load_meshes
    e1.main()
