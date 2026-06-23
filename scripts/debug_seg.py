"""Isolate the seg-probe crash: run _train_eval on the first cached encoder."""
import sys
import traceback

import torch

sys.path.insert(0, ".")
from src.seg_probe import _list_pairs, _load_pair, _train_eval, NUM_CLASSES  # noqa: E402

print("torch", torch.__version__, "threads", torch.get_num_threads(), flush=True)
root, img_size, msize = "data/ADEChallengeData2016", 224, 112

tr = _list_pairs(root, "training")[:600]
va = _list_pairs(root, "validation")[:200]
train_masks = [_load_pair(i, a, img_size, msize)[1] for i, a in tr]
val_masks = [_load_pair(i, a, img_size, msize)[1] for i, a in va]
print(f"masks loaded: {len(train_masks)} / {len(val_masks)}", flush=True)

trf = torch.load("results/feat_cache/random_vit_train_600_224.pt")
vaf = torch.load("results/feat_cache/random_vit_val_200_224.pt")
print(f"feats: train {tuple(trf.shape)} val {tuple(vaf.shape)} dtype {trf.dtype}", flush=True)

try:
    miou = _train_eval(trf, train_masks, vaf, val_masks, msize, 2, 0.003, 16, "cpu", 0)
    print(f"OK mIoU={miou:.3f}", flush=True)
except Exception:
    traceback.print_exc()
    sys.exit(1)
