"""Find the encoder whose forward natively crashes the seg probe.

Builds each panel encoder and runs a forward. A native crash (segfault/abort)
kills the process with no traceback -> the last 'START <name>' printed (and
flushed) without a matching 'OK <name>' identifies the culprit.
"""
import sys

import torch
import yaml

sys.path.insert(0, ".")
from src.encoders import build_encoder  # noqa: E402

cfg = yaml.safe_load(open("configs/week1_wide2.yaml"))
x = torch.randn(3, 224, 224)
for spec in cfg["panel"]["encoders"]:
    if spec["kind"] == "random":
        continue
    print("START", spec["name"], flush=True)
    e = build_encoder(spec, img_size=224)
    z = e.patch_tokens(x)
    print("OK   ", spec["name"], tuple(z.shape), flush=True)
print("ALL FORWARDS OK", flush=True)
