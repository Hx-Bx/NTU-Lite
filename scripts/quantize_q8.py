import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

src = Path(sys.argv[1] if len(sys.argv) > 1 else "models/qwen2.5-0.5b")
dst = Path(str(src) + "-q8")
dst.mkdir(exist_ok=True)

for path in sorted(src.iterdir()):
    if not path.name.startswith("layer_"):
        shutil.copy(path, dst / path.name)        # config, tokenizer, embed, norm: copied as-is
        continue
    out = {}
    for name, t in load_file(str(path)).items():
        if t.dim() == 2:                           # the 7 big matrices -> 8-bit
            scale = t.float().abs().amax(1) / 127  # one scale per output row
            scale[scale == 0] = 1
            out[name] = (t.float() / scale.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
            out[name.replace(".weight", ".scale")] = scale.half()
        else:                                      # norms and biases stay fp16 (tiny)
            out[name] = t
    save_file(out, str(dst / path.name))
    print(f"{path.name}: {path.stat().st_size / 2**20:.1f} MB -> {(dst / path.name).stat().st_size / 2**20:.1f} MB")