import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor                   
from pathlib import Path

import torch

DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8}


class LayerLoader:
    """Reads layer files into two reused buffers; a background thread reads the next layer while this one computes."""

    def __init__(self, model_dir, num_layers, device, dtype):
        self.paths = [Path(model_dir) / f"layer_{i:02d}.safetensors" for i in range(num_layers)]
        self.num_layers = num_layers                                    # NEW
        self.device = device
        self.size = os.path.getsize(self.paths[0])

        with open(self.paths[0], "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
        header.pop("__metadata__", None)
        data_start = 8 + header_len

        # NEW: two byte blocks instead of one
        self.raw = [torch.empty(self.size, dtype=torch.uint8, pin_memory=(device == "cuda")) for _ in range(2)]
        self.raw_np = [r.numpy() for r in self.raw]
        if device == "cuda":
            self.gpu_raw = torch.empty(self.size, dtype=torch.uint8, device="cuda")
            sources = [self.gpu_raw, self.gpu_raw]                      
        else:
            sources = self.raw                                        

        self.views = [{}, {}]                                          
        self.out = {}
        for name, info in header.items():
            start, end = info["data_offsets"]
            for b in range(2):
                self.views[b][name] = sources[b][data_start + start : data_start + end].view(DTYPES[info["dtype"]]).view(info["shape"])
            if DTYPES[info["dtype"]].is_floating_point and DTYPES[info["dtype"]] != dtype:
                self.out[name] = torch.empty(info["shape"], device=device, dtype=dtype)

        self.pool = ThreadPoolExecutor(max_workers=1)                  
        self.pending = None                                            
        self.current = 0                                              

    def _read_into(self, i, b):                                        
        with open(self.paths[i], "rb", buffering=0) as f:
            n = f.readinto(self.raw_np[b])
        if n != self.size:
            raise RuntimeError(f"layer {i} is {n} bytes, expected {self.size}")

    def read(self, i):                                                
        if self.pending is None or self.pending[0] != i:
            self.pending = (i, self.pool.submit(self._read_into, i, i % 2))
        self.pending[1].result()
        self.current = i % 2
        nxt = (i + 1) % self.num_layers
        self.pending = (nxt, self.pool.submit(self._read_into, nxt, nxt % 2))

    def weights(self):
        if self.device == "cuda":
            self.gpu_raw.copy_(self.raw[self.current])
        w = {}
        for name, view in self.views[self.current].items():            
            if name in self.out:
                w[name] = self.out[name].copy_(view)
            else:
                w[name] = view
        return w
    