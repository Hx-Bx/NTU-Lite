import torch
from Engine.Layer import rope


class KVCache:
    """Each layer's past keys and values, so a pass only runs the new tokens."""

    def __init__(self, config, max_tokens, device, dtype, sinks=4, evict=None):
        n_kv = config.num_key_value_heads
        head_dim = config.hidden_size // config.num_attention_heads
        shape = (1, n_kv, max_tokens, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_hidden_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_hidden_layers)]
        self.max_tokens = max_tokens
        self.length = 0
        self.sinks = sinks
        self.evict = evict or max(1, max_tokens // 8)

    def update(self, i, k, v):
        start, end = self.length, self.length + k.shape[2]
        if end > self.max_tokens:
            raise RuntimeError(f"KV cache full ({self.max_tokens} tokens); the context cap comes in 4.4c")
        self.k[i][:, :, start:end] = k
        self.v[i][:, :, start:end] = v
        return self.k[i][:, :, :end], self.v[i][:, :, :end]

    def make_room(self, n, inv_freq):
        need = self.length +n - self.max_tokens
        if need <= 0:
            return
        drop = min(max(self.evict, need), self.length - self.sinks) 
        if drop < need :
            raise RuntimeError("too many new tokens for the cache")

        keep_from = self.sinks +drop
        moved = self.length- keep_from

        angle = -drop * inv_freq.float()
        angle = torch.cat((angle,angle))
        cos, sin = angle.cos(), angle.sin()

        for i in range(len(self.k)):          
            k = self.k[i][:, :, keep_from:self.length].float() 
            k = rope(k, cos, sin) 
            self.k[i][:, :, self.sinks:self.sinks + moved] = k.to(self.k[i].dtype) 

            v = self.v[i][:, :, keep_from:self.length].clone()
            self.v[i][:, :, self.sinks:self.sinks + moved] = v 

        self.length = self.sinks + moved
        

    def advance(self, n):
        self.length += n