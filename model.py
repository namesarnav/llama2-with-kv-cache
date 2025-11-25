import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
import math
from typing import Optional

@dataclass 
class ModelArgs:
    dim: int = 4096 # dimensions
    n_layers: int = 32 # number of layers in the transformers block
    n_heads: int = 32
    n_kv_heads: Optional[int]
    vocab_size: int = -1
    multiple_of: int = 256
    ffn_dim_multiplier: Optional = None
    norm_eps: float = 1e-5

    # needed for kv cache
    max_batch_size: int = 32
    max_seq_len: int = 2048

    device: str = None

class Transformer(nn.Module):

    def __init__(self, args: ModelArgs):
        super().__init__()

        assert args.vocab_size != -1, "vocab size must be set" 

        self.args = args
        self.vocab_size = args.vocab_size 
        self.n_layers = args.n_layers 
        self.tok_embeddings = nn.Embedding(self.vocab_size, args.dim)

        self.layers = nn.ModuleList()

        for _ in range(args.n_layers):
            self.layers.append(EncoderBlock(args)) 
            '''
            the purpose of this is to add each encoder block for the number of layers assigned at initialization
            '''
        
        self.norm = RMSNorm(args.dim, eps=args.norm_eps) ## RMS Norm -> root mean square normalization


        self.output = nn.Linear(args.dim, self.vocab_size, bias=False)

        self.freqs_complex = precompute_theta_post_freqs((self.args.dim//self.args.n_heads), self.args.max_seq_len * 2, device = self.args.device )


    def forward(self, tokens: torch.Tensor, start_pos: int):
        

        # (b, seq_len)
        batch_size, seq_len = tokens.shape

        assert seq_len == 1, "One one token at a time"
        
        h = self.tok_embeddings(tokens)

        freqs_complex = self.freqs_complex[start_pos:start_pos+seq_len]

    