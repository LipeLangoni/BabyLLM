"""
The most atomic way to train and run inference for a GPT, PyTorch-accelerated.
This file is the complete algorithm, matching the manual logic line-for-line!
"""

import os
import torch
import torch.nn.functional as F
import random
import json

torch.manual_seed(42)
random.seed(42)

# Let there be a Dataset `docs`: list[str] of documents
if not os.path.exists('qa.txt'):
    with open('qa.txt', 'w') as f:
        f.write("q:hi! a:hello!\n")
        f.write("q:who are you? a:i am marvin.\n")
        f.write("q:what is 2+2? a:4.\n")
        f.write("q:how are you? a:i am good.\n")
        f.write("q:bye! a:goodbye!\n")
        f.write("q:name? a:marvin.\n")
        f.write("q:are you ai? a:yes.\n")
docs = [line.strip().lower() for line in open('qa.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
uchars = sorted(set(''.join(docs))) # unique characters in the dataset become token ids 0..n-1
BOS = len(uchars) # token id for a special Beginning of Sequence (BOS) token
vocab_size = len(uchars) + 1 # total number of unique tokens, +1 is for BOS
print(f"vocab size: {vocab_size}")

# Initialize the parameters, to store the knowledge of the model
n_layer = 1     # depth of the transformer neural network (number of layers)
n_embd = 16     # width of the network (embedding dimension)
block_size = 32 # maximum context length of the attention window
n_head = 4      # number of attention heads
head_dim = n_embd // n_head # derived dimension of each head

def init_weight(nout, nin, std=0.08):
    w = torch.randn(nout, nin) * std
    w.requires_grad = True
    return w

state_dict = {
    'wte': init_weight(vocab_size, n_embd), 
    'wpe': init_weight(block_size, n_embd), 
    'lm_head': init_weight(vocab_size, n_embd)
}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = init_weight(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = init_weight(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = init_weight(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = init_weight(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = init_weight(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = init_weight(n_embd, 4 * n_embd)

params = list(state_dict.values())

print(f"num params: {sum(p.numel() for p in params)}")

def linear(x, w):
    return w @ x

def softmax(logits):
    return F.softmax(logits, dim=0)

def rmsnorm(x):
    ms = (x * x).mean()
    scale = (ms + 1e-5) ** -0.5
    return x * scale

def gpt(token_id, pos_id, keys, values):
    tok_emb = state_dict['wte'][token_id] # token embedding
    pos_emb = state_dict['wpe'][pos_id] # position embedding
    x = tok_emb + pos_emb # joint token and position embedding
    x = rmsnorm(x) # note: not redundant due to backward pass via the residual connection

    for li in range(n_layer):
        # 1) Multi-head Attention block
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = torch.stack([ki[hs:hs+head_dim] for ki in keys[li]])
            v_h = torch.stack([vi[hs:hs+head_dim] for vi in values[li]])
            attn_logits = (k_h @ q_h) / (head_dim ** 0.5)
            attn_weights = softmax(attn_logits)
            head_out = attn_weights @ v_h
            x_attn.append(head_out)
            
        x_attn = torch.cat(x_attn)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = x + x_residual
        # 2) MLP block
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = F.relu(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = x + x_residual

    logits = linear(x, state_dict['lm_head'])
    return logits
