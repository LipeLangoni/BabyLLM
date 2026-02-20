import os
import json
import torch
from marvin import *

optimizer = torch.optim.Adam(params, lr=0.01, betas=(0.85, 0.99), eps=1e-8)

start_step = 0
checkpoint_path = 'marvin_checkpoint.json'
if os.path.exists(checkpoint_path):
    print(f"Loading checkpoint from {checkpoint_path}")
    with open(checkpoint_path, 'r') as f:
        checkpoint = json.load(f)
    if len(checkpoint['params']) == len(params):
        with torch.no_grad():
            for p, d in zip(params, checkpoint['params']):
                p.copy_(torch.tensor(d))
        start_step = checkpoint['step']
    else:
        print("Vocabulary mismatch. Starting training from scratch.")

num_steps = 5000
for step in range(start_step, num_steps):
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = []
    
    for pos_id in range(n):
        token_id, target_id = tokens[pos_id], tokens[pos_id + 1]
        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax(logits)
        loss_t = -torch.log(probs[target_id])
        losses.append(loss_t)
        
    loss = sum(losses) / n

    optimizer.zero_grad()
    loss.backward()
    
    # linear learning rate decay
    for param_group in optimizer.param_groups:
        param_group['lr'] = 0.01 * (1 - step / num_steps)
        
    optimizer.step()

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.item():.4f}", end='\r')

if start_step < num_steps:
    print("\nSaving checkpoint...")
    with open(checkpoint_path, 'w') as f:
        json.dump({
            'params': [p.tolist() for p in params],
            'step': num_steps
        }, f)
