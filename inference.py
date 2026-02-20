import os
import json
import torch
from marvin import *

checkpoint_path = 'marvin_checkpoint.json'
if os.path.exists(checkpoint_path):
    print(f"Loading checkpoint from {checkpoint_path}")
    with open(checkpoint_path, 'r') as f:
        checkpoint = json.load(f)
    if len(checkpoint['params']) == len(params):
        with torch.no_grad():
            for p, d in zip(params, checkpoint['params']):
                p.copy_(torch.tensor(d))
    else:
        print("Vocabulary mismatch. Will use untrained weights.")

temperature = 0.1
print("\n--- inference (interactive QA) ---")
print("Type your question and press Enter. Leave empty to quit.")

with torch.no_grad():
    while True:
        try:
            user_input = input("User: ")
        except EOFError:
            break
        if not user_input:
            break
        
        user_input = user_input.strip().lower()
        
        prompt = f"q:{user_input} a:"
        tokens_prompt = [BOS] + [uchars.index(ch) for ch in prompt if ch in uchars]
        
        keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
        
        for pos_id, token_id in enumerate(tokens_prompt[:-1]):
            logits = gpt(token_id, pos_id, keys, values)
            
        token_id = tokens_prompt[-1]
        pos_id = len(tokens_prompt) - 1
        
        sample = []
        while pos_id < block_size:
            logits = gpt(token_id, pos_id, keys, values)
            probs = softmax(logits / temperature)
            token_id = torch.multinomial(probs, 1).item()
            if token_id == BOS:
                break
            char = uchars[token_id]
            sample.append(char)
            
            if "".join(sample).endswith(" q:"):
                sample = sample[:-3]
                break
                
            pos_id += 1
            
        print(f"Marvin: {''.join(sample).strip()}")
