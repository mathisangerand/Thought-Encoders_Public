"""Helpers used by notebook 04: model loaders and a per-word masked-LM surprisal.
"""
# IMPORT MODULES

import numpy as np
import fasttext

import torch

import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    AutoModelForCausalLM
)

# -----------------------------
# Utility functions
# -----------------------------

def cosine_dist(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_subtokens(tokenizer, word):
    ids = tokenizer(word, add_special_tokens=False)["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return ids, tokens

def inspect_tokens(tokenizer, input_ids):
    # Remove batch dimension if present
    if len(input_ids.shape) > 1:
        input_ids = input_ids[0]

    # Convert to Python list
    ids = input_ids.tolist()

    # Convert IDs -> tokens (strings)
    tokens = tokenizer.convert_ids_to_tokens(ids)

    print("ID  ->  TOKEN")
    print("-" * 30)
    for i, t in zip(ids, tokens):
        print(f"{i:<5} -> {t}")

    # Also show reconstructed text
    decoded = tokenizer.decode(ids)
    print("Decoded text: ", decoded)

def bert_word_surprisal(model, tokenizer, text_with_mask, word,
                        display_tokens=False,
                        return_embedding=False):

    model.eval()

    word_ids = tokenizer(word, add_special_tokens=False)["input_ids"]
    word_tokens = tokenizer.convert_ids_to_tokens(word_ids)

    inputs = tokenizer(text_with_mask, return_tensors="pt")
    input_ids = inputs["input_ids"][0]

    if display_tokens:
        inspect_tokens(tokenizer, input_ids)

    mask_idx = (input_ids == tokenizer.mask_token_id).nonzero(as_tuple=True)[0].item()

    # ------------------------------------------------------------
    # Replace [MASK] with actual word tokens (for scoring)
    # ------------------------------------------------------------
    new_input = torch.cat([
        input_ids[:mask_idx],
        torch.tensor(word_ids),
        input_ids[mask_idx + 1:]
    ])

    token_surprisals = []

    # ------------------------------------------------------------
    # SURPRISAL
    # ------------------------------------------------------------
    for i, token_id in enumerate(word_ids):

        temp_input = new_input.clone()
        temp_input[mask_idx + i] = tokenizer.mask_token_id

        with torch.no_grad():
            outputs = model(temp_input.unsqueeze(0))

        logits = outputs.logits[0, mask_idx + i]
        log_probs = F.log_softmax(logits, dim=-1)

        token_surprisals.append(-log_probs[token_id])

    token_surprisals = torch.stack(token_surprisals)

    result = {
        "tokens": word_tokens,
        "sum_surprisal": token_surprisals.sum().item(),
        "mean_surprisal": token_surprisals.mean().item()
    }

    # ------------------------------------------------------------
    # EMBEDDING OF PREVIOUS WORD
    # ------------------------------------------------------------
    if return_embedding:

        with torch.no_grad():
            outputs = model(new_input.unsqueeze(0),
                            output_hidden_states=True)

        # last layer hidden states: (1, seq_len, hidden_dim)
        hidden_states_item = np.array([
            t.detach().cpu().to(torch.float32).numpy()
            for t in outputs.hidden_states
        ])
        hidden_states_item = hidden_states_item.squeeze()

        # --------------------------------------------------------
        # Find word BEFORE MASK
        # We take tokens immediately preceding mask_idx
        # --------------------------------------------------------

        prev_idx = mask_idx - 1

        # move backwards to include full word (handle subwords)
        start = prev_idx
        while start > 0 and not tokenizer.convert_ids_to_tokens([new_input[start]])[0].startswith("▁") \
                        and not tokenizer.convert_ids_to_tokens([new_input[start]])[0].startswith("Ġ"):

            start -= 1

        # embedding = mean pooling over previous word tokens
        prev_word_embedding = hidden_states_item[:,start:mask_idx,:].mean(axis=1)

        result["hidden_states"] = prev_word_embedding

    return result

# -----------------------------
# FastText (Static Model)
# -----------------------------
    
def load_fasttext(model_name:str = 'cc.fr.300.bin'):
    return fasttext.load_model(model_name)

# -----------------------------
# BERT (Masked LM)
# -----------------------------

class BertPredictor:
    def __init__(self, model_name="bert-base-multilingual-uncased"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        self.model.eval()

    
# -----------------------------
# Qwen (Causal LM)
# -----------------------------

class QwenPredictor:
    def __init__(self, model_name="Qwen/Qwen2-0.5B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

        
