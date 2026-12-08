"""Word-level surprisal and hidden states from a causal language model (Qwen family).

Used by notebooks 06 and 07.

Surprisal of a word = sum (or mean) over its tokens t of -log p(t | all previous tokens).
A start token (the model's beginning-of-sequence token) is prepended to every series so that
the first word also has a left context; Qwen tokenizers do not add one themselves.
"""
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

class QWEN:
    
    def __init__(self, model_name="Qwen/Qwen2.5-0.5B", gpu: bool = False):
        
        if gpu:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

        # Padding must be on the right: word positions are counted from the start of each series.
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Start token prepended to every series (Qwen tokenizers add no BOS token).
        self.start_token_id = self.model.config.bos_token_id
        if self.start_token_id is None:
            self.start_token_id = self.tokenizer.bos_token_id
        if self.start_token_id is None:
            self.start_token_id = self.tokenizer.eos_token_id
        
        self.model.to(self.device)
        
        self.model.eval()   
        
    
    def tokenize_word_serie_batch(self, 
                            words_list_batch: list, 
                            display_token: bool = False
                            ):
        
        text_input_batch = []
        for words_list in words_list_batch:
            text_input_batch.append(' '.join(words_list))
    
        token_input = self.tokenizer(
            text_input_batch,
            padding = True,
            return_offsets_mapping=True,
            return_tensors="pt"
        )
        
        token_ids_batch = token_input['input_ids']       
        token_offsets_batch = token_input['offset_mapping']
        attention_mask_batch = token_input['attention_mask']

        # Prepend the start token (offset (0, 0), so it is not counted in any word)
        batch_size = token_ids_batch.shape[0]
        token_ids_batch = torch.cat(
            [torch.full((batch_size, 1), self.start_token_id, dtype=token_ids_batch.dtype), token_ids_batch], dim=1)
        token_offsets_batch = torch.cat(
            [torch.zeros((batch_size, 1, 2), dtype=token_offsets_batch.dtype), token_offsets_batch], dim=1)
        attention_mask_batch = torch.cat(
            [torch.ones((batch_size, 1), dtype=attention_mask_batch.dtype), attention_mask_batch], dim=1)
        
        word_offsets_batch = []
        for i, words_list in enumerate(words_list_batch):
            word_offsets = [(0, len(words_list[0]))]
            for k in range(1, len(words_list)):
                word_offsets.append((word_offsets[-1][1], word_offsets[-1][1]+ 1 + len(words_list[k])))
            word_offsets_batch.append(word_offsets)
                
            if display_token:
                print(f"--------------------------------------")
                print(f"{'Token ID':<12} | {'Token':<12} | {'Token STR':<12}")
                print(f"--------------------------------------")
                
                for tk in token_ids_batch[i,:]:
                    tk_id = tk.item() 
                    
                    token_str = self.tokenizer.convert_ids_to_tokens(tk_id)
                    word_str = self.tokenizer.decode(tk_id)
                    
                    print(f"{tk_id:<12} | {token_str:<12} | {word_str:<12}")
                print(f"--------------------------------------\n")
                
        word_offsets_batch = [torch.tensor(seq) for seq in word_offsets_batch]
        word_offsets_batch = torch.nn.utils.rnn.pad_sequence(word_offsets_batch, batch_first=True)
        
        nb_tokens_per_word_batch = []
        for i, words_list in enumerate(words_list_batch):
            word_offsets = word_offsets_batch[i]
            token_offsets = token_offsets_batch[i]

            nb_tokens_per_word = []

            for (w_start, w_end) in word_offsets:
                count = 0
                for (t_start, t_end) in token_offsets:
                    
                    if t_end == 0: # skip special tokens like padding (0,0)
                        continue

                    if t_start >= w_start and t_end <= w_end:
                        count += 1

                nb_tokens_per_word.append(count)

            nb_tokens_per_word_batch.append(torch.tensor(nb_tokens_per_word))
        
        return {
            "words_list_batch": words_list_batch,
            "text_input_batch": text_input_batch,
            "token_ids_batch": token_ids_batch,
            "attention_mask_batch": attention_mask_batch,
            "nb_tokens_per_word_batch": nb_tokens_per_word_batch,
            }

    def compute_surprisals(
        self, words_list_batch: list, 
        return_embedding: bool = False, 
        display_token: bool = False, 
        display_memory_gpu: bool = False
        ):
        
        # Get Tokens
        tokenisation_dict = self.tokenize_word_serie_batch(words_list_batch, display_token=display_token)
        token_ids_batch = tokenisation_dict["token_ids_batch"] # (batch_size, seq_len), position 0 = start token
        token_ids_batch = token_ids_batch.to(self.device)
        attention_mask_batch = tokenisation_dict["attention_mask_batch"].to(self.device)
        
        if display_memory_gpu:
            print(torch.cuda.memory_summary())
        
        print("#### TOKENISATION DONE ####\n")
        
        # Compute Predictions
        with torch.no_grad():
            outputs = self.model(
                token_ids_batch,
                attention_mask=attention_mask_batch,
                output_hidden_states=return_embedding
            )
        if return_embedding:
            # Shape: (n_layers, batch_size, seq_len, hidden_size)
            batch_embedding = torch.stack(outputs.hidden_states, dim=0).cpu()
            
        
        if display_memory_gpu:
            print(torch.cuda.memory_summary())
        
        print("#### INFERENCE DONE ####\n")

        # Get Probabilities
        logits = outputs.logits
        logits = outputs.logits.cpu()
        del outputs
        torch.cuda.empty_cache()
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1) # (batch_size, seq_len, vocab_size)
        
        # Extract Surprisals
        # token_surprisal[:, k] = surprisal of token k+1. Token 0 is the start token, so the k-th
        # word token (k counted from 0 after the start token) has its surprisal at index k.
        target_ids = token_ids_batch.cpu()[:, 1:]
        pred_log_probs = log_probs[:, :-1, :]
        token_surprisal = -pred_log_probs.gather(
            2, target_ids.unsqueeze(-1)
        ).squeeze(-1) 
        
        # Map tokens to words
        nb_tokens_per_word_batch = tokenisation_dict["nb_tokens_per_word_batch"]
        
        word_surprisals_batch_mean = []
        word_surprisals_batch_sum = []
        word_embeddings_batch = []  # (batch_size,) → each: (n_words, n_layers, hidden_size)

        for batch, nb_tokens_per_word in enumerate(nb_tokens_per_word_batch):

            word_surprisals_mean = []
            word_surprisals_sum = []
            word_embeddings = []  # will hold one tensor per word: (n_layers, hidden_size)
            cursor = 0  # index of the word's first token, counted after the start token

            for nb_tokens in nb_tokens_per_word:

                nb_tokens = nb_tokens.item()  # tensor → int

                if nb_tokens == 0:
                    # padding case
                    word_surprisals_mean.append(torch.tensor(float("nan")))
                    word_surprisals_sum.append(torch.tensor(float("nan")))
                    if return_embedding:
                        # NaN embedding for padding: (n_layers, hidden_size)
                        n_layers, _, _, hidden_size = batch_embedding.shape
                        word_embeddings.append(
                            torch.full((n_layers, hidden_size), float("nan"))
                        )
                    continue

                start = cursor
                end = cursor + nb_tokens

                # --- Surprisal mapping ---
                # word tokens are at positions start+1 .. end in the input; their surprisals
                # are at indices start .. end-1 of token_surprisal
                word_tokens = token_surprisal[batch, start:end]
                word_surprisals_mean.append(word_tokens.mean())
                word_surprisals_sum.append(word_tokens.sum())

                # --- Embedding mapping ---
                # batch_embedding shape: (n_layers, batch_size, seq_len, hidden_size)
                # Slice the tokens for this word across all layers, then average over tokens
                # token_embeds shape: (n_layers, nb_tokens, hidden_size)
                if return_embedding:
                    # +1: position 0 of the hidden states is the start token
                    token_embeds = batch_embedding[:, batch, start + 1:end + 1, :]
                    # Average over the token dimension → (n_layers, hidden_size)
                    word_embed = token_embeds.mean(dim=1)
                    word_embeddings.append(word_embed)

                cursor = end  # move forward

            word_surprisals_batch_mean.append(torch.stack(word_surprisals_mean))
            word_surprisals_batch_sum.append(torch.stack(word_surprisals_sum))
            if return_embedding:
                # Stack into (n_words, n_layers, hidden_size)
                word_embeddings_batch.append(torch.stack(word_embeddings))

        print("#### TOKEN TO WORD MAPPING DONE ####\n")
        
        if return_embedding:
            return {
                "word_surprisals_mean": word_surprisals_batch_mean,
                "word_surprisals_sum": word_surprisals_batch_sum,
                "token_surprisal": token_surprisal,            # (batch_size, seq_len - 1); index k = token k+1
                "token_embeddings": batch_embedding,           # token-level: (n_layers, batch_size, seq_len, hidden_size), position 0 = start token
                "word_embeddings": word_embeddings_batch      # word-level:  (batch_size,) list of (n_words, n_layers, hidden_size)
            }
        else:
            return {
                "word_surprisals_mean": word_surprisals_batch_mean,
                "word_surprisals_sum": word_surprisals_batch_sum,
                "token_surprisal": token_surprisal,
            }
