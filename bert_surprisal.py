"""Word-level pseudo-log-likelihood surprisal and hidden states from a masked language model (BERT family).

Used by notebook 05.
"""
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
)

class BERT:
    """
    Word-level surprisal and embedding extraction with a masked LM (BERT family).

    Key differences vs. the causal (QWEN) version:
      * Surprisal is the pseudo-log-likelihood (PLL, Salazar et al. 2020):
        each token is masked one at a time and its log-probability is read
        at the masked position. One forward pass *per token* is required,
        so passes are batched in chunks (`chunk_size`).
      * No logits/target shift: surprisal[t] corresponds to token t directly.
      * [CLS] / [SEP] / [PAD] are excluded via explicit per-word token
        indices (computed from offset mappings), instead of a count+cursor.
      * attention_mask is always passed to the model (mandatory for a
        bidirectional model with padding).
    """

    def __init__(self,
                 model_name: str = "bert-base-uncased",
                 gpu: bool = False,
                 chunk_size: int = 32):
        # For French stimuli, prefer e.g. "camembert-base" or
        # "bert-base-multilingual-cased" (same API).

        if gpu:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        self.mask_token_id = self.tokenizer.mask_token_id
        if self.mask_token_id is None:
            raise ValueError(
                f"{model_name} has no [MASK] token: it is not a masked LM."
            )

        # number of masked sequences sent through the model at once
        self.chunk_size = chunk_size

    # ------------------------------------------------------------------ #
    #                            TOKENIZATION                            #
    # ------------------------------------------------------------------ #

    def tokenize_word_serie_batch(self,
                                  words_list_batch: list,
                                  display_token: bool = False):

        text_input_batch = [' '.join(words_list)
                            for words_list in words_list_batch]

        token_input = self.tokenizer(
            text_input_batch,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt"
        )

        token_ids_batch = token_input['input_ids']            # (B, L)
        attention_mask_batch = token_input['attention_mask']  # (B, L)
        token_offsets_batch = token_input['offset_mapping']   # (B, L, 2)

        # ---- character offsets of each word inside the joined string ----
        # words_list = ['maisons', 'chien', 'colle']
        # text_input = 'maisons chien colle'
        # word_offsets = [(0, 7), (7, 13), (13, 19)]  (each span includes
        # the leading space of non-initial words, matching tokenizer offsets)
        word_offsets_batch = []
        for words_list in words_list_batch:
            word_offsets = [(0, len(words_list[0]))]
            for k in range(1, len(words_list)):
                prev_end = word_offsets[-1][1]
                word_offsets.append((prev_end, prev_end + 1 + len(words_list[k])))
            word_offsets_batch.append(word_offsets)

        # ---- explicit token indices per word -----------------------------
        # Robust replacement for the count+cursor logic: special tokens
        # ([CLS], [SEP], [PAD]) all have offsets (0, 0) and are skipped,
        # and there is no positional shift to track for a masked LM.
        token_indices_per_word_batch = []
        for b, words_list in enumerate(words_list_batch):
            token_offsets = token_offsets_batch[b]
            indices_per_word = []
            for (w_start, w_end) in word_offsets_batch[b]:
                idx = []
                for j, (t_start, t_end) in enumerate(token_offsets.tolist()):
                    if t_end == 0:  # special / padding token
                        continue
                    if t_start >= w_start and t_end <= w_end:
                        idx.append(j)
                indices_per_word.append(torch.tensor(idx, dtype=torch.long))
            token_indices_per_word_batch.append(indices_per_word)

            if display_token:
                print(f"--------------------------------------")
                print(f"{'Token ID':<12} | {'Token':<12} | {'Token STR':<12}")
                print(f"--------------------------------------")
                for tk in token_ids_batch[b, :]:
                    tk_id = tk.item()
                    token_str = self.tokenizer.convert_ids_to_tokens(tk_id)
                    word_str = self.tokenizer.decode(tk_id)
                    print(f"{tk_id:<12} | {token_str:<12} | {word_str:<12}")
                print(f"--------------------------------------\n")

        nb_tokens_per_word_batch = [
            torch.tensor([len(idx) for idx in indices_per_word])
            for indices_per_word in token_indices_per_word_batch
        ]

        return {
            "words_list_batch": words_list_batch,
            "text_input_batch": text_input_batch,
            "token_ids_batch": token_ids_batch,
            "attention_mask_batch": attention_mask_batch,
            "token_offsets_batch": token_offsets_batch,
            "word_offsets_batch": word_offsets_batch,
            "token_indices_per_word_batch": token_indices_per_word_batch,
            "nb_tokens_per_word_batch": nb_tokens_per_word_batch,
        }

    # ------------------------------------------------------------------ #
    #                   PSEUDO-LOG-LIKELIHOOD SURPRISAL                  #
    # ------------------------------------------------------------------ #

    def _compute_token_pll_surprisals(self,
                                      token_ids_batch: torch.Tensor,
                                      attention_mask_batch: torch.Tensor,
                                      token_offsets_batch: torch.Tensor):
        """
        PLL surprisal of every real (non-special, non-pad) token.

        For each maskable position, a copy of its sequence is created with
        that position replaced by [MASK]; the log-probability of the true
        token is read at that position. All masked copies are processed in
        chunks of size `self.chunk_size`.

        Returns:
            token_surprisal: (B, L) tensor, NaN at special/pad positions.
        """
        B, L = token_ids_batch.shape

        # ---- enumerate maskable positions --------------------------------
        # (offsets == (0,0) <=> [CLS]/[SEP]/[PAD] -> excluded)
        jobs = []  # list of (batch_idx, position)
        for b in range(B):
            for j in range(L):
                if token_offsets_batch[b, j, 1].item() == 0:
                    continue
                jobs.append((b, j))

        token_surprisal = torch.full((B, L), float("nan"))

        # ---- chunked forward passes over masked copies --------------------
        with torch.no_grad():
            for start in range(0, len(jobs), self.chunk_size):
                chunk = jobs[start:start + self.chunk_size]

                masked_inputs = []
                attn_masks = []
                positions = []
                true_ids = []
                for (b, j) in chunk:
                    seq = token_ids_batch[b].clone()
                    true_ids.append(seq[j].item())
                    seq[j] = self.mask_token_id
                    masked_inputs.append(seq)
                    attn_masks.append(attention_mask_batch[b])
                    positions.append(j)

                masked_inputs = torch.stack(masked_inputs).to(self.device)
                attn_masks = torch.stack(attn_masks).to(self.device)

                outputs = self.model(
                    input_ids=masked_inputs,
                    attention_mask=attn_masks
                )

                # only the logits at the masked positions are needed
                rows = torch.arange(len(chunk), device=self.device)
                cols = torch.tensor(positions, device=self.device)
                masked_logits = outputs.logits[rows, cols, :]      # (chunk, V)
                log_probs = F.log_softmax(masked_logits, dim=-1)   # (chunk, V)

                true_ids_t = torch.tensor(true_ids, device=self.device)
                surps = -log_probs.gather(1, true_ids_t.unsqueeze(1)).squeeze(1)
                surps = surps.cpu()

                for k, (b, j) in enumerate(chunk):
                    token_surprisal[b, j] = surps[k]

                del outputs
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

        return token_surprisal

    # ------------------------------------------------------------------ #
    #                          MAIN ENTRY POINT                          #
    # ------------------------------------------------------------------ #

    def compute_surprisals(self,
                           words_list_batch: list,
                           return_embedding: bool = False,
                           display_token: bool = False,
                           display_memory_gpu: bool = False):

        # ---- tokenization --------------------------------------------------
        tok = self.tokenize_word_serie_batch(words_list_batch,
                                             display_token=display_token)
        token_ids_batch = tok["token_ids_batch"]
        attention_mask_batch = tok["attention_mask_batch"]
        token_offsets_batch = tok["token_offsets_batch"]
        token_indices_per_word_batch = tok["token_indices_per_word_batch"]

        if display_memory_gpu and self.device.type == "cuda":
            print(torch.cuda.memory_summary())

        print("#### TOKENISATION DONE ####\n")

        # ---- embeddings: one UNMASKED forward pass -------------------------
        # (standard usage for BERT representations; bidirectional context)
        batch_embedding = None
        if return_embedding:
            with torch.no_grad():
                outputs = self.model(
                    input_ids=token_ids_batch.to(self.device),
                    attention_mask=attention_mask_batch.to(self.device),
                    output_hidden_states=True
                )
            # (n_layers + 1, B, L, H)  -- index 0 = embedding layer
            batch_embedding = torch.stack(outputs.hidden_states, dim=0).cpu()
            del outputs
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # ---- surprisals: pseudo-log-likelihood -----------------------------
        token_surprisal = self._compute_token_pll_surprisals(
            token_ids_batch, attention_mask_batch, token_offsets_batch
        )  # (B, L), NaN at special/pad positions

        if display_memory_gpu and self.device.type == "cuda":
            print(torch.cuda.memory_summary())

        print("#### INFERENCE DONE ####\n")

        # ---- token -> word mapping -----------------------------------------
        word_surprisals_batch_mean = []
        word_surprisals_batch_sum = []
        word_embeddings_batch = []  # (B,) -> each: (n_words, n_layers, H)

        for b, indices_per_word in enumerate(token_indices_per_word_batch):

            word_surprisals_mean = []
            word_surprisals_sum = []
            word_embeddings = []

            for idx in indices_per_word:

                if idx.numel() == 0:
                    # word truncated away or empty (should not happen with
                    # short stimuli, kept for safety / parity with padding)
                    word_surprisals_mean.append(torch.tensor(float("nan")))
                    word_surprisals_sum.append(torch.tensor(float("nan")))
                    if return_embedding:
                        n_layers = batch_embedding.shape[0]
                        hidden_size = batch_embedding.shape[-1]
                        word_embeddings.append(
                            torch.full((n_layers, hidden_size), float("nan"))
                        )
                    continue

                # --- surprisal mapping: direct indexing, no shift ---
                word_tokens = token_surprisal[b, idx]
                word_surprisals_mean.append(word_tokens.mean())
                word_surprisals_sum.append(word_tokens.sum())

                # --- embedding mapping ---
                # batch_embedding: (n_layers, B, L, H)
                # -> token_embeds: (n_layers, nb_tokens, H)
                # -> mean over tokens: (n_layers, H)
                if return_embedding:
                    token_embeds = batch_embedding[:, b, idx, :]
                    word_embeddings.append(token_embeds.mean(dim=1))

            word_surprisals_batch_mean.append(torch.stack(word_surprisals_mean))
            word_surprisals_batch_sum.append(torch.stack(word_surprisals_sum))
            if return_embedding:
                word_embeddings_batch.append(torch.stack(word_embeddings))

        print("#### TOKEN TO WORD MAPPING DONE ####\n")

        result = {
            "word_surprisals_mean": word_surprisals_batch_mean,
            "word_surprisals_sum": word_surprisals_batch_sum,
            "token_surprisal": token_surprisal,  # (B, L), NaN on specials/pad
        }
        if return_embedding:
            result["token_embeddings"] = batch_embedding   # (n_layers, B, L, H)
            result["word_embeddings"] = word_embeddings_batch
        return result
