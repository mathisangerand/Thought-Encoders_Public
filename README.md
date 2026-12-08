# Semantic encoders for spontaneous-thought reports: FastText, bi-encoders and language-model surprisal

Code from an M1 research internship (ENS Paris–PSL, Département d'études cognitives; Laboratoire de Sciences Cognitives et Psycholinguistique, 2026). The internship report is available on request.

In thought-sampling experiments, participants report their current thought in a word or a few words, and the reports are mapped into a semantic space. This code evaluates how faithfully different encoders represent such reports:

- **FastText** (static word vectors): item-level failures by input type (compound expressions, proper nouns and brands, acronyms, anglicisms).
- **Bi-encoder sentence embeddings** (MiniLM, MPNet, E5): agreement with FastText's consecutive distances, with and without preceding context.
- **Language-model surprisal** (causal: Qwen; masked: BERT): detection of theme boundaries in synthetic series, and of participant-defined cluster transitions in the experimental series.

> This version includes corrections made after the report (see [Corrections](#corrections)). Numbers obtained with it differ from those in the report.

## Contents

| Notebook | Report | Runs on public material? |
|---|---|---|
| `01_fasttext_item_level_tests.ipynb` | §4.1, Figures 1–4 | Yes, with the invented items in `data/example_items.json` |
| `02_biencoders_vs_fasttext.ipynb` | §4.2, Figures 5A, 6A | No: needs the experimental data |
| `03_e5_with_context.ipynb` | §4.2, Figures 5B, 6B | No: needs the experimental data and the outputs of 02 |
| `04_clean_synthetic_six_signals.ipynb` | §4.3.1 (clean single-word set), Figure 7 | Yes |
| `05_synthetic_boundaries_bert.ipynb` | §4.3.1, Tables 1–3 | Yes |
| `06_synthetic_boundaries_qwen.ipynb` | §4.3.1, Tables 4–9 | Yes |
| `07_experimental_clusters.ipynb` | §4.3.2, Table 10, Figure 8 | Yes, with the invented series in `data/example_participants/` |

Modules:
- `qwen_models.py`: word-level surprisal and hidden states from a causal LM (notebooks 06, 07).
- `bert_surprisal.py`: word-level pseudo-log-likelihood surprisal from a masked LM (notebook 05).
- `models_semantic.py`: model loaders and per-word masked-LM surprisal (notebook 04).
- `text_preprocessing.py`: removal of articles before FastText (notebooks 04–07).

Each notebook starts with a short description and a **Settings** cell (paths, model names, `SEED`). Edit only that cell. `data/` holds invented example inputs in the format of the private data (see `data/README.md`).

## Setup

Tested with Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install jupyterlab
```

- **FastText vectors.** Download the French Common Crawl vectors `cc.fr.300.bin` from https://fasttext.cc/docs/en/crawl-vectors.html (about 7 GB unzipped; licence CC BY-SA 3.0) and set `FASTTEXT_MODEL_PATH`.
- **Transformer models** are downloaded from Hugging Face on first use: `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2-0.5B`, `bert-base-multilingual-cased`, `bert-base-multilingual-uncased`, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` and `intfloat/multilingual-e5-large`. See each model card for its licence.
- A GPU is optional (`USE_GPU` in the settings). On CPU, notebook 05 takes several hours at full size.
- `SEED = 0` by default: series generation, permutations and bootstraps are reproducible. `SEED = None` leaves them unseeded.

## Data

The experimental data (verbal reports from a thought-sampling experiment) are not public, and neither are any results derived from them. This repository contains only code and invented example inputs.

- Notebook 07 reads one CSV per participant; notebooks 02–03 read one folder per participant. Formats are described in `data/README.md`.
- The items tested in sections 1, 2, 3 and 6 of notebook 01 were reported by participants. The notebook reads them from a JSON file (`ITEMS_PATH`); `data/example_items.json` has the same structure with invented items.
- Outputs (pickles, arrays, heatmaps) are written to `outputs/`, which is git-ignored.

## Corrections

Changes made after the report. They change the results.

**Bugs**
1. **Causal-LM surprisal was shifted by one token** (`qwen_models.QWEN`, `compute_text_surprisal` in notebook 04).
   - Before: each word received the surprisal of its tokens 2..n plus the first token of the next word. For a one-token word, that is the next word's surprisal.
   - Now: the model's start token is prepended to every series, and each word gets the surprisal of exactly its own tokens. The first word is conditioned on the start token.
   - `QWEN` also forces right padding, passes the attention mask, and no longer mixes CPU and GPU tensors.
   - In notebook 04, the mean over tokens is divided by the same token count as the sum. Before, it used the token count of the word without its leading space.
2. **Boundary panels of the plots** (`full_visual_analysis`, notebooks 04–06).
   - Distance signals have one value per step. Their boundary index is now the step that arrives at the new theme, in the violin, Δ, ROC and effect-size panels; before, these panels marked the step after it.
   - In the sequence profile, surprisal curves were drawn one position too far to the right.
3. **Permutation test of Table 10** (`evaluate_cluster_signal`, notebook 07). It now permutes the labels once per draw and is two-sided, like the t and Mann–Whitney tests. Before, it drew two independent permutations and was one-sided.
4. **BERT on the first word** (notebook 04): the masked input no longer contains the masked word itself.
5. **Multi-word items in notebook 04.** Boundaries are counted in words, so `generate_sequences` now rejects multi-word items instead of producing shifted boundaries.
6. **Participant loader** (notebooks 02–03).
   - The participant number now comes from the folder name, not from fixed characters of the path.
   - Files are looked up by participant number, not by list position.
   - The 14 participants who did not follow the instructions are excluded (`EXCLUDED`), as in the report. Before, the first 48 files were used.
7. **Notebook 07 data handling.**
   - Malformed CSV rows are reported (`on_bad_lines="warn"`); before, they were skipped silently.
   - A file that cannot be read stops the run instead of being skipped.
   - Qwen embeddings are kept one row per word; before, all-NaN rows were dropped, which could misalign words and embeddings.

**Code aligned with the report text**
- FastText inputs have articles, linking words and elided *d'/l'/n'* removed before averaging the word vectors (notebooks 04–07; `text_preprocessing.py`).
- Notebook 06 uses `Qwen/Qwen2.5-0.5B`, the model named in the captions of Tables 4–9.
- Notebook 04 shuffles words within themes as well as the order of themes.
- Notebook 03 computes both E5 context variants (`E5_CONTEXT_MODE`). The BERT context variant, not in the report, is optional (`RUN_BERT_VARIANT`).
- Notebook 07: the layer band of Figure 8 is a setting (`LAYER_BAND`).

**Still different from the report**
- Notebook 04 keeps the models of the original run, `Qwen/Qwen2-0.5B` and `bert-base-multilingual-uncased`.
- The FastText reference of notebooks 02–03 and the tests of notebook 01 are unchanged. Notebook 01 tests the preprocessing options themselves.
- The local baseline window is 9 items in notebook 04 and 3 in notebooks 05–06.

## How the code was checked

- **Small local models.** Each correction has a test run with small local stand-in models. The same tests fail on the code used for the report.
  - Per-word surprisal equals an independent computation, alone or in a padded batch.
  - Embeddings match each word's tokens.
  - The permutation p-values agree with `scipy.stats.permutation_test`.
  - Plot boundaries fall on the boundary words for both signal types.
  - The loader maps participant numbers correctly for any path length.
- **Unchanged functions.** All functions other than the corrected ones are unchanged, as an AST comparison confirms.
- **Notebooks and imports.** All seven notebooks run top to bottom with the stand-in models and the example data, and two runs with `SEED = 0` give identical tables. All imports resolve in a fresh environment built from `requirements.txt`.
- **Not done here:** runs with the real models or the real data. Numbers for the report's tables have to be recomputed.

## References

- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching word vectors with subword information. *TACL*, 5, 135–146.
- Grave, E., Bojanowski, P., Gupta, P., Joulin, A., & Mikolov, T. (2018). Learning word vectors for 157 languages. *LREC*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP*.
- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 text embeddings: A technical report. arXiv:2402.05672.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*.
- Salazar, J., Liang, D., Nguyen, T. Q., & Kirchhoff, K. (2020). Masked language model scoring. *ACL*.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.

## Licence

MIT, see `LICENSE`. The FastText vectors and the transformer models are not included and keep their own licences.
