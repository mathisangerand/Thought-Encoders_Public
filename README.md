# Semantic encoders for spontaneous-thought reports: FastText, bi-encoders and language-model surprisal

Code from an M1 research internship (ENS Paris–PSL, Département d'études cognitives; Laboratoire de Sciences Cognitives et Psycholinguistique, 2026). The internship report is available on request.

In thought-sampling experiments, participants report their current thought in a word or a few words, and the reports are mapped into a semantic space. This code evaluates how faithfully different encoders represent such reports:

- **FastText** (static word vectors): item-level failures by input type (compound expressions, proper nouns and brands, acronyms, anglicisms).
- **Bi-encoder sentence embeddings** (MiniLM, MPNet, E5): agreement with FastText's consecutive distances, with and without preceding context.
- **Language-model surprisal** (causal: Qwen; masked: BERT): detection of theme boundaries in synthetic series, and of participant-defined cluster transitions in the experimental series.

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
