# Data

The experimental data are not public. The files here are invented and only show the formats the notebooks read.

## `example_items.json` (notebook 01)

A JSON object with the item lists of notebook 01, sections 1, 2, 3 and 6:

| Key | Type | Content |
|---|---|---|
| `mot_composes_original`, `mot_composes` | object | expression (without / with articles) → list of related words |
| `acronym_dataset` | object | acronym → list of related words |
| `full_forms_dict` | object | acronym → expansion |
| `countries`, `places`, `brands`, `personnalitees`, `fictions`, `noms_perso` | list | names by category (`noms_perso` is not tested) |
| `dataset` | object | name → list of related words |
| `categorize_names_lists` | object | category (`country`, `place`, `brand`, `personality`, `fiction`) → list of names, used by `categorize_names` |
| `data` | object | English word → list of related words |
| `french_equivalents` | object | English word → French equivalent |

To reproduce the report, point `ITEMS_PATH` to the private item file (keep it under `data/private/`, which is git-ignored).

## `example_participants/` (notebook 07)

One CSV per participant, named `<participant number>_<anything>.csv`. Columns read by the code:

| Column | Content |
|---|---|
| `Transcription_Corrigee_Main` (fallback: `Transcription_Corrigee`) | the corrected report (a word or a short expression) |
| `Serie_Index` | series number; rows with `Entrainement` (training series) are dropped |
| `Clusters` | cluster label assigned by the participant (empty if none) |
| `Timing_mot` | report time within the series (used by notebooks 02–03) |

Rows are read in file order within each series.

## Notebooks 02–03

Same CSV format, but one folder per participant inside `DATA_ROOT_DIR`. Each folder is named `<participant number>_...` and holds one CSV named `<participant number>_....csv`.
