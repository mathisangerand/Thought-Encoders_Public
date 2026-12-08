"""Cleaning of FastText inputs (notebooks 04-07), as described in the report (sections 3.5 and 4.1).

Free-standing articles and linking words are removed, and elided articles (d', l', n') are
stripped from the word they are attached to. Multi-word inputs are then encoded by the callers as
the mean of their word vectors. The word list is the one tested in notebook 01 (`clean_sequences`);
unlike `clean_sequences`, the remaining words keep their case.
"""

STOPWORDS = {
    "de", "des", "du", "la", "le", "les",
    "un", "une", "à", "sur", "au", "par",
    "mon", "ton", "son", "ma", "ta", "sa",
    "mes", "tes", "ses", "nos", "vos", "leurs",
    "aux",
}
ELIDED = ("d'", "l'", "n'")


def remove_articles(text):
    """Return `text` without articles and linking words.

    If nothing is left (e.g. the input is "la"), the input is returned unchanged.
    """
    kept = []
    for word in text.replace("’", "'").split():
        low = word.lower()
        if low in STOPWORDS:
            continue
        for prefix in ELIDED:
            if low.startswith(prefix) and len(word) > len(prefix):
                word = word[len(prefix):]
                break
        kept.append(word)
    return " ".join(kept) if kept else text
