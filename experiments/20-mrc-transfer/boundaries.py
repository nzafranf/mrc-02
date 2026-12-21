"""Question-conditioned boundary check on archived predictions, without inference."""
import re

import sys
from prepare import ROOT

sys.path.insert(0, str(ROOT.parent))
from scoring_script import normalize_answer


NUM = re.compile(r"(?:\d+(?:[.,]\d+)*|nol|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|"
                 r"sepuluh|sebelas|seratus|seribu|belas|puluh|ratus|ribu|juta|miliar|triliun)")


def shorten(question, answer):
    """Return an original substring. A missing answer remains missing."""
    q = set(normalize_answer(question).split())
    if len(answer.split()) < 2:
        return answer
    leading, rest = answer.split(None, 1)
    word = leading.casefold()
    if q & {"berapa", "berapakah"}:
        number, last = answer.rsplit(None, 1)
        if last.casefold() in q and all(NUM.fullmatch(w.casefold()) for w in number.split()):
            return number
        if word == "sekitar" and all(NUM.fullmatch(w.casefold()) for w in rest.split()):
            return rest
    if q & {"kapan", "kapankah", "tahun"}:
        if word == "sejak" and "sejak" in q:
            return rest
        if word == "tahun" and re.fullmatch(r"\d{3,4}", rest):
            return rest
    if q & {"mengapa", "kenapa"} and word in {"karena", "untuk"}:
        return rest
    if q & {"siapa", "siapakah"} and not q & {"saja", "dan"}:
        if word == "beberapa":
            return rest
        if answer.count(",") == 1 and " dan " not in answer.casefold():
            name = answer.split(",")[1].strip()
            if len(name.split()) >= 2 and all(w[0].isupper() for w in name.split()):
                return name
    if "apa" in q and word in q and word.isalpha() and rest[0].isupper():
        return rest
    return answer
