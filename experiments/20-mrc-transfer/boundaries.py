"""Question-conditioned boundary check on archived predictions, without inference."""
import json
import re

from evaluate import baseline, course, metrics, reader, value
from prepare import restore


NUM = re.compile(r"(?:\d+(?:[.,]\d+)*|nol|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|"
                 r"sepuluh|sebelas|seratus|seribu|belas|puluh|ratus|ribu|juta|miliar|triliun)")


def shorten(question, answer):
    """Return an original substring. A missing answer remains missing."""
    q = set(course.normalize_answer(question).split())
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


def compare(name, split, ref):
    preds = {r["id"]: shorten(r["question"], ref[r["id"]]) for r in split}
    changes = []
    for row in split:
        k = row["id"]
        if preds[k] != ref[k]:
            if preds[k] not in ref[k] or not course.normalize_answer(preds[k]):
                raise ValueError("Must only shorten nonempty spans")
            changes.append(value(row, preds[k]) - value(row, ref[k]))
    return dict(changed=len(changes), wins=sum(x > 0 for x in changes),
                losses=sum(x < 0 for x in changes), **metrics(name, split, preds, ref))


if __name__ == "__main__":
    base = reader()
    for name, split in restore().items():
        print(name, json.dumps(compare(name, split, baseline(name, split, base))))
