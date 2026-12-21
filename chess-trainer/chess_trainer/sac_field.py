"""Fresh ordinary and two-choice safety panels, preserving complete histories."""
import json
import random

from . import repair_referee, repair_data as prior
from .sac_pairs import d, q, s, key, WORK


def seen_boards():
    seen = set(s.gate.load_pack()["holdout"]["position_fingerprints"])
    earlier = repair_referee.packs()
    earlier["queens"] = json.loads((prior.WORK/"queen_rows.json").read_text())
    for group in earlier.values():
        for r in group:
            seen.add(key(d.board(r)))
            if "replies" in r:
                seen.update(key(b) for b in prior.boards(r))
    for group in (json.loads(d.BOARDS.read_text())["packs"]["06"]["rows"],
                  json.loads(d.BOARDS.read_text())["packs"]["09"]["rows"],
                  json.loads(q.data.PAIRS.read_text())["rows"],
                  json.loads((prior.ROOT/"qwen_edit_october.json").read_text())["rows"]):
        seen.update(key(d.board(r)) for r in group)
    return seen


def build():
    rng = random.Random(19849)
    seen = seen_boards()
    field, crossed = [], []
    # The first 512 ordinary positions in August were used last time.
    for i,b in d.games(prior.WORK/"08.zst",prior.SHA["08"]):
        if i < 1000 or key(b) in seen:
            continue
        if len(field)<768:
            seen.add(key(b))
            field.append(dict(history=d.history(b),i=i))
            continue
        row=next((v for v in prior.gen.cases(b,rng) if v["piece"]=="Q" and not v["rank"]),None)
        if row is None:
            continue
        if rng.random()<.5:
            row["replies"].reverse()
            row["moves"].reverse()
        keys={key(b),*(key(z) for z in prior.boards(row))}
        if seen&keys or len(keys)!=3:
            continue
        seen.update(keys)
        row.update(i=i)
        crossed.append(row)
        if len(crossed)==384:
            break
    if len(field)!=768 or len(crossed)!=384:
        raise ValueError("incomplete field")
    q.seal(WORK/"field.json",dict(ordinary=field,crossed=crossed))
    print(len(field),len(crossed),field[0]["i"],crossed[-1]["i"])


if __name__=="__main__":
    build()
