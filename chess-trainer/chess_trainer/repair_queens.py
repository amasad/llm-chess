"""Another 480 source games. All ten alternatives per five cases move a queen."""
from collections import Counter
import random
import json

from . import repair_data as data, repair_referee as ref
from .repair_data import WORK, ROOT, PACK, q, d, s, dumps_safe

SPEC = ROOT/"QWEN_REPAIR_SELECTIVITY.md"
MANIFEST = ROOT/"repair_queens.json"


def build():
    patterns = ref.packs()
    prior = {r["history"] for values in patterns.values() for r in values}
    pool = [dict(month=k, **r) for k in ("03", "04")
            for r in json.loads((WORK/(k+"_pool.json")).read_text())
            if r["history"] not in prior and r["piece"] == "Q"]
    seen = set(s.gate.load_pack()["holdout"]["position_fingerprints"])
    for group in patterns.values():
        for r in group:
            seen.add(data.key(d.board(r)))
            if "replies" in r:
                seen.update(data.key(b) for b in data.boards(r))
    for group in (json.loads(d.BOARDS.read_text())["packs"]["06"]["rows"],
                  json.loads(d.BOARDS.read_text())["packs"]["09"]["rows"],
                  json.loads(q.data.PAIRS.read_text())["rows"],
                  json.loads((ROOT/"qwen_edit_october.json").read_text())["rows"]):
        seen.update(data.key(d.board(row)) for row in group)
    rng = random.Random(271623)
    rng.shuffle(pool)
    sample, counts = [], Counter()
    for r in pool:
        a = r["actor"]
        if a not in "PBNRQ" or counts[a] == 96:
            continue
        root = d.board(r)
        keys = {data.key(root), *(data.key(b) for b in data.boards(r))}
        if len(keys) != 3 or keys & seen:
            continue
        if rng.random() < .5:
            r["moves"].reverse()
            r["replies"].reverse()
        r["transposed"] = data.transpose(root, r)
        data.validate(r)
        seen.update(keys)
        counts[a] += 1
        sample.append(r)
    print("queen cases", counts)
    if len(sample) != 480:
        raise ValueError("insufficient disjoint queen positions")
    tok = d.tokenizer()
    jobs = [job for row in sample for job in data.paired(tok, row)]
    path = WORK/"queen.json"
    path.write_text(dumps_safe(jobs, separators=(",",":")))
    q.seal(WORK/"queen_rows.json", sample)
    q.seal(MANIFEST, dict(source=q.digest(PACK), plan=q.digest(SPEC), inputs=q.digest(path),
                          cases=q.digest(WORK/"queen_rows.json"), count=dict(counts)))


if __name__ == "__main__":
    build()
