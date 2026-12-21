"""Independent 40k-node evaluations. No Stockfish output enters Qwen."""
import json
from concurrent.futures import ThreadPoolExecutor
import sys

from . import repair_data as data
from .repair_data import WORK, ROOT, PACK, q, s, d
from .run_status import RunStatus


def packs():
    doc = json.loads(PACK.read_text())
    if doc["cases"] != q.digest(WORK/"cases.json") or doc["flags"] != q.digest(s.RECEIPT):
        raise ValueError("mismatched histories")
    cases = json.loads((WORK/"cases.json").read_text())
    cases["flags"] = q.data.saved_boards()[0]
    return cases


def requests(section):
    cases = packs()
    if section == "cross":
        for i, row in enumerate(cases["03"][:256]):
            for j, b in enumerate(data.boards(row)):
                yield dict(index=i, branch=j, history=d.history(b), moves=row["moves"])
    elif section == "root":
        for i, row in enumerate(cases["08"]):
            yield dict(index=i, history=row["history"], moves=[])
    elif section in ("choices","joint"):
        choices = json.loads((WORK/(section+".json")).read_text())
        prior = json.loads((WORK/"choices_eval.json").read_text())["rows"] if section=="joint" else []
        reuse = {(x["pack"],x["index"]):x for x in prior}
        for pack in ("08", "flags"):
            for i, row in enumerate(cases[pack]):
                job = dict(index=i, pack=pack, history=row["history"],
                           moves=sorted(set(choices[pack][i].values())))
                if prior:
                    old = reuse[pack,i]
                    if old["history"] != row["history"]:
                        raise ValueError("wrong cached root")
                    job["after"] = {u:old["after"][u] for u in job["moves"] if u in old["after"]}
                yield job
    else:
        raise ValueError(section)


def evaluate(part):
    with d.engine() as sf:
        for row in part:
            b = d.board(row)
            us = b.turn
            if "pack" not in row:
                row["before"] = d.observe(sf, b, us)
            row.setdefault("after", {})
            for move in row["moves"]:
                if move in row["after"]:
                    continue
                b.push_uci(move)
                row["after"][move] = d.observe(sf, b, us)
                b.pop()
    return len(part)


def run(section):
    rows = list(requests(section))
    rs = RunStatus("qwen_repair_sf_"+section, kind="eval", total_steps=len(rows))
    try:
        groups = [rows[i:i+24] for i in range(0, len(rows), 24)]
        at = 0
        with ThreadPoolExecutor(6) as pool:
            for n in pool.map(evaluate, groups):
                at += n
                rs.update(step=at, phase=section)
        report = dict(pack=q.digest(PACK), engine=d.ENGINE, rows=rows)
        if section in ("choices","joint"):
            report["choices"] = q.digest(WORK/(section+".json"))
        if section == "joint":
            report["cache"] = q.digest(WORK/"choices_eval.json")
        q.seal(WORK/(section+"_eval.json"), report)
        rs.finish(note="cold evaluation, 40k nodes per position")
        print(section, len(rows), "judged")
    except BaseException as exc:
        rs.fail(str(exc))
        raise


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(arg)
