"""The commentary-dose sweep's pre-registered rule, supply gate and token math.

The rule has to survive a multi-hour campaign's last five minutes, so it is
exercised here on synthetic bench numbers: the incumbent 8% control keeps the
builder default unless a higher dose beats it on sampled match beyond the
noise band AND clears both secondary guards (CoT interface vs the parent, and
the shipped always-score argmax policy). The supply gate is checked separately
because refusing an unbuildable dose has to happen BEFORE any GPU time is
spent.
"""

import os
import subprocess
import sys

import pytest

from chess_trainer import cotdose_run as c

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


def _arm(sampled, *, argmax=None, guard_ok=True, legal=0.95, grounded=0.82):
    if argmax is None:
        argmax = sampled + 0.10
    return {
        "checkpoint_id": "ckpt", "sampler_path": "tinker://s",
        "wide_bench": {
            "games": 50,
            "sampled": {"match_score": sampled, "completion_rate": 0.98,
                        "blunder_rate": 0.21, "severe_blunder_rate": 0.07},
            "greedy": {"match_score": sampled - 0.2, "completion_rate": 0.7,
                       "blunder_rate": 0.18, "median_forfeit_ply": 90},
        },
        "wide_bench_argmax": {
            "games": 50,
            "greedy": {"match_score": argmax, "completion_rate": 1.0,
                       "blunder_rate": 0.16, "severe_blunder_rate": 0.05},
        },
        "cot_interface": {"greedy_legal_rate": legal, "greedy_format_ok_rate": 0.99,
                          "sampled_legal_rate": 0.99, "grounded_claim_rate": grounded,
                          "avg_reason_chars": 250.0, "mean_regret_cp": 600.0},
        "cot_guard": {"ok": guard_ok}, "cot_guard_ok": guard_ok,
    }


THR = c._noise_threshold(50)  # ~0.20: SE of the difference (task #500)
CTL, D16, D24 = "cot08", "cot16", "cot24"


# --------------------------------------------------------------------------- #
# Geometry: the sweep only means anything if the arms are nested and distinct
# --------------------------------------------------------------------------- #
def test_the_ladder_is_a_dose_ladder_from_the_incumbent_default():
    fracs = [f for _, _, f, _ in c.ARMS]
    assert fracs == sorted(fracs), "arms must climb; the control is the lowest"
    assert c.CONTROL == c.ARMS[0][0]
    assert c.ARMS[0][2] == pytest.approx(0.08), "control is the incumbent 8%"
    # Budgets are exact multiples of the row count, and nested by construction
    # (each arm takes the first N rows of ONE shuffled commentary pool).
    for _, _, frac, budget in c.ARMS:
        assert budget == round(frac * c.TOTAL)
    assert c.MAX_BUDGET == c.ARMS[-1][3]
    prefixes = [p for _, p, _, _ in c.ARMS]
    assert len(set(prefixes)) == len(prefixes), "each arm needs its own namespace"


def test_module_does_not_inherit_a_stray_blend_default():
    # Each arm passes its fraction/fill explicitly; ambient env must not decide.
    # Checked in a fresh interpreter WITH the stray vars set, because the thing
    # under test is what importing the module does to a polluted environment --
    # asserting on this process's env would only report what other tests left
    # behind.
    env = dict(os.environ, COT_FRACTION="0.5", COT_FILL="repeat",
               PYTHONPATH="chess-trainer")
    out = subprocess.run(
        [sys.executable, "-c",
         "import os, chess_trainer.cotdose_run;"
         "print('COT_FRACTION' in os.environ, 'COT_FILL' in os.environ)"],
        env=env, capture_output=True, text=True, cwd=_REPO_ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "False False", out.stdout


# --------------------------------------------------------------------------- #
# Supply gate: a dose we cannot honestly fill is refused, not shrunk
# --------------------------------------------------------------------------- #
def test_a_budget_within_supply_needs_no_repeats():
    v = c.supply_verdict(96_000, 162_883)
    assert v == {"buildable": True, "fill": "unique", "repeats_needed": 1,
                 "shortfall_rows": 0}


def test_a_moderate_shortfall_uses_the_adopted_repeat_fill():
    v = c.supply_verdict(480_000, 162_883)   # a 2M-row corpus at 24%
    assert v["buildable"] and v["fill"] == "repeat"
    assert v["repeats_needed"] == 3 and v["shortfall_rows"] == 480_000 - 162_883


def test_a_dose_past_the_repeat_cap_is_blocked_not_padded():
    v = c.supply_verdict(1_000_000, 162_883)  # x7 -- waits for the OCR unlock
    assert v["buildable"] is False and v["fill"] == "blocked"
    assert v["repeats_needed"] == 7


def test_the_cap_boundary_is_inclusive():
    assert c.supply_verdict(400, 100)["fill"] == "repeat"      # exactly x4
    assert c.supply_verdict(401, 100)["fill"] == "blocked"     # x5


def test_empty_supply_is_never_buildable():
    assert c.supply_verdict(32_000, 0)["buildable"] is False


# --------------------------------------------------------------------------- #
# Token accounting: a row fraction is not a token share
# --------------------------------------------------------------------------- #
def test_token_share_exceeds_row_fraction_because_cot_rows_are_long():
    shares = c.token_shares({CTL: 32_000, D24: 96_000}, 400_000,
                            terse_tokens=60.0, cot_tokens=600.0)
    assert shares[CTL]["row_fraction"] == pytest.approx(0.08)
    assert shares[CTL]["token_share"] > 0.4          # ~10x tokens per row
    assert shares[D24]["token_share"] > shares[CTL]["token_share"]
    # Total tokens grow with the dose at a FIXED row budget -- the cost the
    # verdict must not hide.
    assert shares[D24]["total_tokens"] > shares[CTL]["total_tokens"]


def test_token_share_equals_row_fraction_when_rows_cost_the_same():
    shares = c.token_shares({D16: 64_000}, 400_000,
                            terse_tokens=100.0, cot_tokens=100.0)
    assert shares[D16]["token_share"] == pytest.approx(0.16)


# --------------------------------------------------------------------------- #
# The pre-registered decision rule
# --------------------------------------------------------------------------- #
def test_a_flat_curve_keeps_the_incumbent_default():
    arms = {CTL: _arm(0.62), D16: _arm(0.60), D24: _arm(0.68)}
    winner, notes = c._decide(arms, THR)
    assert winner == CTL
    assert any("FLAT" in n for n in notes)


def test_a_dose_that_wins_beyond_noise_raises_the_default():
    arms = {CTL: _arm(0.50), D16: _arm(0.55), D24: _arm(0.72)}
    winner, notes = c._decide(arms, THR)
    assert winner == D24
    assert any("beyond the" in n for n in notes)


def test_a_broken_cot_interface_disqualifies_a_winning_dose():
    arms = {CTL: _arm(0.50), D16: _arm(0.60), D24: _arm(0.72, guard_ok=False)}
    winner, notes = c._decide(arms, THR)
    assert winner == CTL
    assert any("guard vs the parent FAILED" in n for n in notes)


def test_a_dose_that_costs_the_shipped_policy_is_not_a_win():
    # Sampled match up beyond noise, but always-score argmax (what the app
    # plays) collapses -- the guard catches it.
    arms = {CTL: _arm(0.50, argmax=0.72), D16: _arm(0.52),
            D24: _arm(0.75, argmax=0.50)}
    winner, notes = c._decide(arms, THR)
    assert winner == CTL
    assert any("shipped-policy" in n for n in notes)


def test_a_ladder_that_reverses_the_bench_win_reports_not_corroborated(
        monkeypatch):
    """Task #456: a bench win the Elo ladder reverses must not raise the default."""
    from chess_trainer import checkpoints

    arms = {CTL: _arm(0.50), D16: _arm(0.55), D24: _arm(0.72)}
    for name, ckpt in ((CTL, "ck-ctl"), (D16, "ck-16"), (D24, "ck-24")):
        arms[name]["checkpoint_id"] = ckpt
    elos = {"ck-ctl": 950, "ck-16": 900, "ck-24": 700}  # ladder says control
    monkeypatch.setattr(
        checkpoints, "get_checkpoint",
        lambda cid: {"metrics": {"elo_ladder": {"elo": elos[cid]}}}
        if cid in elos else None)
    winner, notes = c._decide(arms, THR)
    assert winner == CTL
    assert any("NOT CORROBORATED" in n for n in notes)


def test_a_lone_interior_dose_spike_is_variance_not_a_dose_response():
    """Task #456: 16% clearing the bar while 24% sits at control is not a win."""
    arms = {CTL: _arm(0.50), D16: _arm(0.75), D24: _arm(0.52)}
    winner, notes = c._decide(arms, THR)
    assert winner == CTL
    assert any("NOT ORDERED" in n for n in notes)


def test_a_top_dose_that_genuinely_loses_does_not_veto_a_middle_win():
    """A peaked dose response is real when the top dose LOSES beyond noise."""
    arms = {CTL: _arm(0.50), D16: _arm(0.75), D24: _arm(0.25)}
    winner, _ = c._decide(arms, THR)
    assert winner == D16


def test_an_unmeasured_arm_cannot_win():
    arms = {CTL: _arm(0.50), D16: _arm(0.60), D24: _arm(0.72)}
    arms[D24]["wide_bench"]["sampled"].pop("match_score")
    winner, _ = c._decide(arms, THR)
    assert winner == CTL  # D16's +0.10 is inside the noise band


def test_a_failing_control_is_reported_without_changing_the_rule():
    arms = {CTL: _arm(0.50, guard_ok=False), D16: _arm(0.52), D24: _arm(0.55)}
    winner, notes = c._decide(arms, THR)
    assert winner == CTL
    assert any("control itself failed" in n for n in notes)


@pytest.mark.parametrize("missing", ["wide_bench", "wide_bench_argmax",
                                     "cot_interface"])
def test_decide_survives_missing_bench_sections(missing):
    arms = {CTL: _arm(0.50), D16: _arm(0.52), D24: _arm(0.55)}
    arms[D24][missing] = {}
    winner, _ = c._decide(arms, THR)
    assert winner in (CTL, D16, D24)


# --------------------------------------------------------------------------- #
# The verdict document
# --------------------------------------------------------------------------- #
def _report():
    return {
        "total_rows": c.TOTAL,
        "supply": {"unique_supply_rows": 162_883},
        "cot_pool": {"cot_pool_rows": c.MAX_BUDGET},
        "terse_pool": {"endgame_fraction_estimated": 0.276},
    }


def _acct():
    return {
        "method": "tokenizer", "sample_rows": 2000,
        "terse_tokens_per_row": 62.0, "cot_tokens_per_row": 610.0,
        "cot_over_terse": 9.84,
        "arms": c.token_shares({a: b for a, _, _, b in c.ARMS}, c.TOTAL,
                               62.0, 610.0),
    }


def test_verdict_doc_reports_rows_and_tokens_and_the_supply_interaction(
        tmp_path, monkeypatch):
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    monkeypatch.setenv("WIDE_BENCH_GAMES", "50")
    arms = {CTL: _arm(0.62), D16: _arm(0.60), D24: _arm(0.64)}
    winner, notes = c._decide(arms, THR)
    c._write_verdict(_report(), arms, arms[CTL]["cot_interface"], _acct(),
                     winner, notes)
    text = (tmp_path / "verdict.md").read_text()
    assert "CoT row fraction" in text and "CoT token share" in text
    assert "sampled match score" in text and "argmax match score" in text
    assert "grounded claim rate" in text
    assert "UNCHANGED" in text          # flat curve keeps 8%
    assert "OCR" in text                # the supply interaction is spelled out
    assert "Capacity pilot" in text


def test_verdict_doc_renders_a_raised_default(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    monkeypatch.setenv("WIDE_BENCH_GAMES", "50")
    arms = {CTL: _arm(0.50), D16: _arm(0.55), D24: _arm(0.72)}
    winner, notes = c._decide(arms, THR)
    c._write_verdict(_report(), arms, arms[CTL]["cot_interface"], _acct(),
                     winner, notes)
    text = (tmp_path / "verdict.md").read_text()
    assert "RAISED" in text and "24%" in text


def test_verdict_doc_survives_missing_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    monkeypatch.setenv("WIDE_BENCH_GAMES", "50")
    arms = {CTL: _arm(0.62), D16: _arm(0.60), D24: _arm(0.64)}
    arms[D16]["wide_bench"]["sampled"].pop("match_score")
    arms[D24]["cot_interface"] = {}
    arms[D24]["wide_bench_argmax"] = {}
    winner, notes = c._decide(arms, THR)
    c._write_verdict(_report(), arms, {}, _acct(), winner, notes)
    assert "--" in (tmp_path / "verdict.md").read_text()


# --------------------------------------------------------------------------- #
# Surviving the provider: an outage is a delay, not a dead campaign
# --------------------------------------------------------------------------- #
class _Rs:
    """The bits of RunStatus a training arm actually touches."""

    def __init__(self):
        self.phases = []

    def update(self, **kw):
        if kw.get("phase"):
            self.phases.append(kw["phase"])


class _Proc:
    """A launched lane whose exit code is delivered on the first poll()."""

    def __init__(self, rc=0, on_exit=None):
        self.rc, self.on_exit, self.pid = rc, on_exit, 4242

    def poll(self):
        if self.on_exit:
            self.on_exit()
        return self.rc


@pytest.fixture
def arm_harness(monkeypatch):
    """Trainable arms with no filesystem, no provider and no sleeping."""
    monkeypatch.setattr(c.checkpoints, "list_checkpoints", lambda **_: [])
    monkeypatch.setattr(c.checkpoints, "load_pointer", lambda _n: "tinker://s")
    monkeypatch.setattr(c.time, "sleep", lambda _s: None)
    monkeypatch.setattr(c.train_lanes.time, "sleep", lambda _s: None)
    monkeypatch.setattr(c, "_corpus_path", lambda a: f"corpus_{a}.jsonl")
    # One shared trainer state per arm, so a fake lane can "make progress".
    state = {arm: {"done": False, "step": 0} for arm, *_ in c.ARMS}

    def _read(path):
        for arm in state:
            if arm in str(path):
                return dict(state[arm])
        return {}

    monkeypatch.setattr(c, "_read_json", _read)
    monkeypatch.setattr(c.train_lanes, "_read_status", _read)
    monkeypatch.setattr(c.train_lanes, "_log_tail", lambda j, lines=20: "")
    return state


def _finish(state, arm):
    state[arm].update(done=True, checkpoint_id=f"{arm}_x",
                      sampler_path=f"tinker://{arm}")


def test_a_transient_provider_failure_is_retried_not_fatal(
        arm_harness, monkeypatch):
    monkeypatch.setattr(c, "_probe_provider", lambda _p: (True, "ok"))
    launched = []

    def fake_launch(job):
        launched.append(job.arm)
        if launched.count(job.arm) == 1:          # provider 500s mid-run
            arm_harness[job.arm]["step"] = 400    # ... after real progress
            return _Proc(rc=-11)
        return _Proc(rc=0, on_exit=lambda: _finish(arm_harness, job.arm))

    monkeypatch.setattr(c.train_lanes, "_launch", fake_launch)
    out = c._train_arms(3125, _Rs())
    for arm, *_ in c.ARMS:
        assert launched.count(arm) == 2, "the arm resumes instead of dying"
        assert out[arm]["checkpoint_id"] == f"{arm}_x"


def test_an_arm_that_never_trains_still_fails_the_campaign(
        arm_harness, monkeypatch):
    monkeypatch.setattr(c, "_probe_provider", lambda _p: (True, "ok"))
    monkeypatch.setattr(c, "TRAIN_ATTEMPTS", 3)
    launched = []
    monkeypatch.setattr(c.train_lanes, "_launch", lambda job: (
        launched.append(job.arm), _Proc(rc=1))[1])
    with pytest.raises(SystemExit, match="failed 3 times"):
        c._train_arms(3125, _Rs())
    assert max(launched.count(a) for a in set(launched)) == 3, \
        "retries are bounded -- no infinite relaunch loop"


def test_no_gpu_time_is_burned_while_the_provider_is_down(
        arm_harness, monkeypatch):
    # A virtual clock: sleeping advances time, so the wait budget genuinely
    # runs out instead of spinning forever on a frozen "now".
    clock = {"t": 1000.0}
    monkeypatch.setattr(c.time, "time", lambda: clock["t"])
    monkeypatch.setattr(c.time, "sleep",
                        lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr(c, "_probe_provider", lambda _p: (False, "500"))
    monkeypatch.setattr(c, "PROVIDER_WAIT_SECS", 900)
    monkeypatch.setattr(c, "PROBE_EVERY_SECS", 300)
    ran = []
    monkeypatch.setattr(c.train_lanes, "_launch",
                        lambda job: ran.append(job.arm))
    rs = _Rs()
    with pytest.raises(SystemExit, match="never came back"):
        c._train_arms(3125, rs)
    assert ran == [], "the trainer is not launched into a dead provider"
    assert any(p.startswith("waiting_provider") for p in rs.phases), \
        "the wait is visible in run status, not a silent hang"


def test_every_arm_trains_the_same_capped_example_budget(
        arm_harness, monkeypatch):
    # Fixed budget is what makes the sweep a dose comparison: the corpora are
    # 400k rows, but each arm must train the SAME prefix of its own corpus.
    monkeypatch.setattr(c, "_probe_provider", lambda _p: (True, "ok"))
    envs = {}

    def fake_popen(cmd, env=None, **kw):
        envs[env["CKPT_PREFIX"]] = env
        return _Proc(rc=0)

    monkeypatch.setattr(c.train_lanes.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(c.train_lanes, "_launch", lambda job: (
        _finish(arm_harness, job.arm),
        c.train_lanes.subprocess.Popen(
            [], env={"CKPT_PREFIX": job.prefix, "SFT_MAX_STEPS": str(job.steps),
                     "SFT_DATASET_PATH": job.dataset_path}))[1])
    c._train_arms(1250, _Rs())
    assert {e["SFT_MAX_STEPS"] for e in envs.values()} == {"1250"}, \
        "every arm is told to stop at the sweep's shared exposure"
    assert len(envs) == len(c.ARMS), "every arm was launched, not just one"
    assert len({e["SFT_DATASET_PATH"] for e in envs.values()}) == len(c.ARMS), \
        "parallel arms never share a corpus"


def test_a_restart_that_left_the_old_campaign_alive_is_cleaned_up():
    # Two live campaigns train the same arm twice, write the same run doc and
    # register two checkpoints for one arm -- silently, and at double cost.
    table = [
        (99, 1, 450, "bash -c ... python -u -m chess_trainer.cotdose_run"),
        (100, 99, 500, "python -u -m chess_trainer.cotdose_run"),  # older twin
        (101, 100, 550, "python -m chess_trainer.sft_train"),      # its trainer
        (200, 42, 900, "python -u -m chess_trainer.cotdose_run"),  # me
        (201, 200, 950, "python -m chess_trainer.sft_train"),      # my trainer
        (300, 1, 400, "python -m chess_trainer.capacity_run"),     # other lane
        (301, 300, 450, "python -m chess_trainer.sft_train"),      # its trainer
    ]
    victims = c.stale_instances(table, me=200, my_start=900)
    assert victims == [99, 101, 100], (
        "kill the stale launcher shell, then its trainer, then the campaign "
        "-- and nothing else: my own processes and another lane's trainer "
        "must survive")
    assert victims.index(99) < victims.index(100), (
        "the stale launcher is a supervisor: kill only its child and it "
        "respawns the duplicate immediately")
    assert victims.index(101) < victims.index(100), \
        "the trainer dies first, or it keeps training as an orphan"


def test_the_guard_never_kills_its_own_launcher_or_a_lookalike():
    table = [
        # The workflow's launcher shell: older than us, has the module name in
        # its command line, and is our parent. Killing it kills the workflow.
        (42, 1, 100, "bash -c cd /home/runner/workspace && python -u -m "
                     "chess_trainer.cotdose_run"),
        # A one-off inspection that merely imports the module.
        (60, 1, 200, "python -c import chess_trainer.cotdose_run as c; print(c)"),
        # A stale shell from a previous workflow session (not a campaign).
        (70, 1, 150, "sh -c python -u -m chess_trainer.cotdose_run"),
        (200, 42, 900, "python -u -m chess_trainer.cotdose_run"),   # me
    ]
    assert c.stale_instances(table, me=200, my_start=900) == []


def test_two_campaigns_starting_together_cannot_kill_each_other():
    table = [
        (100, 1, 500, "python -u -m chess_trainer.cotdose_run"),
        (200, 1, 900, "python -u -m chess_trainer.cotdose_run"),
    ]
    # The newest wins: the older one sees nothing older than itself.
    assert c.stale_instances(table, me=100, my_start=500) == []
    assert c.stale_instances(table, me=200, my_start=900) == [100]


def test_the_exposure_cap_never_exceeds_the_corpus():
    # A cap larger than the corpus would silently mean "one whole epoch" for
    # some arms and a prefix for others if the corpora ever differ in size.
    assert c.STEPS_PER_ARM <= c._FULL_STEPS
    assert c.STEPS_PER_ARM * c.BATCH <= c.TOTAL


def test_the_wait_ends_the_moment_the_provider_answers(monkeypatch):
    monkeypatch.setattr(c.time, "sleep", lambda _s: None)
    answers = iter([(False, "500"), (False, "500"), (True, "ok")])
    monkeypatch.setattr(c, "_probe_provider", lambda _p: next(answers))
    monkeypatch.setattr(c, "PROBE_EVERY_SECS", 1)
    assert c._wait_for_provider("tinker://s", _Rs(), "cot08") is True
