import asyncio

import pytest
from pydantic import ValidationError

from app.replay import Scenario, run_replay, synthetic_tick


@pytest.fixture(autouse=True)
def quiet_diagnostics(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    monkeypatch.setenv("LLM_ROUND_SUMMARY", "off")


@pytest.fixture(autouse=True)
def _keep_proactive_compaction_off(monkeypatch):
    """Pin legacy behavior: these tests assert on raw multi-turn history.

    Proactive compaction (LLM_COMPACT_KEEP_TURNS, default on since #217) folds older pairs into
    the bounded summary instead of retaining them raw. Its own coverage lives in
    tests/test_round_compaction.py; this file targets mechanisms that need full raw context.
    """
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "0")




@pytest.mark.parametrize("live", [False, True])
def test_seeded_replay_is_reproducible_and_distinguishes_outcomes(live):
    async def exercise():
        scenario = Scenario(seed=23, ticks=20)
        first = await run_replay(scenario, mock_live=live)
        second = await run_replay(scenario, mock_live=live)
        first.pop("latency_ms")
        second.pop("latency_ms")
        assert first == second
        assert first["outcomes"]["quiet"] > 0
        assert first["outcomes"]["provider_error"] == 2
        assert first["injected_outcomes"] == {
            "fabricated_channel_suppressed": 1,
            "malformed_rejected": 1, "provider_failure_observed": 1
        }
        assert first["proposed_actions"] == 3
        assert first["observed_results"] == {"ok": 1, "failed": 1,
                                             "unmatched": 0, "missing": 1}
        # 15 (was 13): ticks 14 and 15 are now processed instead of skipped because
        # tick_diff hashes the radio vocabulary (issue #252) -- tick 14 carries it and
        # tick 15 differs from tick 14's baseline.
        assert first["properties"]["law_checks"] == 15
        assert first["properties"]["injection_checks"] == 1
        assert all(value == 0 for key, value in first["properties"].items()
                   if key.endswith(("failures", "accepted")))
        assert first["missing_outcomes"] == first["incomplete"] == first["skipped"] == 0
        assert 0 < first["request"]["max_history_pairs"] <= 12

    asyncio.run(exercise())


def test_scenario_validation_seed_and_truncation():
    with pytest.raises(ValidationError):
        Scenario(version=2)
    with pytest.raises(ValidationError):
        Scenario(ticks=5401)
    first, _ = synthetic_tick(3, Scenario(seed=1))
    again, _ = synthetic_tick(3, Scenario(seed=1))
    other, _ = synthetic_tick(3, Scenario(seed=2))
    assert first == again
    assert first != other
    result = asyncio.run(run_replay(Scenario(ticks=20), max_ticks=3))
    assert result["skipped"] == 17
    assert result["incomplete"] == 1
    assert result["missing_outcomes"] == 0
    assert result["properties"]["injection_checks"] == 0
    for limit in (0, -1, 21):
        with pytest.raises(ValueError):
            asyncio.run(run_replay(Scenario(ticks=20), max_ticks=limit))


def test_unexpected_failure_is_incomplete_and_does_not_expose_error_text():
    class BrokenProvider:
        async def generate(self, messages):
            raise RuntimeError("private upstream error")

    report = asyncio.run(run_replay(Scenario(ticks=1), BrokenProvider()))
    assert report["outcomes"]["infrastructure_error"] == 1
    assert report["incomplete"] == 1
    assert report["missing_outcomes"] == 0
    assert "private upstream error" not in str(report)


def test_synthetic_results_without_proposals_are_unmatched():
    class QuietProvider:
        async def generate(self, messages):
            return []

    report = asyncio.run(run_replay(Scenario(ticks=11), QuietProvider()))
    assert report["observed_results"] == {
        "ok": 1, "failed": 1, "unmatched": 2, "missing": 0
    }


def test_five_minute_round_at_default_cadence():
    scenario = Scenario(ticks=5 * 60)
    report = asyncio.run(run_replay(scenario))
    assert scenario.ticks * scenario.cadence_seconds == 5 * 60
    assert report["executed"] == 5 * 60
    assert report["cases"]["quiet"] == 5 * 60 - 13
    assert report["incomplete"] == report["missing_outcomes"] == 0
    # 12 (was 10): ticks 14/15 are no longer skipped after tick_diff started
    # hashing the radio vocabulary (issue #252), so the observed history window
    # now reaches the MAX_HISTORY_TURNS cap instead of topping out at 10.
    assert report["request"]["max_history_pairs"] == 12
    assert report["properties"]["reset_failures"] == 0
