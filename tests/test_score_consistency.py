"""Re-score every returned hypothesis with the model and compare to its reported score.

``finalize`` returns candidate sequences together with cumulative
log-probabilities. Teacher-forcing those exact tokens through the same model and
the same logit filters must reproduce each score. If finalize attaches the
wrong history to a score, or drops or adds a token, the two disagree.

Random weights almost never choose EOT, so every beam would run to
``sample_len`` and only the "drain unfinished beams" path would be tested. The
``EotRamp`` adds a bias to the EOT logit that grows with position. Beams
then finish at different steps and the search stops early, which covers
hypotheses finished mid-search and the early-completion exit of
``DecodingTask._main_loop``. The bias depends only on absolute position, so a
single full-sequence forward pass re-scores it exactly.

Runs with ``without_timestamps=True`` so the timestamp-rule NaN
(``test_timestamp_rules.py``) cannot hide a bookkeeping error.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_beamwhisper import decoding


EOT = 50257
SAMPLE_LEN = 20
RAMP_DELAY_STEPS = 6  # the EOT bias starts after this many sampled tokens
RAMP_SLOPE = 1.5  # added to the EOT logit per step after that
ATOL = 1e-3  # KV-cached vs full-sequence float32 drift is ~1e-5 per step

SCENARIOS = {
    "drained": {"beam_size": 5, "patience": None, "n_audio": 1, "eot_ramp": False},
    "early-eot": {"beam_size": 5, "patience": None, "n_audio": 1, "eot_ramp": True},
    "early-eot-patience": {
        "beam_size": 3,
        "patience": 2.0,
        "n_audio": 1,
        "eot_ramp": True,
    },
    "early-eot-two-audios": {
        "beam_size": 3,
        "patience": None,
        "n_audio": 2,
        "eot_ramp": True,
    },
}


def module_scenario_params():
    for name in SCENARIOS:
        yield pytest.param(decoding, name, id=f"dict-{name}")


class EotRamp:
    """Adds ``slope * max(0, pos - start)`` to the EOT logit at absolute input position ``pos``."""

    def __init__(self, eot: int, slope: float, start: int):
        self.eot = eot
        self.slope = slope
        self.start = start

    def __call__(self, logits: mx.array, offset: int) -> mx.array:
        positions = mx.arange(offset, offset + logits.shape[1])
        bias = mx.maximum(positions - self.start, 0).astype(logits.dtype) * self.slope
        is_eot = mx.arange(logits.shape[-1]) == self.eot
        return logits + bias[:, None] * is_eot


def build_task(module, model, scenario: dict):
    options = module.DecodingOptions(
        language="en",
        beam_size=scenario["beam_size"],
        patience=scenario["patience"],
        sample_len=SAMPLE_LEN,
        without_timestamps=True,
        fp16=False,
    )
    task = module.DecodingTask(model, options)
    task.ramp = None
    if not scenario["eot_ramp"]:
        return task

    # Logits at input position p predict sampled token p - sample_begin + 1.
    task.ramp = EotRamp(EOT, RAMP_SLOPE, task.sample_begin - 1 + RAMP_DELAY_STEPS)
    inference = task.inference
    forward = inference.forward

    def ramped_forward(tokens, audio_features):
        offset = inference.kv_cache[0][0].shape[1] if inference.kv_cache else 0
        return task.ramp(forward(tokens, audio_features), offset)

    inference.forward = ramped_forward
    return task


def run_and_capture_finalize(task, features) -> dict:
    """Run the task, recording ``finalize``'s inputs and outputs."""
    captured = {}
    finalize = task.decoder.finalize

    def recording_finalize(tokens, sum_logprobs):
        out_tokens, out_scores = finalize(tokens, sum_logprobs)
        mx.eval(out_tokens, out_scores)
        captured["n_steps"] = tokens.shape[-1] - task.sample_begin
        captured["tokens"] = np.array(out_tokens).tolist()
        captured["scores"] = np.array(out_scores).tolist()
        return out_tokens, out_scores

    task.decoder.finalize = recording_finalize
    task.run(features)
    return captured


def rescore(task, features_row: mx.array, sampled: list[int]) -> float:
    """Teacher-force ``initial_tokens + sampled``; sum log p of each sampled token."""
    initial = list(task.initial_tokens)
    tokens = mx.array([initial + sampled])
    logits, _, _ = task.model.decoder(tokens, features_row[None])
    if task.ramp is not None:
        logits = task.ramp(logits, 0)
    logits = logits.astype(mx.float32)

    total = 0.0
    for t, token in enumerate(sampled):
        step_logits = logits[:, len(initial) + t - 1]
        for logit_filter in task.logit_filters:
            step_logits = logit_filter.apply(step_logits, tokens[:, : len(initial) + t])
        logprobs = step_logits - mx.logsumexp(step_logits, axis=-1, keepdims=True)
        total += logprobs[0, token].item()
    return total


@pytest.mark.parametrize(("module", "scenario_name"), list(module_scenario_params()))
def test_reported_scores_match_rescored_tokens(
    module, scenario_name, tiny_model, audio_features
):
    scenario = SCENARIOS[scenario_name]
    features = audio_features[: scenario["n_audio"]]
    task = build_task(module, tiny_model, scenario)
    captured = run_and_capture_finalize(task, features)

    n_steps = captured["n_steps"]
    initial = list(task.initial_tokens)
    n_finished_in_search = 0

    for i, (candidates, scores) in enumerate(
        zip(captured["tokens"], captured["scores"], strict=True)
    ):
        for j, (candidate, score) in enumerate(zip(candidates, scores, strict=True)):
            where = f"audio {i}, candidate {j}"
            assert candidate[: len(initial)] == initial, (
                f"{where}: prefix {candidate[: len(initial)]} != {initial}"
            )
            sampled = candidate[len(initial) :]
            body = sampled[: sampled.index(EOT)]
            assert len(body) <= n_steps, f"{where}: {len(body)} tokens > {n_steps}"

            # Finished mid-search: the EOT was chosen and is part of the score.
            # Drained at the end: finalize appended EOT without scoring it.
            finished_in_search = len(body) < n_steps
            n_finished_in_search += finished_in_search
            scored = [*body, EOT] if finished_in_search else body

            expected = rescore(task, features[i], scored)
            assert score == pytest.approx(expected, abs=ATOL), (
                f"{where} ({'finished' if finished_in_search else 'drained'}, "
                f"{len(scored)} scored tokens): reported {score:.5f}, "
                f"re-scored {expected:.5f}"
            )

    # Guard the fixture: make sure each scenario exercises the path it names.
    if scenario["eot_ramp"]:
        assert n_steps < SAMPLE_LEN, "EOT ramp no longer stops the search early"
        assert n_finished_in_search > 0
    else:
        assert n_steps == SAMPLE_LEN
        assert n_finished_in_search == 0
