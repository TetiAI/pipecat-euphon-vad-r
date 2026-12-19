"""The integration in a real Pipecat pipeline, with scripted probabilities instead of the model.

The level of the user's audio says what the model would answer; the decision rules are the real ones.
"""

import numpy as np
import pytest
from euphon_vadr import LogicConfig
from euphon_vadr.logic import EventLogic
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.tests.utils import SleepFrame, run_test

try:
    from pipecat.tests.utils import WaitUntilFrame
except ImportError:  # older Pipecat: a fixed pause instead

    def WaitUntilFrame(condition):  # noqa: N802
        return SleepFrame(sleep=0.02)

import pipecat_euphon_vad_r.engine as engine_module  # noqa: E402
from pipecat_euphon_vad_r import EuphonEventFrame, EuphonVADR  # noqa: E402

QUIET, TALK, MHM, TAKES_FLOOR = 0, 3000, 6000, 9000  # levels of the user's audio
MODEL = {QUIET: (0.02, 0.9, 0.0), TALK: (0.95, 0.0, 0.0), MHM: (0.95, 0.0, 0.1), TAKES_FLOOR: (0.95, 0.0, 0.95)}


class ScriptedListener:
    thresholds = {}

    def __init__(self, path, options=None):
        self.logic = EventLogic(LogicConfig(**options))
        self.heard_agent = 0

    @property
    def turn_open(self):
        return self.logic.s.turn_open

    def close_turn(self):
        self.logic.close_turn()

    def push(self, user, agent):
        assert len(user) == len(agent) == 320
        level = round(float(np.abs(user).max()) * 32768 / 1000) * 1000
        vad, eot, barge = MODEL[level]
        agent_active = bool(np.abs(agent).max() > 0.01)
        self.heard_agent += agent_active
        p = {"vad": vad, "eot": eot, "barge_in": barge, "backchannel": 0.0, "para": np.zeros(4)}
        return self.logic.step(p, agent_active)


def pcm(level, samples):
    return np.full(samples, level, dtype=np.int16).tobytes()


@pytest.fixture
def euphon(monkeypatch):
    monkeypatch.setattr(engine_module, "Listener", ScriptedListener)
    monkeypatch.setattr(engine_module, "shared_session", lambda path, variant: path)
    return EuphonVADR(model_path="scripted", options={"eot_min_silence_ms": 600})


async def play(euphon, script, *, agent_audio=True, extra_at=None, rate=24000):
    """script: (seconds, user level, agent level). Returns the frames that came out, in order."""
    pair = LLMContextAggregatorPair(
        LLMContext(),
        user_params=LLMUserAggregatorParams(
            vad_analyzer=euphon.vad_analyzer(),
            user_turn_strategies=euphon.user_turn_strategies(wait_for_transcript=extra_at is not None),
        ),
    )
    stages = [pair.user()] + ([euphon.agent_audio()] if agent_audio else [])
    frames, k, bot, sent = [], 0, False, 0
    for seconds, user, agent in script:
        for _ in range(round(seconds * 50)):
            if bool(agent) != bot:
                bot = bool(agent)
                frames.append(BotStartedSpeakingFrame() if bot else BotStoppedSpeakingFrame())
            if agent:
                frames.append(OutputAudioRawFrame(audio=pcm(agent, rate // 50), sample_rate=rate, num_channels=1))
                if agent_audio:
                    sent += 1
                    frames.append(WaitUntilFrame(condition=lambda n=sent: euphon.pushed >= n))
            frames.append(InputAudioRawFrame(audio=pcm(user, 320), sample_rate=16000, num_channels=1))
            k += 1
            frames.append(WaitUntilFrame(condition=lambda n=k: euphon.frames >= n))
            if extra_at and k == extra_at[0]:
                frames.append(extra_at[1])
    euphon.pushed = 0
    push = euphon.push_agent

    def counted(audio):
        push(audio)
        euphon.pushed += 1

    euphon.push_agent = counted
    down, _ = await run_test(Pipeline(stages), frames_to_send=frames)
    return down


def story(down):
    names = {UserStartedSpeakingFrame: "started", UserStoppedSpeakingFrame: "stopped", InterruptionFrame: "interruption"}
    return [names[type(f)] for f in down if type(f) in names]


async def test_a_turn_starts_and_ends(euphon):
    down = await play(euphon, [(0.3, QUIET, 0), (1.0, TALK, 0), (1.0, QUIET, 0)])
    assert [s for s in story(down) if s != "interruption"] == ["started", "stopped"]
    events = [(f.event, f.time) for f in down if isinstance(f, EuphonEventFrame)]
    assert [e for e, _ in events][:3] == ["speech_start", "speech_end", "end_of_turn"]
    assert dict(events)["end_of_turn"] == pytest.approx(1.3 + 0.6, abs=0.05)


async def test_a_short_listener_response_does_not_interrupt_the_agent(euphon):
    down = await play(euphon, [(0.5, QUIET, 8000), (0.4, MHM, 8000), (0.6, QUIET, 8000)])
    assert story(down) == []
    assert "user_backchannel" in [f.event for f in down if isinstance(f, EuphonEventFrame)]


async def test_a_real_interruption_stops_the_agent(euphon):
    down = await play(euphon, [(0.5, QUIET, 8000), (0.6, TAKES_FLOOR, 8000), (0.4, TALK, 0), (1.0, QUIET, 0)])
    assert "interruption" in story(down)
    assert [s for s in story(down) if s != "interruption"] == ["started", "stopped"]


async def test_still_talking_when_the_agent_stops(euphon):
    down = await play(euphon, [(0.5, QUIET, 8000), (0.4, MHM, 8000), (0.8, MHM, 0), (1.0, QUIET, 0)])
    assert [s for s in story(down) if s != "interruption"] == ["started", "stopped"]


@pytest.mark.parametrize(
    "script",
    [
        [(1.0, TALK, 0), (0.4, TALK, 8000), (0.6, TALK, 0), (1.0, QUIET, 0)],  # "mm-hm" over the user's words
        [(1.0, TALK, 0), (0.3, QUIET, 0), (0.1, QUIET, 8000), (0.3, MHM, 8000), (0.6, TALK, 0), (1.0, QUIET, 0)],  # in a pause
    ],
)
async def test_a_reaction_of_the_agent_does_not_break_the_turn(euphon, script):
    down = await play(euphon, script)
    assert [s for s in story(down) if s != "interruption"] == ["started", "stopped"]


async def test_two_turns(euphon):
    turn = [(0.6, TALK, 0), (0.9, QUIET, 0)]
    down = await play(euphon, [*turn, (0.8, QUIET, 8000), (0.4, QUIET, 0), *turn])
    assert [s for s in story(down) if s != "interruption"] == ["started", "stopped"] * 2


async def test_the_turn_waits_for_the_transcript(euphon):
    text = TranscriptionFrame(text="hello", user_id="u", timestamp="t", finalized=True)
    down = await play(euphon, [(0.6, TALK, 0), (1.2, QUIET, 0)], extra_at=(85, text))
    order = [type(f).__name__ for f in down if isinstance(f, (UserStoppedSpeakingFrame, EuphonEventFrame))]
    assert order.index("UserStoppedSpeakingFrame") > [f.event for f in down if isinstance(f, EuphonEventFrame)].index("end_of_turn")


async def test_the_agent_is_heard_at_any_rate(euphon):
    await play(euphon, [(0.6, QUIET, 8000)], rate=48000)
    assert 25 <= euphon._listener.heard_agent <= 30  # all but the 60 ms held back at the start


async def test_warnings_when_a_piece_is_missing(euphon):
    from loguru import logger

    log = []
    sink = logger.add(log.append, level="WARNING")
    try:
        speak = [(0.3, QUIET, 8000), (0.3, QUIET, 0)]
        await play(euphon, speak * 2, agent_audio=False)
    finally:
        logger.remove(sink)
    assert any("agent_audio()" in str(m) for m in log)


def test_only_16_khz_input(euphon):
    with pytest.raises(ValueError, match="16000"):
        euphon.vad_analyzer().set_sample_rate(8000)


def test_the_agent_audio_never_lags(euphon):
    euphon.push_agent(pcm(8000, 16000 * 3))
    assert len(euphon._agent) == 16000  # half a second
    euphon.clear_agent()
    euphon.push_user(pcm(QUIET, 320))
    assert euphon._listener.heard_agent == 0


def test_the_model_is_read_once_per_process(monkeypatch):
    calls = []
    monkeypatch.setattr(engine_module, "fetch_model", lambda variant: calls.append(variant) or "model.onnx")
    monkeypatch.setattr(engine_module, "open_session", lambda path: object())
    monkeypatch.setattr(engine_module, "Listener", lambda session, options: session)
    engine_module.shared_session.cache_clear()
    first, second = EuphonVADR(), EuphonVADR()
    engine_module.shared_session.cache_clear()
    assert calls == ["int8"] and first._listener is second._listener
