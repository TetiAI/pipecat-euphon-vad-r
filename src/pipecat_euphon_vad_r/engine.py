"""The model shared by the VAD analyzer, the turn strategies and the agent audio tap."""

from __future__ import annotations

import threading
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from euphon_vadr import Event, Listener
from euphon_vadr.assets import fetch_model
from euphon_vadr.events import SPEECH_PROB
from euphon_vadr.listener import open_session
from loguru import logger

if TYPE_CHECKING:
    from pipecat.audio.vad.vad_analyzer import VADParams
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    from .agent_audio import EuphonAgentAudioProcessor
    from .vad import EuphonVADAnalyzer

SAMPLE_RATE = 16000
FRAME_SAMPLES = 320  # 20 ms
FRAME_BYTES = FRAME_SAMPLES * 2
AGENT_START_BYTES = 3 * FRAME_BYTES  # agent audio arrives in bursts: wait for 60 ms before using it
AGENT_MAX_BYTES = 25 * FRAME_BYTES  # and never let it fall more than 0.5 s behind


@lru_cache(maxsize=4)
def shared_session(model_path: str | Path | None, variant: str):
    """The model, opened once per process and shared by all its conversations.

    Hugging Face is asked for the current version here, so once per process too.
    """
    return open_session(model_path or fetch_model(variant=variant))


class EuphonVADR:
    """Euphon VAD-R for one conversation.

    One object per session: it runs the model once for every 20 ms of user audio and
    gives the result to all the pieces of the pipeline.

    Example::

        euphon = EuphonVADR()

        user_params = LLMUserAggregatorParams(
            vad_analyzer=euphon.vad_analyzer(),
            user_turn_strategies=euphon.user_turn_strategies(),
        )
        pipeline = Pipeline([
            transport.input(), stt, user_aggregator, llm, tts,
            transport.output(),
            euphon.agent_audio(),      # right after the output transport
            assistant_aggregator,
        ])
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        variant: str = "int8",
        options: dict[str, Any] | None = None,
        reactions: bool | dict[str, Any] = False,
    ):
        """Prepare a conversation. The first one of the process loads the model, and downloads it
        from Hugging Face if it is not there yet.

        Args:
            model_path: Local ONNX file. If None, ``tetiai/euphon-vad-r`` is used.
            variant: ``int8`` (default) or ``fp32``, when the model is downloaded.
            options: Decision settings that replace the calibrated ones stored in the model,
                e.g. ``{"eot_min_silence_ms": 400, "eot_threshold": 0.47}``.
            reactions: True to say also *which* reaction fits at each ``backchannel`` event, read from the
                transcript by Euphon Backchannel-R (``pip install "pipecat-euphon-vad-r[reactions]"``). A dict
                is passed to ``Reactor.from_pretrained``, e.g. ``{"bits": 4, "expressiveness": 0.5}``.
        """
        options = {**(options or {}), "emit_speech_prob": True}
        self._listener = Listener(shared_session(model_path, variant), options=options)
        self._lock = threading.Lock()  # the VAD analyzer runs the model on its own thread
        self._agent = bytearray()
        self._agent_flowing = False
        self._subscribers: list[deque[Event]] = []
        self.frames = 0
        self.agent_audio_seen = False
        self.reactor = None
        self._agent_line: list[str] = []
        if reactions:
            try:
                from euphon_backchannel import Reactor
            except ImportError as e:
                raise ImportError('reactions=True needs: pip install "pipecat-euphon-vad-r[reactions]"') from e
            self.reactor = Reactor.from_pretrained(**(reactions if isinstance(reactions, dict) else {}))
        self._partial = ""

    # -- pieces of the pipeline

    def vad_analyzer(self, *, params: VADParams | None = None) -> EuphonVADAnalyzer:
        """The VAD analyzer. It drives the model, so the other pieces need it."""
        from .vad import EuphonVADAnalyzer

        return EuphonVADAnalyzer(self, params=params)

    def user_turn_strategies(self, *, wait_for_transcript: bool = True) -> UserTurnStrategies:
        """Turn strategies: when the user's turn starts (or is only a "mm-hm") and when it ends.

        Args:
            wait_for_transcript: See ``TurnAnalyzerUserTurnStopStrategy``.
        """
        from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
        from pipecat.turns.user_turn_strategies import UserTurnStrategies

        from .turn import EuphonTurnAnalyzer, EuphonUserTurnStartStrategy

        return UserTurnStrategies(
            start=[EuphonUserTurnStartStrategy(self)],
            stop=[
                TurnAnalyzerUserTurnStopStrategy(
                    turn_analyzer=EuphonTurnAnalyzer(self), wait_for_transcript=wait_for_transcript
                )
            ],
        )

    def agent_audio(self) -> EuphonAgentAudioProcessor:
        """The processor that lets the model hear the agent. Put it right after ``transport.output()``."""
        from .agent_audio import EuphonAgentAudioProcessor

        return EuphonAgentAudioProcessor(self)

    # -- used by the pieces

    @property
    def turn_open(self) -> bool:
        """True while the user holds the floor."""
        return self._listener.turn_open

    @property
    def thresholds(self) -> dict[str, float]:
        """The calibrated thresholds stored in the model."""
        return dict(self._listener.thresholds)

    def subscribe(self) -> deque[Event]:
        """A queue that receives every event from now on."""
        queue: deque[Event] = deque(maxlen=1000)
        self._subscribers.append(queue)
        return queue

    def close_turn(self) -> None:
        """Something else ended the user's turn."""
        with self._lock:
            self._listener.close_turn()

    # -- reactions (Backchannel-R), only with reactions=True

    def agent_said(self, text: str, new: bool = False) -> None:
        """Text the agent is speaking; new=True when it starts speaking again."""
        if new:
            self._agent_line = []
        if text:
            self._agent_line.append(text)

    def user_turn_started(self) -> None:
        if self.reactor is not None:
            with self._lock:
                self.reactor.start(" ".join(self._agent_line).strip())
                self._partial = ""

    def user_said(self, text: str, final: bool) -> None:
        """Text of the speech recogniser for the current user turn."""
        if self.reactor is None:
            return
        with self._lock:
            if final:
                self.reactor.push(text if not self.reactor._parts else " " + text)
                self._partial = ""
            else:
                self._partial = text

    def reaction(self):
        """The reaction that fits now (runs the text model: call it off the event loop)."""
        with self._lock:
            partial = (" " + self._partial) if self._partial and self.reactor._parts else self._partial
            return self.reactor.react(partial=partial)

    def push_agent(self, pcm: bytes) -> None:
        """Add agent audio (16 kHz mono int16) as it is played."""
        with self._lock:
            self.agent_audio_seen = True
            self._agent.extend(pcm)
            if len(self._agent) > AGENT_MAX_BYTES:
                del self._agent[: len(self._agent) - AGENT_MAX_BYTES]

    def clear_agent(self) -> None:
        """The agent was interrupted: audio not heard yet will not be played."""
        with self._lock:
            self._agent.clear()
            self._agent_flowing = False

    def push_user(self, pcm: bytes) -> float:
        """Run the model on 20 ms of user audio (16 kHz mono int16) and return p(speech)."""
        user = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        with self._lock:
            events = self._listener.push(user, self._next_agent_frame())
            self.frames += 1
        speech = 0.0
        for event in events:
            if event.type == SPEECH_PROB:
                speech = event.data["p"]
                continue
            logger.trace(f"Euphon VAD-R: {event.to_dict()}")
            for queue in self._subscribers:
                queue.append(event)
        return speech

    def _next_agent_frame(self) -> np.ndarray:
        if not self._agent_flowing and len(self._agent) >= AGENT_START_BYTES:
            self._agent_flowing = True
        if not self._agent_flowing:
            return np.zeros(FRAME_SAMPLES, dtype=np.float32)
        chunk = bytes(self._agent[:FRAME_BYTES]).ljust(FRAME_BYTES, b"\0")
        del self._agent[:FRAME_BYTES]
        if not self._agent:
            self._agent_flowing = False
        return np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
