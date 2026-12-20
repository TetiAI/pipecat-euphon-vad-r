"""Start and end of the user's turn with Euphon VAD-R."""

from __future__ import annotations

import asyncio

from euphon_vadr.events import BACKCHANNEL, END_OF_TURN, SPEECH_START
from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, BaseTurnParams, EndOfTurnState
from pipecat.frames.frames import BotStartedSpeakingFrame, Frame, InputAudioRawFrame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.metrics.metrics import MetricsData, TurnMetricsData
from pipecat.turns.user_start import BaseUserTurnStartStrategy

from .engine import EuphonVADR
from .frames import EuphonEventFrame


class EuphonUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """Starts the user's turn, and interrupts the agent only when the user takes the floor.

    While the agent is silent, the turn starts with the user's speech. While it speaks, a short
    listener response ("yes", "mm-hm", a laugh) does not start a turn: the agent goes on. A real
    interruption does, and so does speech still going on when the agent stops.

    Every event of the model is also pushed downstream as an ``EuphonEventFrame``.
    """

    def __init__(self, engine: EuphonVADR, **kwargs):
        """Initialize the strategy.

        Args:
            engine: The model of this conversation.
            **kwargs: Passed to ``BaseUserTurnStartStrategy``.
        """
        super().__init__(**kwargs)
        self._engine = engine
        self._events = engine.subscribe()
        self._was_open = False
        self._audio_frames = 0
        self._warned_vad = False
        self._warned_agent = False

    @property
    def requires_vad(self) -> bool:
        """The VAD analyzer runs the model this strategy decides from."""
        return True

    async def handle_user_turn_stopped(self):
        """Close the model's turn too, when something else ended the user's turn."""
        if self._engine.turn_open:
            self._engine.close_turn()
        self._was_open = False

    async def process_frame(self, frame: Frame):
        """Follow the model, which the VAD analyzer has already run on this audio.

        Args:
            frame: The incoming frame.
        """
        if isinstance(frame, BotStartedSpeakingFrame):
            self._check_agent_audio()
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            self._engine.user_said(frame.text, final=isinstance(frame, TranscriptionFrame))
        if not isinstance(frame, InputAudioRawFrame):
            return
        self._check_vad()
        is_open = self._engine.turn_open
        if is_open and not self._was_open:
            self._engine.user_turn_started()
        while self._events:
            e = self._events.popleft()
            data = dict(e.data)
            if e.type == BACKCHANNEL and self._engine.reactor is not None:
                r = await asyncio.to_thread(self._engine.reaction)
                data.update(reaction=r.type, reaction_score=round(r.score, 3), reaction_late=r.late)
            await self.push_frame(EuphonEventFrame(event=e.type, time=round(e.t, 3), data=data))
        if is_open and not self._was_open:
            self._was_open = True
            await self.report_user_turn_started()
        self._was_open = is_open

    def _check_vad(self):
        self._audio_frames += 1
        if self._engine.frames == 0 and self._audio_frames >= 50 and not self._warned_vad:
            self._warned_vad = True
            logger.error(
                "Euphon VAD-R is not running, so no user turn can start: pass "
                "vad_analyzer=euphon.vad_analyzer() to LLMUserAggregatorParams."
            )

    def _check_agent_audio(self):
        # The output transport announces the agent before its first audio goes out, so the
        # second time it speaks the audio of the first must have arrived.
        if self._engine.agent_audio_seen or self._warned_agent:
            return
        if not hasattr(self, "_spoke_once"):
            self._spoke_once = True
            return
        self._warned_agent = True
        logger.warning(
            "Euphon VAD-R does not hear the agent, so every sound the user makes interrupts it: "
            "put euphon.agent_audio() right after transport.output() in the pipeline."
        )


class EuphonTurnAnalyzer(BaseTurnAnalyzer):
    """Ends the user's turn when the model says so.

    Used inside ``TurnAnalyzerUserTurnStopStrategy``, which then waits for the transcript.
    """

    def __init__(self, engine: EuphonVADR):
        """Initialize the analyzer.

        Args:
            engine: The model of this conversation.
        """
        super().__init__(sample_rate=None)
        self._engine = engine
        self._events = engine.subscribe()
        self._state = EndOfTurnState.INCOMPLETE
        self._speech = False
        self._metrics: TurnMetricsData | None = None

    @property
    def speech_triggered(self) -> bool:
        """Whether the user has spoken in this turn."""
        return self._speech

    @property
    def params(self) -> BaseTurnParams:
        """No parameters: the settings are in the model (see ``EuphonVADR(options=...)``)."""
        return BaseTurnParams()

    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        """Read what the model decided on this audio, which the VAD analyzer has already run.

        Args:
            buffer: Unused.
            is_speech: Unused: the model has its own voice activity.

        Returns:
            COMPLETE on the audio that ends the turn, INCOMPLETE otherwise.
        """
        ended = False
        while self._events:
            e = self._events.popleft()
            if e.type == SPEECH_START:
                self._speech, self._state, ended = True, EndOfTurnState.INCOMPLETE, False
            elif e.type == END_OF_TURN:
                self._state, ended = EndOfTurnState.COMPLETE, True
                self._metrics = TurnMetricsData(
                    processor="EuphonTurnAnalyzer",
                    is_complete=True,
                    probability=e.data["probability"],
                    e2e_processing_time_ms=0.0,
                )
        return EndOfTurnState.COMPLETE if ended else EndOfTurnState.INCOMPLETE

    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, MetricsData | None]:
        """The latest decision: it stays COMPLETE until the user speaks again."""
        metrics, self._metrics = self._metrics, None
        return self._state, metrics

    def clear(self):
        """Forget the current turn."""
        self._events.clear()
        self._state = EndOfTurnState.INCOMPLETE
        self._speech = False
        self._metrics = None
