"""Lets Euphon VAD-R hear what the agent is playing."""

from __future__ import annotations

import numpy as np
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import BotStartedSpeakingFrame, Frame, InterruptionFrame, OutputAudioRawFrame, TTSTextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .engine import SAMPLE_RATE, EuphonVADR


class EuphonAgentAudioProcessor(FrameProcessor):
    """Copies the agent's audio to the model. All frames pass through unchanged.

    Put it right after ``transport.output()``: the output transport pushes each piece of audio
    downstream when it has been sent, so the model hears the agent when the user does.
    """

    def __init__(self, engine: EuphonVADR, **kwargs):
        """Initialize the processor.

        Args:
            engine: The model of this conversation.
            **kwargs: Passed to ``FrameProcessor``.
        """
        super().__init__(**kwargs)
        self._engine = engine
        self._resamplers: dict[int, object] = {}

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Copy output audio to the model and push every frame on.

        Args:
            frame: The frame.
            direction: Its direction.
        """
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            self._engine.clear_agent()
            for resampler in self._resamplers.values():
                await resampler.reset()
        elif isinstance(frame, OutputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            await self._hear(frame)
        elif isinstance(frame, BotStartedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
            self._engine.agent_said("", new=True)
        elif isinstance(frame, TTSTextFrame) and direction == FrameDirection.DOWNSTREAM:
            self._engine.agent_said(frame.text)  # what the agent said last helps to choose the reaction
        await self.push_frame(frame, direction)

    async def _hear(self, frame: OutputAudioRawFrame):
        audio = frame.audio
        if frame.num_channels > 1:
            x = np.frombuffer(audio, dtype=np.int16).reshape(-1, frame.num_channels)
            audio = x.mean(axis=1).astype(np.int16).tobytes()
        if frame.sample_rate != SAMPLE_RATE:
            resampler = self._resamplers.setdefault(frame.sample_rate, create_stream_resampler())
            audio = await resampler.resample(audio, frame.sample_rate, SAMPLE_RATE)
        self._engine.push_agent(audio)
