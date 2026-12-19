"""Voice activity detection with Euphon VAD-R."""

from __future__ import annotations

from pipecat.audio.vad.vad_analyzer import VADAnalyzer, VADParams

from .engine import FRAME_SAMPLES, SAMPLE_RATE, EuphonVADR

# The model's own decision rule: 60 ms above 0.5. stop_secs stays at Pipecat's recommended 0.2 s.
# The model was measured without a volume gate, so quiet speakers are not cut out.
DEFAULT_PARAMS = VADParams(confidence=0.5, start_secs=0.06, stop_secs=0.2, min_volume=0.0)


class EuphonVADAnalyzer(VADAnalyzer):
    """VAD analyzer that runs the shared model. Create it with ``EuphonVADR.vad_analyzer()``."""

    def __init__(self, engine: EuphonVADR, *, params: VADParams | None = None):
        """Initialize the analyzer.

        Args:
            engine: The model of this conversation.
            params: VAD parameters. Defaults to the model's own decision rule.
        """
        super().__init__(sample_rate=None, params=params or DEFAULT_PARAMS.model_copy())
        self._engine = engine

    def set_sample_rate(self, sample_rate: int):
        """Set the input sample rate, which must be 16 kHz (Pipecat's default).

        Args:
            sample_rate: Audio sample rate in Hz.

        Raises:
            ValueError: If the pipeline's input is not 16 kHz.
        """
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"Euphon VAD-R needs 16000 Hz input (got {sample_rate}): set "
                "PipelineParams(audio_in_sample_rate=16000). Telephony serializers resample to it."
            )
        super().set_sample_rate(sample_rate)

    def num_frames_required(self) -> int:
        """Samples per call: 20 ms."""
        return FRAME_SAMPLES

    def voice_confidence(self, buffer: bytes) -> float:
        """Run the model on 20 ms of audio and return the probability of speech.

        Args:
            buffer: 16-bit mono PCM.
        """
        return self._engine.push_user(buffer)
