"""Euphon VAD-R for Pipecat: voice activity, end of turn and interruptions from one local model."""

from .engine import EuphonVADR
from .frames import EuphonEventFrame

__all__ = ["EuphonEventFrame", "EuphonVADR"]
__version__ = "0.1.0"
