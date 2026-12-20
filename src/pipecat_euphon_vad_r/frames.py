"""Frames pushed by the Euphon VAD-R integration."""

from dataclasses import dataclass, field
from typing import Any

from pipecat.frames.frames import SystemFrame


@dataclass
class EuphonEventFrame(SystemFrame):
    """An event of Euphon VAD-R, pushed downstream by the turn start strategy.

    Parameters:
        event: Event name: ``speech_start``, ``speech_end``, ``end_of_turn``, ``barge_in``,
            ``user_backchannel``, ``backchannel``, ``filler``, ``user_laugh``,
            ``raised_voice``, ``whisper`` or ``filled_pause``.
        time: Seconds of user audio heard so far.
        data: Extra fields of the event, such as ``probability``. With ``EuphonVADR(reactions=True)``,
            ``backchannel`` also has ``reaction`` (``continuer``, ``empathy``, ``positive``... or ``none``:
            better to say nothing), ``reaction_score`` and ``reaction_late``.
    """

    event: str = ""
    time: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)
