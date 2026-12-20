"""Reactions (Euphon Backchannel-R) on the backchannel event, in a real Pipecat pipeline.

Needs the text model: set EUPHON_BCR_DIR to a folder with config.json, tokenizer.json and the ONNX files.
"""
import os

import numpy as np
import pytest
from pipecat.frames.frames import TranscriptionFrame

import pipecat_euphon_vad_r.engine as engine_module
from pipecat_euphon_vad_r import EuphonEventFrame, EuphonVADR

from .test_pipeline import QUIET, TALK, ScriptedListener, play

FOLDER = os.environ.get("EUPHON_BCR_DIR")
REACTS = 4000  # a pause where a short reaction fits


class WithPauses(ScriptedListener):
    def push(self, user, agent):
        level = round(float(np.abs(user).max()) * 32768 / 1000) * 1000
        if level != REACTS:
            return super().push(user, agent)
        p = {"vad": 0.3, "eot": 0.0, "barge_in": 0.0, "backchannel": 0.95, "para": np.zeros(4)}
        return self.logic.step(p, False)


@pytest.mark.skipif(not FOLDER, reason="EUPHON_BCR_DIR not set")
async def test_the_backchannel_event_says_which_reaction(monkeypatch):
    monkeypatch.setattr(engine_module, "Listener", WithPauses)
    monkeypatch.setattr(engine_module, "shared_session", lambda path, variant: path)
    euphon = EuphonVADR(model_path="scripted", reactions={"repo": FOLDER})
    said = TranscriptionFrame(text="My dad is in the hospital.", user_id="u", timestamp="0")
    down = await play(euphon, [(0.3, QUIET, 0), (2.5, TALK, 0), (0.4, REACTS, 0), (0.6, TALK, 0), (1.0, QUIET, 0)], extra_at=(130, said))
    bc = [f for f in down if isinstance(f, EuphonEventFrame) and f.event == "backchannel"]
    assert bc, [f.event for f in down if isinstance(f, EuphonEventFrame)]
    assert bc[0].data["reaction"] == "empathy"
    assert 0 < bc[0].data["reaction_score"] <= 1


async def test_without_reactions_nothing_changes(monkeypatch):
    monkeypatch.setattr(engine_module, "Listener", WithPauses)
    monkeypatch.setattr(engine_module, "shared_session", lambda path, variant: path)
    euphon = EuphonVADR(model_path="scripted")
    down = await play(euphon, [(0.3, QUIET, 0), (2.5, TALK, 0), (0.4, REACTS, 0), (1.0, QUIET, 0)])
    bc = [f for f in down if isinstance(f, EuphonEventFrame) and f.event == "backchannel"]
    assert bc and "reaction" not in bc[0].data
