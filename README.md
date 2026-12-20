# pipecat-euphon-vad-r

[Euphon VAD-R](https://huggingface.co/tetiai/euphon-vad-r) for [Pipecat](https://github.com/pipecat-ai/pipecat): voice activity, end of turn and real interruptions from one small model (6.5M parameters) that runs on your CPU. No API key, no language setting.

What it changes in a bot:

- **"Mm-hm" does not stop the bot.** While the bot speaks, a short listener response ("yes", "mm-hm", a laugh) is ignored. The bot stops when the user takes the floor.
- **The end of the turn is decided from the voice**, after 0.6 s of silence, and not only from the length of the pause.
- **One model instead of two**: it replaces both the VAD and the turn model.
- **It says when a reaction fits**: an event tells you where the bot could say "mm-hm" while the user goes on speaking.

Tested with Pipecat 1.16.0 and 1.19.0. Made and maintained by [TetiAI](https://huggingface.co/tetiai), the company that develops Euphon VAD-R.

## Install

```bash
pip install pipecat-euphon-vad-r
```

## Use

```python
from pipecat_euphon_vad_r import EuphonVADR

euphon = EuphonVADR()      # one per conversation; the model is downloaded the first time

user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
    context,
    user_params=LLMUserAggregatorParams(
        vad_analyzer=euphon.vad_analyzer(),
        user_turn_strategies=euphon.user_turn_strategies(),
    ),
)

pipeline = Pipeline([
    transport.input(),
    stt,
    user_aggregator,
    llm,
    tts,
    transport.output(),
    euphon.agent_audio(),      # right after the output: the model must hear the bot
    assistant_aggregator,
])
```

All three pieces are needed. Without `agent_audio()` the model does not know when the bot is speaking, so any speech interrupts it, and a warning says so.

The input must be 16 kHz, which is Pipecat's default (`audio_in_sample_rate`). The bot's audio can have any rate.

### Reactions and other events

The model's events are pushed downstream as `EuphonEventFrame`. `backchannel` means that a short reaction from the bot fits here, while the user goes on speaking:

```python
class Reactions(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, EuphonEventFrame) and frame.event == "backchannel":
            ...  # frame.time, frame.data["probability"]: your app decides what to do
        await self.push_frame(frame, direction)
```

The plugin only sends the event: it never speaks or plays anything. If your app does, the user's turn stays open. For fewer events use `EuphonVADR(options={"reaction_rate": "low"})`, and `"off"` for none.

### Which reaction: Euphon Backchannel-R

The event says *when* a reaction fits. To know also *which* one, add [Euphon Backchannel-R](https://huggingface.co/tetiai/euphon-backchannel-r), a small text model that follows the transcript of your STT, in 98 languages:

```bash
pip install "pipecat-euphon-vad-r[reactions]"
```

```python
euphon = EuphonVADR(reactions=True)        # or reactions={"bits": 4} for the smaller file

# in your processor:
if isinstance(frame, EuphonEventFrame) and frame.event == "backchannel":
    reaction = frame.data["reaction"]      # "continuer", "empathy", "positive", "ouch", ... or "none"
```

`none` means that saying nothing is better. You choose the sound or the words for each reaction, in the voice of your bot. The text model reads what the STT has given so far (place `stt` before the user aggregator, as usual) and what the bot said last.

The events are listed in the [model card](https://huggingface.co/tetiai/euphon-vad-r#events).

### Settings

```python
EuphonVADR(options={"eot_min_silence_ms": 400, "eot_threshold": 0.47})   # faster, more cut pauses
```

The [responsiveness table](https://huggingface.co/tetiai/euphon-vad-r#responsiveness) gives the measured trade-off. `model_path="euphon-vad-r-int8.onnx"` loads a local file, for machines without network.

## Example

[`examples/voice_agent.py`](examples/voice_agent.py) is a complete bot you can talk to in the browser:

```bash
pip install "pipecat-ai[cartesia,deepgram,openai,runner,webrtc]" pipecat-euphon-vad-r
export DEEPGRAM_API_KEY=... OPENAI_API_KEY=... CARTESIA_API_KEY=...
python examples/voice_agent.py
```

## Limits

- About seven real interruptions in ten are caught while the bot is still speaking (71% on held-out real calls, with 12% false stops). The others start a turn as soon as the bot stops.
- The model works after echo cancellation. Browsers and phones do it by themselves.
- It takes about 3.3 ms of one CPU core for every 20 ms of audio.

## Licence

Apache 2.0, for this package and for the model.
