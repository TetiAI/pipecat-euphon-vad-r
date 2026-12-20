# Changelog

## 0.2.0

`EuphonVADR(reactions=True)`: the `backchannel` event also says which reaction fits (`data["reaction"]`), chosen from the transcript by Euphon Backchannel-R, in 98 languages. Optional: `pip install "pipecat-euphon-vad-r[reactions]"`. Nothing changes without it.

## 0.1.1

The `backchannel` event is documented better, and a test checks that a reaction of the bot leaves the user's turn open.

## 0.1.0

First version: VAD analyzer, turn start and stop strategies, bot audio tap, event frames. Model: Euphon VAD-R 1.1.1.
