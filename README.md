# Kitchen Ears

A test page that listens to a gas-stove kitchen through the phone's microphone and:

- counts pressure cooker whistles and alerts at the number you set
- warns when milk is about to boil (early version)
- tells you when a burner has been on for a long time (early version)
- records labelled sound clips for training
- checks a saved recording

Everything runs on the phone. No sound leaves the device.

**Live page:** https://amanseek.github.io/kitchen-ears/ (after GitHub Pages is turned on)

## Files

| File | What it is |
|---|---|
| `index.html` | The whole test page, with the sound model built in |
| `model.json` | The sound model (version 0), the same one that is inside `index.html` |
| `clips/` | The 8 online clips used for training (see `CREDITS.md`) |
| `scripts/prepare_clips.sh` | Converts the clips to the format training needs |
| `scripts/train.py` | Trains the sound model and writes `model.json` |
| `scripts/spectrogram.py` | Draws a sound graph of a clip |
| `scripts/make_test_wav.py`, `scripts/test_page.py` | Make a test sound and test the page in a headless browser |

## Sound model (version 0)

Six kinds of sound: quiet, flame, cooker steam, whistle, getting hot, boiling.

- Each 1 second of sound becomes 64 numbers: 32 pitch bands (100 to 8,000 Hz), their average and how much they change.
- A small neural network (64 → 32 → 6) built with scikit-learn.
- Trained on 8 online clips cut into many 1-second pieces, with pitch changes, background noise and flame mixed in.
- Held-out accuracy was 93%, but the test pieces came from the same clips, so real kitchens will be worse.

## Retrain

```
pip install numpy scikit-learn
sh scripts/prepare_clips.sh
python scripts/train.py clips48 model.json
```

Then replace the `const MODEL = {...}` line in `index.html` with the new `model.json` contents.
