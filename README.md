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

## Sound model (version 1)

Five kinds of sound: quiet, cooking (flame on), boiling, whistle, other sounds (talking, TV, mixer, fans).

- **Ears:** Google's free YAMNet model (in `yamnet/`, browser version), which already knows hundreds of everyday sounds.
- **Our part:** a small final layer (`model_v1.json`) trained on about 200 Freesound recordings plus the 8 original clips:
  boiling in different pots and kettles, cooker whistles and steam, gas burners, frying, and everyday kitchen noise.
  Cooking sounds were also mixed with flame and background noise.
- The page smooths decisions over about 3 seconds and says "Not sure" when it isn't confident.
- If YAMNet can't load, the page falls back to the basic version-0 model.
- **Boiling is its own check**, not a competing label: it combines our model's boiling guess with YAMNet's own
  "Boiling" score. The screen shows "Flame on" for any lit burner and "Flame on · Boiling" when it hears boiling.
- **Watch milk compares the pot with itself:** it learns the pot's sound in the first 10 seconds, then gives an
  orange "Milk will boil soon" warning when the sound and boiling signals start rising, and a red "Milk is boiling"
  alarm when the boiling signals stay clearly high for 3 seconds. Whistles don't set it off.

**Honest test** (recordings it never saw in training): right about 57% of the time over 3-second stretches,
and about 66% for a whole recording. Boiling is often mixed up with other cooking sounds, because online
clips are labelled loosely. Real recordings from real kitchens are the next step.

## Retrain

```
pip install numpy scikit-learn tensorflow tensorflow-hub
python scripts/collect_freesound.py data          # downloads the clips listed in clips/freesound_credits.csv style
sh scripts/prepare_clips.sh                       # converts the original 8 clips to clips48/
python scripts/train_v1.py data clips48 model_v1.json
```

Training clips are not stored in this repo (about 240 MB). `clips/freesound_credits.csv` lists each one with its
author, licence (CC0 or CC BY only) and link.
