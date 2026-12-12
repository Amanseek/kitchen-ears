#!/bin/sh
# Convert every clip in clips/ to mono 48 kHz WAV in clips48/ (what train.py reads).
# Needs ffmpeg. Run from the repo root: sh scripts/prepare_clips.sh
mkdir -p clips48
for f in clips/*; do
  b=$(basename "${f%.*}")
  ffmpeg -loglevel error -y -i "$f" -ac 1 -ar 48000 "clips48/$b.wav"
done
echo "Done: clips48/"
