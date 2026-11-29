# Sample data

`clite101/frames/` holds 101 keyframes from a 7-minute phone video of Clite, the first room in the live demo, chosen from 2,803 candidate frames by `atomspace ingest`. `scenes/clite101/ingest.json` lists them, so they go straight into reconstruction.

```bash
cp -r test/clite101/frames scenes/clite101/
atomspace reconstruct clite101
atomspace splat clite101
atomspace bundle clite101
```

Steps and viewer instructions are in the main [README](../README.md#reconstruct-the-sample-scene). `reconstruct` needs 12 GB of VRAM, so on a smaller card run it on a free Kaggle T4 (see [env/README.md](../env/README.md#reconstruct-on-a-cloud-gpu)); `splat` runs from 4 GB.

Reconstructed from these frames, expect a recognisable Clite that's a little softer than the live demo, which used 400 keyframes of the same video.

These frames aren't under the MIT License: see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#images-and-sample-data).
