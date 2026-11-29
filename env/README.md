# GPU environment

The GPU stages (`reconstruct`, `splat`) need an NVIDIA card from the RTX 20 series (Turing) or newer. `splat` needs 4 GB of VRAM (8 GB recommended); `reconstruct` needs 12 GB, so on a smaller card run it in the cloud (below). They run in WSL2 on Windows, or on native Linux.

Heads-up: we haven't re-run the local setup below since switching reconstruction to MapAnything. The cloud route further down is the one we've tested end to end, on a Kaggle T4 and a Colab A100.

## Setup (once per machine)

1. **Windows:** install the latest NVIDIA Game Ready or Studio driver. Don't install a driver inside WSL, because it picks up the Windows driver.
2. **Windows PowerShell:** `wsl --install -d Ubuntu-24.04`, then restart.
3. **Ubuntu:**
   ```bash
   nvidia-smi                                   # must list your GPU
   sudo apt update && sudo apt install -y build-essential git git-lfs wget libgl1 libglib2.0-0
   # install Miniconda: https://docs.anaconda.com/miniconda/, then open a new terminal
   ```
4. **Clone inside the Linux filesystem** (`~/AtomSpace`, not `/mnt/c/...`). Builds and frame I/O are much slower across the Windows mount.
   ```bash
   git clone https://github.com/SoloBeing/AtomSpace.git ~/AtomSpace && cd ~/AtomSpace
   bash env/setup_wsl.sh
   conda activate atomspace
   python env/smoke_test.py
   ```

`setup_wsl.sh` reads the card's compute capability and builds gsplat for it (`7.5` Turing, `8.6` Ampere, `8.9` Ada, `12.0` Blackwell). gsplat, MapAnything and pycolmap are pinned to fixed versions, and the script checks after each install step that PyTorch is still the CUDA 12.8 build. MapAnything's weights download to the Hugging Face cache on the first `reconstruct`, at a pinned revision.

## Reconstruct on a cloud GPU

If your card has less than 12 GB, run the pipeline in a notebook and bring the scene back:

1. **Kaggle (free T4, 15 GB): start here.** Takes up to 101 keyframes.
2. **Colab Pro (A100): for a sharper result.** Takes up to 400 keyframes.

`setup_wsl.sh` needs conda, so in the notebook install with pip instead. Keep the notebook's own PyTorch: without the `-c keep_torch.txt` constraint, a dependency pulls the newest PyTorch from PyPI, built for a newer driver than the notebook has.

```bash
git clone https://github.com/SoloBeing/AtomSpace.git && cd AtomSpace
pip freeze | grep -iE '^(torch|torchvision)==' > keep_torch.txt
pip install -c keep_torch.txt "mapanything @ git+https://github.com/facebookresearch/map-anything@3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9" pycolmap==4.2.1 gsplat==1.5.3 plyfile ninja
pip install -c keep_torch.txt -e pipeline
atomspace run myroom path/to/video.mp4   # the keyframe limit follows the notebook's GPU
```

gsplat compiles its CUDA kernels the first time `splat` runs, which takes about 5 minutes with no output.

Then download `scenes/myroom/` and carry on locally with `atomspace scale`, `navmesh` and `bundle`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no kernel image is available for execution on the device` | PyTorch isn't the cu128 build. Re-run `pip install -r env/requirements-gpu.txt`. |
| `nvidia-smi` not found in WSL | Update the Windows NVIDIA driver, then run `wsl --shutdown` and reopen. |
| gsplat build fails with an `nvcc` error | Run `conda activate atomspace` first so `CUDA_HOME` points at CUDA 12.8. |
| gsplat build dies with `Killed` | Out of RAM during compilation. Re-run with fewer jobs: `MAX_JOBS=2 bash env/setup_wsl.sh`. |
| `ImportError: libGL.so.1` | `sudo apt install -y libgl1 libglib2.0-0` |
| `.splat` / `.ply` / video files are tiny text files starting with `version https://git-lfs` | git-lfs wasn't installed when you cloned. `sudo apt install -y git-lfs && git lfs install && git lfs pull` |
