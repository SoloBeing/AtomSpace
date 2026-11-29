# Third-party notices

The [MIT License](LICENSE) covers AtomSpace's own code only. Everything below keeps its own license.

## Reconstruction

| Component | License | Where it's used |
|---|---|---|
| [MapAnything](https://github.com/facebookresearch/map-anything) code | Apache-2.0 | Installed by `env/setup_wsl.sh` at a pinned commit |
| [MapAnything Apache weights](https://huggingface.co/facebook/map-anything-apache) (`facebook/map-anything-apache`) | Apache-2.0 | Downloaded to the Hugging Face cache at a pinned revision, not in this repository |
| [UniCeption](https://github.com/castacks/UniCeption) | BSD-3-Clause | Installed with MapAnything |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Apache-2.0 | MapAnything's image encoder |
| [COLMAP](https://github.com/colmap/colmap) / [pycolmap](https://pypi.org/project/pycolmap/) | BSD-3-Clause | Bundle adjustment |

Our changes to these components: none to their source. At runtime `reconstruct` swaps in a chunked DINOv2 encoder call (8 images at a time), moves the encoder to the CPU once it's done, and allows only the memory-efficient and flash attention kernels, so ~100 views fit on a 15 GB GPU (`pipeline/atomspace/reconstruct/mapanything_sfm.py`).

## Viewer

| Component | License |
|---|---|
| [three.js](https://github.com/mrdoob/three.js) | MIT |
| [gaussian-splats-3d](https://github.com/mkkellogg/GaussianSplats3D) | MIT |
| [Fuse.js](https://github.com/krisk/Fuse) | Apache-2.0 |

## Pipeline

| Component | License |
|---|---|
| [gsplat](https://github.com/nerfstudio-project/gsplat) | Apache-2.0 |
| [PyTorch and torchvision](https://github.com/pytorch/pytorch) | BSD-style |
| [OpenCV](https://github.com/opencv/opencv-python) | Apache-2.0 for OpenCV; the wheels bundle other libraries under their own terms |
| [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy) | BSD-3-Clause |
| [Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU |
| [mapbox-earcut](https://github.com/skogler/mapbox_earcut_python) | ISC |
| [jsonschema](https://github.com/python-jsonschema/jsonschema) | MIT |
| [FFmpeg](https://ffmpeg.org/) | LGPL or GPL depending on the build; installed separately and run as a command-line tool, not distributed here |

## Images and sample data

The logo and room pictures in `docs/images/`, the videos in `docs/videos/`, and the sample frames in `test/`, which show real rooms, are **not** covered by the MIT License. They are included only so this project can be evaluated and its results reproduced.
