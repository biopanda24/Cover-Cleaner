# Cover Cleaner

Restores scanned media covers (CD, DVD, VHS, cassette) toward what the
original artwork looked like before it was printed and scanned.

It crops and straightens the cover, then removes the halftone dot pattern,
edge shadows, dust, glare and grain, and resets grayish blacks and tinted
whites. **Auto** does all of this in one click and reports every decision;
any fix can then be adjusted by hand.

## Install

Download the installer for your system from the
[releases page](https://github.com/biopanda24/Cover-Cleaner/releases):

| System | File | |
|---|---|---|
| Windows | `CoverCleaner-<version>-windows-setup.exe` | Installs for the current user; no admin rights needed |
| Linux | `CoverCleaner-<version>-linux.run` | Run with `bash`; needs the `libxcb-cursor0` library |
| macOS | `CoverCleaner-<version>-macos.zip` | Unzip and open the `.command` file (if blocked: right-click > Open) |

Each installer is self-contained: it brings its own Python and pinned
packages and leaves any Python already on the computer alone. It offers two
optional downloads, both recommended:

- **ML models** (about 160 MB): better repairs in textured areas, and
  turning discs upright.
- **NVIDIA GPU acceleration** (about 1.5 GB, Windows and Linux): ML repairs
  about 20 times faster.

Cover Cleaner checks for updates when it starts and from *Help > About*.
*Update now* installs the new version and keeps your models and options; if
anything fails, the previous version is put back.

## Using it

Drop scans or folders onto the window. **Auto** restores the current scan;
from there:

- Zoom with the mouse wheel and drag to pan; the middle mouse button pans
  with any tool. When zoomed in, any edge can be pulled to the middle of
  the window.
- Every fix has an on/off box and sliders.
- Fix the crop by dragging the corners in *Original + outline*, or with
  **Drag to crop**.
- The **Heal / Protect / Eraser** brushes repair or protect spots by hand.
- **Pick black / Pick white** set the tone from a click.
- Hold **Space** to compare with the unprocessed scan.

To work through a list of scans:

1. **Process all** runs Auto on every scan in the background; a ✓ marks the
   finished ones.
2. Go down the list and adjust whatever needs it. Each scan keeps its
   changes when you switch between them.
3. **Save all** saves every scan as it is now.

**Auto-restore all** runs Auto and saves in one step, with no review.

While Cover Cleaner is open, results are kept in a scratch folder (about
50-100 MB per scan) that is emptied when it closes. You can move it to
another drive in *Options > Processing*.

### Outputs

*Settings > Options > Output* holds a list of outputs, and every save
writes all the ticked ones. For example: a full-size 16-bit PNG in
`restored_full` and a 95% JPEG with a 2000 px long edge in `restored_web`.
Each output has its own folder, format, bit depth, JPEG quality, file name
suffix and optional long edge (results are only ever shrunk, with Lanczos
resampling).

## Auto mode

Auto turns a fix on only when it finds evidence for it, and is cautious
where a mistake would damage the picture:

- Dust is removed automatically only on flat color, not inside photos.
- Glare is reported but never removed automatically.
- Black and white are set only from neutral ink and bare paper, so colored
  covers keep their palette.
- The crop steps over lid shadows, finds white covers on a white lid from
  the standard CD sizes, and trims worn edges and booklet staples.
- Discs are cropped square on white and turned upright by reading their
  text.
- **Flat color cleanup** (Experimental) repaints solid-color artwork with
  clean, even colors. It is off by default; turn it on in *Options > Auto*,
  or for one scan in the Fixes panel.

## Traditional and ML

The **Pipeline** selector chooses how dust and brush repairs are filled:

- **Traditional:** classic image processing only.
- **ML** (the default when the models are installed): repairs in textured
  areas use the [LaMa](https://huggingface.co/opencv/inpainting_lama)
  inpainting network, which left a third to half the error of Traditional in
  tests. Flat areas still use the traditional fill, which is exact there.

LaMa takes about 3 s per 512 px area on the CPU and about 0.16 s on an
NVIDIA GPU. Set `COVERCLEANER_DEVICE=cpu` to force the CPU. The models come
from [OpenCV's model zoo](https://huggingface.co/opencv) (Apache-2.0).

## Command line

```
python -m covercleaner auto Scans -o output
python -m covercleaner apply scan.png -p scan.json -o fixed.png
python -m covercleaner --help
```

`auto` restores every scan it is given. It uses the settings from Options;
flags such as `--format`, `--long-edge`, `--pipeline` and `-j` override them
for one run.

## Problems

If something goes wrong, Cover Cleaner writes a crash report. *Help > Open
crash reports and logs folder* shows it, and *Help > Report a problem on
GitHub* opens an issue to attach it to. Nothing is sent automatically.

## Development

Set up a source checkout with [uv](https://docs.astral.sh/uv/):

```
uv venv --managed-python --python 3.14.10 .venv
uv pip install --python .venv --require-hashes -r requirements.lock
uv pip install --python .venv --require-hashes -r requirements-gpu.lock   (optional, NVIDIA GPU)
uv pip install --python .venv pytest
.venv\Scripts\python -m pytest
```

Start the editor with `CoverCleaner.bat`, or `python -m covercleaner`.

- **Code:** `covercleaner/` has one module per stage plus `gui/` for the
  editor; `tests/` and `tools/` hold the tests and review scripts.
- **Versions:** semantic versioning; see [CHANGELOG.md](CHANGELOG.md).
- **Pinned versions:** Python in `.python-version`, packages in
  `requirements.lock` and `requirements-gpu.lock` (written from a tested
  `.venv` by `installer/lock.py`), uv in `installer/build.py`.
- **Installers:** `python installer/build.py` builds them into `dist/` (the
  Windows setup needs [Inno Setup 6](https://jrsoftware.org/isinfo.php)).
  Pushing a `v*` tag runs the tests on Windows, Linux and macOS, then builds
  and publishes the release.
