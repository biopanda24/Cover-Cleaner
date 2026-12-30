# Changelog

Version numbers follow semantic versioning: the minor number goes up for
new features, the patch number for fixes.

## 0.13.3 - 2026-12-30

- Build servers only: the release workflow uses the Node 24 versions of
  the upload and release steps (upload-artifact v7, action-gh-release
  v3), as GitHub is retiring Node 20. Nothing changes in the program.

## 0.13.2 - 2026-12-30

0.13.0 and 0.13.1 were tagged but not released (their tests failed on the
build servers); this release includes them.

- The Linux test machine installs the system graphics libraries Qt needs.
- The panning test allows for macOS, where the corner stops a few pixels
  short of the exact middle of the window.

### From 0.13.0

- **Panning past the edges:** when zoomed in, the image can be panned until
  any edge or corner is in the middle of the window, instead of stopping
  against the side of the view, so work along the edges is no longer
  squeezed into the frame. An image that fits the window stays centered.
- Zooming with the mouse wheel keeps the point under the pointer in place,
  also at the edges and corners.
- **Middle-button panning** works with every tool (Heal, Protect, Eraser,
  Pick, Drag to crop), so there is no need to switch back to move around.
- Drag to crop can start in the gray area outside the picture; the box
  stops at the image edge.

## 0.12.1 - 2026-12-06

- The README is rewritten: shorter, covering installing, using the editor,
  Auto, the ML pipeline, the command line and development.
- American spelling: "colour" is now "color" everywhere, including the
  editor (*Flat color cleanup*, *Unify colors*, *Tone and color*), Auto's
  report and the command-line help. Saved settings are unaffected.

## 0.12.0 - 2026-12-03

- **Save workflows:** *Options > Output* now holds a list of outputs, each
  with its own folder, format, bit depth, JPEG quality, long edge and file
  name suffix. Save, Save all and Auto-restore all write every ticked
  output in turn, from the same result - e.g. a full-size 16-bit PNG in
  `restored_full` and a 95% JPEG with a 2000 px long edge in
  `restored_web` - so settings no longer need switching between saves. A
  folder name means that folder next to each scan; a full path, that
  folder. Existing options become the first output.
- Save all and Auto-restore all show where each output goes; *Choose
  folder...* puts the output folders inside another folder for one run.
  Save with one output still asks for the file name; with several it writes
  them all.
- The side panel shows where Save writes (*Edit outputs...*) instead of a
  bit depth that overrode the options.
- Command line: without `--format`/`--bits`/`--long-edge`/`--suffix`, `auto`
  writes the outputs from Options; with them, one output with those
  settings. `-o` is the folder that takes the place of "next to the scans".

## 0.11.1 - 2026-12-03

Fixes from a code review:

- **Scratch folder:** a folder chosen in Options is no longer used directly:
  Cover Cleaner works in a `CoverCleaner-scratch` folder inside it, and
  start-up cleanup only removes its own session folders (exact name and a
  marker file). Before, choosing e.g. a whole drive could delete folders
  there whose names began with `session-`. On Linux the default moved from
  the shared /tmp to ~/.cache/covercleaner/scratch.
- **Going back to a scan:** the Heal/Protect brushes work at once (strokes
  were dropped until something re-rendered the scan); Pick black/white,
  Hold: before and Show repairs prepare the scan first and say so instead
  of doing nothing.
- **Painted repairs are not lost:** a render that finished after you
  painted and moved to another scan is no longer taken as that scan's
  up-to-date result (Save all could have saved it without the repair).
- **Save all** keeps working when you switch scans or open other files
  while it saves (files it was about to save could be deleted under it).
- **GPU support is recorded only when it was installed.** Installs on
  machines without an NVIDIA GPU no longer download ~1.5 GB of CUDA
  packages with every update (updates also check what is really installed,
  which repairs existing installs).
- **Quitting, or Update now, during Process all:** Update now waits for it;
  quitting asks and stops the worker processes at once (before, they kept
  running invisibly, and an update could be cancelled). Stop processing
  keeps the scans already being processed instead of discarding them.
- A scan that crashes a worker process is retried in a fresh process of
  its own, not inside the editor.
- **Drag to crop** with "Crop, deskew and flatten" switched off now says so
  instead of wiping painted repairs.
- **Two copies of Cover Cleaner at once** no longer cause a false "closed
  unexpectedly" report or overwrite each other's logs.
- Reset trim works after Auto finished while you were on another scan.
- Linux/macOS: the uninstaller removes an install made with `--dir`.
- The update helper reads uv's output as UTF-8 (a decoding error could hide
  why an update failed).

## 0.11.0 - 2026-12-03

Faster Auto, same results: on 24 scans (covers, discs, 600 dpi photos) Auto
took 39% less time (12.3 s -> 7.5 s per scan), with the same choices and
bit-identical images; with flat color cleanup on, 27% less.

- With flat color cleanup (Experimental) off - the default - Auto no
  longer searches for flat color areas at all (before, it searched only
  to write a line in the report). Switching the fix on for a scan still
  finds them.
- Dust is looked for once per scan instead of twice (Auto's check and the
  repair used the same image and settings), and flat color areas once
  instead of twice when the cleaner is on.
- Straightening maps are computed about 9 times faster, and the edge
  fitting of cover detection about 3 times faster (vectorised), both with
  bit-identical results.

## 0.10.0 - 2026-12-02

Python 3.14 and current libraries:

- Cover Cleaner now runs on Python 3.14.10 (3.10 reached its end of life in
  October 2026 and gets no more security fixes), with numpy 2.5.5, SciPy
  1.18.1, OpenCV 5.1, PySide6 6.12.1 and onnxruntime-gpu 1.26.0. Updating
  from an earlier version builds the new environment next to the old one
  and switches over; GPU users download the GPU packages again (about
  1.5 GB).
- Results are unchanged: on 24 scans (covers, discs, 600 dpi photos) Auto
  made the same choices and the images differ by less than 1/255, in both
  pipelines. Processing is about 5-7 % faster.
- GPU support stays on CUDA 12 (onnxruntime-gpu 1.26 is its last release;
  1.27+ need CUDA 13, i.e. NVIDIA driver 580+ and no GTX 10-series or older
  cards) and cuDNN 9.10 (with cuDNN 9.28 and 9.29 the model cannot run on
  the GPU).
- If the GPU cannot run the model, Cover Cleaner now uses the CPU openly
  (and notes why in the log) instead of onnxruntime quietly running it on
  the CPU about ten times slower while it looked like the GPU.
- Installers and updates retry setting up Python once: uv sometimes fails
  right after downloading a Python ("Missing expected target directory").
- Updates tidy up reliably: a previous environment that could not be
  deleted straight away (e.g. while antivirus scans it) is retried and
  otherwise removed by the next update, and Pythons no longer used are
  removed after any update (with uv's version links).

## 0.9.0 - 2026-12-02

- Long edge limit for saving (*Options > Output > Long edge*, off by
  default; `--long-edge` on the command line): Save, Save all and
  Auto-restore all shrink a result whose longer side is bigger than the
  limit to that size, keeping its proportions; smaller results are left
  alone. Resampling is antialiased Lanczos-3, which in measurements kept
  more fine detail than area averaging and, unlike OpenCV's linear, cubic
  and Lanczos resizers, does not let print dots or other fine patterns fold
  back as moire. The status bar and the Save all / batch report give the
  saved size.

## 0.8.0 - 2026-11-26

Working through a list:

- **Process all** runs Auto on every scan in the list in the background
  (several at a time) without saving, so you can go down the list and
  fine-tune; ✓ marks scans that are ready. **Save all…** then saves every
  scan as it is now - with your edits - rendering edited scans from your
  settings and running Auto only on scans never processed.
- Every scan in the list now keeps its finished result for the session, not
  only the last four: results are kept in a scratch folder (16-bit, exact),
  so going back to any scan is immediate instead of rendering it again
  (which looked like Auto running again). Folder: system temp by default,
  *Options > Processing > Scratch folder* to change; emptied on exit.

Cropping:

- **✂ Drag to crop**: drag a box on the result to keep just that part. It
  sets the trim, and painted repairs and staple fills move with it. *Reset
  trim* goes back to Auto's crop. Trim boxes accept up to 20 000 px.
- The trim boxes now follow *Rotate left/right*: "bottom" is always the
  side at the bottom as you see it (before, after a quarter turn it cropped
  a side edge).

## 0.7.1 - 2026-11-13

- Fixed a crash with GPU (CUDA) inpainting: opening a folder, letting a
  scan or two process and moving on could close Cover Cleaner at the first
  scan that needed ML inpainting (an access violation inside onnxruntime).
  It happened when the GPU model was first loaded on a background thread
  that had already processed other scans. The GPU model is now loaded and
  run on one dedicated thread that does nothing else.

## 0.7.0 - 2026-11-13

- Crash reports. The editor keeps a session log (files opened, Auto runs,
  renders, background jobs, free memory) and writes a report to the logs
  folder when something goes wrong: an uncaught Python error in any thread
  or a failed background job (shown straight away, the program keeps
  running), or a hard crash inside native code (OpenCV, Qt, onnxruntime, a
  GPU driver), captured with the stack of every thread as the program dies
  and offered at the next start. A session that ended without an error
  (Task Manager, out of memory) is reported too. *Help* has *Open crash
  reports and logs folder* and *Report a problem on GitHub*. Nothing is sent
  automatically.
- Dropping a single image (or choosing one with *File > Open*) opens just
  that image instead of every scan in its folder. *File > Open* can now
  pick several images; *Open folder* opens a whole folder.

## 0.6.0 - 2026-11-13

- Switching between scans in the list no longer starts each one over.
  Every scan you have opened keeps its settings, your edits (sliders,
  corners, staple fills), its painted repairs and the analysis report for
  the session, so going back to it skips Auto. The last few scans - up to
  four, while at least 2.5 GB of memory stays free - also keep the loaded
  image and finished result, so going back is instant. An Auto run or
  render that finishes after you moved on is kept for that scan instead
  of being thrown away. *Auto* still re-analyses a scan from scratch.

## 0.5.4 - 2026-11-13

- *Auto-restore all*: choosing the suggested `restored` folder no longer
  fails with "path does not exist" when the folder is new. It is created
  before the folder picker opens, and removed again if you cancel or pick
  a different folder.
- *Save*: cancelling no longer leaves an empty `restored` folder behind.

## 0.5.3 - 2026-11-13

- *Update now* failed on Windows installs: the program closed and started
  again without updating. The Windows installer writes `install.json` with
  a byte-order mark, which the updater could not read, so it did not find
  uv (or that GPU support was installed) and the package install failed.
  The update helper now reads it correctly and works out uv, GPU support
  and the right Python itself, so installed 0.5.0-0.5.2 copies can update
  to this version. New installs write `install.json` without the mark.

## 0.5.2 - 2026-11-13

- The new-version window shows what changed: the release notes appear
  formatted, with working links, above *Update now*, *View on GitHub*,
  *Skip this version* and *Later*. Choosing *Update now* starts the update
  without asking a second time.
- *Help > About > Check for updates* opens the same window.
- Each GitHub release now uses that version's CHANGELOG section as its
  notes (they were only a link to the list of commits).

## 0.5.1 - 2026-11-13

- The release build on GitHub failed: `installer/build.py --out dist` gave
  Inno Setup relative paths, which it reads from the .iss file's folder.
  The output folder is now always made absolute.
- GitHub Actions updated to versions that run on Node.js 24.

## 0.5.0 - 2026-11-13

- Program icon: a cover being wiped clean, halftoned and grimy on one side
  and clean on the other. It is drawn by `tools/make_icon.py` with simpler
  versions for small sizes, and used for the window, the Windows taskbar
  (Cover Cleaner gets its own taskbar entry instead of Python's), the
  setup program, Start menu and desktop shortcuts, Add/Remove Programs,
  the Linux applications menu and the macOS app.

## 0.4.1 - 2026-11-13

Installs are self-contained and reproducible:

- Each install has its own Python 3.10.22 in its folder: never the
  system's, not on PATH or in the registry, removed when uninstalling.
  The uv version that sets it up is pinned too.
- Packages are installed from `requirements.lock` /
  `requirements-gpu.lock`: exact versions with SHA-256 checksums, the
  versions the tests ran with (`installer/lock.py` writes them).
- Only the Qt parts Cover Cleaner uses are installed (PySide6-Essentials):
  about 460 MB less than the full PySide6.
- Updates install the new release's locked packages; if a release moves
  to a different Python, a new environment is built beside the old one
  and swapped in. A failed update also puts the previous package versions
  back. The update helper runs from the base Python so the environment
  can be replaced.
- GitHub Actions runs the tests on Windows, Linux and macOS with exactly
  the shipped Python and packages, on every push; installers are only
  built when they pass.

## 0.4.0 - 2026-11-13

Installers and updates:

- Installers for Windows (setup .exe), Linux (.run) and macOS (.command),
  built by `installer/build.py` and, on a version tag, by a GitHub Actions
  workflow that publishes the release. Each sets up its own Python and
  packages and offers - on by default - the ML models and NVIDIA GPU
  support (`python -m covercleaner.setup_models` does the same later).
- *Help > About* links to the GitHub project and has *Check for updates*.
- Cover Cleaner checks for a new version when it starts (can be turned off
  in Options; a version can be skipped) and can update itself: it
  downloads the release, checks its SHA-256, installs it after closing,
  keeps the models, rolls back on failure and starts again.
- Downloads use the system certificate store (truststore), so HTTPS checks
  no longer fail at random on Windows.
- Requires OpenCV 5.

## 0.3.1 - 2026-11-13

Fixes from a code review:

- Results are never written into a scans folder: a `restored` folder
  inside it is used instead (command line too), so originals can't be
  overwritten.
- Output names are reserved for the whole batch up front: two scans with
  the same name (a.png and a.tif, or front.png from two folders) no longer
  overwrite each other in a parallel batch.
- A one-scan batch into a folder with a dot in its name works (the editor's
  target is always a folder; the command line treats `-o` as a file only
  when it ends in an image extension).
- If a batch worker crashes, the remaining scans are retried one at a time
  instead of all being reported as failed.
- The GPU copy of the model is made once before a parallel batch starts,
  not by every worker at once.
- Editor: rotating, trimming, moving corners, Detect outline and Whole
  image clear staple fills and painted repairs (they no longer land on the
  wrong spot), with a note in the status bar.
- Editor: browsing through files while one renders no longer queues
  several Auto runs that overwrite your edits.
- Editor: Detect outline uses the fallback DPI and the Auto crop rules from
  Options, and runs in the background, as does Detect screen.
- Editor: a pending Pick white/black ends when another scan is opened.
- Editor: files dropped from different drives together open correctly.
- Scan resolution is read from TIFF files and from JPEG Exif data, and
  JFIF resolutions in dots per cm are converted.
- Flat color cleanup: much faster and lighter with many colors (22
  colors: 21 s -> 4 s on a test image); results unchanged.
- Options file: an unreadable value only resets that one option, and
  text like "false" is read correctly.
- No console window flashes when checking GPU memory; tiny images no
  longer crash edge shading.
- Removed the "Straighten curved edges" checkbox (it had no effect) and
  other unused code.

## 0.3.0 - 2026-11-13

- Drag scans and/or folders onto the editor window to open them: a
  folder lists its scans, a single scan opens with the rest of its folder,
  several files and folders are listed together.
- `python -m covercleaner gui` (and `CoverCleaner.bat`) accept several
  scans and folders, e.g. when files are dropped onto the .bat.
- Options: bit depth is greyed out while JPEG is the selected format.

## 0.2.1 - 2026-11-13

- Options: the About tab is gone (Help > About shows the same); the
  options file location is shown at the bottom of the dialog.
- Options: JPEG quality is only shown when JPEG is the selected format.

## 0.2.0 - 2026-11-13

- Options menu (Settings > Options...): default save location, format, bit
  depth, JPEG quality, file name suffix and overwrite, saving the settings
  (.json) with results, output scale; default pipeline, GPU on/off, scans
  processed at once, fallback DPI; switches for the Auto crop rules; model
  file status; credits.
- Flat color cleanup is marked Experimental and is off by default in
  Auto; switch it on in Options ("Use flat color cleanup when flat sections
  are detected"), or for one scan in the editor.
- Help > About shows the version and credits.
- The editor's batch runs several scans at once.
- Everything before this release: crop, deskew and rectangle fit; white
  borders, one-sided strips, items under the jacket, standard sizes;
  staples; descreen, shading, dust and glare; flat color cleanup with
  sections, pockets and clean edges; tone and sharpening; discs levelled
  and turned upright by their text; ML inpainting (LaMa) on the GPU;
  parallel command-line batch.
