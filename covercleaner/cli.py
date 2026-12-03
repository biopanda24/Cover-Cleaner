"""Command line / batch interface.

    python -m covercleaner auto  Scans/ -o output/   [-j 6] [--flat]
    python -m covercleaner apply scan.png -p scan.json -o fixed.png
    python -m covercleaner gui [image]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from . import ml
from .auto import auto_params
from .imageio import SUPPORTED, load_image, read_dpi, save_image
from .params import Params
from .pipeline import Pipeline


def _collect(inputs: list[str]) -> list[str]:
    files: list[str] = []
    for item in inputs:
        if os.path.isdir(item):
            for name in sorted(os.listdir(item)):
                if name.lower().endswith(SUPPORTED):
                    files.append(os.path.join(item, name))
        else:
            hits = sorted(glob.glob(item))
            files.extend(hits if hits else [item])
    return files


def available_memory() -> int | None:
    """Bytes of memory free for use, or None if unknown."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("pt", ctypes.c_ulonglong), ("pa", ctypes.c_ulonglong),
                            ("vt", ctypes.c_ulonglong), ("va", ctypes.c_ulonglong),
                            ("ve", ctypes.c_ulonglong)]
            m = _Mem()
            m.len = ctypes.sizeof(_Mem)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return int(m.avail)
        elif os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def default_jobs(n_files: int, gpu: bool = False) -> int:
    """Scans processed at once: about one per four CPU threads (each scan
    still uses a few threads inside OpenCV), at most one per ~3 GB of
    memory, which a large scan with its cached stages can use, and - when
    ML inpainting runs on the GPU - one per ~1.9 GB of free GPU memory."""
    cpus = os.cpu_count() or 1
    jobs = max(1, cpus // 4)
    avail = available_memory()
    if avail:
        jobs = min(jobs, max(1, int(avail / 3e9)))
    if gpu:
        free = ml.gpu_free_mb()
        if free:
            jobs = min(jobs, max(1, int((free - 500) / 1900)))
    return max(1, min(jobs, n_files))


def _worker_init(threads: int) -> None:
    import cv2
    cv2.setNumThreads(threads)


IMAGE_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")


def _resized(result, saved_width: int) -> str:
    return "" if saved_width == result.shape[1] else \
        f", shrunk from {result.shape[1]} x {result.shape[0]}"


def _write_outputs(result, params, dsts, st) -> tuple[list[str], bool]:
    """Write `result` to every (output, file) in `dsts`; report lines and ok.
    One output failing (e.g. a folder that cannot be written) does not stop
    the others."""
    lines, ok = [], True
    for out, dst in dsts:
        try:
            w, h = save_image(dst, result, out.bits, out.jpeg_quality, out.long_edge)
            if st.save_params and params is not None:
                with open(os.path.splitext(dst)[0] + ".json", "w", encoding="utf8") as fh:
                    fh.write(params.to_json())
            lines.append(f"   -> {dst}  ({w} x {h}{_resized(result, w)})")
        except Exception as exc:
            lines.append(f"   FAILED -> {dst}: {exc}")
            ok = False
    return lines, ok


def _auto_one(path: str, dsts: list | None, opts: dict) -> tuple[str, bool]:
    """Analyse and restore one scan into the outputs `dsts` [(OutputSpec, file)].
    Returns (report text, ok)."""
    from . import settings as _settings
    t0 = time.time()
    st = _settings.AppSettings.from_dict(opts["settings"])
    ml.set_use_gpu(st.use_gpu)
    lines = [f"== {path}"]
    try:
        src = load_image(path)
        pipe = Pipeline(src)
        params, report = auto_params(src, pipeline=pipe, mode=st.mode(ml.available()),
                                     dpi=st.dpi_for(read_dpi(path)), flat_cleaner=st.flat_cleaner,
                                     rules=st.rules, scale=st.scale)
        lines += ["   " + line for line in report]
        if opts.get("analyze_only") or not dsts:
            return "\n".join(lines), True
        result = pipe.run(params)
        out_lines, ok = _write_outputs(result, params, dsts, st)
        lines += out_lines
        lines.append(f"   ({time.time() - t0:.1f}s)")
        return "\n".join(lines), ok
    except Exception as exc:  # keep going with the rest of the batch
        lines.append(f"   FAILED: {exc}")
        return "\n".join(lines), False


# ---- editor: process the whole list without saving, then save it all ----------
def process_one(path: str, result_file: str, opts: dict) -> dict:
    """Auto on one scan; the result goes to `result_file` (scratch), not saved."""
    from . import scratch
    from . import settings as _settings
    t0 = time.time()
    st = _settings.AppSettings.from_dict(opts["settings"])
    ml.set_use_gpu(st.use_gpu)
    try:
        src = load_image(path)
        pipe = Pipeline(src)
        params, report = auto_params(src, pipeline=pipe, mode=opts.get("mode") or st.mode(ml.available()),
                                     dpi=st.dpi_for(read_dpi(path)), flat_cleaner=st.flat_cleaner,
                                     rules=st.rules, scale=st.scale)
        scratch.save_result(result_file, pipe.run(params))
        geom = pipe.stage_output("geometry")
        return dict(path=path, ok=True, params=params.to_json(), report=list(report),
                    result_file=result_file, seconds=time.time() - t0,
                    geom_shape=list(geom.shape[:2]) if geom is not None else None)
    except Exception as exc:
        return dict(path=path, ok=False, error=f"{type(exc).__name__}: {exc}")


def save_one(path: str, dsts: list, opts: dict, job: dict) -> tuple[str, bool]:
    """Save one scan as it is in the editor: its result from the scratch folder,
    or its settings (and painted masks) rendered, or - never processed - Auto."""
    from . import scratch
    from . import settings as _settings
    from .params import Params
    if not job.get("result_file") and not job.get("params"):
        return _auto_one(path, dsts, opts)
    st = _settings.AppSettings.from_dict(opts["settings"])
    ml.set_use_gpu(st.use_gpu)
    t0 = time.time()
    try:
        params = Params.from_json(job["params"]) if job.get("params") else None
        if job.get("result_file"):
            result, how = scratch.load_result(job["result_file"]), "as edited"
        else:
            pipe = Pipeline(load_image(path))
            masks = job.get("masks")
            if masks:
                import cv2
                import numpy as np
                pipe.heal_mask = cv2.imdecode(np.frombuffer(masks[0], np.uint8), cv2.IMREAD_UNCHANGED)
                pipe.protect_mask = cv2.imdecode(np.frombuffer(masks[1], np.uint8), cv2.IMREAD_UNCHANGED)
                pipe.masks_changed()
            result, how = pipe.run(params), "rendered from your settings"
        out_lines, ok = _write_outputs(result, params, dsts, st)
        return "\n".join([f"== {path}  ({how}, {time.time() - t0:.1f}s)"] + out_lines), ok
    except Exception as exc:
        return f"== {path}\n   FAILED: {exc}", False


_active_pools: set = set()


def _terminate(ex) -> None:
    """Stop a worker pool now: kill its processes (running scans are lost)."""
    for proc in list((getattr(ex, "_processes", None) or {}).values()):
        try:
            proc.terminate()
        except Exception:
            pass
    ex.shutdown(wait=False, cancel_futures=True)
    _active_pools.discard(ex)


def terminate_pools() -> None:
    """Kill every worker pool of this process (the editor is quitting), so the
    program does not keep running invisibly until their scans finish."""
    for ex in list(_active_pools):
        _terminate(ex)


def _isolated(fn, task):
    """Run one task in a fresh worker process of its own (after a worker died),
    so a scan that crashes a process cannot take the caller down with it."""
    from concurrent.futures.process import BrokenProcessPool
    ex = ProcessPoolExecutor(1, initializer=_worker_init, initargs=(os.cpu_count() or 1,))
    _active_pools.add(ex)
    try:
        return ex.submit(fn, *task).result()
    except BrokenProcessPool:
        return RuntimeError("the worker process stopped unexpectedly on this scan "
                            "(out of memory, or a crash)")
    finally:
        _active_pools.discard(ex)
        ex.shutdown(wait=True)


def run_pool(fn, tasks: list[tuple], jobs: int, on_result, stop=None, kill=None) -> None:
    """Run fn(*task) for each task, `jobs` at a time in worker processes, and
    call on_result(task, result_or_exception) as each finishes (in the calling
    thread). `stop` (threading.Event): start nothing new, but collect what is
    already running. `kill`: stop at once (see terminate_pools). Tasks whose
    worker died are retried one at a time, each in a fresh process."""
    from concurrent.futures.process import BrokenProcessPool

    def halted(ev):
        return ev is not None and ev.is_set()

    if not tasks:
        return
    jobs = max(1, min(jobs, len(tasks)))
    if jobs == 1:
        for t in tasks:
            if halted(stop) or halted(kill):
                return
            try:
                res = fn(*t)
            except Exception as exc:
                res = exc
            on_result(t, res)
        return
    threads = max(1, (os.cpu_count() or 1) // jobs)
    retry = []
    ex = ProcessPoolExecutor(jobs, initializer=_worker_init, initargs=(threads,))
    _active_pools.add(ex)
    try:
        futures = {ex.submit(fn, *t): t for t in tasks}
        pending = set(futures)
        stopping = False
        while pending:
            if halted(kill):
                _terminate(ex)
                return
            if halted(stop) and not stopping:
                stopping = True
                for f in pending:
                    f.cancel()                     # those not started yet
            done = [f for f in pending if f.done()]
            if not done:
                time.sleep(0.1)
                continue
            for f in done:
                pending.discard(f)
                if f.cancelled():
                    continue
                try:
                    res = f.result()
                except BrokenProcessPool:          # a worker died (out of memory, a crash)
                    retry.append(futures[f])
                    continue
                except Exception as exc:
                    res = exc
                on_result(futures[f], res)
    finally:
        if ex in _active_pools:
            _active_pools.discard(ex)
            ex.shutdown(wait=not halted(kill), cancel_futures=True)
    for t in retry:
        if halted(stop) or halted(kill):
            return
        on_result(t, _isolated(fn, t))


def plan_outputs(files: list[str], st, output: str | None = None,
                 output_is_dir: bool = False) -> dict:
    """The files each scan is saved to: {scan: [(OutputSpec, file), ...]}, one
    per enabled output, all different and none over an original.

    `output` is a folder that takes the place of "next to the scans" (named
    output folders are made inside it) - or, for a single scan on the command
    line, a file name when it ends in an image extension and is not a folder.
    """
    import dataclasses
    outs = st.enabled_outputs()
    if (output and len(files) == 1 and not output_is_dir and not os.path.isdir(output)
            and os.path.splitext(output)[1].lower() in IMAGE_EXTS):
        dst = os.path.abspath(output)
        if os.path.normcase(dst) == os.path.normcase(os.path.abspath(files[0])):
            raise ValueError(f"refusing to overwrite the scan itself: {dst}")
        ext = os.path.splitext(dst)[1].lower().lstrip(".")
        fmt = {"jpeg": "jpg", "tiff": "tif"}.get(ext, ext)
        out = dataclasses.replace(outs[0] if outs else _default_output(), format=fmt).clean()
        return {files[0]: [(out, dst)]}
    taken: set = set()
    return {f: [(o, st.output_path(f, o, output, taken)) for o in outs] for f in files}


def _default_output():
    from .settings import OutputSpec
    return OutputSpec()


def run_batch(files: list[str], st, output: str | None = None, analyze_only: bool = False,
              emit=print, progress=None, output_is_dir: bool = False, kill=None) -> int:
    """Run Auto on `files` with options `st` (AppSettings); returns the number
    that failed.  `emit` receives each scan's report as it finishes,
    `progress(done, total)` the count."""
    ml.set_use_gpu(st.use_gpu)
    opts = dict(settings=st.to_dict(), analyze_only=analyze_only)
    if not analyze_only and not st.enabled_outputs():
        emit("No outputs are switched on (Options > Output): nothing to save.")
        return len(files)
    dsts = {} if analyze_only else plan_outputs(files, st, output, output_is_dir)
    mode = st.mode(ml.available())
    use_gpu = mode == "ml" and ml.gpu_usable()
    jobs = st.jobs if st.jobs > 0 else default_jobs(len(files), use_gpu)
    jobs = max(1, min(jobs, len(files)))
    if use_gpu and jobs > 1:
        ml.prepare_gpu_model()            # convert once here, not in every worker
    t_start = time.time()
    failed = 0
    done = 0

    def report(text, ok):
        nonlocal failed, done
        done += 1
        emit(f"[{done}/{len(files)}] " + text if len(files) > 1 else text)
        failed += not ok
        if progress:
            progress(done, len(files))

    def on_result(task, res):
        if isinstance(res, Exception):
            report(f"== {task[0]}\n   FAILED: {res}", False)
        else:
            report(*res)

    if jobs > 1:
        emit(f"Processing {len(files)} scans, {jobs} at a time.")
    run_pool(_auto_one, [(path, dsts.get(path), opts) for path in files], jobs, on_result,
             kill=kill)
    emit(f"Done: {done - failed} of {len(files)} scans in {time.time() - t_start:.0f}s"
         + (f", {failed} failed." if failed else "."))
    return failed + (len(files) - done)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="covercleaner", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    from . import __version__
    ap.add_argument("--version", action="version", version=f"Cover Cleaner {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    a = sub.add_parser("auto", help="analyse and restore scans automatically",
                       description="Defaults come from Options (the editor's Settings > "
                                   "Options...); these flags override them for this run.")
    a.add_argument("inputs", nargs="+", help="image files, folders or wildcards")
    a.add_argument("-o", "--output", help="folder in place of 'next to the scans' for the "
                                         "outputs (or a file for a single input)")
    a.add_argument("--format", default=None, choices=["png", "tif", "jpg"],
                   help="with --bits/--long-edge/--suffix: save one output with these "
                        "instead of the outputs set in Options")
    a.add_argument("--bits", type=int, default=None, choices=[8, 16])
    a.add_argument("--scale", type=float, default=None, help="resize factor for the result")
    a.add_argument("--long-edge", type=int, default=None, metavar="PX",
                   help="shrink saved results to this long side (0: off)")
    a.add_argument("--suffix", default=None, help="added to each file name, e.g. _clean")
    a.add_argument("--save-params", action=argparse.BooleanOptionalAction, default=None,
                   help="write the chosen settings next to each result (.json)")
    a.add_argument("--analyze-only", action="store_true", help="report only, write nothing")
    a.add_argument("--pipeline", choices=["traditional", "ml"], default=None,
                   help="ml uses neural inpainting for repairs (default from Options: ml when "
                        "the model file is present)")
    a.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=None,
                   help="run ML inpainting on the GPU when available")
    a.add_argument("--flat", action=argparse.BooleanOptionalAction, default=None,
                   help="(Experimental) flat colour cleanup when flat sections are detected")
    a.add_argument("--dpi", type=float, default=None,
                   help="DPI to assume for scans that store none")
    a.add_argument("-j", "--jobs", type=int, default=None,
                   help="scans processed at once (0: from CPU threads and memory)")

    b = sub.add_parser("apply", help="apply saved settings (.json) to a scan")
    b.add_argument("input")
    b.add_argument("-p", "--params", required=True)
    b.add_argument("-o", "--output", required=True)
    b.add_argument("--bits", type=int, default=8, choices=[8, 16])
    b.add_argument("--long-edge", type=int, default=0, metavar="PX",
                   help="shrink the result to this long side (0: off)")

    g = sub.add_parser("gui", help="open the interactive editor (default)")
    g.add_argument("paths", nargs="*", help="scans and/or folders to open")

    args = ap.parse_args(argv)
    if args.cmd in (None, "gui"):
        from .gui.app import run_gui
        return run_gui(getattr(args, "paths", None))

    if args.cmd == "apply":
        with open(args.params, encoding="utf8") as fh:
            params = Params.from_json(fh.read())
        result = Pipeline(load_image(args.input)).run(params)
        w, h = save_image(args.output, result, args.bits, long_edge=args.long_edge)
        print(f"saved {args.output} ({w} x {h})")
        return 0

    files = _collect(args.inputs)
    if not files:
        print("No input images found.", file=sys.stderr)
        return 1
    from . import settings as _settings
    st = _settings.load()
    one = {k: getattr(args, k) for k in ("format", "bits", "long_edge", "suffix")
           if getattr(args, k) is not None}
    if one:                     # one output with these settings for this run
        import dataclasses
        base_out = (st.enabled_outputs() or [_default_output()])[0]
        st.outputs = [dataclasses.replace(base_out, enabled=True, **one).clean()]
    for name, attr in (("scale", "scale"), ("save_params", "save_params"),
                       ("pipeline", "pipeline"), ("gpu", "use_gpu"), ("flat", "flat_cleaner"),
                       ("dpi", "fallback_dpi"), ("jobs", "jobs")):
        val = getattr(args, name)
        if val is not None:
            setattr(st, attr, val)
    failed = run_batch(files, st, args.output, args.analyze_only,
                       emit=lambda t: print(t, flush=True))
    return 1 if failed else 0
