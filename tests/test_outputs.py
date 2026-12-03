"""Save workflows: several outputs per save."""
import os

import cv2
import numpy as np

from covercleaner import cli, scratch
from covercleaner.settings import AppSettings, OutputSpec


def _workflow():
    st = AppSettings()
    st.outputs = [OutputSpec(folder="restored_full", format="png", bits=16),
                  OutputSpec(folder="restored_web", format="jpg", jpeg_quality=95, long_edge=200)]
    st.save_params = False
    return st


def test_plan_gives_every_output_its_own_file(tmp_path):
    scans = [str(tmp_path / "a.png"), str(tmp_path / "b.tif")]
    plan = cli.plan_outputs(scans, _workflow())
    assert [os.path.relpath(d, tmp_path) for _, d in plan[scans[0]]] == \
        [os.path.join("restored_full", "a.png"), os.path.join("restored_web", "a.jpg")]
    plan = cli.plan_outputs(scans, _workflow(), str(tmp_path / "export"))   # Choose folder...
    assert os.path.relpath(plan[scans[1]][1][1], tmp_path) == os.path.join("export", "restored_web", "b.jpg")


def test_disabled_outputs_are_skipped_and_paths_are_never_among_the_scans(tmp_path):
    st = _workflow()
    st.outputs[1].enabled = False
    st.outputs.append(OutputSpec(folder=str(tmp_path)))                    # the scans' own folder
    plan = cli.plan_outputs([str(tmp_path / "a.png")], st)[str(tmp_path / "a.png")]
    assert [os.path.relpath(d, tmp_path) for _, d in plan] == \
        [os.path.join("restored_full", "a.png"), os.path.join("restored", "a.png")]


def test_save_one_writes_each_output_with_its_settings(tmp_path):
    img = np.random.rand(400, 300, 3).astype(np.float32)
    rf = scratch.save_result(str(tmp_path / "r.npy"), img)
    st = _workflow()
    scan = str(tmp_path / "a.png")
    text, ok = cli.save_one(scan, cli.plan_outputs([scan], st)[scan],
                            dict(settings=st.to_dict()), {"result_file": rf, "params": None})
    assert ok, text
    full = cv2.imread(str(tmp_path / "restored_full" / "a.png"), cv2.IMREAD_UNCHANGED)
    web = cv2.imread(str(tmp_path / "restored_web" / "a.jpg"), cv2.IMREAD_UNCHANGED)
    assert full.dtype == np.uint16 and full.shape[:2] == (400, 300)          # 16-bit, full size
    assert web.dtype == np.uint8 and max(web.shape[:2]) == 200               # JPEG, long edge


def test_one_failing_output_does_not_stop_the_others(tmp_path):
    img = np.random.rand(40, 30, 3).astype(np.float32)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where a folder should be")
    st = _workflow()
    dsts = [(st.outputs[0], str(blocked / "a.png")), (st.outputs[1], str(tmp_path / "ok" / "a.jpg"))]
    lines, ok = cli._write_outputs(img, None, dsts, st)
    assert not ok and "FAILED" in lines[0] and os.path.exists(tmp_path / "ok" / "a.jpg")


def test_command_line_flags_make_a_single_output(tmp_path, monkeypatch):
    monkeypatch.setenv("COVERCLEANER_SETTINGS", str(tmp_path / "s.json"))
    from covercleaner import settings
    settings.save(_workflow())
    seen = {}
    monkeypatch.setattr(cli, "run_batch", lambda files, st, *a, **k: seen.update(st=st) or 0)
    open(tmp_path / "a.png", "w").close()
    cli.main(["auto", str(tmp_path / "a.png"), "--format", "jpg"])
    assert [(o.folder, o.format) for o in seen["st"].outputs] == [("restored_full", "jpg")]
    cli.main(["auto", str(tmp_path / "a.png")])                      # no flags: the workflow
    assert len(seen["st"].outputs) == 2
