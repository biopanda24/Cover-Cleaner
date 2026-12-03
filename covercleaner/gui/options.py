"""Options and About dialogs."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSpinBox,
                               QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__
from .. import ml as _ml
from .. import ocr as _ocr
from ..settings import AppSettings, AutoRules, OutputSpec, settings_path

APP_NAME = "Cover Cleaner"
CREDITS = "Biopanda"
EXPERIMENTAL = "(Experimental)"


def _form(parent: QTabWidget, title: str) -> QFormLayout:
    page = QWidget()
    form = QFormLayout(page)
    form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
    parent.addTab(page, title)
    return form


def _note(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: gray;")
    return lab


class OptionsDialog(QDialog):
    """Edit AppSettings. `result_settings()` returns the edited copy."""

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Options")
        self.setMinimumWidth(560)
        self._s = AppSettings.from_dict(settings.to_dict())
        tabs = QTabWidget()

        # ---- Output ------------------------------------------------------
        f = _form(tabs, "Output")
        f.addRow(_note("Save, Save all and Auto-restore all write every ticked output, in "
                       "this order, from the same result - e.g. a full-size PNG and a "
                       "smaller JPEG for the web."))
        self._outputs = [OutputSpec.from_dict(vars(o)) for o in self._s.outputs]
        self.out_list = QListWidget()
        self.out_list.setMinimumHeight(110)
        self.out_list.itemDoubleClicked.connect(lambda _it: self._edit_output())
        f.addRow(self.out_list)
        row = QHBoxLayout()
        for text, slot, tip in (("Add…", self._add_output, "Another output"),
                                ("Edit…", self._edit_output, "Change the selected output"),
                                ("Duplicate", self._duplicate_output, "Copy the selected output"),
                                ("Remove", self._remove_output, "Remove the selected output"),
                                ("↑", lambda: self._move_output(-1), "Earlier"),
                                ("↓", lambda: self._move_output(1), "Later")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        f.addRow(row)
        self._fill_outputs()
        self.overwrite = QCheckBox("Overwrite existing files")
        self.overwrite.setChecked(self._s.overwrite)
        self.overwrite.setToolTip("Otherwise a number is added: 'name (2).png'.")
        f.addRow("", self.overwrite)
        self.save_params = QCheckBox("Save the chosen settings (.json) with each result")
        self.save_params.setChecked(self._s.save_params)
        self.save_params.setToolTip("They can be loaded again (File > Load settings…) to "
                                    "adjust a result later.")
        f.addRow("", self.save_params)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.1, 2.0)
        self.scale.setSingleStep(0.05)
        self.scale.setDecimals(2)
        self.scale.setValue(self._s.scale)
        self.scale.setToolTip("Resize factor Auto sets for results (the Resize slider); 0.5 "
                              "turns a 600 dpi scan into 300 dpi. Per output, use its long "
                              "edge instead.")
        f.addRow("Output scale (Auto)", self.scale)

        # ---- Processing --------------------------------------------------
        f = _form(tabs, "Processing")
        self.pipeline = QComboBox()
        self.pipeline.addItems(["Automatic (ML when the model is installed)", "ML",
                                "Traditional"])
        self.pipeline.setCurrentIndex(("auto", "ml", "traditional").index(self._s.pipeline))
        f.addRow("Default pipeline", self.pipeline)
        self.gpu = QCheckBox("Use the GPU for ML inpainting when available")
        self.gpu.setChecked(self._s.use_gpu)
        f.addRow("", self.gpu)
        self.jobs = QSpinBox()
        self.jobs.setRange(0, 64)
        self.jobs.setSpecialValueText("Automatic")
        self.jobs.setValue(self._s.jobs)
        self.jobs.setToolTip("For 'Auto-restore all' and the command line. Automatic picks "
                             "a number from the CPU threads, free memory and, with the GPU, "
                             "free GPU memory (about 1.9 GB per scan).")
        f.addRow("Scans processed at once", self.jobs)
        self.dpi = QDoubleSpinBox()
        self.dpi.setRange(0, 4800)
        self.dpi.setDecimals(0)
        self.dpi.setSingleStep(100)
        self.dpi.setSpecialValueText("None")
        self.dpi.setValue(self._s.fallback_dpi)
        self.dpi.setToolTip("Assumed for scans that store no resolution. The standard-size, "
                            "white-border and staple rules need it.")
        f.addRow("Fallback DPI", self.dpi)
        self.updates = QCheckBox("Check for a new version when Cover Cleaner starts")
        self.updates.setChecked(self._s.check_updates)
        self.updates.setToolTip("Asks GitHub for the latest release; nothing else is sent. "
                                "Help > About can always check by hand.")
        f.addRow("Updates", self.updates)
        row = QHBoxLayout()
        from ..scratch import base_dir
        self.scratch = QLineEdit(self._s.scratch_dir)
        self.scratch.setPlaceholderText(f"default: {base_dir('')}")
        self.scratch.setToolTip("While Cover Cleaner is open, the results of the scans in the "
                                "list are kept in a 'CoverCleaner-scratch' folder inside the "
                                "folder chosen here (about 50-100 MB per scan) so going back "
                                "to a scan, or Save all, needs no processing again. Emptied "
                                "when Cover Cleaner closes. Pick a drive with free space.")
        b = QPushButton("Browse…")
        b.clicked.connect(self._browse_scratch)
        d = QPushButton("Default")
        d.clicked.connect(lambda: self.scratch.setText(""))
        row.addWidget(self.scratch, 1)
        row.addWidget(b)
        row.addWidget(d)
        f.addRow("Scratch folder", row)
        f.addRow("", _note("Holds the results of the scans in the list while you work "
                           "(about 50-100 MB each); emptied on exit. Used from the next start."))

        # ---- Auto --------------------------------------------------------
        f = _form(tabs, "Auto")
        self.flat = QCheckBox(f"Use flat colour cleanup when flat sections are detected "
                              f"{EXPERIMENTAL}")
        self.flat.setChecked(self._s.flat_cleaner)
        self.flat.setToolTip("Covers that are mostly solid-colour artwork get every flat "
                             "section painted with its one colour and clean edges between "
                             "them. Still experimental: check the results.")
        f.addRow(self.flat)
        f.addRow(_note("Off: Auto reports flat sections but leaves them as scanned; "
                       "flat colour cleanup can still be switched on for a single scan in "
                       "the Fixes panel."))
        f.addRow(QLabel("<b>Crop rules</b>"))
        r = self._s.rules
        self.r_size = QCheckBox("Place edges that cannot be seen from standard jacket sizes")
        self.r_size.setChecked(r.standard_size)
        self.r_white = QCheckBox("Restore a white border cut off on a white scanner lid")
        self.r_white.setChecked(r.white_border)
        self.r_strip = QCheckBox("Crop off things showing past one edge "
                                 "(booklet, tray card, thin white strip)")
        self.r_strip.setChecked(r.strip_crop)
        self.r_staples = QCheckBox("Fill in or crop out staples at a booklet's spine")
        self.r_staples.setChecked(r.staples)
        for cb in (self.r_size, self.r_white, self.r_strip, self.r_staples):
            f.addRow(cb)

        # ---- Models ------------------------------------------------------
        f = _form(tabs, "Models")
        self._model_rows(f)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel
                                   | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._defaults)
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(_note(f"Options are stored in {settings_path()}"))
        lay.addWidget(buttons)

    def _model_rows(self, f: QFormLayout):
        def status(path: str) -> str:
            if os.path.isfile(path):
                return f"installed ({os.path.getsize(path) / 1e6:.0f} MB)"
            return "missing"

        f.addRow(QLabel("<b>Inpainting (ML pipeline)</b>"))
        f.addRow("LaMa model", QLabel(status(_ml.model_path())))
        path_lab = _note(_ml.model_path())
        path_lab.setWordWrap(False)
        path_lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addRow("", path_lab)
        f.addRow("GPU copy", QLabel(status(_ml.float_model_path())
                                    + ("" if os.path.isfile(_ml.float_model_path()) else
                                       " - written on first GPU use")))
        try:
            import onnxruntime as ort
            gpu = ("CUDA available" if "CUDAExecutionProvider" in ort.get_available_providers()
                   else "no CUDA provider")
            gpu = f"onnxruntime {ort.__version__}: {gpu}"
        except ImportError:
            gpu = "onnxruntime-gpu not installed - ML runs on the CPU"
        f.addRow("GPU support", QLabel(gpu))
        f.addRow(QLabel("<b>Disc text (turning discs upright)</b>"))
        for path in getattr(_ocr, "model_paths", lambda: [])():
            f.addRow(os.path.basename(path), QLabel(status(path)))

    # ---- outputs list ------------------------------------------------------
    def _fill_outputs(self, select: int | None = None):
        self.out_list.clear()
        for o in self._outputs:
            it = QListWidgetItem(f"{o.folder_label()}  -  {o.describe()}")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if o.enabled else Qt.Unchecked)
            self.out_list.addItem(it)
        if self._outputs:
            self.out_list.setCurrentRow(min(select if select is not None else 0,
                                            len(self._outputs) - 1))

    def _sync_enabled(self):
        for i, o in enumerate(self._outputs):
            o.enabled = self.out_list.item(i).checkState() == Qt.Checked

    def _add_output(self):
        self._sync_enabled()
        dlg = OutputDialog(OutputSpec(folder="restored", format="png"), self)
        if dlg.exec():
            self._outputs.append(dlg.result_output())
            self._fill_outputs(len(self._outputs) - 1)

    def _edit_output(self):
        i = self.out_list.currentRow()
        if i < 0:
            return
        self._sync_enabled()
        dlg = OutputDialog(self._outputs[i], self)
        if dlg.exec():
            self._outputs[i] = dlg.result_output()
            self._fill_outputs(i)

    def _duplicate_output(self):
        i = self.out_list.currentRow()
        if i < 0:
            return
        self._sync_enabled()
        self._outputs.insert(i + 1, OutputSpec.from_dict(vars(self._outputs[i])))
        self._fill_outputs(i + 1)

    def _remove_output(self):
        i = self.out_list.currentRow()
        if i < 0 or len(self._outputs) <= 1:
            return                                  # keep at least one
        self._sync_enabled()
        del self._outputs[i]
        self._fill_outputs(i)

    def _move_output(self, step: int):
        i = self.out_list.currentRow()
        j = i + step
        if i < 0 or not 0 <= j < len(self._outputs):
            return
        self._sync_enabled()
        self._outputs[i], self._outputs[j] = self._outputs[j], self._outputs[i]
        self._fill_outputs(j)

    def _browse_scratch(self):
        d = QFileDialog.getExistingDirectory(self, "Scratch folder",
                                             self.scratch.text() or os.getcwd())
        if d:
            self.scratch.setText(d)

    def _defaults(self):
        d = AppSettings()
        self.scratch.setText(d.scratch_dir)
        self._outputs = list(d.outputs)
        self._fill_outputs()
        self.overwrite.setChecked(d.overwrite)
        self.save_params.setChecked(d.save_params)
        self.scale.setValue(d.scale)
        self.pipeline.setCurrentIndex(("auto", "ml", "traditional").index(d.pipeline))
        self.gpu.setChecked(d.use_gpu)
        self.jobs.setValue(d.jobs)
        self.dpi.setValue(d.fallback_dpi)
        self.updates.setChecked(d.check_updates)
        self.flat.setChecked(d.flat_cleaner)
        for cb, v in ((self.r_size, d.rules.standard_size), (self.r_white, d.rules.white_border),
                      (self.r_strip, d.rules.strip_crop), (self.r_staples, d.rules.staples)):
            cb.setChecked(v)

    def result_settings(self) -> AppSettings:
        s = AppSettings()
        self._sync_enabled()
        s.outputs = [OutputSpec.from_dict(vars(o)) for o in self._outputs]
        s.overwrite = self.overwrite.isChecked()
        s.save_params = self.save_params.isChecked()
        s.scale = float(self.scale.value())
        s.pipeline = ("auto", "ml", "traditional")[self.pipeline.currentIndex()]
        s.use_gpu = self.gpu.isChecked()
        s.jobs = self.jobs.value()
        s.fallback_dpi = float(self.dpi.value())
        s.check_updates = self.updates.isChecked()
        s.skip_version = self._s.skip_version
        s.scratch_dir = self.scratch.text().strip()
        s.flat_cleaner = self.flat.isChecked()
        s.rules = AutoRules(standard_size=self.r_size.isChecked(),
                            white_border=self.r_white.isChecked(),
                            strip_crop=self.r_strip.isChecked(),
                            staples=self.r_staples.isChecked())
        return s


class OutputDialog(QDialog):
    """Edit one output: folder, format, bit depth, JPEG quality, long edge, suffix."""

    def __init__(self, out: OutputSpec, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Output")
        self.setMinimumWidth(520)
        self._enabled = out.enabled
        f = QFormLayout(self)
        row = QHBoxLayout()
        self.folder = QLineEdit(out.folder)
        self.folder.setPlaceholderText("restored")
        b = QPushButton("Browse…")
        b.clicked.connect(self._browse)
        row.addWidget(self.folder, 1)
        row.addWidget(b)
        f.addRow("Folder", row)
        f.addRow("", _note("A name (e.g. restored_web) is a folder next to each scan; a full "
                           "path is that folder; empty is 'restored' next to each scan."))
        self.format = QComboBox()
        self.format.addItems(["PNG", "TIFF", "JPEG"])
        self.format.setCurrentIndex(("png", "tif", "jpg").index(out.format))
        f.addRow("Format", self.format)
        self.bits = QComboBox()
        self.bits.addItems(["8-bit", "16-bit"])
        self.bits.setCurrentIndex(1 if out.bits == 16 else 0)
        f.addRow("Bit depth", self.bits)
        self.jpeg_q = QSpinBox()
        self.jpeg_q.setRange(50, 100)
        self.jpeg_q.setValue(out.jpeg_quality)
        f.addRow("JPEG quality", self.jpeg_q)

        def format_changed(i):
            jpeg = i == 2
            f.setRowVisible(self.jpeg_q, jpeg)
            self.bits.setEnabled(not jpeg)
            self.bits.setToolTip("JPEG is always 8-bit." if jpeg else
                                 "16-bit is kept for PNG and TIFF.")
        self.format.currentIndexChanged.connect(format_changed)
        format_changed(self.format.currentIndex())
        row = QHBoxLayout()
        self.long_on = QCheckBox("Limit the long edge to")
        self.long_edge = QSpinBox()
        self.long_edge.setRange(100, 50000)
        self.long_edge.setSingleStep(100)
        self.long_edge.setSuffix(" px")
        self.long_edge.setValue(out.long_edge or 2000)
        self.long_on.setChecked(out.long_edge > 0)
        self.long_edge.setEnabled(self.long_on.isChecked())
        self.long_on.toggled.connect(self.long_edge.setEnabled)
        tip = ("A result whose longer side is bigger than this is shrunk to it, keeping its "
               "proportions (high-quality antialiased Lanczos). Smaller results are never "
               "enlarged.")
        self.long_on.setToolTip(tip)
        self.long_edge.setToolTip(tip)
        row.addWidget(self.long_on)
        row.addWidget(self.long_edge)
        row.addStretch(1)
        f.addRow("Size", row)
        self.suffix = QLineEdit(out.suffix)
        self.suffix.setPlaceholderText("none, e.g. _web")
        f.addRow("File name suffix", self.suffix)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        f.addRow(buttons)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.folder.text() or os.getcwd())
        if d:
            self.folder.setText(d)

    def result_output(self) -> OutputSpec:
        return OutputSpec(enabled=self._enabled, folder=self.folder.text().strip(),
                          format=("png", "tif", "jpg")[self.format.currentIndex()],
                          bits=16 if self.bits.currentIndex() == 1 else 8,
                          jpeg_quality=self.jpeg_q.value(),
                          long_edge=self.long_edge.value() if self.long_on.isChecked() else 0,
                          suffix=self.suffix.text().strip()).clean()


def about_label() -> QLabel:
    from ..updater import REPO_URL
    lab = QLabel(
        f"<h2>{APP_NAME}</h2>"
        f"<p>Version {__version__}</p>"
        "<p>Restores scanned CD, DVD, VHS and cassette covers to look like the clean "
        "original artwork.</p>"
        f'<p><a href="{REPO_URL}">{REPO_URL}</a></p>'
        f"<p><b>Credits</b><br>{CREDITS}</p>"
        "<p>LaMa inpainting model and text models from the OpenCV model zoo "
        "(Apache-2.0).</p>")
    lab.setTextFormat(Qt.RichText)
    lab.setOpenExternalLinks(True)
    lab.setTextInteractionFlags(Qt.TextBrowserInteraction)
    lab.setWordWrap(True)
    return lab


class UpdateDialog(QDialog):
    """A new version: its release notes, and what to do about it.
    After exec(), `choice` is "update", "view", "skip" or "later"."""

    def __init__(self, release, parent=None, allow_skip: bool = True):
        super().__init__(parent)
        self.choice = "later"
        self.setWindowTitle(f"{APP_NAME} {release.version}")
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"<b>{APP_NAME} {release.version} is available.</b> "
                             f"You have version {__version__}."))
        notes = QTextBrowser()
        notes.setOpenExternalLinks(True)
        notes.setMarkdown(release.notes or "No notes were published for this version.")
        lay.addWidget(notes, 1)
        lay.addWidget(_note("Update now downloads it, closes Cover Cleaner while it installs "
                            "and starts it again. Unsaved results are lost."))
        box = QDialogButtonBox()
        buttons = [("Update now", QDialogButtonBox.AcceptRole, "update"),
                   ("View on GitHub", QDialogButtonBox.ActionRole, "view")]
        if allow_skip:
            buttons.append(("Skip this version", QDialogButtonBox.RejectRole, "skip"))
        buttons.append(("Later", QDialogButtonBox.RejectRole, "later"))
        for text, role, choice in buttons:
            b = box.addButton(text, role)
            b.clicked.connect(lambda _=False, c=choice: self._choose(c))
            if choice == "update":
                b.setDefault(True)
        lay.addWidget(box)

    def _choose(self, choice: str):
        self.choice = choice
        self.accept() if choice == "update" else self.reject()


class AboutDialog(QDialog):
    """Version, credits, GitHub link and a manual update check.

    `check(on_result)` runs the check in the background and calls
    on_result(release_or_None, error_text_or_None); `update(release)` starts
    the update."""

    def __init__(self, parent=None, check=None, update=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setMinimumWidth(420)
        self._check, self._update, self._release = check, update, None
        lay = QVBoxLayout(self)
        lay.addWidget(about_label())
        row = QHBoxLayout()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.btn_check = QPushButton("Check for updates")
        self.btn_check.clicked.connect(self._run_check)
        self.btn_update = QPushButton("Update now…")
        self.btn_update.clicked.connect(self._run_update)
        self.btn_update.hide()
        row.addWidget(self.status, 1)
        row.addWidget(self.btn_update)
        row.addWidget(self.btn_check)
        lay.addLayout(row)
        b = QDialogButtonBox(QDialogButtonBox.Ok)
        b.accepted.connect(self.accept)
        lay.addWidget(b)
        if check is None:
            self.btn_check.hide()

    def _run_check(self):
        self.btn_check.setEnabled(False)
        self.status.setText("Checking…")
        self._check(self._checked)

    def _checked(self, release, error):
        self.btn_check.setEnabled(True)
        if error:
            self.status.setText(f"Could not check: {error}")
        elif release is None:
            self.status.setText(f"You have the latest version ({__version__}).")
        else:
            self._release = release
            self.status.setText(f"Version {release.version} is available.")
            self.btn_update.setVisible(self._update is not None)

    def _run_update(self):
        if self._release is not None and self._update is not None:
            self.accept()
            self._update(self._release)
