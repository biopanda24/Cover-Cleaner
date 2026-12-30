"""Editor view: panning past the image edges, zooming at the mouse and
middle-button panning with any tool."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication

from covercleaner.gui.view import ImageView

W, H = 3000, 2000


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def view(app):
    v = ImageView()
    v.resize(800, 600)
    v.show()
    _settle()
    pix = QPixmap(W, H)
    pix.fill(QColor(128, 128, 128))
    v.set_image(pix, keep_view=False)
    _settle()
    yield v
    v.close()


def _settle():
    """Let the event loop catch up, as it does in the editor (scroll bars
    appear or go a little after the scroll range changes)."""
    for _ in range(3):
        QApplication.processEvents()


def _at(view, x, y):
    p = view.mapFromScene(QPointF(x, y))
    return p.x(), p.y()


def test_fit_has_no_margin(view):
    assert view.sceneRect() == view._pix.boundingRect()
    view.actual_size()
    _settle()
    view._zoom(2.0, view.viewport().rect().center())
    _settle()
    view.fit()
    _settle()
    assert view.sceneRect() == view._pix.boundingRect()


def test_every_edge_reaches_the_middle_of_the_window(view):
    view.actual_size()
    _settle()
    vp = view.viewport().rect()
    cx, cy = vp.width() / 2, vp.height() / 2
    # within 2% of the window: on macOS the corner stops a few pixels short of
    # the exact middle (its scroll bars and metrics differ); without the
    # margin it would stop at the side, half a window away
    tx, ty = 0.02 * vp.width(), 0.02 * vp.height()
    h, v = view.horizontalScrollBar(), view.verticalScrollBar()
    h.setValue(h.maximum()); v.setValue(v.maximum())
    x, y = _at(view, W, H)                       # bottom-right corner
    assert abs(x - cx) <= tx and abs(y - cy) <= ty, (x, y, cx, cy)
    h.setValue(h.minimum()); v.setValue(v.minimum())
    x, y = _at(view, 0, 0)                       # top-left corner
    assert abs(x - cx) <= tx and abs(y - cy) <= ty, (x, y, cx, cy)


def test_wheel_zoom_keeps_the_corner_under_the_mouse(view):
    view.actual_size()
    _settle()
    h, v = view.horizontalScrollBar(), view.verticalScrollBar()
    h.setValue(h.maximum()); v.setValue(v.maximum())
    x, y = _at(view, W, H)
    anchor = view.mapFromScene(QPointF(W, H))
    for _ in range(8):
        view._zoom(1.25, anchor)
        _settle()
    x2, y2 = _at(view, W, H)
    assert abs(x2 - x) <= 2 and abs(y2 - y) <= 2


def _mouse(kind, pos, button, buttons):
    p = QPointF(*pos)
    return QMouseEvent(kind, p, p, button, buttons, Qt.NoModifier)


def test_middle_drag_pans_with_the_brush_without_painting(view):
    view.actual_size()
    _settle()
    view.set_mode("brush")
    strokes = []
    view.strokeFinished.connect(strokes.append)
    h, v = view.horizontalScrollBar(), view.verticalScrollBar()
    h0, v0 = h.value(), v.value()
    view.mousePressEvent(_mouse(QEvent.MouseButtonPress, (400, 300),
                                Qt.MiddleButton, Qt.MiddleButton))
    view.mouseMoveEvent(_mouse(QEvent.MouseMove, (300, 250),
                               Qt.NoButton, Qt.MiddleButton))
    view.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, (300, 250),
                                  Qt.MiddleButton, Qt.NoButton))
    assert (h.value() - h0, v.value() - v0) == (100, 50)
    assert strokes == []
    assert view.viewport().cursor().shape() == Qt.CrossCursor
