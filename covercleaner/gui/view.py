"""Zoomable image view with crop handles, mask overlay and brush input."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QImage, QPainter, QPainterPath, QPen,
                           QPixmap, QPolygonF)
from PySide6.QtWidgets import (QGraphicsEllipseItem, QGraphicsItem, QGraphicsPathItem,
                               QGraphicsPixmapItem, QGraphicsPolygonItem, QGraphicsScene,
                               QGraphicsView)

from ..imageio import to_uint8


def to_pixmap(img: np.ndarray) -> QPixmap:
    """float BGR (0..1) or uint8 BGR -> QPixmap."""
    u8 = img if img.dtype == np.uint8 else to_uint8(img)
    rgb = np.ascontiguousarray(cv2.cvtColor(u8, cv2.COLOR_BGR2RGB))
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def mask_pixmap(layers: list[tuple[np.ndarray, tuple[int, int, int]]], alpha: int = 150) -> QPixmap:
    """Colored translucent overlay from one or more uint8 masks (r, g, b)."""
    h, w = layers[0][0].shape[:2]
    rgba = np.zeros((h, w, 4), np.uint8)
    for mask, (r, g, b) in layers:
        sel = mask > 0
        rgba[sel] = (r, g, b, alpha)
    qimg = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


class _Handle(QGraphicsEllipseItem):
    def __init__(self, index: int, view: "ImageView"):
        r = 7
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.index = index
        self.view = view
        self.setBrush(QBrush(QColor(0, 220, 90)))
        self.setPen(QPen(QColor(0, 0, 0), 1.5))
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemSendsGeometryChanges
                      | QGraphicsItem.ItemIgnoresTransformations)
        self.setCursor(Qt.CrossCursor)
        self.setZValue(20)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged and not self.view._moving_handles:
            self.view.cornerMoved.emit(self.index, value.x(), value.y())
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.view.cornerReleased.emit()


class ImageView(QGraphicsView):
    cornerMoved = Signal(int, float, float)
    cornerReleased = Signal()
    strokeFinished = Signal(object)        # list of (x, y) in image pixels
    picked = Signal(float, float)
    cropped = Signal(float, float, float, float)   # x0, y0, x1, y1 in image pixels

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor(48, 48, 52))
        # zooming keeps the point under the mouse fixed itself (see _zoom), so
        # that it still works where the image is panned past its edges
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self._pan_from: QPointF | None = None    # middle-button panning
        self._resizing = False
        self._pix = QGraphicsPixmapItem()
        self._pix.setTransformationMode(Qt.SmoothTransformation)
        self._overlay = QGraphicsPixmapItem()
        self._overlay.setZValue(5)
        self._outline = QGraphicsPolygonItem()
        pen = QPen(QColor(0, 230, 90), 0)
        self._outline.setPen(pen)
        self._outline.setZValue(10)
        self._stroke_item = QGraphicsPathItem()
        self._stroke_item.setZValue(15)
        # drag-to-crop: the picture outside the box is dimmed while dragging
        self._crop_shade = QGraphicsPathItem()
        self._crop_shade.setBrush(QColor(0, 0, 0, 140))
        self._crop_shade.setPen(QPen(Qt.NoPen))
        self._crop_shade.setZValue(20)
        self._crop_box = QGraphicsPathItem()
        box_pen = QPen(QColor(255, 255, 255), 0, Qt.DashLine)
        self._crop_box.setPen(box_pen)
        self._crop_box.setZValue(21)
        self._crop_start: tuple[float, float] | None = None
        for it in (self._pix, self._overlay, self._outline, self._stroke_item,
                   self._crop_shade, self._crop_box):
            self.scene().addItem(it)
        self._handles = [_Handle(i, self) for i in range(4)]
        for hnd in self._handles:
            self.scene().addItem(hnd)
            hnd.hide()
        self._moving_handles = False
        self.mode = "pan"                 # pan | brush | pick | crop
        self.brush_size = 24
        self.brush_color = QColor(255, 60, 60, 150)
        self._stroke: list[tuple[float, float]] = []
        self._has_image = False

    # ---- content ---------------------------------------------------------
    def set_image(self, pixmap: QPixmap, keep_view: bool = True) -> None:
        old = self._pix.pixmap().size()
        center = self._view_center()
        self._pix.setPixmap(pixmap)
        if not self._has_image or not keep_view or old != pixmap.size():
            self.fit()
        else:
            self._update_scene_rect(center)
        self._has_image = True

    # ---- scrolling past the edges -------------------------------------------
    def _view_center(self) -> QPointF:
        return self.mapToScene(self.viewport().rect().center())

    def _update_scene_rect(self, center: QPointF | None = None) -> None:
        """Let the image be panned past its edges once it is larger than the
        window: up to half the window, so any edge or corner can be brought to
        the middle.  The margin grows smoothly from nothing, so an image that
        fits the window stays centered and still."""
        if center is None:
            center = self._view_center()
        r = self._pix.boundingRect()
        # Setting the rect can show or hide the scroll bars straight away (on
        # macOS), which changes the visible area: measure again until it
        # settles.  Elsewhere they change later, through viewportEvent.
        for _ in range(3):
            size = self.viewport().size()
            vis = self.mapToScene(self.viewport().rect()).boundingRect()
            mx = min(max(r.width() - vis.width(), 0.0), vis.width() / 2)
            my = min(max(r.height() - vis.height(), 0.0), vis.height() / 2)
            self.scene().setSceneRect(r.adjusted(-mx, -my, mx, my))
            if self.viewport().size() == size:
                break
        self.centerOn(center)

    def _zoom(self, factor: float, anchor) -> None:
        """Scale by `factor`, keeping the scene point under viewport position
        `anchor` (QPoint) where it is."""
        p = self.mapToScene(anchor)
        self.scale(factor, factor)
        s = self.transform().m11()
        off = QPointF(self.viewport().rect().center() - anchor) / s
        self._update_scene_rect(p + off)
        # centerOn rounds to whole pixels: correct what is left so repeated
        # zooming does not drift
        d = self.mapFromScene(p) - anchor
        h, v = self.horizontalScrollBar(), self.verticalScrollBar()
        h.setValue(h.value() + d.x())
        v.setValue(v.value() + d.y())

    def viewportEvent(self, event):
        # The visible area changes size with the window and when scroll bars
        # appear or go (which the new margins themselves can cause): measure
        # the margins again, keeping the same point in the middle.
        if event.type() == QEvent.Resize and self._has_image and not self._resizing:
            old = event.oldSize()
            center = (self.mapToScene(QPoint(old.width() // 2, old.height() // 2))
                      if old.isValid() else self._view_center())
            result = super().viewportEvent(event)
            self._resizing = True
            try:
                self._update_scene_rect(center)
            finally:
                self._resizing = False
            return result
        return super().viewportEvent(event)

    def set_overlay(self, pixmap: QPixmap | None, scale: float = 1.0) -> None:
        if pixmap is None:
            self._overlay.setPixmap(QPixmap())
        else:
            self._overlay.setPixmap(pixmap)
            self._overlay.setScale(scale)

    def set_outline(self, points: np.ndarray | None, corners: np.ndarray | None) -> None:
        if points is None:
            self._outline.setPolygon(QPolygonF())
            for hnd in self._handles:
                hnd.hide()
            return
        self._outline.setPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in points]))
        self._moving_handles = True
        for hnd, (x, y) in zip(self._handles, corners):
            hnd.setPos(float(x), float(y))
            hnd.show()
        self._moving_handles = False

    def update_outline_only(self, points: np.ndarray) -> None:
        self._outline.setPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in points]))

    def fit(self) -> None:
        if not self._pix.pixmap().isNull():
            self.scene().setSceneRect(self._pix.boundingRect())
            self.fitInView(self._pix, Qt.KeepAspectRatio)
            self._update_scene_rect(self._pix.boundingRect().center())

    def actual_size(self) -> None:
        center = self._view_center()
        self.resetTransform()
        self._update_scene_rect(center)

    def set_mode(self, mode: str) -> None:
        if mode != "crop":
            self._crop_clear()
        self.mode = mode
        self.setDragMode(QGraphicsView.ScrollHandDrag if mode == "pan" else QGraphicsView.NoDrag)
        self._cursor()

    # ---- events ----------------------------------------------------------
    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        scale = self.transform().m11() * factor
        if 0.02 < scale < 40:
            self._zoom(factor, event.position().toPoint())

    def _img_pos(self, event) -> tuple[float, float]:
        p = self.mapToScene(event.position().toPoint())
        return p.x(), p.y()

    def _cursor(self) -> None:
        self.viewport().setCursor(Qt.CrossCursor if self.mode != "pan" else Qt.OpenHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:      # pan with any tool
            self._pan_from = event.position()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self.mode == "brush":
            self._stroke = [self._img_pos(event)]
            pen = QPen(self.brush_color, self.brush_size, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            self._stroke_item.setPen(pen)
            self._draw_stroke()
            return
        if event.button() == Qt.LeftButton and self.mode == "pick":
            self.picked.emit(*self._img_pos(event))
            return
        if event.button() == Qt.LeftButton and self.mode == "crop":
            self._crop_start = self._clamp(*self._img_pos(event))
            self._crop_draw(*self._crop_start)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pan_from is not None:
            d = event.position() - self._pan_from
            self._pan_from = event.position()
            h, v = self.horizontalScrollBar(), self.verticalScrollBar()
            h.setValue(h.value() - round(d.x()))
            v.setValue(v.value() - round(d.y()))
            event.accept()
            return
        if self._stroke and self.mode == "brush":
            self._stroke.append(self._img_pos(event))
            self._draw_stroke()
            return
        if self._crop_start is not None and self.mode == "crop":
            self._crop_draw(*self._clamp(*self._img_pos(event)))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._pan_from is not None:
            self._pan_from = None
            self._cursor()
            event.accept()
            return
        if self._stroke and self.mode == "brush":
            pts, self._stroke = self._stroke, []
            self._stroke_item.setPath(QPainterPath())
            self.strokeFinished.emit(pts)
            return
        if self._crop_start is not None and self.mode == "crop":
            (x0, y0), (x1, y1) = self._crop_start, self._clamp(*self._img_pos(event))
            self._crop_clear()
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            if x1 - x0 >= 8 and y1 - y0 >= 8:      # a click, not a box: ignore
                self.cropped.emit(x0, y0, x1, y1)
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self._crop_start is not None:
            self._crop_clear()
            return
        super().keyPressEvent(event)

    # ---- drag-to-crop ----------------------------------------------------------
    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        r = self._pix.boundingRect()
        return min(max(x, 0.0), r.width()), min(max(y, 0.0), r.height())

    def _crop_draw(self, x: float, y: float) -> None:
        x0, y0 = self._crop_start
        box = QRectF(QPointF(min(x0, x), min(y0, y)), QPointF(max(x0, x), max(y0, y)))
        shade = QPainterPath()
        shade.addRect(self._pix.boundingRect())
        inner = QPainterPath()
        inner.addRect(box)
        self._crop_shade.setPath(shade.subtracted(inner))
        outline = QPainterPath()
        outline.addRect(box)
        self._crop_box.setPath(outline)

    def _crop_clear(self) -> None:
        self._crop_start = None
        self._crop_shade.setPath(QPainterPath())
        self._crop_box.setPath(QPainterPath())

    def _draw_stroke(self):
        path = QPainterPath(QPointF(*self._stroke[0]))
        for x, y in self._stroke[1:]:
            path.lineTo(x, y)
        if len(self._stroke) == 1:
            path.lineTo(self._stroke[0][0] + 0.01, self._stroke[0][1])
        self._stroke_item.setPath(path)
