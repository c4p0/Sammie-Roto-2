# sammie/text_search_dialog.py
"""Dialog to choose which of the objects found by a text search become Sammie objects."""
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QVBoxLayout
)

from sammie import core

PREVIEW_SIZE = (720, 480)


class TextSearchDialog(QDialog):
    """Shows the numbered detections over the frame, each with a checkbox."""

    def __init__(self, parent, text, image, detections, max_objects):
        super().__init__(parent)
        self.setWindowTitle(f'Found "{text}"')
        self.max_objects = max_objects

        # Work on a reduced image, so that redrawing is instant on large frames
        height, width = image.shape[:2]
        scale = min(PREVIEW_SIZE[0] / width, PREVIEW_SIZE[1] / height, 1.0)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        self._image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self._masks = [
            cv2.resize(d["mask"].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) for d in detections
        ]
        self._labels_at = [(int(d["point"][0] * scale), int(d["point"][1] * scale)) for d in detections]

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Each checked result is added as a new object on this frame."))

        row = QHBoxLayout()
        self._preview = QLabel()
        row.addWidget(self._preview)
        self.list = QListWidget()
        self.list.setFixedWidth(200)
        for index, detection in enumerate(detections):
            item = QListWidgetItem(f"{index + 1}  {detection['label']} ({detection['score']:.0%})")
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if index < max_objects else Qt.Unchecked)
            self.list.addItem(item)
        row.addWidget(self.list)
        layout.addLayout(row)

        self._limit_label = QLabel(f"Only {max_objects} more object(s) can be added.")
        self._limit_label.setStyleSheet("color: red;")
        layout.addWidget(self._limit_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._ok = buttons.button(QDialogButtonBox.Ok)
        self._ok.setText("Add Objects")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.list.itemChanged.connect(lambda _: self._refresh())
        self._refresh()

    def selected_indices(self):
        """Indices of the checked detections, best score first."""
        return [i for i in range(self.list.count()) if self.list.item(i).checkState() == Qt.Checked]

    def _refresh(self):
        selected = self.selected_indices()
        self._limit_label.setVisible(len(selected) > self.max_objects)
        self._ok.setEnabled(0 < len(selected) <= self.max_objects)

        canvas = self._image.copy()
        for index, mask in enumerate(self._masks):
            color = core.PALETTE[index % len(core.PALETTE)]
            if index in selected:
                tinted = (canvas * 0.5 + np.array(color, dtype=np.float32) * 0.5).astype(np.uint8)
                canvas = np.where(mask[..., None] > 0, tinted, canvas)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            canvas = np.ascontiguousarray(canvas)
            cv2.drawContours(canvas, contours, -1, tuple(int(c) for c in color), 2)
        for index, (x, y) in enumerate(self._labels_at):
            for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(canvas, str(index + 1), (x - 6, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            color, thickness, cv2.LINE_AA)
        height, width = canvas.shape[:2]
        self._preview.setPixmap(QPixmap.fromImage(
            QImage(canvas.data, width, height, 3 * width, QImage.Format_RGB888)))
