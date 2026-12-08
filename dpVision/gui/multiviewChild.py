"""Four workspace views in one MDI child, with one active viewer."""

import numpy as np
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QMdiSubWindow, QPushButton, QSplitter, QVBoxLayout, QWidget

from .gLViewer import GLViewer


class MultiviewChild(QWidget):
    """Own four ordinary GLViewers and route focus to the active panel."""

    _PLANES = {
        "XY": ((0, 0, 1), (0, 1, 0)),
        "XZ": ((0, -1, 0), (0, 0, 1)),
        "YZ": ((1, 0, 0), (0, 0, 1)),
    }

    def __init__(self, win, parent=None):
        super().__init__(parent)
        self.mainWindow = win
        self.viewers = {}
        self._panels = {}
        self._active = None
        self._maximized = None
        self._split_sizes = None
        self._closing = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.vertical_splitter = QSplitter(Qt.Vertical, self)
        self.rows = [QSplitter(Qt.Horizontal, self.vertical_splitter) for _ in range(2)]
        for row in self.rows:
            self.vertical_splitter.addWidget(row)
        outer.addWidget(self.vertical_splitter)

        scale, center = self._scene_frame()
        for name, row in zip(("XY", "XZ", "YZ", "3D"), (self.rows[0], self.rows[0], self.rows[1], self.rows[1])):
            panel = QFrame(row)
            panel.setObjectName("multiviewPanel")
            layout = QVBoxLayout(panel)
            layout.setContentsMargins(2, 2, 2, 2)
            layout.setSpacing(1)
            header = QHBoxLayout()
            label = QLabel(name, panel)
            label.setObjectName("multiviewLabel")
            button = QPushButton("Maximize", panel)
            button.setToolTip("Maximize or restore this view")
            button.clicked.connect(lambda checked=False, key=name: self.toggle_maximize(key))
            header.addWidget(label)
            header.addStretch(1)
            header.addWidget(button)
            layout.addLayout(header)
            viewer = GLViewer(win, panel)
            viewer.setFocusPolicy(Qt.StrongFocus)
            viewer.installEventFilter(self)
            if name in self._PLANES:
                eye, up = self._PLANES[name]
                viewer.set_fixed_orientation(eye, up, scale, center)
            else:
                viewer.setViewScale(scale)
                viewer.transform.setTranslation(*(-center))
            layout.addWidget(viewer)
            row.addWidget(panel)
            self.viewers[name] = viewer
            self._panels[name] = panel
        self.set_active_viewer(self.viewers["3D"])

    def _scene_frame(self):
        """Find a conservative display-space frame from top-level hierarchy bounds."""
        bounds = []
        for obj in self.mainWindow.workspace.m_data:
            if obj is None:
                continue
            bb = obj.getHierarchyBBInParentSpace()
            if bb is not None and bb[0] and bb[1] is not None and bb[2] is not None:
                bounds.append((np.asarray(bb[1], dtype=float), np.asarray(bb[2], dtype=float)))
        if not bounds:
            return 200.0, np.zeros(3)
        low = np.min([b[0] for b in bounds], axis=0)
        high = np.max([b[1] for b in bounds], axis=0)
        if not np.isfinite((low, high)).all():
            return 200.0, np.zeros(3)
        return max(float(np.max(high - low)) * 1.5, 1.0), (low + high) / 2.0

    @property
    def active_viewer(self):
        """The active live GLViewer in this MDI child."""
        return self._active

    def set_active_viewer(self, viewer):
        """Select a panel without changing the workspace selection."""
        if viewer not in self.viewers.values() or self._closing:
            return
        changed = self._active is not viewer
        self._active = viewer
        if changed:
            for name, panel in self._panels.items():
                active = self.viewers[name] is viewer
                panel.setStyleSheet("QFrame#multiviewPanel { border: 2px solid %s; }" % ("#4aa3ff" if active else "#555555"))
        subwindow = self.parentWidget()
        if isinstance(subwindow, QMdiSubWindow) and self.mainWindow.mdiArea.activeSubWindow() is not subwindow:
            self.mainWindow.mdiArea.setActiveSubWindow(subwindow)
        if (self.mainWindow.workspace.m_currentObject is None and
                not self.mainWindow.dock["properties"].isShowingViewer(viewer)):
            self.mainWindow.dock["properties"].selectionChanged(viewer)
        self.mainWindow.updateSelectionActions()
        update_navigation = getattr(self.mainWindow, "updateNavigationToolbar", None)
        if callable(update_navigation):
            update_navigation()

    def eventFilter(self, source, event):
        if source in self.viewers.values() and event.type() in (QEvent.FocusIn, QEvent.MouseButtonPress, QEvent.Wheel):
            self.set_active_viewer(source)
        return super().eventFilter(source, event)

    def toggle_maximize(self, name):
        """Hide sibling panels while retaining their widgets and splitter sizes."""
        if self._maximized is None:
            self._split_sizes = (self.vertical_splitter.sizes(), [row.sizes() for row in self.rows])
            self._maximized = name
            for key, panel in self._panels.items():
                panel.setVisible(key == name)
        else:
            self._maximized = None
            for panel in self._panels.values():
                panel.show()
            if self._split_sizes:
                self.vertical_splitter.setSizes(self._split_sizes[0])
                for row, sizes in zip(self.rows, self._split_sizes[1]):
                    row.setSizes(sizes)
        self.set_active_viewer(self.viewers[name])

    def closeEvent(self, event):
        """Close viewers explicitly so their context-owned WBOIT state is released."""
        self._closing = True
        for viewer in self.viewers.values():
            viewer.close()
        super().closeEvent(event)
