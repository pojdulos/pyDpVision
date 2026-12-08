import dpVision.gui.dpVision_rc
from ..version import __version__

from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt, QObject, QFileInfo, pyqtSlot
from PyQt5 import uic

from .. import AP, Workspace, Parser, Transform, Mesh
from ..parsers.parserATMDL import WriterATMDL, _default_shell_resolver

from .dockWidgetWorkspace import DockWidgetWorkspace
from .dockWidgetProperties import DockWidgetProperties
from .dockWidgetPluginList import DockWidgetPluginList
from .dockWidgetPluginPanel import DockWidgetPluginPanel
from .dockWidgetPythonConsole import DockWidgetPythonConsole
from .mdiChild import MdiChild
from .multiviewChild import MultiviewChild
from .gLViewer import GLViewer
from .graphViewer import GraphViewer
from .externalSaveDialog import ExternalSaveConfirmationDialog
from .taskManager import (
	TaskManager, ParserLoadTaskRunner, ParserSaveTaskRunner,
	WorkspaceLoadTaskRunner, _WORKSPACE_LOAD_CANCELLED,
)
import os
import re
import logging
import sys
import uuid


MAX_NUMBER_OF_RECENT_FILES = 10
logger = logging.getLogger(__name__)


def _default_shell_path(obj, context):
	"""Format and validate an object source path using ATMDL's shared resolver."""
	return _default_shell_resolver(obj, context)


def _get_e57_import_options(parent):
	"""Show mode and associated-image choices; return None when cancelled."""
	labels = ["Spherical (legacy)", "Cartesian - Resident", "Cartesian - Disk-backed"]
	modes = ["spherical", "cartesian_resident", "cartesian_disk"]
	selected = AP.settings.value("e57ImportMode", "spherical")
	index = modes.index(selected) if selected in modes else 0
	options = QDialog(parent)
	options.setWindowTitle("E57 import options")
	form = QVBoxLayout(options)
	form.addWidget(QLabel("Import mode"))
	mode_box = QComboBox(options)
	mode_box.addItems(labels)
	mode_box.setCurrentIndex(index)
	form.addWidget(mode_box)
	form.addWidget(QLabel("Disk-backed authoritative geometry is currently read-only."))
	use_color_image = QCheckBox("Use associated color image if available", options)
	use_color_image.setChecked(AP.settings.value(
		"e57UseAssociatedColorImage", True, type=bool))
	form.addWidget(use_color_image)
	buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, options)
	buttons.accepted.connect(options.accept)
	buttons.rejected.connect(options.reject)
	form.addWidget(buttons)
	if options.exec_() != QDialog.Accepted:
		return None
	return modes[mode_box.currentIndex()], use_color_image.isChecked()


class _WorkspaceLoadDialog(QDialog):
	"""Application-modal interaction lock with a task-framework cancel action."""

	def __init__(self, parent):
		super().__init__(parent)
		self.setWindowTitle("Open Workspace")
		self.setWindowModality(Qt.ApplicationModal)
		self.setWindowFlag(Qt.WindowCloseButtonHint, False)
		self._status = QLabel("Loading workspace...", self)
		self._cancel_button = QPushButton("Cancel", self)
		layout = QVBoxLayout(self)
		layout.addWidget(self._status)
		layout.addWidget(self._cancel_button)
		self._task = None
		self._finished = False
		self._cancel_button.clicked.connect(self._cancel)

	def bind_task(self, task):
		self._task = task

	def _cancel(self):
		if self._task is None:
			return
		self._cancel_button.setEnabled(False)
		self._status.setText("Cancelling workspace load...")
		self._task.cancel()

	def reject(self):
		"""Keep the interaction lock open while routing Escape to task cancellation."""
		self._cancel()

	def finish(self):
		"""Release the application-modal interaction lock after task completion."""
		self._finished = True
		self.done(QDialog.Accepted)

	def closeEvent(self, event):
		if not self._finished:
			self._cancel()
			event.ignore()
			return
		super().closeEvent(event)


class MainWindow(QMainWindow):
	def __init__(self):
		super(MainWindow, self).__init__()
		#uic.loadUi('dpVision/gui/forms/mainWindow.ui', self)
		AP.loadUi('mainWindow.ui', self)
		self.actionNewGraphView = QAction("Scene graph", self)
		self.menuNew.addAction(self.actionNewGraphView)
		self.actionNewGraphView.triggered.connect(self.createGraphViewer)
		self.actionNewMultiview = QAction("Workspace multiview (XY, XZ, YZ, 3D)", self)
		self.menuNew.addAction(self.actionNewMultiview)
		self.actionNewMultiview.triggered.connect(self.createMultiview)
		self.actionFixedViewSplats = QAction("Render splats in fixed multiview panels", self)
		self.actionFixedViewSplats.setCheckable(True)
		self.actionFixedViewSplats.setChecked(AP.settings.value(
			"render/splatsInFixedViews", False, type=bool))
		self.actionFixedViewSplats.setToolTip(
			"By default fixed XY, XZ and YZ panels render SphereGrid splats as points.")
		self.menuWindows.addAction(self.actionFixedViewSplats)
		self.actionFixedViewSplats.toggled.connect(self._set_fixed_view_splats)
		self.actionPerformanceDebug = QAction("Enable DEBUG performance logging", self)
		self.actionPerformanceDebug.setCheckable(True)
		self.actionPerformanceDebug.setChecked(AP.settings.value(
			"diagnostics/performanceDebug", False, type=bool))
		self.menuWindows.addAction(self.actionPerformanceDebug)
		self.actionPerformanceDebug.toggled.connect(self._set_performance_debug_logging)
		self._performance_log_handler = None
		self._performance_log_path = None
		self._performance_session_id = uuid.uuid4().hex
		self.actionOpenPerformanceLog = QAction("Open performance log", self)
		self.actionOpenPerformanceLog.triggered.connect(self._open_performance_log)
		self.menuWindows.addAction(self.actionOpenPerformanceLog)
		self.actionExportPerformanceMetrics = QAction("Export performance metrics...", self)
		self.actionExportPerformanceMetrics.triggered.connect(self._export_performance_metrics)
		self.menuWindows.addAction(self.actionExportPerformanceMetrics)
		self.actionClearPerformanceMetrics = QAction("Clear performance metrics", self)
		self.actionClearPerformanceMetrics.triggered.connect(self._clear_performance_metrics)
		self.menuWindows.addAction(self.actionClearPerformanceMetrics)
		self._set_performance_debug_logging(self.actionPerformanceDebug.isChecked())
		self._build_navigation_toolbar()
		self.action_File_SaveAs.triggered.connect(self.fileSave)
		self.actionSaveWorkspace.triggered.connect(self.saveWorkspace)
		self.actionOpenWorkspace.triggered.connect(self.openWorkspace)
		self._workspace_load_pending = False

		self.workspace = Workspace()
		
		self.dock = {}

		self.dock["workspace"] = DockWidgetWorkspace(self)
		self.addDockWidget(
			Qt.DockWidgetArea.LeftDockWidgetArea, self.dock["workspace"])

		self.dock["plugins"] = DockWidgetPluginList(self)
		self.addDockWidget(
			Qt.DockWidgetArea.LeftDockWidgetArea, self.dock["plugins"])

		self.tabifyDockWidget(self.dock["plugins"],self.dock["workspace"])

		self.dock["properties"] = DockWidgetProperties(self)
		self.addDockWidget(
			Qt.DockWidgetArea.LeftDockWidgetArea, self.dock["properties"])

		self.dock["panel"] = DockWidgetPluginPanel(self)
		self.addDockWidget(
		 	Qt.DockWidgetArea.LeftDockWidgetArea, self.dock["panel"])

		self.tabifyDockWidget(self.dock["panel"],self.dock["properties"])

		self.dock["pythonConsole"] = DockWidgetPythonConsole(self)
		self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock["pythonConsole"])
		self.dock["pythonConsole"].hide()
		self.actionPythonConsole = self.dock["pythonConsole"].toggleViewAction()
		self.actionPythonConsole.setText("Python Console")
		self.actionPythonConsole.setToolTip(
			"Open a trusted Python console that executes code inside pyDpVision."
		)
		self.menuWindows.addSeparator()
		self.menuWindows.addAction(self.actionPythonConsole)

		leftDocks = [self.dock["workspace"], self.dock["properties"]]
		#rightDocks = [self.dock["plugins"], self.dock["panel"]]

		wh = self.size().height()
		hA = int(0.25 * wh)
		hB = wh - hA
		dockSizes = [hA, hB]

		self.resizeDocks(leftDocks, dockSizes, Qt.Orientation.Vertical)
		#self.resizeDocks(rightDocks, dockSizes, Qt.Orientation.Vertical)

		self.dock["workspace"].rebuildTree()

		self.taskManager = TaskManager(self)
		self.loadTaskManager = self.taskManager

		self.create_recent_files_menu()

		self.dock["workspace"].object_updated.connect(self.onCurrentObjectUpdated)
		self.dock["workspace"].object_changed.connect(self.onCurrentObjectChanged)
		self.dock["properties"].object_updated.connect(self.onCurrentObjectUpdated)

		self.mdiArea.subWindowActivated.connect(self.onSubWindowActivated)
		MdiChild.create(self, self.mdiArea, MdiChild.Show.Maximized)

	# def load_ui(self):
	# 	if hasattr(sys, '_MEIPASS'):
	# 		# PyInstaller uruchamia się z pliku spakowanego
	# 		ui_path = os.path.join(sys._MEIPASS, 'dpVision/gui/forms/mainWindow.ui')
	# 	else:
	# 		# Tryb developerski
	# 		ui_path = os.path.join(os.path.dirname(__file__), 'forms/mainWindow.ui')
	# 	uic.loadUi(ui_path, self)

	def _set_fixed_view_splats(self, enabled):
		"""Persist the viewer-local fixed-projection splat override."""
		AP.settings.setValue("render/splatsInFixedViews", bool(enabled))
		AP.updateAllViews()

	def _set_performance_debug_logging(self, enabled):
		"""Enable correlated performance DEBUG records in the application log."""
		from ..performance import set_metrics_enabled
		set_metrics_enabled(enabled)
		import logging
		from logging.handlers import RotatingFileHandler
		from PyQt5.QtCore import QStandardPaths
		from pathlib import Path
		AP.settings.setValue("diagnostics/performanceDebug", bool(enabled))
		logger_names = ("dpVision.performance", "dpVision.fingerprint")
		if enabled and self._performance_log_handler is None:
			log_dir = Path(QStandardPaths.writableLocation(
				QStandardPaths.AppDataLocation)) / "logs"
			log_dir.mkdir(parents=True, exist_ok=True)
			log_path = log_dir / "performance.log"
			self._performance_log_path = log_path
			handler = RotatingFileHandler(str(log_path), maxBytes=5_000_000,
				backupCount=3, encoding="utf-8")
			handler.setLevel(logging.DEBUG)
			handler.setFormatter(logging.Formatter(
				"%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
			states = {}
			for name in logger_names:
				child_logger = logging.getLogger(name)
				states[name] = (child_logger.level, child_logger.propagate)
				child_logger.setLevel(logging.DEBUG)
				child_logger.propagate = False
				child_logger.addHandler(handler)
			self._performance_logger_states = states
			self._performance_log_handler = handler
			import os
			logger = logging.getLogger("dpVision.performance")
			logger.debug("APP_SESSION %s", {
				"session_id": self._performance_session_id,
				"revision_or_version": os.environ.get(
					"PYDPVISION_REVISION", __version__),
				"process_id": os.getpid(),
				"log_path": str(log_path.resolve()),
				"debug_enabled": True,
				"application_name": QApplication.applicationName(),
				"organization_name": QApplication.organizationName(),
				"argv0": os.path.abspath(sys.argv[0]) if sys.argv else None,
				"handler": type(handler).__name__,
				"handler_path": str(Path(handler.baseFilename).resolve()),
				"app_data_location": str(log_dir.parent.resolve()),
				"logger_levels": {name: logging.getLogger(name).getEffectiveLevel()
								  for name in logger_names},
			})
			self.statusBar.showMessage(
				f"Performance DEBUG enabled | session {self._performance_session_id} | "
				f"log: {log_path.resolve()}", 30000)
		elif not enabled and self._performance_log_handler is not None:
			for name in logger_names:
				child_logger = logging.getLogger(name)
				child_logger.removeHandler(self._performance_log_handler)
				level, propagate = self._performance_logger_states[name]
				child_logger.setLevel(level)
				child_logger.propagate = propagate
			self._performance_log_handler.close()
			self._performance_log_handler = None
			self._performance_logger_states = None
			self.statusBar.showMessage("Performance DEBUG logging disabled", 5000)

	def _open_performance_log(self):
		"""Open the configured log file in the platform's default text viewer."""
		from PyQt5.QtCore import QStandardPaths, QUrl
		from PyQt5.QtGui import QDesktopServices
		from pathlib import Path
		log_path = self._performance_log_path
		if log_path is None:
			log_path = (Path(QStandardPaths.writableLocation(
				QStandardPaths.AppDataLocation)) / "logs" / "performance.log")
		log_path.parent.mkdir(parents=True, exist_ok=True)
		QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_path)))

	def _performance_export_metadata(self):
		"""Capture lightweight view and active OpenGL identity metadata on request."""
		from OpenGL.GL import GL_RENDERER, GL_VENDOR, GL_VERSION, glGetString
		from PyQt5.QtGui import QOpenGLContext
		from ..performance import metrics_enabled
		views = []
		gl_identity = None
		for index, viewer in enumerate(self.allGLViewers()):
			dpr = float(viewer.devicePixelRatioF())
			row = {"index": index, "logical_size": [viewer.width(), viewer.height()],
			       "device_pixel_ratio": dpr,
			       "framebuffer_size_estimate": [round(viewer.width() * dpr),
			                                    round(viewer.height() * dpr)]}
			context = viewer.context()
			row["context_valid"] = bool(context and context.isValid())
			if row["context_valid"] and gl_identity is None:
				try:
					viewer.makeCurrent()
					decode = lambda value: bytes(value).decode("utf-8", "replace") if value else None
					gl_identity = {"vendor": decode(glGetString(GL_VENDOR)),
						"renderer": decode(glGetString(GL_RENDERER)),
						"version": decode(glGetString(GL_VERSION))}
				finally:
					viewer.doneCurrent()
			views.append(row)
		return {"metrics_enabled_at_export": metrics_enabled(),
		        "views": views, "opengl": gl_identity or {"status": "unavailable"},
		        "measurement_scope": "session counters and bounded recent samples; no presentation or GPU completion timing"}

	def _export_performance_metrics(self):
		"""Export the in-memory performance snapshot without clearing it."""
		from ..performance import export_metrics
		path, _selected_filter = QFileDialog.getSaveFileName(
			self, "Export performance metrics", "performance-metrics.json",
			"JSON files (*.json)")
		if not path:
			return
		try:
			export_metrics(path, metadata=self._performance_export_metadata())
		except Exception as error:
			QMessageBox.warning(self, "Performance metrics export failed", str(error))
			return
		self.statusBar.showMessage(f"Performance metrics exported: {path}", 10000)

	def _clear_performance_metrics(self):
		"""Explicitly begin a new in-memory performance metric session."""
		from ..performance import reset_metrics
		reset_metrics()
		self.statusBar.showMessage("In-memory performance metrics cleared", 5000)

	def closeEvent(self, event):
		if getattr(self, "_close_decision_pending", False):
			event.accept()
			return
		if getattr(self, "_workspace_load_pending", False) or getattr(self, "_save_operation_active", lambda: False)():
			event.ignore()
			return
		pending = self._external_objects_needing_save()
		if not pending:
			event.accept()
			return
		rows = MainWindow._external_save_confirmation_rows(self, pending)
		for obj, state, reason, _hierarchy, source in rows:
			logger.info(
				"Pending external object label=%r type=%s id=%#x state=%s source=%r",
				getattr(obj, "label", ""), type(obj).__name__, id(obj), state.value, source)
			if reason:
				logger.debug("External object id=%#x state=%s reason=%s", id(obj), state.value, reason)
		dialog_parent = self if isinstance(self, QWidget) else None
		dialog = ExternalSaveConfirmationDialog(rows, dialog_parent)
		reply = dialog.exec_()
		if reply == QMessageBox.Cancel:
			event.ignore()
			return
		if reply == QMessageBox.Save:
			from ..externalPersistence import ExternalPathProtection
			protection = ExternalPathProtection(getattr(getattr(self, "workspace", None), "m_data", ()))
			self._exit_save_active = True
			try:
				for obj in pending:
					if not self._save_external_interactively(obj, path_protection=protection):
						event.ignore()
						return
			finally:
				self._exit_save_active = False
		elif reply != QMessageBox.Discard:
			event.ignore()
			return
		self._close_decision_pending = True
		event.accept()

	def _save_operation_active(self):
		manager = getattr(self, "taskManager", None)
		return bool(
			getattr(self, "_workspace_save_active", False)
			or getattr(self, "_save_ui_active", False)
			or getattr(self, "_exit_save_active", False)
			or (manager is not None and (
				getattr(manager, "_active_by_kind", {}).get("save")
				or any(getattr(task, "kind", None) == "save" for task in getattr(manager, "_queue", ()))
			))
		)

	def buttonClicked(self):
		QMessageBox.information(self, 'Komunikat', 'Kliknięto przycisk!')

	def create_recent_files_menu(self):
		# create empty recent menu (all actions are invisible)
		for _ in range(MAX_NUMBER_OF_RECENT_FILES):
			action = QAction(self)
			action.setVisible(False)
			action.triggered.connect(self.openRecent)
			self.menuRecentFiles.addAction(action)
		
		self.menuRecentFiles.setToolTipsVisible(True)
		# and fill it with recentFiles from registry
		self.update_recent_files_menu()

	
	def	update_recent_files_menu(self, paths=None):
		def shorten_path(my_path, max_length=60):
			if len(my_path) <= max_length:
				return my_path
			else:
				part_length = (max_length - 3) // 2
				return my_path[:part_length] + '...' + my_path[-part_length:]

		if not paths or not isinstance(paths, list):
			paths = AP.settings.value("recentFiles",[])

		actions_list = self.menuRecentFiles.actions()
		paths_count = min(len(paths), MAX_NUMBER_OF_RECENT_FILES)

		# Aktualizacja widoczności i danych akcji
		for i in range(MAX_NUMBER_OF_RECENT_FILES):
			if i < paths_count:
				actions_list[i].setText(QFileInfo(paths[i]).fileName())
				# actions_list[i].setToolTip(shorten_path(paths[i]))
				actions_list[i].setToolTip(paths[i])
				actions_list[i].setData(paths[i])
				actions_list[i].setVisible(True)
			else:
				actions_list[i].setVisible(False)


	def update_recent_files(self, file_path):
		self.setWindowFilePath(file_path)

		recent_paths = AP.settings.value("recentFiles",[])
		
		recent_paths = [i for i in recent_paths if i != file_path]
		recent_paths.insert(0, file_path)

		recent_paths = recent_paths[:MAX_NUMBER_OF_RECENT_FILES]
		# while len(recent_paths) > MAX_NUMBER_OF_RECENT_FILES:
		# 	recent_paths.pop()
		
		AP.settings.setValue("recentFiles", recent_paths)
		AP.settings.setValue("recentFile", file_path)
		self.update_recent_files_menu(paths=recent_paths)

	def remove_from_recent_files(self, file_path):
		recent_paths = AP.settings.value("recentFiles",[])
		if file_path in recent_paths:
			recent_paths.remove(file_path)
			AP.settings.setValue("recentFiles", recent_paths)
			self.update_recent_files_menu(paths=recent_paths)


	@pyqtSlot(QMdiSubWindow)
	def onSubWindowActivated(self, subWindow):
		self.updateSelectionActions()
		self.updateNavigationToolbar()
		if not subWindow is None:
			child = subWindow.widget()
			if not child is None:
				# Only show viewer properties when no scene object is currently selected.
				# Without this guard, regaining window focus would overwrite the active
				# object's property panel with the viewer properties.
				if self.workspace.m_currentObject is None:
					if isinstance(child, MultiviewChild):
						if child.active_viewer is not None:
							if not self.dock["properties"].isShowingViewer(child.active_viewer):
								self.dock["properties"].selectionChanged(child.active_viewer)
					elif not isinstance(child.m_widget, GraphViewer):
						self.dock["properties"].selectionChanged(child.m_widget)

	def updateSelectionActions(self):
		"""Reflect the active GLViewer's local selection mode in shared actions."""
		viewer = self.currentGLViewer()
		available = viewer is not None
		self.action_select_Vertex.setEnabled(available)
		self.action_select_None.setEnabled(available)
		if available:
			self.action_select_Vertex.setChecked(bool(viewer.selection_mode))
			self.action_select_None.setChecked(not viewer.selection_mode)
		else:
			self.action_select_Vertex.setChecked(False)
			self.action_select_None.setChecked(True)

	def _build_navigation_toolbar(self):
		"""Expose active-view navigation and viewpoint actions in the main window."""
		bar = QToolBar("View navigation", self)
		bar.setObjectName("toolBarViewNavigation")
		self.addToolBar(Qt.TopToolBarArea, bar)
		self.navigationModeControl = QComboBox(bar)
		self.navigationModeControl.addItem("Orbit", GLViewer.NavigationMode.ORBIT)
		self.navigationModeControl.addItem("Look around", GLViewer.NavigationMode.LOOK_AROUND)
		self.navigationModeControl.setToolTip("Active viewer navigation mode")
		bar.addWidget(self.navigationModeControl)
		self.referenceUpControl = QComboBox(bar)
		for label, value in (("Up: X", GLViewer.ReferenceUp.WORKSPACE_X),
		                     ("Up: Y", GLViewer.ReferenceUp.WORKSPACE_Y),
		                     ("Up: Z", GLViewer.ReferenceUp.WORKSPACE_Z),
		                     ("Up: Scan", GLViewer.ReferenceUp.SCAN),
		                     ("Up: Free", GLViewer.ReferenceUp.FREE)):
			self.referenceUpControl.addItem(label, value)
		self.referenceUpControl.setToolTip(
			"Interactive horizon alignment starts on the next yaw or pitch. Scan uses a documented acquisition axis when available; this does not assert physical level. Free retains unrestricted rotation.")
		bar.addWidget(self.referenceUpControl)
		self.navigationSpeedControl = QDoubleSpinBox(bar)
		self.navigationSpeedControl.setRange(0.05, 20.0)
		self.navigationSpeedControl.setSingleStep(0.25)
		self.navigationSpeedControl.setDecimals(2)
		self.navigationSpeedControl.setPrefix("Speed ")
		bar.addWidget(self.navigationSpeedControl)
		self.actionFitScene = bar.addAction("Fit scene")
		self.actionWorkspaceOrigin = bar.addAction("Workspace origin")
		self.actionScanViewpoint = bar.addAction("Scan viewpoint")
		self.actionScanViewpoint.setToolTip(
			"Reset to the selected scan's local acquisition origin and inspection direction. A SphereGrid origin is not necessarily a measured scanner position or physical gravity direction.")
		self.actionResetViewer = bar.addAction("Reset view")
		self.navigationModeControl.currentIndexChanged.connect(self._changeNavigationMode)
		self.referenceUpControl.currentIndexChanged.connect(self._changeReferenceUp)
		self.navigationSpeedControl.valueChanged.connect(self._changeNavigationSpeed)
		self.actionFitScene.triggered.connect(self._fitActiveScene)
		self.actionWorkspaceOrigin.triggered.connect(self._moveActiveViewerToOrigin)
		self.actionScanViewpoint.triggered.connect(self._moveActiveViewerToScan)
		self.actionResetViewer.triggered.connect(self._resetActiveViewer)
		self.updateNavigationToolbar()

	def updateNavigationToolbar(self):
		"""Synchronize toolbar state with the currently active viewer and selection."""
		if not hasattr(self, "navigationModeControl"):
			return
		viewer = self.currentGLViewer()
		controls = (self.navigationModeControl, self.referenceUpControl,
		            self.navigationSpeedControl)
		for control in controls:
			control.blockSignals(True)
		available = viewer is not None
		if available:
			idx = self.navigationModeControl.findData(viewer.navigation_mode)
			if idx >= 0:
				self.navigationModeControl.setCurrentIndex(idx)
			idx = self.referenceUpControl.findData(viewer.reference_up)
			if idx >= 0:
				self.referenceUpControl.setCurrentIndex(idx)
			self.navigationSpeedControl.setValue(viewer.movement_speed)
			fixed = viewer._fixed_orientation is not None
			self.navigationModeControl.setEnabled(not fixed)
			self.referenceUpControl.setEnabled(not fixed and
			                                   viewer.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND)
			self.navigationSpeedControl.setEnabled(
				not fixed and viewer.navigation_mode == GLViewer.NavigationMode.LOOK_AROUND)
			self.actionFitScene.setEnabled(bool(viewer.mainWindow.workspace.m_data) and not fixed)
			self.actionWorkspaceOrigin.setEnabled(not fixed)
			try:
				selected = self.dock["workspace"].getSelectedObjects()
			except (AttributeError, RuntimeError):
				selected = []
			self.actionScanViewpoint.setEnabled(
				not fixed and len(selected) == 1 and viewer.can_use_scan_viewpoint(selected[0]))
		else:
			self.navigationModeControl.setEnabled(False)
			self.referenceUpControl.setEnabled(False)
			self.navigationSpeedControl.setEnabled(False)
			self.actionFitScene.setEnabled(False)
			self.actionWorkspaceOrigin.setEnabled(False)
			self.actionScanViewpoint.setEnabled(False)
		self.actionResetViewer.setEnabled(available)
		for control in controls:
			control.blockSignals(False)

	def _changeNavigationMode(self, _index):
		viewer = self.currentGLViewer()
		if viewer is None:
			return
		try:
			viewer.set_navigation_mode(self.navigationModeControl.currentData())
		except ValueError as error:
			viewer._report_navigation_rejection(error)
		self.updateNavigationToolbar()
		self.dock["properties"].updateProperties()

	def _changeReferenceUp(self, _index):
		viewer = self.currentGLViewer()
		if viewer is not None:
			viewer.set_reference_up(self.referenceUpControl.currentData())
		self.updateNavigationToolbar()

	def _changeNavigationSpeed(self, value):
		viewer = self.currentGLViewer()
		if viewer is not None:
			viewer.movement_speed = float(value)
			self.dock["properties"].updateProperties()

	def _fitActiveScene(self):
		viewer = self.currentGLViewer()
		if viewer is not None:
			viewer.fit_scene()
			self.updateNavigationToolbar()

	def _moveActiveViewerToOrigin(self):
		viewer = self.currentGLViewer()
		if viewer is not None:
			try:
				viewer.move_observer_to_workspace_origin()
			except ValueError as error:
				viewer._report_navigation_rejection(error)

	def _moveActiveViewerToScan(self):
		viewer = self.currentGLViewer()
		if viewer is not None:
			try:
				viewer.move_observer_to_scan()
			except ValueError as error:
				viewer._report_navigation_rejection(error)

	def _resetActiveViewer(self):
		viewer = self.currentGLViewer()
		if viewer is not None:
			viewer.resetView()
			self.updateNavigationToolbar()
			self.dock["properties"].updateProperties()

	@pyqtSlot()
	def createGLViewer(self):
		# MdiChild.create(MdiChild::Type::GL, ui.mdiArea, MdiChild::Show::Normal);
		MdiChild.create(self, self.mdiArea)

	@pyqtSlot()
	def createMultiview(self):
		"""Open a shared-workspace four-panel MDI window."""
		return MdiChild.create_multiview(self, self.mdiArea)

	@pyqtSlot()
	def createGraphViewer(self):
		MdiChild.create_graph_viewer(self, self.mdiArea)

	def currentGLViewer(self):
		win = self.mdiArea.activeSubWindow()
		if not win is None:
			child = win.widget()
			if isinstance(child, MultiviewChild):
				return child.active_viewer
			if child is not None and type(child.m_widget) is GLViewer:
				return child.m_widget
		return None

	def allGLViewers(self):
		result = []
		for win in self.mdiArea.subWindowList():
			child = win.widget()
			if isinstance(child, MultiviewChild):
				result.extend(child.viewers.values())
			elif child is not None and type(child.m_widget) is GLViewer:
				result.append(child.m_widget)
		return result


	@pyqtSlot(QObject)	
	def onCurrentObjectUpdated( self, obj ):
		sender = self.sender()
		if isinstance(sender, GLViewer) and obj is sender:
			if self.currentGLViewer() is sender and self.workspace.m_currentObject is None:
				self.dock["properties"].updateProperties()
			return
		#print('MainWindow.onCurrentObjectUpdated(obj)', sender)

		# if type(sender) is not DockWidgetWorkspace:
		if not sender == self.dock["workspace"]:
			self.dock["workspace"].refreshAll()

		if type(sender) is not DockWidgetProperties:
			# self.dock["properties"].updateProperties()
			self.dock["properties"].selectionChanged(obj)

		AP.updateAllViews()

	@pyqtSlot(QObject)	
	def onCurrentObjectChanged( self, obj ):
		self.workspace.m_currentObject = obj
		if obj is None:
			obj = self.currentGLViewer()
		
		sender = self.sender()
		if type(sender) is not DockWidgetWorkspace:
			self.dock["workspace"].refreshAll()

		if type(sender) is not DockWidgetProperties:
			self.dock["properties"].selectionChanged(obj)
		AP.updateAllViews()
		self.updateNavigationToolbar()


	@pyqtSlot()
	def on_model_showbb(self):
		sel = self.dock["workspace"].getSelectedObjects()
		if len(sel):
			for obj in sel:
				obj.m_showBB = not obj.m_showBB
			AP.updateAllViews()

	def viewerSelected(self):
		pass

	def useShaders(self):
		pass

	def modelLock(self):
		pass

	def modelInvertNormals(self):
		pass

	def modelVisibility(self):
		pass

	def meshApplyTransformations(self):
		pass

	def pickSnap(self):
		pass

	def grabPoints(self):
		pass

	def viewChildFS(self):
		pass


	def load_file(self, fileName, on_success=None, on_error=None):
		if not os.path.exists(fileName):
			print(f"File not exists: {fileName}")
			return False
		e57_mode = None
		if fileName.lower().endswith(".e57"):
			choices = _get_e57_import_options(self)
			if choices is None:
				return None
			e57_mode, use_color_image = choices
			AP.settings.setValue("e57ImportMode", e57_mode)
			AP.settings.setValue("e57UseAssociatedColorImage", use_color_image)
		runner = ParserLoadTaskRunner(fileName, parent=self.taskManager)
		if runner.parser is None:
			return False
		if e57_mode is not None:
			runner.parser.mode = e57_mode
			runner.parser.use_associated_color_image = use_color_image
			runner.import_mode = e57_mode

		def handle_success(obj):
			if obj:
				if isinstance(obj, list) and len(obj) > 0:
					tra = Transform()
					for kid in obj:
						tra.addChild(kid)
				elif hasattr(obj, 'hasType'):
					if obj.hasType('Transform'):
						tra = obj
					else:
						tra = Transform()
						tra.addChild(obj)
				else:
					if on_error:
						on_error(None)
					return

				tra.label = os.path.basename(fileName)
				print(f"Loaded: {fileName} as {obj.__class__.__name__}, label: {tra.label}")
				print(f"{obj.info()}")

				self.workspace.m_data.append(tra)
				operation_id = runner.operation_id
				if operation_id:
					from ..performance import register_object_operation
					register_object_operation(tra, operation_id)
				self.dock["workspace"].addNewItem(tra)
				if operation_id:
					from ..performance import log_event
					log_event(operation_id, "SCENE_ATTACHED",
					          scene_root_type=type(tra).__name__,
					          object_id=id(tra), source=os.path.abspath(fileName),
					          mode=getattr(runner, "import_mode", "unknown"),
					          viewer_ids=[id(viewer) for viewer in self.allGLViewers()])
					log_event(operation_id, "IMPORT_COMPLETE", outcome="success")
				self.update_recent_files(fileName)
				from ..globals import AP
				AP.updateAllViews()

				if on_success:
					on_success(obj)
			elif on_error:
				try:
					on_error(None)
				except TypeError:
					on_error()

		def handle_error(error):
			if on_error:
				try:
					on_error(error)
				except TypeError:
					on_error()

		task = self.taskManager.start_runner(
			runner,
			on_success=handle_success,
			on_error=handle_error,
			kind="load",
			label=os.path.basename(fileName),
		)
		return task is not None

	@pyqtSlot()
	def fileOpen(self):
		recentFile = AP.settings.value("recentFile","")

		exts = Parser.getLoadExts()
		fileName = QFileDialog.getOpenFileName( self, "Open File", recentFile, exts )
		
		if fileName[0] != '':
			self.load_file(fileName[0])

	@pyqtSlot()
	def openRecent(self):
		action = self.sender()
		if action:
			fileName = action.data()
			if self.load_file(fileName) is False:
				self.remove_from_recent_files(fileName)

	def stereoscopyOff(self):
		pass

	def stereoscopyQuadbuff(self):
		pass

	def stereoscopyRedCyan(self):
		pass

	def stereoscopyBlueRed(self):
		pass

	def stereoscopyGreenRed(self):
		pass

	def stereoscopyRedBlue(self):
		pass

	def stereoscopyCyanRed(self):
		pass

	def stereoscopyRedGreen(self):
		pass

	def stereoscopyAboveBelow(self):
		pass

	def stereoscopySideBySide(self):
		pass

	def stereoscopyRowInterlaced(self):
		pass

	def stereoscopyColInterlaced(self):
		pass

	def mesh_renderAsFaces(self):
		sel = self.dock["workspace"].getSelectedObjects()
		if len(sel):
			for obj in sel:
				if obj.hasType('Mesh'):
					obj.gl_renderAs = 4
					AP.updateAllViews()

	def mesh_renderAsEdges(self):
		sel = self.dock["workspace"].getSelectedObjects()
		if len(sel):
			for obj in sel:
				if obj.hasType('Mesh'):
					obj.gl_renderAs = 1
					AP.updateAllViews()

	def mesh_renderAsVertices(self):
		sel = self.dock["workspace"].getSelectedObjects()
		if len(sel):
			for obj in sel:
				if obj.hasType('Mesh'):
					obj.gl_renderAs = 0
					AP.updateAllViews()

	@pyqtSlot(bool)
	def textureOnOff(self, b):
		sel = self.dock["workspace"].getSelectedObjects()
		if len(sel):
			for obj in sel:
				if obj.hasType('Mesh'):
					obj.b_renderTexture = b
					AP.updateAllViews()

	def mesh_renderSmooth(self, b):
		sel = self.dock["workspace"].getSelectedObjects()
		if len(sel):
			for obj in sel:
				if obj.hasType('Mesh'):
					print('Smoothing set to ', b)
					obj.b_renderSmooth = b
					AP.updateAllViews()

	def createNewCopy(self):
		pass

	def cameraResetPosition(self):
		pass

	@pyqtSlot()
	def projectionOrthogonal(self):
		self.currentGLViewer().applyProjection(GLViewer.Projection.ORTHOGONAL)
		self.currentGLViewer().recalcView()
		self.currentGLViewer().update()

	@pyqtSlot()
	def projectionPerspective(self):
		self.currentGLViewer().applyProjection(GLViewer.Projection.PERSPECTIVE)
		self.currentGLViewer().recalcView()
		self.currentGLViewer().update()

	@pyqtSlot()
	def bbShowHide(self):
		self.currentGLViewer().switchBB()
		self.currentGLViewer().update()

	def openWorkspace(self):
		"""Replace the current scene after a complete ATMDL/DPW load succeeds."""
		file_name, _ = QFileDialog.getOpenFileName(
			self,
			"Open Workspace",
			AP.settings.value("recentFile", ""),
			"ATMDL/DPW scene (*.atmdl *.dpw)",
		)
		if not file_name:
			return False
		return self.load_workspace(file_name)

	def load_workspace(self, file_name, *, confirm=True):
		"""Load a workspace off-thread and replace the scene only on success."""
		if getattr(self, "_workspace_load_pending", False):
			self.statusBar.showMessage("A workspace load is already pending.", 5000)
			return False
		if os.path.splitext(file_name)[1].lower() not in {".atmdl", ".dpw"}:
			QMessageBox.warning(self, "Open Workspace", "Workspace files must use .atmdl or .dpw.")
			return False
		if not os.path.isfile(file_name):
			QMessageBox.warning(self, "Open Workspace", f"File not found: {file_name}")
			return False
		if self.workspace.m_data and confirm:
			reply = QMessageBox.question(
				self,
				"Replace Workspace",
				"The current workspace is not empty. Replace it?",
				QMessageBox.Yes | QMessageBox.No,
				QMessageBox.No,
			)
			if reply != QMessageBox.Yes:
				return False

		runner = WorkspaceLoadTaskRunner(file_name, parent=self.taskManager)
		self._workspace_load_pending = True
		load_dialog = _WorkspaceLoadDialog(self)
		load_dialog.show()
		load_finished = False

		def finish_workspace_load():
			nonlocal load_finished
			if load_finished:
				return
			load_finished = True
			self._workspace_load_pending = False
			load_dialog.bind_task(None)
			load_dialog.finish()
			load_dialog.deleteLater()
			runner.deleteLater()

		def replace_workspace(roots):
			if runner.is_cancelled() or roots is _WORKSPACE_LOAD_CANCELLED:
				finish_workspace_load()
				return
			if roots is None:
				show_error("The document could not be loaded.")
				return
			from ..baseObject import BaseObject
			if not isinstance(roots, list) or any(not isinstance(root, BaseObject) for root in roots):
				show_error("The document did not produce a valid root-object list.")
				return
			# This is the final GUI-thread cancellation gate before scene mutation.
			if runner.is_cancelled():
				finish_workspace_load()
				return
			finish_workspace_load()
			for old_root in self.workspace.m_data:
				AP._release_object_render_resources(old_root)
			self.workspace.m_data = roots
			self.workspace.m_checked = []
			self.workspace.m_currentObject = None
			self.dock["workspace"].rebuildTree()
			self.dock["properties"].selectionChanged(None)
			self.update_recent_files(file_name)
			AP.updateAllViews()

		def show_error(error):
			was_cancelled = runner.is_cancelled()
			finish_workspace_load()
			if was_cancelled:
				return
			message = str(error).strip() or "The document could not be loaded."
			QMessageBox.warning(self, "Open Workspace", message)

		def handle_cancelled():
			finish_workspace_load()

		task = self.taskManager.start_runner(
			runner,
			on_success=replace_workspace,
			on_error=show_error,
			on_cancelled=handle_cancelled,
			kind="load",
			label=os.path.basename(file_name),
		)
		if task is not None and self._workspace_load_pending:
			load_dialog.bind_task(task)
		elif task is None:
			finish_workspace_load()
		return task is not None

	@pyqtSlot()
	def modelClose(self):
		sel = self.dock["workspace"].getSelectedObjects()
		if len(sel):
			for obj in sel:
				AP._release_object_render_resources(obj)
				if obj.parent is None:
					self.workspace.m_data.remove(obj)
				else:
					obj.parent.removeChild(obj)
				self.dock["workspace"].removeItem(obj)
			# self.update()

			for v in self.allGLViewers():
				v.update()
		self.workspace.m_currentObject = None



	def removeAllModels(self):
		pass

	def removeSelectedModels(self):
		pass

	def lockAllModels(self):
		pass

	def lockSelectedModels(self):
		pass

	def unlockAllModels(self):
		pass

	def unlockSelectedModels(self):
		pass

	def selectAll(self):
		pass

	def unselectAll(self):
		pass

	def hideAllModels(self):
		pass

	def hideSelectedModels(self):
		pass

	def showAllModels(self):
		pass

	def showSelectedModels(self):
		pass

	def modelInSelection(self):
		pass

	def modelResetTransformations(self):
		pass

	@pyqtSlot()
	def actionSelectVertex(self):
		"""Obsługa Select->Area (Shift+V) - włącza tryb zaznaczania obszaru"""
		viewer = self.currentGLViewer()
		if viewer:
			viewer.enableSelectionMode()
			# Upewnij się, że akcja jest zaznaczona
			self.action_select_Vertex.setChecked(True)
			self.action_select_None.setChecked(False)
		self.updateSelectionActions()

	@pyqtSlot()
	def actionSelectFace(self):
		pass
	
	@pyqtSlot()
	def actionSelectNone(self):
		"""Obsługa Select->None - wyłącza tryb zaznaczania i czyści zaznaczenie"""
		viewer = self.currentGLViewer()
		if viewer:
			viewer.disableSelectionMode()
			# Upewnij się, że akcja jest zaznaczona
			self.action_select_None.setChecked(True)
			self.action_select_Vertex.setChecked(False)
		self.updateSelectionActions()

	def saveWorkspace(self):
		if getattr(self, "_save_operation_active", lambda: False)():
			return False
		self._workspace_save_active = True
		try:
			return MainWindow._save_workspace_impl(self)
		finally:
			self._workspace_save_active = False

	def _save_workspace_impl(self):
		roots = [obj for obj in self.workspace.m_data if obj is not None]
		if not roots:
			QMessageBox.information(self, "Save Workspace", "Workspace jest pusty.")
			return False
		file_name, _ = QFileDialog.getSaveFileName(
			self, "Save Workspace", "workspace.atmdl", "ATMDL/DPW scene (*.atmdl *.dpw)")
		if not file_name:
			return False
		if os.path.splitext(file_name)[1].lower() not in {'.atmdl', '.dpw'}:
			file_name += '.atmdl'
		from ..externalPersistence import ExternalPathProtection, _representation_paths, canonical_path
		protection = ExternalPathProtection(roots)
		document_paths = (file_name,)
		if not protection.can_write_scene_document(document_paths):
			QMessageBox.warning(self, "Save Workspace", "The scene document destination is required by another object's external representation.")
			return False
		if os.path.exists(file_name):
			if QMessageBox.question(self, "Overwrite workspace", f"Replace existing workspace?\n{file_name}", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
				return False
		use_rel = QMessageBox.question(
			self, "Save Workspace", "Use relative paths to external files?",
			QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes
		resolved = {}
		protection.reserved_writes[canonical_path(file_name)] = -1
		def resolve_shell(obj, context):
			if id(obj) in resolved:
				return _default_shell_path(obj, {
					"base_dir": os.path.dirname(os.path.abspath(file_name)),
					"use_relative_paths": use_rel,
				})
			from ..fingerprint import SavedContentState
			state = obj.saved_content_state(kind="external")
			ref = Parser.get_source_reference(obj)
			if state is SavedContentState.CLEAN and ref is not None:
				path = ref["path"] if ref["kind"] == "file" else ref["files"][0]
			else:
				if not self._save_external_interactively(
						obj, state=state, path_protection=protection):
					return None
				ref = Parser.get_source_reference(obj)
				if ref is None:
					return None
				path = ref["path"] if ref["kind"] == "file" else ref["files"][0]
			ref_paths = _representation_paths(obj)
			if not ref_paths:
				return None
			resolved[id(obj)] = path
			return _default_shell_path(obj, {
				"base_dir": os.path.dirname(os.path.abspath(file_name)),
				"use_relative_paths": use_rel,
			})
		def preflight(node):
			if WriterATMDL.requires_external_representation(node) and resolve_shell(node, {"path": file_name}) is None:
				return False
			return all(preflight(child) for child in node.children())
		if not all(preflight(root) for root in roots):
			return False
		protection.refresh_owners(roots)
		if not protection.can_write_scene_document(document_paths, reservation=-1):
			QMessageBox.warning(self, "Save Workspace", "The scene document destination became protected by an external representation.")
			return False
		ok = WriterATMDL.save(roots, file_name, use_relative_paths=use_rel,
			shell_path_resolver=resolve_shell)
		if ok:
			self.statusBar.showMessage(f"Workspace saved: {file_name}", 5000)
		else:
			warnings = Parser.consume_save_warnings(roots)
			message = "Failed to save workspace."
			if warnings:
				message += "\n\n" + "\n\n".join(warnings)
			QMessageBox.warning(self, "Save Workspace", message)
		return ok

	def _external_objects_needing_save(self):
		from ..fingerprint import SavedContentState, saved_content_diagnostic
		objects = []
		diagnostics = {}
		def visit(node):
			if WriterATMDL.requires_external_representation(node):
				from ..baseObject import BaseObject
				state_method = getattr(node, "saved_content_state", None)
				if getattr(state_method, "__func__", None) is BaseObject.saved_content_state:
					state, reason = saved_content_diagnostic(node, kind="external")
				else:
					state = state_method(kind="external") if callable(state_method) else SavedContentState.UNKNOWN
					reason = (None if state is SavedContentState.CLEAN
						else "Object-specific saved-content state reports this representation as pending.")
				if state is not SavedContentState.CLEAN:
					objects.append(node)
					diagnostics[id(node)] = (state, reason)
			for child in node.children():
				visit(child)
		for root in self.workspace.m_data:
			if root is not None:
				visit(root)
		self._external_save_diagnostics = diagnostics
		return objects

	def _external_save_confirmation_rows(self, pending):
		"""Build dialog rows using the already evaluated state when available."""
		from ..fingerprint import saved_content_diagnostic
		from ..parser import Parser
		cached = getattr(self, "_external_save_diagnostics", {})
		paths = {}
		def visit(node, parent_path):
			label = str(getattr(node, "label", "") or type(node).__name__)
			part = f"{label} [{type(node).__name__}]"
			current = f"{parent_path} / {part}" if parent_path else part
			paths[id(node)] = current
			for child in node.children():
				visit(child, current)
		for root in getattr(getattr(self, "workspace", None), "m_data", ()):
			if root is not None:
				visit(root, "")
		rows = []
		for obj in pending:
			state, reason = cached.get(id(obj), (None, None))
			if state is None:
				state, reason = saved_content_diagnostic(obj, kind="external")
			reference = Parser.get_source_reference(obj)
			if reference and reference.get("kind") == "file":
				source = reference.get("path", "")
			elif reference and reference.get("kind") == "dicom_series":
				files = tuple(reference.get("files", ()))
				if len(files) <= 2:
					source = "\n".join(files)
				elif files:
					source = (f"DICOM series ({len(files)} files)\n"
						f"First: {files[0]}\nLast: {files[-1]}")
				else:
					source = ""
			else:
				source = ""
			hierarchy = paths.get(id(obj),
				f"{getattr(obj, 'label', type(obj).__name__)} [{type(obj).__name__}]")
			rows.append((obj, state, reason, hierarchy, source))
		# Sibling objects may have identical labels and therefore identical
		# hierarchy text. Add the existing in-process object identity only for
		# collisions so each pending row can be traced to its object.
		counts = {}
		for _obj, _state, _reason, hierarchy, _source in rows:
			counts[hierarchy] = counts.get(hierarchy, 0) + 1
		rows = [
			(obj, state, reason,
			 f"{hierarchy} (object {id(obj):#x})" if counts[hierarchy] > 1 else hierarchy,
			 source)
			for obj, state, reason, hierarchy, source in rows
		]
		return rows

	def _confirm_save_options(self, obj, parser_cls):
		"""Ask for format-specific lossy-export approval shared by save workflows."""
		options = {}
		if parser_cls is not None and parser_cls.__name__ == "ParserSTL":
			def contains_polygon_mesh(node):
				return (isinstance(node, Mesh) and node.hasPolygonTopology()) or any(
					contains_polygon_mesh(child) for child in node.children())
			if contains_polygon_mesh(obj):
				choice = QMessageBox.question(
					self, "Export STL triangles",
					"STL stores triangles only. Export the derived triangles from polygon meshes? The source mesh will remain unchanged.",
					QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
				if choice != QMessageBox.Yes:
					return None
				options["allow_polygon_meshes"] = True
		return options

	def _save_external_interactively(self, obj, state=None, forbidden_paths=None, protected_paths=None, path_protection=None):
		try:
			return MainWindow._save_external_interactively_impl(
				self, obj, state=state, forbidden_paths=forbidden_paths,
				protected_paths=protected_paths, path_protection=path_protection)
		except Exception as exc:
			QMessageBox.warning(self, "Save External Data", f"The external representation was not saved: {exc}")
			return False

	def _save_external_interactively_impl(self, obj, state=None, forbidden_paths=None, protected_paths=None, path_protection=None):
		from ..fingerprint import SavedContentState
		state = state or obj.saved_content_state(kind="external")
		if state is SavedContentState.UNKNOWN:
			choice = QMessageBox.question(
				self, "Unverified external data",
				"The existing representation cannot be verified. Save a new copy?",
				QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes)
			if choice == QMessageBox.Cancel:
				return False
		parsers = [parser for parser in Parser.getSaveParsers(obj)
			if parser.__name__ != "ParserATMDL"]
		if not parsers:
			QMessageBox.warning(self, "Save external data", "No supported external save format is available for this object.")
			return False
		filters = ";;".join(
			f"{parser.descr} ({' '.join('*' + ext for ext in parser.save_exts)})"
			for parser in parsers)
		default_ext = parsers[0].save_exts[0]
		stem = re.sub(r'[<>:\\\\\|?*\"]', "_", getattr(obj, "label", "data") or "data")
		if state is SavedContentState.MODIFIED:
			stem += "-modified"
		from ..externalPersistence import ExternalPathProtection, parser_output_paths, same_output_paths
		path_protection = path_protection or ExternalPathProtection(getattr(getattr(self, "workspace", None), "m_data", ()))
		while True:
			file_name, selected_filter = QFileDialog.getSaveFileName(
				self, "Save External Data", stem + default_ext, filters)
			if not file_name:
				return False
			if not os.path.splitext(file_name)[1]:
				match = re.search(r"\*(\.[A-Za-z0-9]+)", selected_filter or filters)
				file_name += match.group(1) if match else default_ext
			parser_cls = Parser.get_save_parser_class(obj, file_name)
			output_paths = parser_output_paths(parser_cls, obj, file_name)
			if output_paths is None:
				QMessageBox.warning(self, "Save external data", "The writer's complete output paths cannot be protected safely.")
				return False
			if not path_protection.can_write(obj, output_paths):
				QMessageBox.warning(self, "Shared external file", "Choose a destination that is not referenced or reserved by another scene object.")
				continue
			save_options = MainWindow._confirm_save_options(self, obj, parser_cls)
			if save_options is None:
				return False
			existing = [path for path in output_paths if os.path.exists(path)]
			if existing and QMessageBox.question(
					self, "Overwrite file", "Replace existing output file(s)?\n" + "\n".join(existing),
					QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
				continue
			current_outputs = parser_output_paths(parser_cls, obj, file_name)
			path_protection.refresh_owners(getattr(
				getattr(self, "workspace", None), "m_data", ()))
			if (not same_output_paths(output_paths, current_outputs)
					or not path_protection.can_write(obj, current_outputs)):
				QMessageBox.warning(self, "Save external data", "The output destinations changed or became protected after confirmation. Choose the destination again.")
				continue
			if not path_protection.reserve_write(obj, output_paths):
				continue
			break
		from ..externalPersistence import save_external_object
		ok, verified = save_external_object(obj, file_name, **save_options)
		if not ok:
			warnings = Parser.consume_save_warnings(obj)
			message = "The external data could not be saved."
			if warnings:
				message += "\n\n" + "\n\n".join(warnings)
			QMessageBox.warning(self, "Save External Data", message)
			return False
		save_warnings = Parser.consume_save_warnings(obj)
		if save_warnings:
			QMessageBox.warning(
				self, "Save warning", "\n\n".join(save_warnings))
		if not verified:
			QMessageBox.warning(self, "Export not accepted", "The object changed during saving, its content could not be fingerprinted, or the writer reported a potentially lossy representation. Save again before using this representation.")
			return False
		return True

	@pyqtSlot()
	def fileSave(self):
		if getattr(self, "_save_operation_active", lambda: False)():
			return
		self._save_ui_active = True
		try:
			return MainWindow._file_save_impl(self)
		finally:
			self._save_ui_active = False

	def _file_save_impl(self):
		selected = self.dock["workspace"].getSelectedObjects()
		obj = selected[0] if len(selected) == 1 else self.workspace.m_currentObject
		if obj is None:
			QMessageBox.warning(self, "Save as...", "No object is selected.")
			return
		parsers = Parser.getSaveParsers(obj)
		if not parsers:
			QMessageBox.warning(self, "Save as...", f"No save formats are available for {type(obj).__name__}.")
			return
		filters = Parser.getSaveExts(obj)
		default_ext = parsers[0].save_exts[0]
		name = getattr(obj, "label", "export") or "export"
		if not os.path.splitext(name)[1]:
			name += default_ext
		path, selected_filter = QFileDialog.getSaveFileName(self, "Save File", name, filters)
		if not path:
			return
		if not os.path.splitext(path)[1]:
			match = re.search(r"\*(\.[A-Za-z0-9]+)", selected_filter or filters)
			path += match.group(1) if match else default_ext
		from ..externalPersistence import ExternalPathProtection, parser_output_paths, same_output_paths, canonical_path
		path_protection = ExternalPathProtection(getattr(self.workspace, "m_data", ()))
		parser_cls = Parser.get_save_parser_class(obj, path)
		if parser_cls is None:
			QMessageBox.warning(self, "Save as...", "No writer matches the selected format.")
			return
		output_paths = parser_output_paths(parser_cls, obj, path)
		scene_document = bool(getattr(parser_cls, "is_scene_document_parser", False))
		if output_paths is None or (scene_document
				and not path_protection.can_write_scene_document(output_paths, obj=obj)) or (
				not scene_document and not path_protection.can_write(obj, output_paths)):
			QMessageBox.warning(self, "Shared external file", "The complete output conflicts with another object or cannot be protected safely.")
			return
		existing_outputs = [target for target in output_paths if os.path.exists(target)]
		if existing_outputs and QMessageBox.question(
				self, "Overwrite file", "Replace existing output file(s)?\n" + "\n".join(existing_outputs),
				QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
			return
		if not scene_document and not path_protection.reserve_write(obj, output_paths):
			return
		save_options = MainWindow._confirm_save_options(self, obj, parser_cls)
		if save_options is None:
			return
		current_outputs = parser_output_paths(parser_cls, obj, path)
		path_protection.refresh_owners(getattr(self.workspace, "m_data", ()))
		if (not same_output_paths(output_paths, current_outputs)
				or (scene_document and not path_protection.can_write_scene_document(
					current_outputs, obj=obj, reservation=id(obj)))
				or (not scene_document and not path_protection.can_write(obj, current_outputs))):
			QMessageBox.warning(self, "Save as...", "The output destinations changed or became protected after confirmation.")
			return
		path_protection.reserved_writes[canonical_path(path)] = id(obj)
		runner = ParserSaveTaskRunner(obj, path, parent=self.taskManager)
		runner.approved_output_paths = tuple(output_paths)
		runner.save_kwargs.update(save_options)
		def handle_success(result):
			path, verified = result
			self.statusBar.showMessage(f"Saved: {path}", 5000)
			warnings = Parser.consume_save_warnings(obj)
			if verified is False:
				warnings.append("The save completed, but a stable supported content fingerprint was unavailable; the external state remains unverified.")
			if warnings:
				QMessageBox.warning(self, "Save warning", "\n\n".join(warnings))
		def handle_error(_error):
			warnings = Parser.consume_save_warnings(obj)
			message = "The object could not be saved in the selected format."
			if _error:
				message += f"\n\n{_error}"
			if warnings:
				message += "\n\n" + "\n\n".join(warnings)
			QMessageBox.warning(self, "Save as...", message)
		self.taskManager.start_runner(runner, on_success=handle_success,
			on_error=handle_error, kind="save", label=os.path.basename(path))

	def pmEcol(self):
		pass

	def pmVsplit(self):
		pass

	@pyqtSlot()
	def helpAbout(self):
		dialog = QDialog(self)
		AP.loadUi('aboutDialog.ui', dialog)
		dialog.label_2.setText(dialog.label_2.text().replace('{version}', __version__))
		dialog.exec()

	def resetAllTransformations(self):
		pass

	def resetSelectedTransformations(self):
		pass
