import os
import sys
import multiprocessing

# TODO: Temporary workaround for PyQt5/Open3D DLL initialization
# conflict on Windows. Remove after resolving the conflict.
if sys.platform == "win32":
    try:
        import open3d
    except ImportError as exc:
        import warnings
        warnings.warn(f"Open3D early initialization failed: {exc}")

from PyQt5.QtCore import QSettings

from dpVision import AP, MainApplication
from dpVision.version import __version__
from dpVision.gui import MainWindow
from dpVision.parsers import *
import locale

def set_logger():
    import logging
    logging.basicConfig(
        level=logging.INFO,
        # level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            # logging.FileHandler("pyDpVision.log", mode="w", encoding="utf-8"), # logi do pliku
            logging.StreamHandler()              # logi na konsolę
        ]
    )
    #logging.getLogger("frasta").setLevel(logging.DEBUG)

if __name__ == '__main__':
    multiprocessing.freeze_support()

    set_logger()

    try:
        locale.setlocale(locale.LC_NUMERIC, 'pl_PL.UTF-8')
    except locale.Error:
        pass  # locale pl_PL.UTF-8 niedostępne (np. Linux bez locale-gen)

    MainApplication.setOrganizationName('IITiS PAN')
    MainApplication.setOrganizationDomain("iitis.pl")
    MainApplication.setApplicationName("dpVision")
    MainApplication.setApplicationVersion(__version__)

    # inicjalizacja 'zmiennych globalnych'
    AP.mainApp = MainApplication(sys.argv)
    AP.mainApp.setApplicationDisplayName("pyDpVision")
    AP.settings = QSettings()
    AP.mainWin = MainWindow()

    # ładowanie pluginów z określonego katalogu
    if hasattr(sys, '_MEIPASS'):
        _base_dir = os.path.dirname(sys.executable)
    else:
        _base_dir = os.path.dirname(os.path.abspath(__file__))
    AP.mainApp.load_plugins(os.path.join(_base_dir, "plugins"))
    #from plugins import *

    if AP.settings.value("mainwindow/maximized", False, type=bool):
        AP.mainWin.showMaximized()
    else:
        AP.mainWin.show()

    # from dp_testy import *

    sys.exit(AP.mainApp.exec_())
