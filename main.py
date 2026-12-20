import os
import sys
import multiprocessing
import locale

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
from dpVision.gui import MainWindow
from dpVision.parsers import *


def configure_numeric_locale():
    """Keep locale-sensitive native volume IO independent of the UI locale."""
    # ITK/NRRD parses decimal metadata using the process numeric locale.
    locale.setlocale(locale.LC_NUMERIC, "C")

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

    configure_numeric_locale()

    MainApplication.setOrganizationName('IITiS PAN')
    MainApplication.setOrganizationDomain("iitis.pl")
    MainApplication.setApplicationName("dpVision")

    # inicjalizacja 'zmiennych globalnych'
    AP.mainApp = MainApplication(sys.argv)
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
