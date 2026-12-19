"""Entry point PyInstaller freezes into MasriFlow.exe."""

import multiprocessing

from masri_flow.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
