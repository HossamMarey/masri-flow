# PyInstaller spec for Masri Flow (one-folder build: dist/MasriFlow/MasriFlow.exe).
# Build with packaging/build.ps1, which also makes the icon and the installer.
# -*- mode: python ; coding: utf-8 -*-

import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).parent
BUILD = ROOT / "build"
ICON = BUILD / "masri-flow.ico"

version = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "src/masri_flow/__init__.py").read_text("utf-8")).group(1)
numeric = [int(n) for n in re.findall(r"\d+", re.match(r"[\d.]+", version).group(0))][:4]
numeric += [0] * (4 - len(numeric))

datas = [(str(ROOT / "src/masri_flow/assets"), "masri_flow/assets")]
binaries = []
hiddenimports = [
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "pystray._win32",
    "win32ctypes.core",
    *collect_submodules("keyring.backends"),
]

# Packages with data files or DLLs that plain import analysis misses
# (Silero VAD model, CTranslate2 DLLs, CustomTkinter themes, ONNX Runtime).
for package in ("faster_whisper", "ctranslate2", "customtkinter", "onnxruntime"):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h

# Optional Node sidecar for non-Gemini text enhancers (needs Node.js on the user's PC).
sidecar = ROOT / "llm-sidecar"
for name in ("server.mjs", "package.json"):
    datas.append((str(sidecar / name), "llm-sidecar"))
if (sidecar / "node_modules").is_dir():
    datas.append((str(sidecar / "node_modules"), "llm-sidecar/node_modules"))

# Windows version resource (shown in the file's Properties > Details).
BUILD.mkdir(exist_ok=True)
version_file = BUILD / "version_info.txt"
version_file.write_text(
    f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={tuple(numeric)}, prodvers={tuple(numeric)}, mask=0x3f, flags=0x0,
                    OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', 'Masri Flow contributors'),
      StringStruct('FileDescription', 'Masri Flow - Egyptian Arabic voice dictation'),
      StringStruct('FileVersion', '{version}'),
      StringStruct('InternalName', 'MasriFlow'),
      StringStruct('LegalCopyright', 'MIT License'),
      StringStruct('OriginalFilename', 'MasriFlow.exe'),
      StringStruct('ProductName', 'Masri Flow'),
      StringStruct('ProductVersion', '{version}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""",
    encoding="utf-8",
)

a = Analysis(
    [str(ROOT / "packaging/launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "IPython", "matplotlib", "torch", "tensorflow"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MasriFlow",
    console=False,
    icon=str(ICON) if ICON.is_file() else None,
    version=str(version_file),
    upx=False,
)

coll = COLLECT(exe, a.binaries, a.datas, name="MasriFlow", upx=False)
