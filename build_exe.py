#!/usr/bin/env python3
"""
Build script for Wiki_24K_FX_AI executable.

Creates standalone Windows executable via PyInstaller.
Supports --onedir, --portable, --installer, --clean, --all options.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DIST_DIR = PROJECT_ROOT / "dist"
BUILD_DIR = PROJECT_ROOT / "build"
SPEC_FILE = PROJECT_ROOT / "Wiki_24K_FX_AI.spec"

# Hidden imports for PyInstaller
HIDDEN_IMPORTS = [
    # Core
    "streamlit",
    "streamlit.runtime",
    "streamlit.runtime.scriptrunner",
    "streamlit.runtime.state",
    "streamlit.runtime.media_file_storage",
    "streamlit.elements",
    "streamlit.components",
    "streamlit.web",
    "streamlit.web.server",
    "streamlit.web.bootstrap",
    # FastAPI/Uvicorn
    "fastapi",
    "fastapi.applications",
    "fastapi.routing",
    "fastapi.middleware",
    "uvicorn",
    "uvicorn.main",
    "uvicorn.config",
    "uvicorn.server",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.websockets",
    "uvicorn.lifespan",
    "uvicorn.logging",
    # AI Providers
    "google.genai",
    "google.genai.types",
    "google.genai.client",
    "google.auth",
    "google.auth.transport",
    "google.auth.transport.requests",
    "google.oauth2",
    "openai",
    "openai._client",
    "openai.resources",
    "openai.resources.chat",
    "openai.resources.chat.completions",
    "httpx",
    "httpx._client",
    "httpx._transports",
    "tenacity",
    # Data
    "pandas",
    "pandas.core",
    "pandas.io",
    "numpy",
    "numpy.core",
    "plotly",
    "plotly.graph_objs",
    "plotly.express",
    # Config & Utils
    "pydantic",
    "pydantic.main",
    "pydantic.fields",
    "pydantic.validators",
    "pydantic_settings",
    "python_dotenv",
    "dotenv",
    "loguru",
    "PIL",
    "PIL.Image",
    "PIL.ImageFile",
    "requests",
    "orjson",
    "asyncio_throttle",
    # Email/MIME (for hidden imports)
    "email.mime",
    "email.mime.text",
    "email.mime.multipart",
    "email.mime.base",
    "email.mime.application",
    "email.encoders",
    "email.utils",
    # Standard library modules that PyInstaller might miss
    "json",
    "csv",
    "uuid",
    "datetime",
    "pathlib",
    "tempfile",
    "io",
    "base64",
    "hashlib",
    "hmac",
    "secrets",
    "threading",
    "signal",
    "atexit",
    "subprocess",
    "importlib",
    "importlib.metadata",
    "importlib.resources",
    "pkgutil",
    "dataclasses",
    "enum",
    "typing",
    "collections",
    "itertools",
    "functools",
    "contextlib",
    "warnings",
    "traceback",
    "inspect",
    "textwrap",
    "string",
    "re",
    "time",
    "math",
    "statistics",
    "decimal",
    "fractions",
    "random",
    "bisect",
    "heapq",
    "copy",
    "pprint",
]

# Excludes to reduce size
EXCLUDES = [
    "tkinter",
    "matplotlib",
    "scipy",
    "notebook",
    "jupyter",
    "IPython",
    "pytest",
    "setuptools",
    "wheel",
    "pip",
    "sphinx",
    "docutils",
    "pygments",
    "jedi",
    "parso",
    "test",
    "unittest",
    "doctest",
    "pdb",
    "profile",
    "cProfile",
    "pstats",
]


def build_spec(onedir: bool = False) -> str:
    """Generate PyInstaller spec file content."""
    spec_content = f'''# -*- mode: python ; coding: utf-8 -*-

block_cipher = None

a = Analysis(
    ['{PROJECT_ROOT / "main.py"}'],
    pathex=['{PROJECT_ROOT}'],
    binaries=[],
    datas=[
        ('{PROJECT_ROOT / "app_ui.py"}', '.'),
        ('{PROJECT_ROOT / "vision_analyzer.py"}', '.'),
        ('{PROJECT_ROOT / "fast_api_server.py"}', '.'),
        ('{PROJECT_ROOT / "symbol_normalizer.py"}', '.'),
        ('{PROJECT_ROOT / ".env.example"}', '.'),
        ('{PROJECT_ROOT / "requirements.txt"}', '.'),
        ('{PROJECT_ROOT / "README.md"}', '.'),
    ],
    hiddenimports={HIDDEN_IMPORTS},
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={EXCLUDES},
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='Wiki_24K_FX_AI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
'''
    return spec_content


def run_pyinstaller(clean: bool = False, onedir: bool = False):
    """Run PyInstaller build."""
    # Clean previous builds
    if clean:
        for d in [DIST_DIR, BUILD_DIR, SPEC_FILE]:
            if d.exists():
                if d.is_dir():
                    shutil.rmtree(d)
                else:
                    d.unlink()
        print("Cleaned previous builds")

    # Write spec file
    spec_content = build_spec(onedir=onedir)
    SPEC_FILE.write_text(spec_content)
    print(f"Written spec: {SPEC_FILE}")

    # Run PyInstaller
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--clean",
        "--noconfirm",
        str(SPEC_FILE),
    ]

    if onedir:
        cmd.insert(-1, "--onedir")
    else:
        cmd.insert(-1, "--onefile")

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Build failed:\n{result.stdout}\n{result.stderr}")
        return False

    print("Build successful!")
    return True


def create_portable_package():
    """Create portable zip package with run scripts."""
    exe_path = DIST_DIR / "Wiki_24K_FX_AI.exe"
    if not exe_path.exists():
        print(f"Executable not found: {exe_path}")
        return False

    portable_dir = DIST_DIR / "Wiki_24K_FX_AI_Portable"
    if portable_dir.exists():
        shutil.rmtree(portable_dir)
    portable_dir.mkdir(parents=True)

    # Copy executable
    shutil.copy2(exe_path, portable_dir / "Wiki_24K_FX_AI.exe")

    # Copy .env.example
    shutil.copy2(PROJECT_ROOT / ".env.example", portable_dir / ".env.example")

    # Create run.bat
    run_bat = portable_dir / "run.bat"
    run_bat.write_text("""@echo off
echo Starting Wiki_24K_FX_AI...
echo.
echo Make sure to copy .env.example to .env and add your API keys
echo.
Wiki_24K_FX_AI.exe
pause
""")

    # Create run.sh
    run_sh = portable_dir / "run.sh"
    run_sh.write_text("""#!/bin/bash
echo "Starting Wiki_24K_FX_AI..."
echo
echo "Make sure to copy .env.example to .env and add your API keys"
echo
./Wiki_24K_FX_AI
""")
    run_sh.chmod(0o755)

    # Create README.txt
    readme = portable_dir / "README.txt"
    readme.write_text("""Wiki_24K_FX_AI Portable Package
================================

QUICK START:
1. Copy .env.example to .env
2. Edit .env with your API keys (at least one provider):
   - GOOGLE_API_KEY_1 (from https://aistudio.google.com/apikey)
   - OPENAI_API_KEY (from https://platform.openai.com/api-keys)
   - OPENROUTER_API_KEY (from https://openrouter.ai/keys)
3. Run Wiki_24K_FX_AI.exe (Windows) or ./Wiki_24K_FX_AI (Linux/macOS)

ACCESS:
- Streamlit UI: http://localhost:8501
- FastAPI Docs: http://localhost:8000/docs

REQUIREMENTS:
- Windows 10/11, Linux, or macOS
- No Python installation needed

FILES:
- Wiki_24K_FX_AI.exe  - Main executable
- .env.example        - Configuration template
- run.bat             - Windows launcher
- run.sh              - Linux/macOS launcher
- README.txt          - This file

SUPPORT:
- GitHub: https://github.com/wiki-24k-fx-ai
- Issues: https://github.com/wiki-24k-fx-ai/issues
""")

    # Create zip
    zip_path = DIST_DIR / "Wiki_24K_FX_AI_Portable.zip"
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", portable_dir)
    print(f"Portable package created: {zip_path}")
    return True


def create_installer_scripts():
    """Create OS-specific installer scripts."""
    # Windows installer (PowerShell)
    ps1 = PROJECT_ROOT / "install.ps1"
    ps1.write_text("""# Wiki_24K_FX_AI Windows Installer
# Run as Administrator: PowerShell -ExecutionPolicy Bypass -File install.ps1

$installDir = "$env:ProgramFiles\\Wiki_24K_FX_AI"
$startMenuDir = "$env:APPDATA\\Microsoft\\Windows\\Start Menu\\Programs\\Wiki_24K_FX_AI"

Write-Host "Installing Wiki_24K_FX_AI to $installDir..."

# Create directories
New-Item -ItemType Directory -Force -Path $installDir | Out-Null
New-Item -ItemType Directory -Force -Path $startMenuDir | Out-Null

# Copy files (assumes running from dist folder)
Copy-Item "Wiki_24K_FX_AI.exe" -Destination $installDir -Force
Copy-Item ".env.example" -Destination $installDir -Force

# Create shortcut
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut("$startMenuDir\\Wiki_24K_FX_AI.lnk")
$shortcut.TargetPath = "$installDir\\Wiki_24K_FX_AI.exe"
$shortcut.WorkingDirectory = $installDir
$shortcut.Save()

# Add to PATH (optional)
# [Environment]::SetEnvironmentVariable("PATH", $env:PATH + ";$installDir", "Machine")

Write-Host "Installation complete!"
Write-Host "Run from Start Menu or: $installDir\\Wiki_24K_FX_AI.exe"
""")

    # Linux/macOS installer (bash)
    sh = PROJECT_ROOT / "install.sh"
    sh.write_text("""#!/bin/bash
# Wiki_24K_FX_AI Linux/macOS Installer
# Run: sudo ./install.sh

INSTALL_DIR="/opt/wiki-24k-fx-ai"
BIN_DIR="/usr/local/bin"

echo "Installing Wiki_24K_FX_AI to $INSTALL_DIR..."

# Create directories
mkdir -p "$INSTALL_DIR"
mkdir -p "$BIN_DIR"

# Copy files (assumes running from dist folder)
cp Wiki_24K_FX_AI "$INSTALL_DIR/"
cp .env.example "$INSTALL_DIR/"

# Create symlink
ln -sf "$INSTALL_DIR/Wiki_24K_FX_AI" "$BIN_DIR/wiki-24k-fx-ai"

# Create desktop entry (Linux)
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    DESKTOP_DIR="/usr/share/applications"
    mkdir -p "$DESKTOP_DIR"
    cat > "$DESKTOP_DIR/wiki-24k-fx-ai.desktop" << EOF
[Desktop Entry]
Name=Wiki_24K_FX_AI
Comment=Multi-provider AI Chart Analysis
Exec=$INSTALL_DIR/Wiki_24K_FX_AI
Icon=applications-science
Terminal=false
Type=Application
Categories=Office;Finance;
EOF
fi

echo "Installation complete!"
echo "Run: wiki-24k-fx-ai"
""")
    sh.chmod(0o755)

    print(f"Installer scripts created: {ps1}, {sh}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Build Wiki_24K_FX_AI executable")
    parser.add_argument("--clean", action="store_true", help="Clean previous builds")
    parser.add_argument("--onedir", action="store_true", help="Build as directory (faster startup)")
    parser.add_argument("--portable", action="store_true", help="Create portable zip package")
    parser.add_argument("--installer", action="store_true", help="Create installer scripts")
    parser.add_argument("--all", action="store_true", help="Build everything (onefile + portable + installer)")

    args = parser.parse_args()

    if args.all:
        args.clean = True
        args.onedir = False
        args.portable = True
        args.installer = True

    if not any([args.clean, args.onedir, args.portable, args.installer, args.all]):
        # Default: build onefile
        args.clean = True

    # Check PyInstaller
    try:
        import PyInstaller
    except ImportError:
        print("PyInstaller not installed. Run: pip install pyinstaller")
        return 1

    # Build
    if args.clean or args.onedir or args.all:
        if not run_pyinstaller(clean=args.clean, onedir=args.onedir):
            return 1

    # Portable package
    if args.portable or args.all:
        if not create_portable_package():
            return 1

    # Installer scripts
    if args.installer or args.all:
        if not create_installer_scripts():
            return 1

    print("\n✅ Build completed successfully!")
    print(f"Output: {DIST_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())