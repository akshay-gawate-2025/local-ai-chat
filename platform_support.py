"""Operating-system helpers kept apart from the Tkinter UI.

Windows keeps its original code paths in ``local_chat_app.py``. This module
holds the macOS equivalents (``afplay``, ``say``, ``open``, CoreText) and the
per-platform paths and labels the UI needs.
"""

import ctypes
import ctypes.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"

APP_DIR_NAME = "LocalAIChat"

if IS_MACOS:
    DEFAULT_OFFLINE_VOICE_LABEL = "macOS default (offline)"
    OLLAMA_DOWNLOAD_URL = "https://ollama.com/download/mac"
else:
    DEFAULT_OFFLINE_VOICE_LABEL = "Windows default (offline)"
    OLLAMA_DOWNLOAD_URL = "https://ollama.com/download/windows"

_SAY_VOICE_LINE = re.compile(
    r"^(?P<name>.+?)\s+(?P<lang>[A-Za-z]{2,3}[_-][A-Za-z0-9]+)\s+#"
)


def app_data_dir() -> Path:
    """Return the per-user folder for chat history."""
    if IS_MACOS:
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    return base / APP_DIR_NAME


def log_dir() -> Path:
    """Return the per-user folder for log files."""
    if IS_MACOS:
        return Path.home() / "Library" / "Logs" / APP_DIR_NAME
    return app_data_dir() / "logs"


def default_workspace() -> Path:
    """Folder the agent works in until the user picks another one."""
    return Path.home() / "LocalAIChatWorkspace"


def find_ollama_executable() -> str | None:
    """Locate the Ollama CLI on PATH or in its usual install locations."""
    executable = shutil.which("ollama")
    if executable:
        return executable
    if IS_MACOS:
        candidates = [
            Path("/opt/homebrew/bin/ollama"),
            Path("/usr/local/bin/ollama"),
            Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        ]
    else:
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
            / "Programs"
            / "Ollama"
            / "ollama.exe",
            Path(os.environ.get("ProgramFiles", "C:\\Program Files"))
            / "Ollama"
            / "ollama.exe",
        ]
    return next((str(path) for path in candidates if path.is_file()), None)


def register_font_macos(path) -> bool:
    """Make a bundled font available to this process through CoreText."""
    core_foundation = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    core_text = ctypes.CDLL(ctypes.util.find_library("CoreText"))
    core_foundation.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
    core_foundation.CFURLCreateFromFileSystemRepresentation.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_bool,
    ]
    core_foundation.CFRelease.argtypes = [ctypes.c_void_p]
    core_text.CTFontManagerRegisterFontsForURL.restype = ctypes.c_bool
    core_text.CTFontManagerRegisterFontsForURL.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    encoded = os.fsencode(os.path.abspath(path))
    url = core_foundation.CFURLCreateFromFileSystemRepresentation(
        None, encoded, len(encoded), False
    )
    try:
        # Scope 1 is kCTFontManagerScopeProcess: undone when the app exits.
        return bool(core_text.CTFontManagerRegisterFontsForURL(url, 1, None))
    finally:
        core_foundation.CFRelease(url)


def play_sound_file(path) -> None:
    """Start a short sound without waiting for it to finish."""
    subprocess.Popen(
        ["afplay", str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def play_audio_file_macos(path, cancel_event, on_process=None) -> None:
    """Play an audio file with ``afplay`` until it ends or is cancelled."""
    process = subprocess.Popen(
        ["afplay", str(path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if on_process is not None:
        on_process(process)
    while process.poll() is None:
        if cancel_event.is_set():
            process.terminate()
            break
        cancel_event.wait(0.05)
    stderr = process.stderr.read()
    process.wait()
    if process.returncode and not cancel_event.is_set():
        raise OSError(stderr.strip() or "macOS could not play the generated voice audio.")


def list_macos_voices(language_prefix: str = "en") -> list[tuple[str, str]]:
    """Return ``(label, voice_name)`` pairs for installed ``say`` voices."""
    output = subprocess.run(
        ["say", "-v", "?"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=True,
    ).stdout
    voices = []
    for line in output.splitlines():
        match = _SAY_VOICE_LINE.match(line)
        if match and match.group("lang").lower().startswith(language_prefix):
            name = match.group("name").strip()
            voices.append((f"Offline · {name}", name))
    return voices


def start_macos_speech(voice_name: str) -> subprocess.Popen:
    """Start ``say`` reading UTF-8 text from stdin with an optional voice."""
    command = ["say", *(["-v", voice_name] if voice_name else []), "-f", "-"]
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def open_macos_app(app_name: str) -> tuple[bool, str]:
    """Open an installed macOS application by name."""
    result = subprocess.run(
        ["open", "-a", app_name], capture_output=True, text=True, timeout=15
    )
    return result.returncode == 0, result.stderr.strip()
