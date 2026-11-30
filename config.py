import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
TEMP_DIR = BASE_DIR / "temp"
BANNERS_DIR = BASE_DIR / "banners"
for d in [INPUT_DIR, OUTPUT_DIR, TEMP_DIR, BANNERS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "").strip()
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium").strip()
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto").strip()
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()


def refresh_env():
    global DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, DEEPSEEK_API_KEY, WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE_TYPE
    load_dotenv(BASE_DIR / ".env", override=True)
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "").strip()
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "").strip()
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
    WHISPER_MODEL = os.getenv("WHISPER_MODEL", "medium").strip()
    WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto").strip()
    WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip()


def get_llm_providers() -> list[dict]:
    """Return configured LLM providers in priority order.
    Supports legacy DEEPSEEK_* and numbered LLM_1_*, LLM_2_* ... LLM_5_* vars.
    """
    refresh_env()
    providers = []

    # Numbered providers first (explicit priority)
    for i in range(1, 6):
        base = os.getenv(f"LLM_{i}_BASE_URL", "").strip()
        model = os.getenv(f"LLM_{i}_MODEL", "").strip()
        key = os.getenv(f"LLM_{i}_API_KEY", "").strip()
        name = os.getenv(f"LLM_{i}_NAME", "").strip() or f"LLM_{i}"
        if base and model and key:
            providers.append({"name": name, "base_url": base, "model": model, "api_key": key})

    # Legacy fallback
    if DEEPSEEK_BASE_URL and DEEPSEEK_MODEL and DEEPSEEK_API_KEY:
        legacy = {"name": "DEEPSEEK", "base_url": DEEPSEEK_BASE_URL, "model": DEEPSEEK_MODEL, "api_key": DEEPSEEK_API_KEY}
        # avoid duplicate if same endpoint/model/key already present
        if not any(p["base_url"] == legacy["base_url"] and p["model"] == legacy["model"] and p["api_key"] == legacy["api_key"] for p in providers):
            providers.append(legacy)

    return providers


def find_ffmpeg() -> str:
    env_path = os.getenv("FFMPEG_PATH", "").strip()
    if env_path and Path(env_path).exists():
        return env_path
    # Common WinGet location
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    winget = local / "Microsoft" / "WinGet" / "Packages"
    if winget.exists():
        for p in winget.rglob("ffmpeg.exe"):
            if "bin" in str(p).lower():
                return str(p)
    # PATH fallback
    from shutil import which
    w = which("ffmpeg")
    return w or "ffmpeg"


def find_ffprobe() -> str:
    ffmpeg = Path(find_ffmpeg())
    cand = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if cand.exists():
        return str(cand)
    from shutil import which
    w = which("ffprobe")
    return w or "ffprobe"


FFMPEG = find_ffmpeg()
FFPROBE = find_ffprobe()
