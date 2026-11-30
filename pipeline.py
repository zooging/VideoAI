import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import pysubs2
from openai import OpenAI

import config


def run_cmd(cmd: list[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd[:6])}...\n{p.stderr[-2000:]}")
    return p


def get_duration(video_path: str) -> float:
    cmd = [
        config.FFPROBE, "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path,
    ]
    p = run_cmd(cmd)
    return float(p.stdout.strip())


def format_ts(seconds: float) -> str:
    seconds = max(0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _patch_av_open_compat():
    # PyAV 19+ removed metadata_errors kwarg; faster-whisper 1.2.1 still passes it.
    try:
        import av
        if getattr(av.open, "_videoai_patched", False):
            return
        _orig = av.open

        def _compat(*args, **kwargs):
            kwargs.pop("metadata_errors", None)
            return _orig(*args, **kwargs)

        _compat._videoai_patched = True
        av.open = _compat
        # also patch reference used by faster_whisper.audio if already imported
        try:
            import faster_whisper.audio as _fw_audio
            _fw_audio.av.open = _compat
        except Exception:
            pass
    except Exception:
        pass


def transcribe_video(
    video_path: str,
    language: str = "auto",
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    compute_type: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[dict]:
    _patch_av_open_compat()
    from faster_whisper import WhisperModel

    model_name = model_name or config.WHISPER_MODEL
    device = device or config.WHISPER_DEVICE
    compute_type = compute_type or config.WHISPER_COMPUTE_TYPE
    lang = None if language == "auto" else language

    duration = get_duration(video_path)
    chunk_sec = 20 * 60  # 20 min chunks to avoid huge in-memory STFT on long streams
    offsets = list(range(0, max(1, int(duration)), chunk_sec))
    if duration <= chunk_sec + 5:
        offsets = [0]

    def _load_model(dev, ct):
        if progress_cb:
            progress_cb(f"Загружаю модель Whisper: {model_name} ({dev}, {ct})...")
        return WhisperModel(model_name, device=dev, compute_type=ct)

    try:
        model = _load_model(device, compute_type)
    except Exception as e:
        if device != "cpu":
            if progress_cb:
                progress_cb(f"Не удалось загрузить модель на {device} ({e}). Переключаюсь на CPU...")
            device, compute_type = "cpu", "int8"
            model = _load_model(device, compute_type)
        else:
            raise

    all_segments = []
    detected_lang = language
    tmp_dir = Path(config.TEMP_DIR)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for i, offset in enumerate(offsets, 1):
        this_dur = min(chunk_sec, duration - offset)
        if this_dur <= 1:
            continue
        chunk_path = video_path
        temp_chunk = None
        if len(offsets) > 1:
            temp_chunk = tmp_dir / f"asr_chunk_{os.getpid()}_{i}.wav"
            if progress_cb:
                progress_cb(f"Транскрибация: часть {i}/{len(offsets)} (с {format_ts(offset)}), извлекаю аудио...")
            cmd = [
                config.FFMPEG, "-y", "-i", video_path,
                "-ss", str(offset), "-t", str(this_dur),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(temp_chunk),
            ]
            run_cmd(cmd)
            chunk_path = str(temp_chunk)
        else:
            if progress_cb:
                progress_cb("Транскрибирую аудио... Это может занять время.")

        try:
            segments_iter, info = model.transcribe(
                chunk_path,
                language=lang,
                vad_filter=True,
                word_timestamps=False,
            )
        except Exception as e:
            err = str(e).lower()
            if device != "cpu" and ("cublas" in err or "cudnn" in err or "cuda" in err or "library" in err):
                if progress_cb:
                    progress_cb(f"Ошибка CUDA ({e}). Переключаюсь на CPU и продолжаю...")
                device, compute_type = "cpu", "int8"
                model = _load_model(device, compute_type)
                segments_iter, info = model.transcribe(
                    chunk_path,
                    language=lang,
                    vad_filter=True,
                    word_timestamps=False,
                )
            else:
                raise
        detected_lang = getattr(info, "language", detected_lang)
        if lang is None and detected_lang:
            lang = detected_lang

        for seg in segments_iter:
            all_segments.append({
                "start": float(seg.start) + offset,
                "end": float(seg.end) + offset,
                "text": seg.text.strip(),
            })
            if progress_cb and len(all_segments) % 50 == 0:
                progress_cb(f"Транскрибировано сегментов: {len(all_segments)}...")

        if temp_chunk and temp_chunk.exists():
            try:
                temp_chunk.unlink()
            except Exception:
                pass

    if progress_cb:
        progress_cb(f"Транскрибация готова. Сегментов: {len(all_segments)}. Язык: {detected_lang}")
    return all_segments


def transcript_to_text(segments: list[dict]) -> str:
    lines = []
    for s in segments:
        lines.append(f"[{format_ts(s['start'])} - {format_ts(s['end'])}] {s['text']}")
    return "\n".join(lines)


def chunk_segments(segments: list[dict], max_chars: int = 6000) -> list[list[dict]]:
    chunks, cur, cur_len = [], [], 0
    for s in segments:
        line = f"[{format_ts(s['start'])} - {format_ts(s['end'])}] {s['text']}\n"
        if cur and cur_len + len(line) > max_chars:
            chunks.append(cur)
            cur, cur_len = [], 0
        cur.append(s)
        cur_len += len(line)
    if cur:
        chunks.append(cur)
    return chunks


def _extract_json(text: str):
    text = text.strip()
    # try direct json
    try:
        return json.loads(text)
    except Exception:
        pass
    # try code block
    m = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    # try first array/object
    for pat in [r"\[.*\]", r"\{.*\}"]:
        m = re.search(pat, text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                continue
    raise ValueError(f"РќРµ СѓРґР°Р»РѕСЃСЊ СЂР°СЃРїР°СЂСЃРёС‚СЊ JSON РёР· РѕС‚РІРµС‚Р° РјРѕРґРµР»Рё:\n{text[:1000]}")


def select_highlights(
    segments: list[dict],
    language: str,
    num_clips: int = 5,
    min_sec: int = 20,
    max_sec: int = 60,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> list[dict]:
    providers = config.get_llm_providers()
    if not providers:
        raise RuntimeError(
            "Не настроен ни один LLM-провайдер. Заполни DEEPSEEK_* или LLM_1_* переменные в C:\\VideoAI\\.env"
        )

    def _is_failover_error(err: Exception) -> bool:
        msg = str(err).lower()
        status = getattr(err, "status_code", None) or getattr(err, "status", None)
        if status in {402, 403, 429, 408, 500, 502, 503, 504, 529}:
            return True
        # Network/connection/timeout errors - fail over to next provider
        err_name = type(err).__name__.lower()
        if "connection" in err_name or "timeout" in err_name:
            return True
        markers = [
            "out of credits", "insufficient", "quota", "rate limit", "too many requests",
            "billing", "credit", "not available for this api key", "model name is invalid",
            "model_not_found", "does not exist",
            "connection error", "connect error", "connection refused", "timed out", "timeout",
            "name or service not known", "getaddrinfo failed", "nodename nor servname",
            "10061", "actively refused",
        ]
        return any(x in msg for x in markers)

    provider_idx = 0
    def _make_client(idx):
        p = providers[idx]
        if progress_cb:
            progress_cb(f"LLM: {p['name']} / {p['model']}")
        return p, OpenAI(base_url=p["base_url"], api_key=p["api_key"])

    current_provider, client = _make_client(provider_idx)
    chunks = chunk_segments(segments)
    candidates = []

    lang_name = "русском" if language == "ru" else "английском" if language == "en" else "исходном"
    queue = list(chunks)
    qi = 0
    while qi < len(queue):
        i, chunk = qi + 1, queue[qi]
        qi += 1
        if progress_cb:
            progress_cb(f"Анализирую транскрипт через LLM: часть {i}/{len(queue)}...")
        text = transcript_to_text(chunk)
        prompt = f"""Ты редактор коротких вертикальных клипов. Проанализируй фрагмент транскрипта стрима на {lang_name} языке.

Найди самые интересные моменты, которые могут удержать внимание в Shorts/Reels/TikTok.
Интересное: сильные эмоции, юмор, неожиданный поворот, полезный совет, спорное мнение, яркая история, кульминация.

Верни ТОЛЬКО валидный JSON-массив без пояснений. Каждый объект:
{{
  "start": "HH:MM:SS.mmm",
  "end": "HH:MM:SS.mmm",
  "title": "короткий заголовок",
  "hook": "первая фраза/хук",
  "reason": "почему момент интересный"
}}

Правила:
- Длина момента от {min_sec} до {max_sec} секунд.
- Таймкоды только внутри данного фрагмента.
- Не выдумывай то, чего нет в транскрипте.
- Выбери не больше 3 лучших моментов из этого фрагмента.
- Заголовок и хук на {lang_name} языке.

Транскрипт:
{text}
"""
        content = None
        last_err = None
        attempts = 0
        while attempts < len(providers):
            attempts += 1
            try:
                resp = client.chat.completions.create(
                    model=current_provider["model"],
                    messages=[
                        {"role": "system", "content": "Ты возвращаешь только валидный JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.4,
                )
                content = resp.choices[0].message.content or "[]"
                break
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                is_ctx_err = (
                    ("context size" in msg or "too many tokens" in msg)
                    or ("exceeds" in msg and "token" in msg)
                )
                if is_ctx_err and len(chunk) > 1:
                    mid = max(1, len(chunk) // 2)
                    if progress_cb:
                        progress_cb(f"Чанк слишком большой для контекста модели, делю пополам ({len(chunk)} сегм. -> {mid}+{len(chunk)-mid})...")
                    queue[qi - 1:qi] = [chunk[:mid], chunk[mid:]]
                    qi -= 1
                    content = None
                    last_err = None
                    break
                if _is_failover_error(e) and provider_idx + 1 < len(providers):
                    if progress_cb:
                        progress_cb(f"Провайдер {current_provider['name']} недоступен/лимит ({e}). Переключаюсь на следующий...")
                    provider_idx += 1
                    current_provider, client = _make_client(provider_idx)
                    continue
                raise
        if content is None:
            if last_err is None:
                continue  # chunk was split due to context size, retry smaller
            raise RuntimeError(f"Не удалось получить ответ от LLM: {last_err}")

        try:
            data = _extract_json(content)
            if isinstance(data, dict) and "clips" in data:
                data = data["clips"]
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    start = _parse_ts(item.get("start"))
                    end = _parse_ts(item.get("end"))
                    if start is None or end is None or end <= start:
                        continue
                    dur = end - start
                    if dur < min_sec * 0.7 or dur > max_sec * 1.5:
                        end = start + min(max(dur, min_sec), max_sec)
                    candidates.append({
                        "start": start,
                        "end": end,
                        "title": str(item.get("title", "Клип")).strip()[:120],
                        "hook": str(item.get("hook", "")).strip()[:200],
                        "reason": str(item.get("reason", "")).strip()[:300],
                    })
        except Exception as e:
            if progress_cb:
                progress_cb(f"Предупреждение: не удалось разобрать ответ части {i}: {e}")

    candidates.sort(key=lambda x: x["start"])
    filtered = []
    for c in candidates:
        if not filtered or c["start"] >= filtered[-1]["end"] - 2:
            filtered.append(c)
        else:
            if (c["end"] - c["start"]) > (filtered[-1]["end"] - filtered[-1]["start"]):
                filtered[-1] = c
    if len(filtered) > num_clips:
        idxs = [int(i * (len(filtered) - 1) / max(1, num_clips - 1)) for i in range(num_clips)] if num_clips > 1 else [0]
        picked = [filtered[i] for i in dict.fromkeys(idxs)]
        filtered = picked[:num_clips]
    if progress_cb:
        progress_cb(f"Выбрано моментов: {len(filtered)}")
    return filtered

def _parse_ts(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    m = re.match(r"(?:(\d+):)?(\d+):(\d+(?:[\.,]\d+)?)$", s)
    if not m:
        return None
    h = int(m.group(1) or 0)
    mn = int(m.group(2))
    sec = float(m.group(3).replace(",", "."))
    return h * 3600 + mn * 60 + sec



def make_ass_subtitles(segments: list[dict], ass_path: str, video_w: int = 1080, video_h: int = 1920):
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(video_w)
    subs.info["PlayResY"] = str(video_h)
    subs.info["WrapStyle"] = "2"
    style = pysubs2.SSAStyle()
    style.fontname = "Arial"
    style.fontsize = 58
    style.primarycolor = pysubs2.Color(255, 255, 255)
    style.outlinecolor = pysubs2.Color(0, 0, 0)
    style.backcolor = pysubs2.Color(0, 0, 0)
    style.bold = True
    style.outline = 3
    style.shadow = 1
    style.alignment = 2  # bottom center
    style.marginv = 220
    style.marginl = 60
    style.marginr = 60
    subs.styles["Default"] = style
    for s in segments:
        text = re.sub(r"\s+", " ", s["text"]).strip()
        if not text:
            continue
        ev = pysubs2.SSAEvent(start=int(s["start"] * 1000), end=int(s["end"] * 1000), text=text)
        subs.events.append(ev)
    subs.save(ass_path)


def _escape_filter_path(path: str) -> str:
    # ffmpeg filter path escaping for Windows
    p = path.replace("\\", "/")
    p = p.replace(":", "\\:")
    p = p.replace("'", "\\'")
    return p


def render_clip(
    video_path: str,
    clip: dict,
    out_path: str,
    segments: list[dict],
    language: str = "ru",
    banner_path: Optional[str] = None,
    banner_position: str = "bottom",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> str:
    start = max(0, float(clip["start"]))
    end = float(clip["end"])
    duration = max(1.0, end - start)

    # subtitles for this clip window
    clip_segments = []
    for s in segments:
        if s["end"] <= start or s["start"] >= end:
            continue
        clip_segments.append({
            "start": max(0.0, s["start"] - start),
            "end": min(duration, s["end"] - start),
            "text": s["text"],
        })

    tmp_dir = Path(config.TEMP_DIR)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ass_path = tmp_dir / f"subs_{os.getpid()}_{int(start*1000)}.ass"
    make_ass_subtitles(clip_segments, str(ass_path))

    vf_parts = []
    # vertical 9:16 with blurred background
    vf_parts.append("[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:20[bg]")
    vf_parts.append("[0:v]scale=1080:1920:force_original_aspect_ratio=decrease[fg]")
    vf_parts.append("[bg][fg]overlay=(W-w)/2:(H-h)/2[base]")
    last = "base"

    # subtitles
    ass_escaped = _escape_filter_path(str(ass_path.resolve()))
    vf_parts.append(f"[{last}]ass='{ass_escaped}'[sub]")
    last = "sub"

    # banner for RU only (image or video; video will loop muted)
    use_banner = language == "ru" and banner_path and Path(banner_path).exists()
    inputs = ["-y", "-ss", str(start), "-t", str(duration), "-i", video_path]
    if use_banner:
        banner_ext = Path(banner_path).suffix.lower()
        is_video_banner = banner_ext in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".gif"}
        if is_video_banner:
            inputs += ["-stream_loop", "-1", "-i", banner_path]
        else:
            inputs += ["-i", banner_path]
        # scale banner to 900px wide, keep aspect
        y_pos = "40" if banner_position == "top" else "H-h-40"
        vf_parts.append("[1:v]scale=900:-1[banner]")
        vf_parts.append(f"[{last}][banner]overlay=(W-w)/2:{y_pos}:shortest=0:eof_action=repeat[outv]")
        last = "outv"
    # if no banner, last is already [sub]

    filter_complex = ";".join(vf_parts)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        config.FFMPEG, *inputs,
        "-filter_complex", filter_complex,
        "-map", f"[{last}]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out),
    ]
    if progress_cb:
        progress_cb(f"Р РµРЅРґРµСЂСЋ РєР»РёРї: {out.name}...")
    run_cmd(cmd)
    try:
        ass_path.unlink(missing_ok=True)
    except Exception:
        pass
    return str(out)


def process_video(
    video_path: str,
    language: str = "ru",
    num_clips: int = 5,
    min_sec: int = 20,
    max_sec: int = 60,
    whisper_model: Optional[str] = None,
    banner_path: Optional[str] = None,
    banner_position: str = "bottom",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict:
    video_path = str(Path(video_path).resolve())
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Р’РёРґРµРѕ РЅРµ РЅР°Р№РґРµРЅРѕ: {video_path}")

    stem = Path(video_path).stem
    out_dir = config.OUTPUT_DIR / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(f"FFmpeg: {config.FFMPEG}")
    duration = get_duration(video_path)
    if progress_cb:
        progress_cb(f"Р”Р»РёС‚РµР»СЊРЅРѕСЃС‚СЊ РІРёРґРµРѕ: {duration/60:.1f} РјРёРЅ")

    segments = transcribe_video(
        video_path, language=language, model_name=whisper_model, progress_cb=progress_cb
    )
    if not segments:
        raise RuntimeError("РўСЂР°РЅСЃРєСЂРёР±Р°С†РёСЏ РЅРµ РґР°Р»Р° СЃРµРіРјРµРЅС‚РѕРІ. РџСЂРѕРІРµСЂСЊ Р°СѓРґРёРѕ РІ РІРёРґРµРѕ.")

    # save transcript
    transcript_path = out_dir / "transcript.txt"
    transcript_path.write_text(transcript_to_text(segments), encoding="utf-8")
    srt_path = out_dir / "transcript.srt"
    subs = pysubs2.SSAFile()
    for s in segments:
        subs.events.append(pysubs2.SSAEvent(start=int(s["start"]*1000), end=int(s["end"]*1000), text=s["text"]))
    subs.save(str(srt_path))

    highlights = select_highlights(
        segments, language=language, num_clips=num_clips, min_sec=min_sec, max_sec=max_sec, progress_cb=progress_cb
    )
    if not highlights:
        raise RuntimeError("РњРѕРґРµР»СЊ РЅРµ РІРµСЂРЅСѓР»Р° РїРѕРґС…РѕРґСЏС‰РёС… РјРѕРјРµРЅС‚РѕРІ. РџРѕРїСЂРѕР±СѓР№ СѓРІРµР»РёС‡РёС‚СЊ РґР»РёС‚РµР»СЊРЅРѕСЃС‚СЊ РёР»Рё РёР·РјРµРЅРёС‚СЊ РїСЂРѕРјРїС‚/РјРѕРґРµР»СЊ.")

    manifest = {
        "source": video_path,
        "language": language,
        "duration": duration,
        "clips": [],
    }
    for idx, clip in enumerate(highlights, 1):
        safe_title = re.sub(r"[^\w\- ]+", "", clip.get("title", "clip"), flags=re.UNICODE).strip().replace(" ", "_")[:40] or f"clip_{idx}"
        out_name = f"{idx:02d}_{safe_title}.mp4"
        out_path = out_dir / out_name
        render_clip(
            video_path, clip, str(out_path), segments,
            language=language, banner_path=banner_path, banner_position=banner_position,
            progress_cb=progress_cb,
        )
        manifest["clips"].append({**clip, "file": str(out_path)})

    manifest_path = out_dir / "clips.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if progress_cb:
        progress_cb(f"Р“РѕС‚РѕРІРѕ! РљР»РёРїС‹ СЃРѕС…СЂР°РЅРµРЅС‹ РІ: {out_dir}")
    return manifest



def load_transcript_txt(path: str) -> list[dict]:
    segments = []
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        m = re.match(r"\[(\d{2}:\d{2}:\d{2}\.\d{3})\s*-\s*(\d{2}:\d{2}:\d{2}\.\d{3})\]\s*(.*)", line.strip())
        if not m:
            continue
        start = _parse_ts(m.group(1))
        end = _parse_ts(m.group(2))
        text = m.group(3).strip()
        if start is None or end is None or not text:
            continue
        segments.append({"start": start, "end": end, "text": text})
    if not segments:
        raise RuntimeError(f"Не удалось прочитать сегменты из транскрипта: {path}")
    return segments


def process_from_transcript(
    video_path: str,
    transcript_path: str,
    language: str = "ru",
    num_clips: int = 5,
    min_sec: int = 20,
    max_sec: int = 60,
    banner_path: Optional[str] = None,
    banner_position: str = "bottom",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict:
    video_path = str(Path(video_path).resolve())
    transcript_path = str(Path(transcript_path).resolve())
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Видео не найдено: {video_path}")
    if not Path(transcript_path).exists():
        raise FileNotFoundError(f"Транскрипт не найден: {transcript_path}")

    stem = Path(video_path).stem
    out_dir = config.OUTPUT_DIR / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(f"FFmpeg: {config.FFMPEG}")
    duration = get_duration(video_path)
    if progress_cb:
        progress_cb(f"Длительность видео: {duration/60:.1f} мин")

    segments = load_transcript_txt(transcript_path)
    if progress_cb:
        progress_cb(f"Загружен транскрипт: {len(segments)} сегментов")

    # save transcript copies in output dir for convenience
    transcript_out = out_dir / "transcript.txt"
    transcript_out.write_text(transcript_to_text(segments), encoding="utf-8")

    highlights = select_highlights(
        segments, language=language, num_clips=num_clips, min_sec=min_sec, max_sec=max_sec, progress_cb=progress_cb
    )
    if not highlights:
        raise RuntimeError("Модель не вернула подходящих моментов. Попробуй изменить настройки или модель.")

    manifest = {
        "source": video_path,
        "language": language,
        "duration": duration,
        "clips": [],
        "resumed_from_transcript": transcript_path,
    }
    for idx, clip in enumerate(highlights, 1):
        safe_title = re.sub(r"[^\w\- ]+", "", clip.get("title", "clip"), flags=re.UNICODE).strip().replace(" ", "_")[:40] or f"clip_{idx}"
        out_name = f"{idx:02d}_{safe_title}.mp4"
        out_path = out_dir / out_name
        render_clip(
            video_path, clip, str(out_path), segments,
            language=language, banner_path=banner_path, banner_position=banner_position,
            progress_cb=progress_cb,
        )
        manifest["clips"].append({**clip, "file": str(out_path)})

    manifest_path = out_dir / "clips.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if progress_cb:
        progress_cb(f"Готово! Клипы сохранены в: {out_dir}")
    return manifest
