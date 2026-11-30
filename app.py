import os
import traceback
from pathlib import Path

import gradio as gr

import config
from pipeline import process_video, process_from_transcript


def open_output_folder():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.startfile(str(config.OUTPUT_DIR))
    return f"Открыта папка: {config.OUTPUT_DIR}"


def run_pipeline(video_file, video_path_text, language, num_clips, min_sec, max_sec, whisper_model, banner_file, banner_position, progress=gr.Progress()):
    logs = []

    def cb(msg):
        logs.append(msg)
        try:
            progress(0, desc=msg)
        except Exception:
            pass

    try:
        video_path = (video_path_text or "").strip().strip('"')
        if not video_path:
            if not video_file:
                return "Загрузи видеофайл или укажи путь к локальному файлу.", [], ""
            video_path = video_file if isinstance(video_file, str) else getattr(video_file, "name", None) or str(video_file)
        if not video_path or not Path(video_path).exists():
            return f"Файл не найден: {video_path}", [], ""

        banner_path = None
        if banner_file:
            banner_path = banner_file if isinstance(banner_file, str) else getattr(banner_file, "name", None) or str(banner_file)
            if banner_path and not Path(banner_path).exists():
                banner_path = None

        cb("Старт обработки...")
        manifest = process_video(
            video_path=video_path,
            language=language,
            num_clips=int(num_clips),
            min_sec=int(min_sec),
            max_sec=int(max_sec),
            whisper_model=whisper_model,
            banner_path=banner_path,
            banner_position=banner_position,
            progress_cb=cb,
        )

        clips = manifest.get("clips", [])
        files = [c["file"] for c in clips if Path(c.get("file", "")).exists()]
        md = [f"## Готово: {len(clips)} клипов", f"**Папка:** `{Path(files[0]).parent}`" if files else "", ""]
        for i, c in enumerate(clips, 1):
            md.append(f"**{i}. {c.get('title','Клип')}**  ")
            md.append(f"Таймкоды: `{c.get('start',0):.1f}s - {c.get('end',0):.1f}s`  ")
            if c.get("hook"):
                md.append(f"Хук: {c.get('hook')}  ")
            if c.get("reason"):
                md.append(f"Почему: {c.get('reason')}  ")
            md.append("")
        report = "\n".join(md)
        log_text = "\n".join(logs[-200:])
        return report + "\n\n---\n\n### Лог\n```\n" + log_text + "\n```", files, str(Path(files[0]).parent) if files else str(config.OUTPUT_DIR)
    except Exception as e:
        tb = traceback.format_exc()
        logs.append(f"ОШИБКА: {e}")
        return f"## Ошибка\n`{e}`\n\n```\n{tb}\n```", [], ""


def run_resume(video_file, video_path_text, transcript_path, language, num_clips, min_sec, max_sec, banner_file, banner_position, progress=gr.Progress()):
    logs = []

    def cb(msg):
        logs.append(msg)
        try:
            progress(0, desc=msg)
        except Exception:
            pass

    try:
        video_path = (video_path_text or "").strip().strip('"')
        if not video_path:
            if not video_file:
                return "Укажи путь к видео (лучше локальный путь) или загрузи файл.", [], ""
            video_path = video_file if isinstance(video_file, str) else getattr(video_file, "name", None) or str(video_file)
        if not video_path or not Path(video_path).exists():
            return f"Файл видео не найден: {video_path}", [], ""

        transcript_path = (transcript_path or "").strip().strip('"')
        if not transcript_path:
            # try default in output/<stem>/transcript.txt
            stem = Path(video_path).stem
            candidate = config.OUTPUT_DIR / stem / "transcript.txt"
            if candidate.exists():
                transcript_path = str(candidate)
            else:
                return "Укажи путь к transcript.txt или положи его в output/<имя_видео>/transcript.txt", [], ""
        if not Path(transcript_path).exists():
            return f"Транскрипт не найден: {transcript_path}", [], ""

        banner_path = None
        if banner_file:
            banner_path = banner_file if isinstance(banner_file, str) else getattr(banner_file, "name", None) or str(banner_file)
            if banner_path and not Path(banner_path).exists():
                banner_path = None

        cb("Продолжаю из готового транскрипта...")
        manifest = process_from_transcript(
            video_path=video_path,
            transcript_path=transcript_path,
            language=language,
            num_clips=int(num_clips),
            min_sec=int(min_sec),
            max_sec=int(max_sec),
            banner_path=banner_path,
            banner_position=banner_position,
            progress_cb=cb,
        )

        clips = manifest.get("clips", [])
        files = [c["file"] for c in clips if Path(c.get("file", "")).exists()]
        md = [f"## Готово: {len(clips)} клипов (из транскрипта)", f"**Папка:** `{Path(files[0]).parent}`" if files else "", ""]
        for i, c in enumerate(clips, 1):
            md.append(f"**{i}. {c.get('title','Клип')}**  ")
            md.append(f"Таймкоды: `{c.get('start',0):.1f}s - {c.get('end',0):.1f}s`  ")
            if c.get("hook"):
                md.append(f"Хук: {c.get('hook')}  ")
            if c.get("reason"):
                md.append(f"Почему: {c.get('reason')}  ")
            md.append("")
        report = "\n".join(md)
        log_text = "\n".join(logs[-200:])
        return report + "\n\n---\n\n### Лог\n```\n" + log_text + "\n```", files, str(Path(files[0]).parent) if files else str(config.OUTPUT_DIR)
    except Exception as e:
        tb = traceback.format_exc()
        logs.append(f"ОШИБКА: {e}")
        return f"## Ошибка\n`{e}`\n\n```\n{tb}\n```", [], ""


with gr.Blocks(title="VideoAI - Нарезка стримов") as demo:
    gr.Markdown("""
# VideoAI — нарезка стримов (RU/EN)
Загрузи запись стрима, выбери язык, и система сделает транскрипт, найдёт интересные моменты через DeepSeek, нарежет вертикальные клипы 9:16 и вшьёт субтитры.
**Для RU** можно добавить рекламный баннер (PNG/JPG), для EN баннер не накладывается.
""")

    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.File(label="Видео (mp4/mkv/mov/...)", file_types=["video"])
            video_path_text = gr.Textbox(label="Или путь к локальному файлу (лучше для больших файлов)", placeholder=r"C:\VideoAI\input\stream.mp4")
            transcript_path_text = gr.Textbox(label="Путь к transcript.txt (для продолжения без транскрибации)", placeholder=r"C:\VideoAI\output\stream\transcript.txt")
            language = gr.Dropdown(choices=["ru", "en", "auto"], value="ru", label="Язык стрима")
            num_clips = gr.Slider(1, 15, value=5, step=1, label="Количество клипов")
            min_sec = gr.Slider(10, 60, value=20, step=5, label="Мин. длина клипа (сек)")
            max_sec = gr.Slider(20, 120, value=60, step=5, label="Макс. длина клипа (сек)")
            whisper_model = gr.Dropdown(choices=["small", "medium", "large-v3-turbo", "large-v3"], value=config.WHISPER_MODEL, label="Whisper модель (транскрибация)")
            gr.Markdown("### Баннер (только для RU)")
            banner_file = gr.File(label="Баннер (PNG/JPG/MP4/MOV, опционально)", file_types=["image", "video"])
            banner_position = gr.Dropdown(choices=["bottom", "top"], value="bottom", label="Позиция баннера")
            run_btn = gr.Button("Сделать нарезки", variant="primary")
            resume_btn = gr.Button("Продолжить из transcript.txt", variant="secondary")
            open_btn = gr.Button("Открыть папку output")

        with gr.Column(scale=1):
            status = gr.Markdown("Готов к работе. Проверь `.env` (DeepSeek ключ/URL/модель) перед запуском.")
            out_files = gr.Files(label="Готовые клипы (скачать/открыть)")
            out_dir_text = gr.Textbox(label="Папка с результатом", interactive=False)

    run_btn.click(
        fn=run_pipeline,
        inputs=[video_in, video_path_text, language, num_clips, min_sec, max_sec, whisper_model, banner_file, banner_position],
        outputs=[status, out_files, out_dir_text],
    )
    resume_btn.click(
        fn=run_resume,
        inputs=[video_in, video_path_text, transcript_path_text, language, num_clips, min_sec, max_sec, banner_file, banner_position],
        outputs=[status, out_files, out_dir_text],
    )
    open_btn.click(fn=open_output_folder, outputs=[status])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
