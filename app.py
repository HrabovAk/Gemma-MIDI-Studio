from __future__ import annotations

import argparse
import atexit
from datetime import datetime
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.request
import uuid

import gradio as gr

from midi_codec import MidiCodecConfig, MidiTextCodec

# Повинен точно збігатися з PROMPT_HEADER із build_midicaps_parquet.py
PROMPT_HEADER = (
    "You are a polyphonic MIDI composer. Output valid MIDI events only "
    "in format: TEMPO:<bpm> TIME:<num>/<den> STEPS:<n> followed by bar lines "
    "B<bar> <P0..P127|DR> | <step>: <note>(<dur>,<vel>) ..."
)

BAR_NUM_RE = re.compile(r"^B(\d+)\b", re.MULTILINE)

ADAPTER_LABELS = {
    "piano": "Соло-піаніно (LoRA: piano)",
    "trio": "Ансамбль до 3 інструментів + ударні (LoRA: trio)",
}

COMMON_SOUNDFONTS = [
    "./FluidR3_GM.sf2",
    "./GeneralUser_GS.sf2",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/GeneralUser_GS.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/opt/homebrew/share/soundfonts/default.sf2",
]

_SERVER_LOCK = threading.Lock()
_SERVER_STATE: dict[str, Any] = {
    "proc": None,
    "log_file": None,
    "config_key": None,
    "port": 8081,
    "adapter_ids": {},  # {"piano": 0, "trio": 1}
    "active_adapter": None,
    "active_scale": 1.0,
}

OUTPUT_DIR = Path("./midi_outputs")


def find_default_soundfont() -> str:
    for sf in Path(".").glob("*.sf2"):
        return str(sf.resolve())
    for candidate in COMMON_SOUNDFONTS:
        if Path(candidate).is_file():
            return candidate
    return ""


def find_default_llama_server() -> str:
    candidates = [
        Path("./llama_bin/llama-server.exe"),
        Path("./llama-server.exe"),
        Path("./llama_bin/llama-server"),
        Path("./llama-server"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path.resolve())
    found = shutil.which("llama-server")
    return found or "./llama_bin/llama-server.exe"


def make_codec(
    steps_per_quarter: int,
    piano_only: bool,
    include_drums: bool,
) -> MidiTextCodec:
    return MidiTextCodec(
        MidiCodecConfig(
            steps_per_quarter=int(steps_per_quarter),
            merge_to_piano=bool(piano_only),
            include_drums=bool(include_drums) and not bool(piano_only),
        )
    )


def build_user_prompt(
    caption: Optional[str],
    prefix_text: Optional[str],
    prefix_bars: int,
) -> str:
    clean_caption = (caption or "").strip()
    if prefix_text and clean_caption:
        return (
            f"{PROMPT_HEADER}\n\n"
            f"Continue this MIDI piece starting from bar B{prefix_bars + 1}, "
            f"matching the description:\n{clean_caption}\n\n"
            f"MIDI prefix:\n{prefix_text}"
        )
    if prefix_text:
        return (
            f"{PROMPT_HEADER}\n\n"
            f"Continue this MIDI piece smoothly starting from bar B{prefix_bars + 1}:\n\n"
            f"{prefix_text}"
        )
    if clean_caption:
        return (
            f"{PROMPT_HEADER}\n\n"
            f"Compose a polyphonic MIDI piece matching this description:\n{clean_caption}"
        )
    raise ValueError("Вкажіть текстовий промпт та/або завантажте вхідний .mid файл.")


def normalize_file(path_str: str) -> str:
    raw = (path_str or "").strip()
    if not raw:
        return ""
    p = Path(raw).expanduser()
    return str(p.resolve()) if p.exists() else raw


def _http_json(
    method: str,
    url: str,
    payload: Any = None,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        return exc.code, body


def _stop_server_locked() -> None:
    proc = _SERVER_STATE.get("proc")
    if proc is not None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        _SERVER_STATE["proc"] = None

    log_file = _SERVER_STATE.get("log_file")
    if log_file is not None:
        try:
            log_file.close()
        except Exception:
            pass
        _SERVER_STATE["log_file"] = None

    _SERVER_STATE["config_key"] = None
    _SERVER_STATE["adapter_ids"] = {}
    _SERVER_STATE["active_adapter"] = None


def _cleanup_on_exit() -> None:
    with _SERVER_LOCK:
        _stop_server_locked()


atexit.register(_cleanup_on_exit)


def _read_log_tail(log_path: Path, max_chars: int = 800) -> str:
    if not log_path.is_file():
        return ""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")[-max_chars:].strip()
    except Exception:
        return ""


def _build_lora_payload(mode: str, lora_scale: float) -> list[dict[str, Any]]:
    adapter_ids: dict[str, int] = _SERVER_STATE["adapter_ids"]
    return [
        {
            "id": idx,
            "scale": float(lora_scale) if name == mode else 0.0,
        }
        for name, idx in adapter_ids.items()
    ]


def _apply_lora_locked(mode: str, lora_scale: float) -> list[dict[str, Any]]:
    port = int(_SERVER_STATE["port"])
    payload = _build_lora_payload(mode, lora_scale)
    status, body = _http_json(
        "POST",
        f"http://127.0.0.1:{port}/lora-adapters",
        payload=payload,
        timeout=15.0,
    )
    if status != 200:
        raise RuntimeError(f"POST /lora-adapters повернув HTTP {status}: {body}")
    _SERVER_STATE["active_adapter"] = mode
    _SERVER_STATE["active_scale"] = float(lora_scale)
    return payload


def ensure_server_and_adapter(
    mode: str,
    lora_scale: float,
    llama_server_bin: str,
    base_gguf: str,
    piano_gguf: str,
    trio_gguf: str,
    max_seq_length: int,
    n_threads: int,
) -> tuple[float, bool]:
    """Запускає llama-server.exe за потреби та активує потрібну LoRA."""
    server_path = normalize_file(llama_server_bin)
    if not Path(server_path).is_file():
        which_bin = shutil.which(server_path)
        if which_bin:
            server_path = which_bin
        else:
            raise FileNotFoundError(
                f"Не знайдено llama-server: {server_path}. "
                "Розпакуйте реліз llama.cpp у папку ./llama_bin."
            )

    base_path = normalize_file(base_gguf)
    if not Path(base_path).is_file():
        raise FileNotFoundError(f"Не знайдено базову GGUF-модель: {base_path}")

    adapter_paths = {
        "piano": normalize_file(piano_gguf),
        "trio": normalize_file(trio_gguf),
    }
    if mode not in adapter_paths:
        raise ValueError(f"Невідомий режим адаптера: {mode}")

    if not Path(adapter_paths[mode]).is_file():
        raise FileNotFoundError(
            f"Не знайдено GGUF-файл адаптера '{mode}': {adapter_paths[mode] or 'шлях не вказано'}"
        )

    available_adapters: list[tuple[str, str]] = [
        (name, path)
        for name, path in adapter_paths.items()
        if path and Path(path).is_file()
    ]

    seq_len = int(max_seq_length)
    threads = max(1, int(n_threads))
    config_key = (
        server_path,
        base_path,
        tuple(available_adapters),
        seq_len,
        threads,
    )

    with _SERVER_LOCK:
        t0 = time.perf_counter()
        proc = _SERVER_STATE.get("proc")
        need_restart = (
            proc is None
            or proc.poll() is not None
            or _SERVER_STATE.get("config_key") != config_key
        )

        if need_restart:
            _stop_server_locked()
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            log_path = OUTPUT_DIR / "llama_server.log"
            log_handle = log_path.open("w", encoding="utf-8")

            port = int(_SERVER_STATE["port"])
            lora_arg = ",".join(path for _, path in available_adapters)

            cmd = [
                server_path,
                "-m", base_path,
                "--lora", lora_arg,
                "-c", str(seq_len),
                "-t", str(threads),
                "-np", "1",
                "--host", "127.0.0.1",
                "--port", str(port),
            ]

            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                cwd=str(Path(server_path).parent),
                creationflags=creationflags,
            )

            _SERVER_STATE["proc"] = proc
            _SERVER_STATE["log_file"] = log_handle
            _SERVER_STATE["config_key"] = config_key
            _SERVER_STATE["adapter_ids"] = {
                name: idx for idx, (name, _) in enumerate(available_adapters)
            }

            # Чекаємо готовності сервера (/health -> 200)
            health_url = f"http://127.0.0.1:{port}/health"
            deadline = time.perf_counter() + 180.0
            ready = False
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    log_handle.flush()
                    tail = _read_log_tail(log_path)
                    _stop_server_locked()
                    raise RuntimeError(
                        f"llama-server завершився з кодом {proc.returncode}.\n"
                        f"Лог ({log_path}):\n{tail}"
                    )
                try:
                    status, _ = _http_json("GET", health_url, timeout=2.0)
                    if status == 200:
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(0.5)

            if not ready:
                log_handle.flush()
                tail = _read_log_tail(log_path)
                _stop_server_locked()
                raise RuntimeError(
                    f"Таймаут запуску llama-server (180 с).\nЛог ({log_path}):\n{tail}"
                )

            _apply_lora_locked(mode, lora_scale)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return elapsed_ms, True

        _apply_lora_locked(mode, lora_scale)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, False


def on_mode_change(
    mode: str,
    lora_scale: float,
    llama_server_bin: str,
    base_gguf: str,
    piano_gguf: str,
    trio_gguf: str,
    max_seq_length: int,
    n_threads: int,
) -> tuple[bool, bool, str]:
    new_piano_only = mode == "piano"
    new_include_drums = mode == "trio"

    if _SERVER_STATE.get("proc") is None or _SERVER_STATE["proc"].poll() is not None:
        return (
            new_piano_only,
            new_include_drums,
            f"Вибрано режим: {ADAPTER_LABELS[mode]}. llama-server запуститься під час першої генерації.",
        )

    try:
        elapsed_ms, restarted = ensure_server_and_adapter(
            mode=mode,
            lora_scale=lora_scale,
            llama_server_bin=llama_server_bin,
            base_gguf=base_gguf,
            piano_gguf=piano_gguf,
            trio_gguf=trio_gguf,
            max_seq_length=max_seq_length,
            n_threads=n_threads,
        )
        action = (
            f"Сервер перезапущено ({elapsed_ms / 1000:.1f} с)"
            if restarted
            else f"Адаптер перемкнуто за {elapsed_ms:.1f} мс (scale={lora_scale:g})"
        )
        return new_piano_only, new_include_drums, f"Активний режим «{mode}». {action}."
    except Exception as exc:
        return new_piano_only, new_include_drums, f"Не вдалося перемкнути адаптер '{mode}': {exc}"


def render_midi_to_wav(
    midi_path: Path,
    wav_path: Path,
    soundfont_path: str,
    sample_rate: int = 44100,
) -> tuple[Optional[Path], Optional[str]]:
    fs_bin = shutil.which("fluidsynth")
    if fs_bin is None:
        return None, "FluidSynth не знайдено в PATH (але сам .mid файл збережено і він готовий до завантаження)."

    sf2_str = (soundfont_path or "").strip()
    sf2_path = Path(sf2_str).expanduser() if sf2_str else None
    if sf2_path is None or not sf2_path.is_file():
        return None, f"SoundFont (.sf2) не знайдено: {sf2_str or 'не вказано'}."

    cmd = [
        fs_bin,
        "-ni",
        "-g", "0.6",
        "-F", str(wav_path),
        "-r", str(sample_rate),
        str(sf2_path),
        str(midi_path),
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return None, "Рендер FluidSynth перевищив таймаут (120 с)."
    except subprocess.CalledProcessError as exc:
        err_tail = (exc.stderr or exc.stdout or "").strip()[-400:]
        return None, f"Помилка FluidSynth: {err_tail or exc}"

    if not wav_path.is_file() or wav_path.stat().st_size == 0:
        return None, "FluidSynth завершився без помилок, але WAV-файл виявився порожнім."

    return wav_path, None


def decode_and_render(
    midi_text: str,
    codec: MidiTextCodec,
    soundfont_path: str,
    tag: str,
) -> tuple[Optional[str], Optional[str], str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    mid_path = OUTPUT_DIR / f"{tag}_{stamp}.mid"
    wav_path = OUTPUT_DIR / f"{tag}_{stamp}.wav"

    pm = codec.decode(midi_text, output_path=mid_path)
    total_notes = sum(len(inst.notes) for inst in pm.instruments)
    num_tracks = len(pm.instruments)
    duration_sec = pm.get_end_time() if total_notes else 0.0

    if total_notes == 0:
        mid_path.unlink(missing_ok=True)
        return None, None, "Не вдалося розпарсити жодної валідної ноти."

    rendered_wav, fs_err = render_midi_to_wav(mid_path, wav_path, soundfont_path)
    summary = f"Доріжок: {num_tracks} | Нот: {total_notes} | Тривалість: {duration_sec:.1f} с"
    if fs_err:
        return str(mid_path), None, f"{summary}. Аудіо не створено: {fs_err}"
    return str(mid_path), str(rendered_wav), summary


def preview_prefix(
    midi_path: Optional[str],
    prefix_bars: int,
    piano_only: bool,
    include_drums: bool,
    steps_per_quarter: int,
    soundfont_path: str,
) -> tuple[str, Optional[str], str]:
    if not midi_path:
        return "", None, "Вхідний MIDI не вибрано."

    try:
        codec = make_codec(steps_per_quarter, piano_only, include_drums)
        encoded = codec.encode(midi_path)
        prefix_text, _ = codec.split_bars(encoded, prefix_bars=int(prefix_bars))
        actual_bars = max((int(x) for x in BAR_NUM_RE.findall(prefix_text)), default=0)

        _, wav_path, summary = decode_and_render(
            midi_text=prefix_text,
            codec=codec,
            soundfont_path=soundfont_path,
            tag="prefix",
        )
        return prefix_text, wav_path, f"Префікс готовий (тактів: {actual_bars}). {summary}"
    except Exception as exc:
        return "", None, f"Помилка читання вхідного MIDI: {exc}"


def generate_music(
    adapter_mode: str,
    prompt: str,
    midi_path: Optional[str],
    prefix_bars: int,
    include_prefix: bool,
    piano_only: bool,
    include_drums: bool,
    steps_per_quarter: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    lora_scale: float,
    seed: Optional[float],
    random_seed: bool,
    llama_server_bin: str,
    base_gguf: str,
    piano_gguf: str,
    trio_gguf: str,
    soundfont_path: str,
    max_seq_length: int,
    n_threads: int,
) -> tuple[str, str, str, Optional[str], Optional[str]]:
    clean_prompt = (prompt or "").strip()
    if not clean_prompt and not midi_path:
        return (
            "Заповніть текстовий промпт та/або завантажте вхідний .mid файл.",
            "",
            "",
            None,
            None,
        )

    codec = make_codec(steps_per_quarter, piano_only, include_drums)
    prefix_text: Optional[str] = None
    actual_prefix_bars = 0

    if midi_path:
        try:
            encoded = codec.encode(midi_path)
            prefix_text, _ = codec.split_bars(encoded, prefix_bars=int(prefix_bars))
            actual_prefix_bars = max(
                (int(x) for x in BAR_NUM_RE.findall(prefix_text)),
                default=0,
            )
            if actual_prefix_bars == 0:
                return (
                    "У вхідному MIDI не знайдено нот для продовження.",
                    "",
                    "",
                    None,
                    None,
                )
        except Exception as exc:
            return f"Помилка обробки вхідного MIDI: {exc}", "", "", None, None

    try:
        user_content = build_user_prompt(clean_prompt, prefix_text, actual_prefix_bars)
    except ValueError as exc:
        return str(exc), "", "", None, None

    try:
        switch_ms, _ = ensure_server_and_adapter(
            mode=adapter_mode,
            lora_scale=lora_scale,
            llama_server_bin=llama_server_bin,
            base_gguf=base_gguf,
            piano_gguf=piano_gguf,
            trio_gguf=trio_gguf,
            max_seq_length=max_seq_length,
            n_threads=n_threads,
        )
    except Exception as exc:
        return f"Не вдалося активувати адаптер '{adapter_mode}': {exc}", "", "", None, None

    used_seed = (
        random.randint(0, 2**31 - 1)
        if (random_seed or seed is None or int(seed) < 0)
        else int(seed)
    )

    t_gen = time.perf_counter()
    try:
        with _SERVER_LOCK:
            lora_payload = _apply_lora_locked(adapter_mode, lora_scale)
            port = int(_SERVER_STATE["port"])
            req_payload = {
                "model": "gemma-3-4b-it",
                "messages": [{"role": "user", "content": user_content}],
                "max_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "repeat_penalty": 1.0,
                "seed": used_seed,
                "cache_prompt": False,
                "lora": lora_payload,
            }
            status_code, resp = _http_json(
                "POST",
                f"http://127.0.0.1:{port}/v1/chat/completions",
                payload=req_payload,
                timeout=900.0,
            )
            if status_code != 200:
                raise RuntimeError(f"HTTP {status_code}: {resp}")
    except Exception as exc:
        return f"Помилка під час генерації: {exc}", prefix_text or "", "", None, None

    gen_sec = time.perf_counter() - t_gen
    choices = resp.get("choices") or []
    raw_generated = (
        choices[0].get("message", {}).get("content", "").strip()
        if choices
        else ""
    )
    gen_tokens = resp.get("usage", {}).get("completion_tokens", "?")

    if prefix_text and include_prefix:
        final_text = codec.merge_continuation(prefix_text, raw_generated)
    else:
        final_text = raw_generated

    mid_out, wav_out, summary = decode_and_render(
        midi_text=final_text,
        codec=codec,
        soundfont_path=soundfont_path,
        tag=f"gen_{adapter_mode}",
    )
    status = (
        f"Готово за {gen_sec:.1f} с [LoRA: {adapter_mode}, scale={lora_scale:g}, "
        f"перемикання: {switch_ms:.1f} мс | seed={used_seed}, токенів={gen_tokens}]. {summary}"
    )
    return status, final_text, raw_generated, mid_out, wav_out


def rerender_from_text(
    midi_text: str,
    steps_per_quarter: int,
    piano_only: bool,
    include_drums: bool,
    soundfont_path: str,
) -> tuple[str, Optional[str], Optional[str]]:
    clean = (midi_text or "").strip()
    if not clean:
        return "Текстове поле MIDI порожнє.", None, None

    try:
        codec = make_codec(steps_per_quarter, piano_only, include_drums)
        mid_out, wav_out, summary = decode_and_render(
            midi_text=clean,
            codec=codec,
            soundfont_path=soundfont_path,
            tag="edit",
        )
        return f"Перерендерено з редактора. {summary}", mid_out, wav_out
    except Exception as exc:
        return f"Помилка декодування тексту MIDI: {exc}", None, None


def build_ui(
    default_mode: str,
    default_llama_server: str,
    default_base_gguf: str,
    default_piano_gguf: str,
    default_trio_gguf: str,
    default_soundfont: str,
    default_max_seq_length: int,
    default_threads: int,
    default_lora_scale: float,
) -> gr.Blocks:
    init_piano_only = default_mode == "piano"
    init_include_drums = default_mode == "trio"

    with gr.Blocks(title="Gemma MIDI Studio (GGUF Multi-LoRA)") as demo:
        gr.Markdown(
            "# Gemma MIDI Studio (CPU / GGUF)\n"
            "Єдина базова **Gemma 3 GGUF** із миттєвим перемиканням LoRA-адаптерів "
            "(**Соло-піаніно** / **Ансамбль + ударні**) через `llama-server` без CUDA та Ollama."
        )

        with gr.Row():
            with gr.Column(scale=5):
                adapter_mode = gr.Radio(
                    label="Активний LoRA-адаптер (миттєве перемикання)",
                    choices=[
                        (ADAPTER_LABELS["piano"], "piano"),
                        (ADAPTER_LABELS["trio"], "trio"),
                    ],
                    value=default_mode,
                )

                prompt_input = gr.Textbox(
                    label="Текстовий промпт",
                    placeholder=(
                        "Наприклад: A melancholic solo piano waltz in A minor, 3/4 time signature, "
                        "slow tempo around 90 BPM, expressive arpeggios..."
                    ),
                    lines=4,
                )

                gr.Examples(
                    examples=[
                        [
                            "piano",
                            "A melancholic solo piano waltz in A minor, 3/4 time signature, "
                            "slow tempo around 90 BPM, expressive arpeggios and rich left-hand chords.",
                        ],
                        [
                            "trio",
                            "An upbeat jazz piano trio in F major, 120 BPM, swinging walking bass, "
                            "syncopated chords and light drums.",
                        ],
                        [
                            "trio",
                            "A driving synth-rock groove in E minor, 128 BPM, punchy electric bass, "
                            "energetic rock drums and rhythmic synth chords.",
                        ],
                    ],
                    inputs=[adapter_mode, prompt_input],
                    label="Приклади промптів (перемикають і режим)",
                )

                midi_input = gr.File(
                    label="Вхідний MIDI-файл (необов'язково, для продовження)",
                    file_types=[".mid", ".midi"],
                    type="filepath",
                )

                with gr.Row():
                    prefix_bars = gr.Slider(
                        label="Скільки перших тактів узяти з .mid",
                        minimum=1,
                        maximum=16,
                        step=1,
                        value=4,
                    )
                    preview_btn = gr.Button("Прев'ю префікса", scale=0)

                prefix_audio = gr.Audio(
                    label="Прев'ю вхідного префікса (FluidSynth)",
                    type="filepath",
                    interactive=False,
                )

                with gr.Accordion("Параметри кодека та генерації", open=True):
                    with gr.Row():
                        piano_only = gr.Checkbox(
                            label="Тільки піаніно (P0)",
                            value=init_piano_only,
                        )
                        include_drums = gr.Checkbox(
                            label="Включати ударні (DR)",
                            value=init_include_drums,
                        )
                        include_prefix = gr.Checkbox(
                            label="Склеїти префікс із продовженням",
                            value=True,
                        )

                    with gr.Row():
                        steps_per_quarter = gr.Dropdown(
                            label="Квантизація (STEPS)",
                            choices=[
                                ("1/16 (4 кроки на чверть)", 4),
                                ("1/16 + тріолі (12 кроків)", 12),
                            ],
                            value=4,
                        )
                        max_new_tokens = gr.Slider(
                            label="Макс. нових токенів",
                            minimum=128,
                            maximum=2560,
                            step=64,
                            value=1024,
                        )

                    with gr.Row():
                        temperature = gr.Slider(0.1, 1.5, value=0.85, step=0.05, label="Temperature")
                        top_p = gr.Slider(0.5, 1.0, value=0.92, step=0.01, label="Top-p")
                        top_k = gr.Slider(1, 128, value=64, step=1, label="Top-k")

                    with gr.Row():
                        lora_scale = gr.Number(
                            value=default_lora_scale,
                            label="LoRA scale (1.0; якщо відповідає текстом — 5.657 для r=32 / 8.0 для r=64)",
                        )
                        seed = gr.Number(value=42, precision=0, label="Seed")
                        random_seed = gr.Checkbox(value=True, label="Випадковий seed")

                with gr.Accordion("Шляхи до llama-server, GGUF та FluidSynth", open=False):
                    llama_server_box = gr.Textbox(
                        label="Шлях до llama-server.exe",
                        value=default_llama_server,
                    )
                    base_gguf_box = gr.Textbox(
                        label="Базова Gemma GGUF (.gguf)",
                        value=default_base_gguf,
                    )
                    piano_gguf_box = gr.Textbox(
                        label="LoRA «Соло-піаніно» (.gguf)",
                        value=default_piano_gguf,
                    )
                    trio_gguf_box = gr.Textbox(
                        label="LoRA «Ансамбль + ударні» (.gguf)",
                        value=default_trio_gguf,
                    )
                    soundfont_box = gr.Textbox(
                        label="Шлях до SoundFont (.sf2, необов'язково)",
                        value=default_soundfont,
                    )
                    with gr.Row():
                        max_seq_length_box = gr.Number(
                            label="Контекст (-c)",
                            value=default_max_seq_length,
                            precision=0,
                        )
                        n_threads_box = gr.Number(
                            label="Потоків CPU (-t)",
                            value=default_threads,
                            precision=0,
                        )

                generate_btn = gr.Button("Згенерувати MIDI", variant="primary", size="lg")

            with gr.Column(scale=5):
                status_box = gr.Textbox(
                    label="Статус",
                    interactive=False,
                    lines=2,
                )
                output_audio = gr.Audio(
                    label="Результат (аудіопрев'ю через FluidSynth)",
                    type="filepath",
                    interactive=False,
                )
                output_midi_file = gr.File(
                    label="Завантажити підсумковий .mid файл",
                    interactive=False,
                )

                final_text_box = gr.Textbox(
                    label="Підсумковий MIDI-текст (можна редагувати та перерендерити)",
                    lines=14,
                    max_lines=24,
                    interactive=True,
                )
                rerender_btn = gr.Button("Перерендерити MIDI та аудіо з редактора")

                with gr.Accordion("Префікс і сира відповідь моделі", open=False):
                    prefix_preview_box = gr.Textbox(
                        label="Закодований префікс вхідного MIDI",
                        lines=6,
                        interactive=False,
                    )
                    raw_text_box = gr.Textbox(
                        label="Сирий вивід Gemma (до склеювання з префіксом)",
                        lines=8,
                        interactive=False,
                    )

        adapter_mode.change(
            fn=on_mode_change,
            inputs=[
                adapter_mode,
                lora_scale,
                llama_server_box,
                base_gguf_box,
                piano_gguf_box,
                trio_gguf_box,
                max_seq_length_box,
                n_threads_box,
            ],
            outputs=[piano_only, include_drums, status_box],
        )

        midi_input.change(
            fn=preview_prefix,
            inputs=[
                midi_input,
                prefix_bars,
                piano_only,
                include_drums,
                steps_per_quarter,
                soundfont_box,
            ],
            outputs=[prefix_preview_box, prefix_audio, status_box],
        )
        preview_btn.click(
            fn=preview_prefix,
            inputs=[
                midi_input,
                prefix_bars,
                piano_only,
                include_drums,
                steps_per_quarter,
                soundfont_box,
            ],
            outputs=[prefix_preview_box, prefix_audio, status_box],
        )

        generate_btn.click(
            fn=generate_music,
            inputs=[
                adapter_mode,
                prompt_input,
                midi_input,
                prefix_bars,
                include_prefix,
                piano_only,
                include_drums,
                steps_per_quarter,
                max_new_tokens,
                temperature,
                top_p,
                top_k,
                lora_scale,
                seed,
                random_seed,
                llama_server_box,
                base_gguf_box,
                piano_gguf_box,
                trio_gguf_box,
                soundfont_box,
                max_seq_length_box,
                n_threads_box,
            ],
            outputs=[
                status_box,
                final_text_box,
                raw_text_box,
                output_midi_file,
                output_audio,
            ],
        )

        rerender_btn.click(
            fn=rerender_from_text,
            inputs=[
                final_text_box,
                steps_per_quarter,
                piano_only,
                include_drums,
                soundfont_box,
            ],
            outputs=[status_box, output_midi_file, output_audio],
        )

    return demo


def main() -> None:
    global OUTPUT_DIR

    default_threads = max(1, (os.cpu_count() or 4) // 2)

    parser = argparse.ArgumentParser(description="Gradio UI для Gemma MIDI (GGUF Multi-LoRA)")
    parser.add_argument("--llama-server", type=str, default=find_default_llama_server())
    parser.add_argument("--base-gguf", type=str, default="./model/gemma-3-4b-it-Q4_K_M.gguf")
    parser.add_argument("--piano-lora", type=str, default="./model/piano_lora.gguf")
    parser.add_argument("--trio-lora", type=str, default="./model/trio_lora.gguf")
    parser.add_argument("--default-mode", choices=["piano", "trio"], default="piano")
    parser.add_argument("--lora-scale", type=float, default=5.657)
    parser.add_argument("--soundfont", type=str, default=find_default_soundfont())
    parser.add_argument("--output-dir", type=Path, default=Path("./midi_outputs"))
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=default_threads)
    parser.add_argument("--llama-port", type=int, default=8081)
    parser.add_argument("--preload", action="store_true", help="Запустити llama-server одразу під час старту")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _SERVER_STATE["port"] = int(args.llama_port)

    if args.preload:
        print("Запуск llama-server і завантаження GGUF + обох LoRA...")
        elapsed_ms, _ = ensure_server_and_adapter(
            mode=args.default_mode,
            lora_scale=args.lora_scale,
            llama_server_bin=args.llama_server,
            base_gguf=args.base_gguf,
            piano_gguf=args.piano_lora,
            trio_gguf=args.trio_lora,
            max_seq_length=args.max_seq_length,
            n_threads=args.threads,
        )
        loaded = ", ".join(_SERVER_STATE["adapter_ids"].keys())
        print(f"Готово за {elapsed_ms / 1000:.1f} с | Завантажені LoRA: {loaded}")

    demo = build_ui(
        default_mode=args.default_mode,
        default_llama_server=args.llama_server,
        default_base_gguf=args.base_gguf,
        default_piano_gguf=args.piano_lora,
        default_trio_gguf=args.trio_lora,
        default_soundfont=args.soundfont,
        default_max_seq_length=args.max_seq_length,
        default_threads=args.threads,
        default_lora_scale=args.lora_scale,
    )
    demo.queue(max_size=10).launch(
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[str(OUTPUT_DIR.resolve())],
    )


if __name__ == "__main__":
    main()
