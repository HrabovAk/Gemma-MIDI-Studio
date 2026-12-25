from __future__ import annotations

import argparse
from concurrent.futures import Future, ProcessPoolExecutor, wait, FIRST_COMPLETED
import io
import os
from pathlib import Path
import random
import re
import tarfile
from typing import Any, Optional
import warnings

from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
import pretty_midi
from tqdm import tqdm

from midi_codec import MidiCodecConfig, MidiTextCodec

BAR_NUM_RE = re.compile(r"^B(\d+)\b", re.MULTILINE)
PIANO_PROGRAMS = {0, 1, 2}  # Acoustic Grand, Bright Acoustic, Electric Grand
DRUM_PROGRAM_ID = 128       # В MidiCaps ударні помічені кодом 128

# Єдина інструкція без окремої роли system — сумісна і з Gemma 2, і з Gemma 3
PROMPT_HEADER = (
    "You are a polyphonic MIDI composer. Output valid MIDI events only "
    "in format: TEMPO:<bpm> TIME:<num>/<den> STEPS:<n> followed by bar lines "
    "B<bar> <P0..P127|DR> | <step>: <note>(<dur>,<vel>) ..."
)


def normalize_rel_path(path_str: str) -> str:
    return path_str.replace("\\", "/").lstrip("./")


def row_passes_filter(
    row: dict[str, Any],
    piano_only: bool,
    max_instruments: int,
    allow_drums: bool,
    min_duration: float,
    max_duration: float,
    allowed_time_sigs: Optional[set[str]],
) -> bool:
    caption = (row.get("caption") or "").strip()
    if len(caption) < 20:
        return False

    duration = row.get("duration")
    if duration is None or not (min_duration <= float(duration) <= max_duration):
        return False

    if allowed_time_sigs:
        ts = str(row.get("time_signature") or "").strip()
        if ts not in allowed_time_sigs:
            return False

    # В MidiCaps instrument_numbers_sorted містить дублікати (по числу доріжок) і 128 для ударних
    raw_insts = row.get("instrument_numbers_sorted") or []
    unique_insts = {int(x) for x in raw_insts}
    if not unique_insts:
        return False

    if piano_only:
        return unique_insts.issubset(PIANO_PROGRAMS)

    if not allow_drums and DRUM_PROGRAM_ID in unique_insts:
        return False

    if len(unique_insts) > max_instruments:
        return False

    return True


def build_training_sample(
    encoded_midi: str,
    meta: dict[str, Any],
    codec: MidiTextCodec,
    min_bars: int,
    max_chars: int,
    rng: random.Random,
) -> Optional[dict[str, Any]]:
    """Формує 1 навчальний приклад (40% text->midi, 40% text+prefix->cont, 20% prefix->cont)."""
    if len(encoded_midi) > max_chars:
        return None

    bar_nums = [int(x) for x in BAR_NUM_RE.findall(encoded_midi)]
    if not bar_nums:
        return None

    total_bars = max(bar_nums)
    if total_bars < min_bars:
        return None

    caption = meta["caption"].strip()
    roll = rng.random()

    if roll < 0.40:
        task = "text_to_midi"
        user_content = (
            f"{PROMPT_HEADER}\n\n"
            f"Compose a polyphonic MIDI piece matching this description:\n{caption}"
        )
        assistant_content = encoded_midi
        out_bars = total_bars
    else:
        max_prefix = min(6, total_bars - 4)
        if max_prefix < 2:
            return None
        prefix_bars = rng.randint(2, max_prefix)
        prefix_text, target_text = codec.split_bars(encoded_midi, prefix_bars=prefix_bars)

        target_bar_nums = [int(x) for x in BAR_NUM_RE.findall(target_text)]
        if len(set(target_bar_nums)) < 4:
            return None

        if roll < 0.80:
            task = "text_and_prefix_to_midi"
            user_content = (
                f"{PROMPT_HEADER}\n\n"
                f"Continue this MIDI piece starting from bar B{prefix_bars + 1}, "
                f"matching the description:\n{caption}\n\n"
                f"MIDI prefix:\n{prefix_text}"
            )
        else:
            task = "prefix_to_midi"
            user_content = (
                f"{PROMPT_HEADER}\n\n"
                f"Continue this MIDI piece smoothly starting from bar B{prefix_bars + 1}:\n\n"
                f"{prefix_text}"
            )

        assistant_content = target_text
        out_bars = len(set(target_bar_nums))

    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "task": task,
        "location": meta["location"],
        "is_test": bool(meta.get("test_set", False)),
        "tempo": int(round(float(meta.get("tempo") or 120))),
        "key": str(meta.get("key") or ""),
        "bars": int(out_bars),
        "num_chars": len(user_content) + len(assistant_content),
    }


def _process_midi_worker(
    raw_bytes: bytes,
    meta: dict[str, Any],
    codec_cfg_dict: dict[str, Any],
    min_bars: int,
    max_chars: int,
    seed: int,
) -> Optional[dict[str, Any]]:
    warnings.filterwarnings("ignore")
    try:
        pm = pretty_midi.PrettyMIDI(io.BytesIO(raw_bytes))
        codec = MidiTextCodec(MidiCodecConfig(**codec_cfg_dict))
        encoded = codec.encode(pm)
    except Exception:
        return None

    rng = random.Random(seed)
    return build_training_sample(
        encoded_midi=encoded,
        meta=meta,
        codec=codec,
        min_bars=min_bars,
        max_chars=max_chars,
        rng=rng,
    )


def select_metadata(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    print("1/3 Завантаження метаданних amaai-lab/MidiCaps...")
    ds = load_dataset("amaai-lab/MidiCaps", split="train")

    allowed_ts = (
        {x.strip() for x in args.time_signatures.split(",") if x.strip()}
        if args.time_signatures
        else None
    )

    train_candidates: list[dict[str, Any]] = []
    val_candidates: list[dict[str, Any]] = []

    for row in tqdm(ds, desc="Фільтрація метаданних"):
        if not row_passes_filter(
            row=row,
            piano_only=args.piano_only,
            max_instruments=args.max_instruments,
            allow_drums=not args.no_drums,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            allowed_time_sigs=allowed_ts,
        ):
            continue

        slim_meta = {
            "location": normalize_rel_path(row["location"]),
            "caption": row["caption"],
            "test_set": bool(row.get("test_set", False)),
            "tempo": row.get("tempo", 120),
            "key": row.get("key", ""),
        }
        if slim_meta["test_set"]:
            val_candidates.append(slim_meta)
        else:
            train_candidates.append(slim_meta)

    rng = random.Random(args.seed)
    rng.shuffle(train_candidates)
    rng.shuffle(val_candidates)

    # Беремо невеликий запас (+15%), щоб скомпенсувати биті MIDI та короткі треки
    train_limit = int(args.max_train_samples * 1.15) if args.max_train_samples else len(train_candidates)
    val_limit = int(args.max_val_samples * 1.15) if args.max_val_samples else len(val_candidates)

    selected = train_candidates[:train_limit] + val_candidates[:val_limit]
    print(
        f"Відібрано кандидатів: train={min(len(train_candidates), train_limit)}, "
        f"val={min(len(val_candidates), val_limit)} (з {len(train_candidates) + len(val_candidates)} що пройшли фільтр)"
    )
    return {m["location"]: m for m in selected}


def main() -> None:
    parser = argparse.ArgumentParser(description="Збірка Parquet-датасета з amaai-lab/MidiCaps")
    parser.add_argument("--output-dir", type=Path, default=Path("./midicaps_parquet"))
    parser.add_argument("--piano-only", action="store_true", help="Тільки соло-піаніно (GM 0-2)")
    parser.add_argument("--max-instruments", type=int, default=3, help="Максимум унікальных інструментів")
    parser.add_argument("--no-drums", action="store_true", help="Виключити треки з ударними (DR)")
    parser.add_argument("--min-duration", type=float, default=12.0, help="Мін. тривалість трека (сек)")
    parser.add_argument("--max-duration", type=float, default=90.0, help="Макс. тривалість трека (сек)")
    parser.add_argument("--time-signatures", type=str, default="4/4,3/4,6/8", help="Розміри через кому (порожньо = будь-які)")
    parser.add_argument("--steps-per-quarter", type=int, default=4, help="Квантизація (4 = 1/16, 12 = 1/16+тріолі)")
    parser.add_argument("--min-bars", type=int, default=8, help="Мінімум тактів в треці")
    parser.add_argument("--max-bars", type=int, default=24, help="Обрізка треку по тактам")
    parser.add_argument("--max-chars", type=int, default=8000, help="Ліміт символів на закодований MIDI (~2.5-3k токенів)")
    parser.add_argument("--max-train-samples", type=int, default=15000, help="Цільове число train-прикладів (0 = всі)")
    parser.add_argument("--max-val-samples", type=int, default=1000, help="Цільове число val-прикладів (0 = всі)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    wanted = select_metadata(args)
    if not wanted:
        raise RuntimeError("Після фільтрації не залишилося ні одного треку. Послабте фільтри.")

    print("2/3 Завантаження / перевірка кешу midicaps.tar.gz...")
    tar_path = hf_hub_download(
        repo_id="amaai-lab/MidiCaps",
        filename="midicaps.tar.gz",
        repo_type="dataset",
    )

    codec_cfg_dict = {
        "steps_per_quarter": args.steps_per_quarter,
        "merge_to_piano": args.piano_only,
        "include_drums": not args.no_drums and not args.piano_only,
        "max_bars": args.max_bars,
    }

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    skipped = 0
    matched_count = 0
    max_in_flight = args.workers * 4

    def collect_done(pending: set[Future[Optional[dict[str, Any]]]]) -> set[Future[Optional[dict[str, Any]]]]:
        nonlocal skipped
        done, not_done = wait(pending, return_when=FIRST_COMPLETED)
        for fut in done:
            res = fut.result()
            if res is None:
                skipped += 1
                continue
            is_test = res.pop("is_test")
            if is_test:
                val_records.append(res)
            else:
                train_records.append(res)
        return not_done

    print(f"3/3 Стрімінг архіву і кодування MIDI в {args.workers} потоках...")
    pending: set[Future[Optional[dict[str, Any]]]] = set()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # Режим "r|gz" читає архів послідовно без накопичення індекса в RAM
        with tarfile.open(tar_path, mode="r|gz") as tar:
            pbar = tqdm(total=len(wanted), desc="Знайдено MIDI в архіві")
            for idx, member in enumerate(tar):
                if not member.isfile():
                    continue
                norm_name = normalize_rel_path(member.name)
                meta = wanted.get(norm_name)
                if meta is None:
                    continue

                extracted = tar.extractfile(member)
                if extracted is None:
                    skipped += 1
                    continue

                raw_bytes = extracted.read()
                matched_count += 1
                pbar.update(1)

                fut = pool.submit(
                    _process_midi_worker,
                    raw_bytes,
                    meta,
                    codec_cfg_dict,
                    args.min_bars,
                    args.max_chars,
                    args.seed + idx,
                )
                pending.add(fut)

                if len(pending) >= max_in_flight:
                    pending = collect_done(pending)

                if matched_count >= len(wanted):
                    break
            pbar.close()

        while pending:
            pending = collect_done(pending)

    # Обрізаємо до точного ліміту, якщо з запасом вийшло більше
    rng = random.Random(args.seed)
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    if args.max_train_samples:
        train_records = train_records[: args.max_train_samples]

    # Якщо вбудований test_set після жорстких фільтрів виявився пустим, відщеплюємо 5% від train
    if not val_records and len(train_records) > 20:
        val_size = max(1, int(len(train_records) * 0.05))
        val_records = train_records[:val_size]
        train_records = train_records[val_size:]
    elif args.max_val_samples:
        val_records = val_records[: args.max_val_samples]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.parquet"
    val_path = args.output_dir / "val.parquet"

    if train_records:
        Dataset.from_list(train_records).to_parquet(str(train_path))
    if val_records:
        Dataset.from_list(val_records).to_parquet(str(val_path))

    print("\nГотово!")
    print(f"  Train: {len(train_records)} прикладів -> {train_path}")
    print(f"  Val:   {len(val_records)} прикладів -> {val_path}")
    print(f"  Відкинуто (биті/короткі/занадто довгі): {skipped}")


if __name__ == "__main__":
    main()