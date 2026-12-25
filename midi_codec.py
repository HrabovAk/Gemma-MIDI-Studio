from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional, Union

import pretty_midi


HEADER_TEMPO_RE = re.compile(r"TEMPO:(\d+)")
HEADER_TIME_RE = re.compile(r"TIME:(\d+)/(\d+)")
HEADER_STEPS_RE = re.compile(r"STEPS:(\d+)")
BAR_LINE_RE = re.compile(r"^B(\d+)(?:\s+(DR|P\d+))?\s*\|(.*)$")
STEP_SEG_RE = re.compile(r"^\s*(\d+)\s*:(.*)$")
NOTE_TOKEN_RE = re.compile(r"^([A-Ga-g][#b]?-?\d+|\d+)\((\d+),(\d+)\)$")


@dataclass
class MidiCodecConfig:
    """Настройки квантизации и фильтрации MIDI."""

    steps_per_quarter: int = 4        # 4 = сітка 1/16, 12 = підтримка і шістнадцятих, і тріолей
    velocity_step: int = 8            # квантизація гучності (зменшує шум для LLM)
    max_duration_steps: int = 32      # обмеження довжини однієї ноти (32 = 2 цілих при сітці 1/16)
    merge_to_piano: bool = False      # звести усі мелодичні треки в один інструмент P0
    include_drums: bool = True        # чи включати доріжки ударних (DR)
    trim_leading_empty_bars: bool = True  # зсувати початок на B1, якщо в початку пусті такти
    max_bars: Optional[int] = None    # обрізка трека по числу тактів (зручно для датасета)


class MidiTextCodec:
    """Двосторонній кодек між поліфоничним MIDI та текстовим форматом для LLM."""

    def __init__(self, config: Optional[MidiCodecConfig] = None) -> None:
        self.config = config or MidiCodecConfig()

    def encode(self, midi_source: Union[str, Path, pretty_midi.PrettyMIDI]) -> str:
        """Конвертує .mid файл або об'єкт PrettyMIDI в компактний текст."""
        pm = (
            midi_source
            if isinstance(midi_source, pretty_midi.PrettyMIDI)
            else pretty_midi.PrettyMIDI(str(midi_source))
        )

        # Берём начальный темп и размер (безопасно даже для коротких MIDI)
        _, tempi = pm.get_tempo_changes()
        tempo = int(round(tempi[0])) if len(tempi) > 0 else 120
        tempo = max(20, min(300, tempo))

        if pm.time_signature_changes:
            ts = pm.time_signature_changes[0]
            num, den = ts.numerator, ts.denominator
        else:
            num, den = 4, 4

        steps_per_quarter = self.config.steps_per_quarter
        steps_per_bar = max(1, int(round(num * (4.0 / den) * steps_per_quarter)))
        resolution = float(pm.resolution)

        # Структура: bars[bar_idx][(is_drum, program)][step_in_bar][pitch] = (dur_steps, vel)
        bars: dict[int, dict[tuple[bool, int], dict[int, dict[int, tuple[int, int]]]]] = (
            defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        )

        for inst in pm.instruments:
            if inst.is_drum and (not self.config.include_drums or self.config.merge_to_piano):
                continue

            track_key = (
                (False, 0)
                if self.config.merge_to_piano
                else (inst.is_drum, 0 if inst.is_drum else int(inst.program))
            )

            for note in inst.notes:
                start_tick = pm.time_to_tick(max(0.0, note.start))
                end_tick = pm.time_to_tick(max(note.start, note.end))

                start_quarter = start_tick / resolution
                end_quarter = end_tick / resolution

                start_step = max(0, int(round(start_quarter * steps_per_quarter)))
                dur_steps = int(round((end_quarter - start_quarter) * steps_per_quarter))
                dur_steps = max(1, min(self.config.max_duration_steps, dur_steps))

                bar_idx = start_step // steps_per_bar
                step_in_bar = start_step % steps_per_bar
                vel = self._quantize_velocity(note.velocity)

                slot = bars[bar_idx][track_key][step_in_bar]
                if note.pitch in slot:
                    prev_dur, prev_vel = slot[note.pitch]
                    slot[note.pitch] = (max(prev_dur, dur_steps), max(prev_vel, vel))
                else:
                    slot[note.pitch] = (dur_steps, vel)

        lines = [f"TEMPO:{tempo} TIME:{num}/{den} STEPS:{steps_per_quarter}"]
        if not bars:
            return lines[0]

        bar_offset = min(bars.keys()) if self.config.trim_leading_empty_bars else 0

        for raw_bar_idx in sorted(bars.keys()):
            shifted_bar = raw_bar_idx - bar_offset
            if self.config.max_bars is not None and shifted_bar >= self.config.max_bars:
                break

            bar_num = shifted_bar + 1
            track_map = bars[raw_bar_idx]

            # Спочатку мелодичні інструменти за номером програми, потім ударні
            for is_drum, program in sorted(track_map.keys()):
                track_label = "DR" if is_drum else f"P{program}"
                step_map = track_map[(is_drum, program)]

                segments: list[str] = []
                for step_in_bar in sorted(step_map.keys()):
                    pitch_map = step_map[step_in_bar]
                    note_tokens: list[str] = []
                    for pitch in sorted(pitch_map.keys()):
                        dur_steps, vel = pitch_map[pitch]
                        pitch_repr = (
                            str(pitch)
                            if is_drum
                            else pretty_midi.note_number_to_name(pitch)
                        )
                        note_tokens.append(f"{pitch_repr}({dur_steps},{vel})")

                    segments.append(f"{step_in_bar}: {' '.join(note_tokens)}")

                if segments:
                    lines.append(f"B{bar_num} {track_label} | {' | '.join(segments)}")

        return "\n".join(lines)

    def decode(
        self,
        text: str,
        output_path: Optional[Union[str, Path]] = None,
    ) -> pretty_midi.PrettyMIDI:
        """Парсить текстовий вивід LLM та збирає валідний об'єкт PrettyMIDI."""
        tempo = 120
        num, den = 4, 4
        steps_per_quarter = self.config.steps_per_quarter

        # Витягуємо метаданні, якщо LLM їх вказала
        if m := HEADER_TEMPO_RE.search(text):
            tempo = max(20, min(300, int(m.group(1))))
        if m := HEADER_TIME_RE.search(text):
            num = max(1, min(16, int(m.group(1))))
            den = int(m.group(2)) if int(m.group(2)) in (1, 2, 4, 8, 16) else 4
        if m := HEADER_STEPS_RE.search(text):
            steps_per_quarter = max(1, min(24, int(m.group(1))))

        steps_per_bar = max(1, int(round(num * (4.0 / den) * steps_per_quarter)))
        sec_per_step = (60.0 / tempo) / steps_per_quarter

        tracks: dict[tuple[bool, int], list[pretty_midi.Note]] = defaultdict(list)

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("```"):
                continue

            bar_match = BAR_LINE_RE.match(line)
            if not bar_match:
                continue

            bar_num = int(bar_match.group(1))
            if bar_num < 1:
                continue

            track_str = bar_match.group(2) or "P0"
            if track_str == "DR":
                is_drum, program = True, 0
            else:
                is_drum = False
                program = max(0, min(127, int(track_str[1:])))

            body = bar_match.group(3)
            for seg in body.split("|"):
                seg_match = STEP_SEG_RE.match(seg)
                if not seg_match:
                    continue

                step_in_bar = int(seg_match.group(1))
                if step_in_bar < 0 or step_in_bar >= steps_per_bar:
                    continue

                abs_start_step = (bar_num - 1) * steps_per_bar + step_in_bar
                start_sec = abs_start_step * sec_per_step

                for token in seg_match.group(2).split():
                    parsed = self._parse_note_token(token)
                    if parsed is None:
                        continue
                    pitch, dur_steps, vel = parsed
                    dur_steps = max(1, min(self.config.max_duration_steps, dur_steps))
                    end_sec = (abs_start_step + dur_steps) * sec_per_step

                    tracks[(is_drum, program)].append(
                        pretty_midi.Note(
                            velocity=vel,
                            pitch=pitch,
                            start=start_sec,
                            end=end_sec,
                        )
                    )

        pm = pretty_midi.PrettyMIDI(initial_tempo=float(tempo))
        pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, 0.0))

        for (is_drum, program), notes in sorted(tracks.items()):
            cleaned_notes = self._resolve_same_pitch_overlaps(notes)
            inst_name = (
                "Drums"
                if is_drum
                else pretty_midi.program_to_instrument_name(program)
            )
            instrument = pretty_midi.Instrument(
                program=program,
                is_drum=is_drum,
                name=inst_name,
            )
            instrument.notes = cleaned_notes
            pm.instruments.append(instrument)

        if output_path is not None:
            pm.write(str(output_path))

        return pm

    @staticmethod
    def split_bars(text: str, prefix_bars: int) -> tuple[str, str]:
        """Ділить закодований трек на префікс (перші N тактів) та продовження.
        Зручно для формування навчальних прикладів та промптів на продовження.
        """
        header_lines: list[str] = []
        prefix_lines: list[str] = []
        target_lines: list[str] = []

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            bar_match = BAR_LINE_RE.match(line)
            if not bar_match:
                if line.startswith("TEMPO:"):
                    header_lines.append(line)
                continue

            bar_num = int(bar_match.group(1))
            if bar_num <= prefix_bars:
                prefix_lines.append(line)
            else:
                target_lines.append(line)

        prefix_text = "\n".join(header_lines + prefix_lines)
        target_text = "\n".join(target_lines)
        return prefix_text, target_text

    @staticmethod
    def merge_continuation(
        prefix_text: str,
        continuation_text: str,
        auto_shift_bars: bool = True,
    ) -> str:
        """Зклеює вихідний MIDI-префікс з продовженням від LLM.
        Якщо модель почала нумерацію продовення заново з B1, автоматично зсуває такти.
        """
        prefix_lines = [l.strip() for l in prefix_text.splitlines() if l.strip()]
        last_prefix_bar = 0
        for line in prefix_lines:
            if m := BAR_LINE_RE.match(line):
                last_prefix_bar = max(last_prefix_bar, int(m.group(1)))

        cont_bar_lines: list[tuple[int, str]] = []
        for raw_line in continuation_text.splitlines():
            line = raw_line.strip()
            if m := BAR_LINE_RE.match(line):
                cont_bar_lines.append((int(m.group(1)), line))

        if not cont_bar_lines:
            return "\n".join(prefix_lines)

        first_cont_bar = min(b for b, _ in cont_bar_lines)
        shift = (
            last_prefix_bar - first_cont_bar + 1
            if auto_shift_bars and first_cont_bar <= last_prefix_bar
            else 0
        )

        merged = list(prefix_lines)
        for bar_num, line in cont_bar_lines:
            new_bar = bar_num + shift
            if new_bar <= last_prefix_bar:
                continue
            shifted_line = re.sub(r"^B\d+", f"B{new_bar}", line, count=1)
            merged.append(shifted_line)

        return "\n".join(merged)

    def _quantize_velocity(self, velocity: int) -> int:
        step = self.config.velocity_step
        q = int(round(velocity / step) * step)
        return max(step, min(127, q))

    @staticmethod
    def _parse_note_token(token: str) -> Optional[tuple[int, int, int]]:
        m = NOTE_TOKEN_RE.match(token)
        if not m:
            return None

        pitch_str, dur_str, vel_str = m.group(1), m.group(2), m.group(3)
        try:
            if pitch_str.isdigit():
                pitch = int(pitch_str)
            else:
                normalized = pitch_str[0].upper() + pitch_str[1:]
                pitch = pretty_midi.note_name_to_number(normalized)
        except ValueError:
            return None

        pitch = max(0, min(127, pitch))
        dur_steps = int(dur_str)
        vel = max(1, min(127, int(vel_str)))
        return pitch, dur_steps, vel

    @staticmethod
    def _resolve_same_pitch_overlaps(
        notes: list[pretty_midi.Note],
    ) -> list[pretty_midi.Note]:
        """Видаляє перекриття однакових нот на одному інструменті."""
        by_pitch: dict[int, list[pretty_midi.Note]] = defaultdict(list)
        for note in sorted(notes, key=lambda n: (n.start, -n.end)):
            by_pitch[note.pitch].append(note)

        cleaned: list[pretty_midi.Note] = []
        for pitch_notes in by_pitch.values():
            prev: Optional[pretty_midi.Note] = None
            for curr in pitch_notes:
                if prev is not None:
                    if curr.start <= prev.start + 1e-4:
                        continue
                    if prev.end > curr.start:
                        prev.end = max(prev.start + 1e-3, curr.start - 1e-3)
                cleaned.append(curr)
                prev = curr

        cleaned.sort(key=lambda n: (n.start, n.pitch))
        return cleaned