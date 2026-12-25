# 🎹 Gemma MIDI Studio

Локальна студія генерації та продовження поліфонічної MIDI-музики на базі **Gemma 3 4B-IT** із донавчанням **QLoRA / rsLoRA** на датасеті [MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps).

Підтримує миттєве перемикання (**Multi-LoRA hot-swap**) між двома спеціалізованими адаптерами поверх однієї квантованої GGUF-моделі через локальний сервер `llama.cpp` — запускається навіть на звичайному CPU без відеокарти.

## Можливості

- **Три сценарії роботи:**
  - генерація поліфонічного MIDI з нуля за текстовим описом (`text_to_midi`);
  - продовження завантаженого `.mid`-файлу за першими $N$ тактами (`prefix_to_midi`);
  - гібридне продовження за MIDI-префіксом і текстовим промптом (`text_and_prefix_to_midi`).
- **Два ізольовані LoRA-адаптери з гарячим перемиканням:**
  - `piano` — соло-фортепіано (`P0`, без ударних);
  - `trio` — ансамбль до 3 інструментів з ударними (`P0..P127`, `DR`).
- **Компактний текстовий формат MIDI (`midi_codec.py`):** двосторонній детермінований кодек без розширення словника токенізатора Gemma, з очищенням накладань однакових нот та автоматичним зсувом тактів під час склеювання продовження.
- **Вебінтерфейс на Gradio (`app_3_uk.py`):** перемикання LoRA через `POST /lora-adapters` без перезавантаження базової моделі, аудіопрев'ю префікса, рендеринг у `.wav` через **FluidSynth** (з graceful fallback у `.mid`), а також вбудований текстовий редактор нот із миттєвим перерендерингом.

## Структура репозиторію

```text
.
├── app_3_uk.py                # Вебзастосунок (Gradio UI + менеджер llama-server)
├── midi_codec.py              # Двосторонній кодек MIDI <-> компактний текст (Note-List)
├── build_midicaps_parquet.py  # Потокове збирання датасетів з amaai-lab/MidiCaps у Parquet
├── train_gemma_midi.py        # QLoRA/rsLoRA-донавчання Gemma 3 4B-IT через Unsloth + TRL
├── requirements.txt           # Залежності Python
├── data_piano/                # Підготовлений Parquet-датасет для соло-фортепіано (train/val)
├── data_trio/                 # Підготовлений Parquet-датасет для ансамблів <= 3 інстр. + DR
├── llama_bin/                 # (завантажується з Google Drive) Збірка llama.cpp (llama-server.exe та бібліотеки)
└── model/                     # (завантажується з Google Drive) Базова GGUF-модель і GGUF-адаптери LoRA
```

## Готові ваги та бінарні файли `llama.cpp` (Google Drive)

Через обмеження GitHub на розмір файлів ваги моделей, навчені LoRA-адаптери та бінарну збірку `llama_bin` винесено на Google Drive:

- 📦 **Архів із `model/` (`gemma-3-4b-it-Q4_K_M.gguf`, `piano_lora.gguf`, `trio_lora.gguf`) та `llama_bin/` (`llama-server.exe` + бібліотеки):** 👉 [**Завантажити з Google Drive**](https://drive.google.com/drive/folders/1tVsA28S2dPtj9G9UgdvU59HFRAOSTF_n?usp=sharing)

Завантажте та розпакуйте папки `llama_bin/` і `model/` у корінь репозиторію:

```text
.
├── llama_bin/
│   ├── llama-server.exe
│   └── *.dll
└── model/
    ├── gemma-3-4b-it-Q4_K_M.gguf
    ├── piano_lora.gguf
    └── trio_lora.gguf
```

*(Для Linux/macOS замість `llama_bin` із Google Drive можна використати власну збірку `llama-server` і вказати шлях до неї через прапорець `--llama-server`.)*

## Швидкий старт (локальний запуск для тестування)

### 1. Встановлення залежностей

Для запуску вебінтерфейсу з `llama-server` достатньо Python 3.10+ та мінімального набору пакетів:

```bash
pip install gradio pretty_midi
```

*(Якщо ви плануєте також запускати навчання або перезбирати датасети на GPU з CUDA, встановіть повний стек: `pip install -r requirements.txt`.)*

### 2. Завантаження `llama_bin/` та `model/`

Завантажте обидві папки з [Google Drive](https://drive.google.com/drive/folders/1tVsA28S2dPtj9G9UgdvU59HFRAOSTF_n?usp=sharing) та покладіть їх у корінь проєкту, як показано в розділі вище.

### 3. Встановлення FluidSynth і SoundFont (опціонально, для прослуховування WAV у браузері)

- Встановіть **FluidSynth** і додайте його до `PATH`.
- Покладіть будь-який General MIDI SoundFont (наприклад, `FluidR3_GM.sf2` або `GeneralUser_GS.sf2`) у корінь проєкту — застосунок знайде його автоматично.
- Без FluidSynth застосунок також працює: він зберігає та віддає готовий `.mid`-файл.

### 4. Запуск студії

```bash
python app_3_uk.py --lora-scale 5.657
```

Після запуску відкрийте у браузері `http://127.0.0.1:7860`. Сервер `llama-server` автоматично підніметься з `./llama_bin/` на порту `8081` під час першої генерації (або одразу під час старту, якщо додати прапорець `--preload`).

### Корисні прапорці запуску

| Прапорець | За замовчуванням | Опис |
| :--- | :--- | :--- |
| `--lora-scale` | `1.0` *(ставте `5.657`)* | Масштаб ваг LoRA (див. примітку про `rsLoRA` нижче) |
| `--base-gguf` | `./model/gemma-3-4b-it-Q4_K_M.gguf` | Шлях до базової GGUF-моделі |
| `--piano-lora` | `./model/piano_lora.gguf` | Шлях до GGUF-адаптера `piano` |
| `--trio-lora` | `./model/trio_lora.gguf` | Шлях до GGUF-адаптера `trio` |
| `--llama-server` | `./llama_bin/llama-server.exe` | Шлях до бінарного файлу `llama-server` |
| `--threads` | авто | Кількість CPU-потоків для `llama-server` |
| `--max-seq-length` | `4096` | Розмір контекстного вікна |
| `--preload` | вимкн. | Запустити `llama-server` одразу під час старту застосунку |

## ⚠️ Важливо: коефіцієнт масштабування `rsLoRA` (`5.657`)

Обидва адаптери навчено з конфігурацією **`r = 32`, `lora_alpha = 32`, `use_rslora = True`**.  
У режимі `rsLoRA` ефективний множник ваг дорівнює $\alpha / \sqrt{r} = \sqrt{32} \approx 5.657$, тоді як `llama.cpp` за замовчуванням застосовує класичний множник $\alpha / r = 1.0$.

- За `lora_scale = 1.0` вплив адаптера послаблюється у 5.66 раза, і модель втрачає формат MIDI.
- Використовуйте **`--lora-scale 5.657`** (або встановіть `5.657` у панелі параметрів інтерфейсу — для більшої варіативності можна спробувати діапазон `4.8–5.657`).

### Рекомендовані параметри генерації

- **`repeat_penalty`:** суворо `1.0` (зафіксовано в коді — штраф за повтори руйнує музичні мотиви та синтаксис роздільників).
- **`temperature` / `top_p` / `top_k`:** `0.85–1.05` / `0.92–0.95` / `64–100`.
- **`max_new_tokens`:** `1024` для `piano`; для `trio` рекомендовано `1536–2048`, щоб композиція встигала вийти за межі ритм-вступу.

## Формат представлення MIDI

Кодек `midi_codec.py` перетворює поліфонічний MIDI у читабельний порядковий формат (сітка 1/16 при `STEPS:4`, квантизація гучності з кроком 8):

```text
TEMPO:120 TIME:4/4 STEPS:4
B1 P0 | 0: C3(8,72) C4(4,80) E4(4,80) G4(4,80) | 8: G2(8,72) B3(4,72) D4(4,80) G4(4,80)
B1 DR | 0: 36(1,96) 42(1,72) | 4: 38(1,88) 42(1,72) | 8: 36(1,96) 42(1,72) | 12: 38(1,88) 42(1,72)
```

- `P0..P127` — мелодичні програми General MIDI (`<NoteName>(<dur_steps>,<velocity>)`).
- `DR` — канал ударних (10-й канал GM, ноти кодуються числовими кодами MIDI: `36` kick, `38` snare, `42` hi-hat тощо).

## Продуктивність на CPU

На 6 потоках CPU (`gemma-3-4b-it-Q4_K_M.gguf` + 2 GGUF-адаптери, контекст `4096`):
- холодний старт `llama-server` і завантаження обох LoRA: **~10 с**;
- обробка промпту (`prompt eval`): **~53.8 токен/с**;
- генерація: **~9.0 токен/с** (1024 токени ≈ 115 с).

## Навчання з нуля (GPU 12–16 ГБ VRAM)

Датасети `data_piano/` і `data_trio/` вже включено до репозиторію, але за потреби їх можна перезібрати з `amaai-lab/MidiCaps` без розпакування архіву на диск:

```bash
# Збирання датасету соло-фортепіано
python build_midicaps_parquet.py --output-dir ./data_piano --piano-only --max-bars 24

# Збирання датасету ансамблів (до 3 інструментів + ударні)
python build_midicaps_parquet.py --output-dir ./data_trio --max-instruments 3 --max-bars 20
```

Запуск QLoRA/rsLoRA-навчання (`train_on_responses_only`, `adamw_8bit`, `r=32`):

```bash
python train_gemma_midi.py --data-dir ./data_piano --output-dir ./gemma3_piano_lora
python train_gemma_midi.py --data-dir ./data_trio --output-dir ./gemma3_trio_lora
```

Після навчання конвертуйте папки адаптерів у GGUF за допомогою скрипту `convert_lora_to_gguf.py` із `llama.cpp` та помістіть їх у `./model/`.
