# quant_py

Набор standalone-скриптов для работы с квантованными моделями в формате GGUF: структурное слияние, распаковка в HF/safetensors, расширение словаря и расширение ширины модели.

Все операции по возможности выполняются без деквантования/переквантования существующих весов и без промежуточных файлов. Существующие тензоры копируются байт-в-байт, чтобы сохранять исходную квантизацию и избежать раздувания.

## Состав проекта

- `gguf_structural_merge.py` — структурное слияние двух GGUF (в т.ч. MoE) в один файл.
- `gguf_to_safetensors.py` — распаковка одного GGUF в папку HF-чекпойнта (`safetensors` + конфиги/токенизатор/метаданные).
- `gguf_vocab_expand.py` — расширение словаря (`n_vocab`) GGUF.
- `gguf_width_expand.py` — расширение ширины модели (`embedding_length` / `n_embd`) GGUF.

## Требования

- Python 3.10+ (рекомендуется использовать текущий venv проекта).
- Общие зависимости:
  - `gguf`
  - `numpy`
- Для `gguf_to_safetensors.py` дополнительно:
  - `torch`
  - `safetensors`
  - опционально `tokenizers` (обычно ставится вместе с `transformers`)

Установка зависимостей:

```bash
pip install gguf numpy torch safetensors
```

## Общие принципы

- Скрипты работают с одним GGUF-файлом (для merge — с двумя входными GGUF).
- Запись выполняется потоково (тензор за тензором), поэтому пиковое потребление RAM обычно близко к размеру одного тензора, а не всей модели.
- Перед записью полезно запускать `--dry-run` (где поддерживается), чтобы увидеть план изменений.
- Для операций расширения/слияния итоговая модель обычно требует дообучения (fine-tuning/annealing), особенно при нетривиальной адаптации.

## 1. Структурное слияние GGUF — `gguf_structural_merge.py`

Сливает два квантованных GGUF в один выходной GGUF без деквантования и промежуточных файлов.

### Стратегии

- `stack` (по умолчанию) — добавляет совместимые слои донора к базе (в конец или через `--interleave`), перенумеровывает `blk.N`, обновляет `block_count`.
- `union` — берёт базу целиком и добавляет только не-слойные уникальные тензоры донора; уникальные слои донора пропускаются.

### Ключевые возможности

- Проверка совместимости слоёв по обязательным тензорам/формам.
- `--adapt` — адаптация слоёв донора под архитектуру базы:
  - byte-to-byte копирование совместимых тензоров;
  - сборка fused-тензоров из компонент донора;
  - синтез недостающих тензоров (нормы/проекции по правилам скрипта);
  - перенос MTP-слоя базы в конец;
  - продление послойных KV-массивов метаданных.
- Кросс-ширинная адаптация при разном `embedding_length` (только вместе с `--adapt`, `stack`): паддинг/усечение по ширине, свёртка MoE-экспертов в плотную FFN (`--collapse avg|top`). Режим экспериментальный.
- `--force` — разрешить разные токенизаторы (разное число токенов); словарь и output берутся от базы.
- `--require-same-arch` — запретить слияние при разной архитектуре.
- `--dry-run` — только план.

### Использование

```bash
python gguf_structural_merge.py BASE.gguf DONOR.gguf -o merged.gguf
python gguf_structural_merge.py BASE.gguf DONOR.gguf -o merged.gguf --strategy stack --interleave
python gguf_structural_merge.py BASE.gguf DONOR.gguf -o merged.gguf --adapt
python gguf_structural_merge.py BASE.gguf DONOR.gguf -o merged.gguf --adapt --force
python gguf_structural_merge.py BASE.gguf DONOR.gguf -o merged.gguf --dry-run
```

Важные аргументы:

- `--base {a,b}` — какая модель считается базовой (метаданные/словарь/output).
- `--stack-from N --stack-to M` — диапазон слоёв донора для `stack`.
- `--collapse {avg,top}` — способ свёртки MoE при кросс-ширинной адаптации.

## 2. GGUF -> safetensors/HF — `gguf_to_safetensors.py`

Распаковывает один GGUF в папку формата Hugging Face: шарды `*.safetensors`, `model.safetensors.index.json`, `config.json`, файлы токенизатора (по возможности), `generation_config.json`, `gguf_metadata.json`, `conversion_report.json`.

### Режимы

- `--quant dequant` (по умолчанию) — деквантизация весов в float (`bf16` по умолчанию для деквантизованных тензоров). Подходит для загрузки в `transformers`, но размер существенно больше.
- `--quant raw` — сохраняет сырые GGML-блоки как `uint8` под HF-именами + sidecar `gguf_raw_weights.json` (v2). Размер папки близок к исходному GGUF. Предназначено для обратной конвертации через `convert_hf_to_gguf` (патч gguf-py/base.py, деквантизация на лету при чтении).
- `--legacy-raw` — старый raw-формат (GGUF-имена, sidecar v1, `hf_name_mapping.json`, trust-remote-code shim).

### Ключевые возможности

- Маппинг имён GGUF -> HF:
  - специальная поддержка `qwen35moe` (Qwen3.5/Qwen3.5-MoE);
  - поддержка `qwen2moe` / `qwen3moe`;
  - generic-обратный маппинг для других архитектур (несопоставленные имена остаются с предупреждением).
- `--ref-repo` / `--config-json` / `--tokenizer-from` — использовать оригинальные config/tokenizer/generation config и получить отчёт полноты.
- `--layout {auto,reference,text-only}` — раскладка имён для `qwen35moe`.
- `--dry-run` — план/оценка размера без записи.
- `--verify` — проверка записанных шардов (имена/формы/dtype).
- `--tensors ...` — конвертировать только выбранные тензоры (fnmatch по GGUF-именам).

### Использование

```bash
python gguf_to_safetensors.py -i model.gguf -o out_dir --dry-run
python gguf_to_safetensors.py -i model.gguf -o out_dir
python gguf_to_safetensors.py -i model.gguf -o out_raw --quant raw
python gguf_to_safetensors.py -i model.gguf -o out_dir --ref-repo Qwen/Qwen3.5-397B-A17B
python gguf_to_safetensors.py -i model.gguf -o out_dir --dtype f32 --keep-gguf-names --tensors "blk.0.*"
```

Примечания:

- Для Qwen3.5 GGUF обычно содержит только текстовую часть (без vision/mtp). Полная мультимодальная загрузка требует оригинальных vision-весов.
- `--quant raw` не эквивалентен обычному float-чекпойнту для прямой загрузки в стандартный `transformers` без специального пути.

## 3. Расширение словаря GGUF — `gguf_vocab_expand.py`

Расширяет `n_vocab` у квантованной GGUF-модели: добавляет токены в tokenizer и расширяет `token_embd.weight` / `output.weight` (если есть).

### Особенности

- Без деквантования и переквантования существующих весов.
- Новые строки эмбеддингов инициализируются:
  - `--init copy` (по умолчанию) — байт-копия строки-донора (`<unk>`, `<pad>` и т.п.);
  - `--init mean` — среднее существующих строк (если для типа кванта доступен квантайзер в gguf-py; иначе fallback на copy).
- Обновляет `*.vocab_size` в метаданных.
- Если в тензорах уже есть свободные строки, физический размер может почти не вырасти.

### Использование

```bash
python gguf_vocab_expand.py model.gguf --add 256
python gguf_vocab_expand.py model.gguf --align 256
python gguf_vocab_expand.py model.gguf --tokens-from donor.gguf
python gguf_vocab_expand.py model.gguf --target 152192 --init mean
python gguf_vocab_expand.py model.gguf --add 64 --dry-run
```

Полезные аргументы:

- `--tokens-file` — добавить токены из текстового файла (по одному на строку).
- `--donor-token` — выбрать токен/ID-строку донора для `copy`.
- `--token-type` — тип добавляемых токенов.
- `--in-place` — заменить исходный файл (используется временный файл и безопасная замена).

После расширения словаря новые токены нужно дообучить (обычно через fine-tuning embeddings/output/lm_head).

## 4. Расширение ширины GGUF — `gguf_width_expand.py`

Расширяет `embedding_length` (`n_embd`) квантованной GGUF-модели методом zero-init widening (Net2Net / LLaMA Pro).

### Особенности

- Новые нейроны инициализируются нулями, поэтому сразу после операции функция модели сохраняется.
- Существующие весовые блоки копируются байт-в-байт.
- Расширяются только релевантные оси тензоров (вход/выход/1D-нормы по таблице правил); неподходящие тензоры не трогаются.
- Для квантизованных тензоров при расширении по входной оси `delta` должна быть кратна `block_size` (частый случай — кратность 256).
- Потоковая запись чанками, низкое потребление RAM.
- По умолчанию выполняется побайтовая проверка результата (`--no-verify` для отключения).

### Использование

```bash
python gguf_width_expand.py model.gguf --target 8192
python gguf_width_expand.py model.gguf --add 256
python gguf_width_expand.py model.gguf --align 256
python gguf_width_expand.py model.gguf --add 256 --dry-run
python gguf_width_expand.py model.gguf --add 64 --expand "attn_q_a.weight:0"
```

Примечание: после zero-init widening модель обычно требует дообучения, чтобы новая ширина дала практическую пользу.

## Ограничения и предупреждения

- Скрипты ориентированы на GGUF и низкоуровневую структуру тензоров; перед работой с ценными моделями делайте резервную копию.
- `gguf_structural_merge.py`: слияние моделей с разной шириной/токенизатором/архитектурой возможно не всегда; читайте диагностику и используйте `--dry-run`.
- `gguf_to_safetensors.py`: деквантизация (`dequant`) увеличивает размер; raw-режим предназначен для специальных сценариев.
- `vocab/width expand`: операции меняют геометрию модели — downstream-конфиги/скрипты обучения должны использовать новые значения (`n_vocab` / `embedding_length`).

## Структура репозитория

```text
.
├── gguf_structural_merge.py   # Слияние двух GGUF
├── gguf_to_safetensors.py     # Конвертация GGUF -> safetensors/HF
├── gguf_vocab_expand.py       # Расширение словаря GGUF
├── gguf_width_expand.py       # Расширение ширины GGUF
└── .gitignore
```
