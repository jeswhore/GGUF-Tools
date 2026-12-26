# quant_pipeline_openvino.py — квантизация LLM (INT4/INT8) + бенчмарк tok/s на OpenVINO

Версия конвейера **без vLLM**: модель из transformers (HF) экспортируется в
**OpenVINO IR**, веса сжимаются через **NNCF weight-compression** (INT4/INT8,
group-wise), бенчмарк токенов/сек делается нативным рантаймом OpenVINO —
**openvino_genai.LLMPipeline** (fallback — optimum-модель на OpenVINO Runtime).

Подходит для **Intel CPU** (в т.ч. со **AMX** на Xeon SPR/Granite), **Intel GPU**
(Arc/Flex — ядра XMX) и гибрида (`--device AUTO`). Работает с любыми
текстовыми LLM, включая **MoE**: Qwen3-30B-A3B, Qwen3-Coder-30B-A3B,
Qwen3.5-27B-A3B, Mixtral, DeepSeek-V3, GLM-4.5 и т.п. — роутеры/гейты экспертов
автоматически исключаются из квантизации.

## Модель: `hf download` подходит?

Да, любой из трёх способов:

| Способ | Что передать в `--model` |
|---|---|
| Модель в кэше `hf download <org>/<name>` | просто `--model org/name` — скрипт найдёт снапшот в кэше (`~/.cache/huggingface/hub/models--org--name/snapshots/<sha>`); полностью офлайн — `HF_HUB_OFFLINE=1` |
| Знаете путь снапшота | `--model ~/.cache/huggingface/hub/models--org--name/snapshots/<sha>` |
| Скопировали/скачали модель в папку | `--model /path/to/model-dir` (внутри `config.json` + `*.safetensors`) |

Скрипт печатает, какой снапшот разрешён, перед началом работы. Формат весов —
обычный HF `safetensors`; конвертация в OpenVINO IR делается на лету.

## Установка

```bash
pip install -U "optimum-intel[openvino,nncf]"   # transformers, torch, openvino, nncf, optimum-intel
pip install openvino-genai                       # быстрый движок генерации для бенчмарка (рекомендуется)
```

Проверено на: optimum-intel 2.4.0, openvino 2026.5.1, nncf 3.5.0,
openvino-genai 2026.5.1, transformers 5.x. Поддержка Qwen3-MoE и Qwen3.5-MoE
встроена (patchers в optimum-intel). Python ≥ 3.10.

> Если модель — мультимодальная (Qwen3-VL/Omni и т.п.), скрипт остановится с
> подсказкой: он рассчитан на текстовые LLM.

## Быстрый старт

```bash
# 1) план без тяжёлых импортов (детект MoE, пресеты, движок)
python quant_pipeline_openvino.py --model Qwen/Qwen3.5-27B-A3B --dry-run

# 2) полный прогон: INT4 (группа 64) + бенчмарк + baseline «до сжатия»
python quant_pipeline_openvino.py --model Qwen/Qwen3.5-27B-A3B \
    --output-dir ./quant_out \
    --variants int4_g64,int4_g128,int4_g64_gptq \
    --bench-repeats 3 --bench-max-new-tokens 256 --bench-include-base

# 3) только квантизация (например, на одной машине; бенчмарк — на другой)
python quant_pipeline_openvino.py --model Qwen/Qwen3.5-27B-A3B --steps quantize

# 4) только бенчмарк уже собранных вариантов
python quant_pipeline_openvino.py --model Qwen/Qwen3.5-27B-A3B \
    --output-dir ./quant_out --steps bench --bench-include-base
```

## Пресеты квантизации

| Вариант | Что делает | Когда брать |
|---|---|---|
| `int4_g64` | INT4 asym, группа 64, без калибровки | **по умолчанию**: лучший баланс размер/скорость/качество на CPU/GPU |
| `int4_g128` | INT4 asym, группа 128 | чуть меньше оверхед масштабов, немного быстрее decode |
| `int4_g64_sym` | INT4 sym, группа 64 | для инференс-стеков, ожидающих симметричные веса |
| `int4_g64_gptq` | INT4 + **GPTQ**-компенсация ошибок (калибровка) | лучшее качество, нужна калибровка (~дольше) |
| `int4_g64_se` | INT4 + **scale estimation** NNCF | альтернатива GPTQ: качество почти как GPTQ, калибровка проще |
| `int8_sym` | INT8 sym, per-column | максимум decode-скорости при 2× сжатии (диск ~50% bf16) |

`--group-size` переопределяет группу для всех int4-вариантов; `--ratio 0.9`
оставляет 10% «чувствительных» слоёв в INT8 (встроенный backup-механизм NNCF).
`lm_head`/`embeddings` NNCF по умолчанию не трогает (`all_layers`).

## Как сохраняются MoE-характеристики

Роутеры не квантуются: в `ignored_scope` автоматически добавляются паттерны
`re:.*mlp\.gate$` (Qwen2/3 MoE, DeepSeek, GLM, OLMoE), `re:.*block_sparse_moe\.gate$`
(Mixtral), `re:.*\.router$`, `re:.*\.gating$`. Маршрутизация остаётся в полной
точности; эксперты (`gate_proj/up_proj/down_proj`) сжимаются. Отключить:
`--moe-no-protect`; добавить свои слои: `--ignore-extra "re:.*my_layer$,lm_head_2"`.

## Бенчмарк

- Движок **`genai`** (по умолчанию, если установлен `openvino-genai`): C++ цикл
  декодирования OpenVINO GenAI — это и есть «продакшн» скорость; метрики TTFT /
  tok/s берутся из встроенного `PerfMetrics` (токенизация/сэмплинг исключены).
- Движок **`optimum`**: generate() через transformers-стиль (медленнее decode,
  годится как верхняя оценка оверхеда питон-цикла).
- **Медиана** по `--bench-repeats × --bench-num-prompts` запускам; первый запуск
  — прогрев (компиляция IR), в статистику не попадает.
- Промпты: встроенные 6 ru/en, либо `--bench-prompts-file` (txt построчно,
  jsonl с полем `text|prompt`, json-массив).
- `--temperature 0` (по умолчанию) — жадная генерация: детерминированный замер.
- Chat-шаблон модели применяется автоматически (через токенизатор чекпойнта).
- Каждая стадия (квантизация и бенчмарк каждого варианта) живёт в **своём
  подпроцессе** — нет накопления памяти между вариантами.

## Результаты

```
quant_out/
├── int4_g64/            # OpenVINO IR: model.xml/model.bin + tokenizer + config.json
├── int4_g128/
├── int4_g64_gptq/
├── base/                # IR без сжатия (если --bench-include-base)
├── bench_results.json   # полные метрики: повторы, MoE-инфо, конфиги сжатия
├── bench_results.csv    # таблица для Excel/Sheets
└── best_variant.txt     # лучший вариант + готовый сниппет генерации
```

Пример итоговой таблицы:

```
Вариант            prefill tok/s  decode tok/s  vs base   размер, МБ  статус
int4_g64                 1834.2          41.5     2.86x        19.6  OK
int4_g128                1801.7          39.8     2.74x        19.8  OK
base                     1702.3          14.5        -         70.1  OK
```

(числа иллюстративные; реальные зависят от CPU/потоков/модели — для этого и
нужен `--bench-include-base`)

## Ключевые флаги

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--variants` | `int4_g64` | кома-список пресетов (см. таблицу выше) |
| `--steps` | `all` | `quantize` / `bench` / `all` |
| `--device` | `CPU` | устройство бенчмарка: `CPU`, `GPU`, `AUTO` |
| `--engine` | `auto` | `genai` (быстрый decode) / `optimum` |
| `--threads` | все ядра | `INFERENCE_NUM_THREADS` |
| `--group-size` | из пресета | переопределение группы (64/128/-1=per-column) |
| `--ratio` | `1.0` | доля весов в целевой точности (остальное — INT8) |
| `--dataset` | `wikitext2` | калибровка для gptq/se: имя HF-датасета или локальный jsonl/json/txt |
| `--num-samples` | `32` | сколько калибровочных примеров |
| `--max-seq-length` | `512` | длина калибровочных последовательностей |
| `--bench-repeats` | `3` | повторов замера (медиана) |
| `--bench-num-prompts` | `6` | промптов на прогон |
| `--bench-max-new-tokens` | `256` | длина генерации |
| `--bench-prompts-file` | встроенные | файл промптов (txt/jsonl/json) |
| `--bench-include-base` | выкл | baseline без сжатия → колонка «vs base» |
| `--temperature` | `0` | 0 = жадная генерация |
| `--ignore-extra` | — | доп. слои/паттерны в игнор |
| `--moe-no-protect` | выкл | не защищать роутеры MoE |
| `--local-files-only` | выкл | офлайн-режим (только кэш HF); либо `HF_HUB_OFFLINE=1` |
| `--force` | выкл | пересобрать вариант поверх существующего |
| `--log-level` | `warning` | подробность логов/прогресса NNCF/Optimum: `warning`, `info`, `debug` |
| `--dry-run` | — | план без torch/openvino |

## Советы по tok/s

- **CPU**: полная нагрузка ядрами даётся автоматически; на Xeon с AMX INT4
  декодирование MoE A3B-класса (активных ~3B) обычно измеряется десятками
  tok/s на 1 поток запроса. Сравнивайте всегда с `--bench-include-base`.
- **group_size 64 vs 128**: 128 даёт чуть меньше масштабов → чуть быстрее decode,
  64 — чуть лучше качество. Разница в tok/s обычно единицы процентов: решайте
  по качеству.
- **Гибридный MoE**: у A3B-моделей decode упирается в чтение весов активных
  экспертов — INT4 здесь даёт больший выигрыш, чем у плотных моделей.
- **`--device AUTO`**: если в системе есть iGPU/dGPU, OpenVINO сам распределит
  слои; для однозначного сравнения используйте чистые `CPU` или `GPU`.
- **KV-кэш**: в OpenVINO GenAI он paged по умолчанию; контекст ~независим от
  точности весов, экономия памяти даётся именно сжатием весов (~3.5–4× против
  bf16 при INT4).
- Качество после INT4 проверяйте на своих задачах; для большинства случаев
  `int4_g64_gptq` ≈ `int4_g64_se` > `int4_g64` > `int8_sym`.

## Отличия от версии с vLLM (quant_pipeline.py)

| Было (vLLM) | Стало (OpenVINO) |
|---|---|
| `llm-compressor` → compressed-tensors чекпойнты | NNCF → OpenVINO IR (model.xml/model.bin) |
| Ядра Marlin/Machete (NVIDIA Ampere/Hopper) | kernels OpenVINO: CPU (incl. AMX), Intel GPU (XMX) |
| бенчмарк через `vllm.LLM` | бенчмарк через `openvino_genai.LLMPipeline` + `PerfMetrics` |
| W4A16 (активации fp16) | weight-only INT4/INT8, активации в высокой точности |
| `--kv-cache-dtype fp8`, `--quantization-override` | не требуются: рантайм сам выбирает ядра |
| пресеты: awq/gptq-рецепты | пресеты: int4_g64/g128/sym, gptq, se, int8_sym |

Если нужен именно GPU-NVIDIA serving — используйте прежнюю версию
`quant_pipeline.py` (vLLM); этот скрипт — для OpenVINO-рантайма.

## Что проверено в песочнице (2 CPU, без GPU)

- `py_compile`, `--help`, `--dry-run` (детект MoE Qwen3-30B-A3B: 128 экспертов/8 активных).
- Полный прогон на крошечной модели: конвертация в IR, INT4 (группа 64) и INT8,
  baseline, генерация и метрики tok/s через openvino_genai; отчёты
  JSON/CSV/best_variant.txt.
- unit-тесты логики (пресеты, MoE/VLM-детект, агрегация метрик, промпты).
