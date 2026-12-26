# quant_pipeline.py — многократная квантизация safetensors-модели + бенчмарк tok/s

Конвейер для локальных моделей формата **safetensors** (любая архитектура, включая
**MoE**: Qwen3-30B-A3B / Qwen3-Coder-30B-A3B, «Qwen4 27B A3B», Mixtral, DeepSeek-V2/V3,
GLM-4-MoE и т.п.):

1. **Квантизация** — несколько рецептов **W4A16** подряд (каждый — независимая копия
   из исходной FP16/BF16 модели) через `llm-compressor`:
   - `awq_gptq_w4a16` — **AWQ** (сглаживание активаций, `duo_scaling`) + **GPTQ**
     (компенсация ошибок по Гессе). Самое высокое качество, две калибровки.
   - `awq_w4a16` — AWQ + квантование. Официальный рецепт llm-compressor для
     Qwen3-30B-A3B. Быстрая калибровка.
   - `gptq_w4a16` — чистый GPTQ. Самая быстрая калибровка.
2. **Бенчмарк** — каждый вариант запускается в **vLLM**, меряются **токены/сек**
   (decode, фиксированная длина генерации, несколько повторов, берётся медиана).
   Опционально замеряется и исходная модель (`--bench-include-base`) — чтобы увидеть
   фактическое ускорение «до/после». Итог: ранжирование, `bench_results.json/csv`,
   `best_variant.txt`, готовая команда `vllm serve`.

Формат результата — **compressed-tensors** (`pack-quantized`, INT4-веса в
safetensors, ~4× сжатие против FP16). vLLM исполняет такие чекпойнты ядром
**Marlin** (Ampere/Ada, SM 8.0–8.9) или **Machete** (Hopper, SM 9.0) автоматически;
оба дают почти «идеальные» **~3.9×** ускорения декодирования при малых/средних
батчах и **до 2.8×** end-to-end. Принудительно задать ядро можно через
`--quantization-override` (`gptq_marlin`, `awq_marlin`, `machete`).

---

## Требования

| Что | Значение |
|---|---|
| GPU | NVIDIA. Marlin: compute capability ≥ 8.0 (A100, A6000, RTX 30xx/40xx, A10). Machete: Hopper (H100/H200). |
| RAM/VRAM | На этапе калибровки модель целиком грузится с `device_map` (для больших MoE рекомендован `--device-map auto_offload`). |
| Python | ≥ 3.10 |
| Библиотеки | `torch`, `transformers`, `llmcompressor`, `compressed-tensors`, `datasets`, `accelerate`; для бенчмарка — `vllm`. |

Сигнатуры проверены на **llmcompressor 0.15.0 + compressed-tensors 0.20.1**
(транспортные пути импортов подстраиваются под другие версии автоматически).

```bash
pip install torch llmcompressor compressed-tensors transformers accelerate datasets
pip install vllm            # отдельным шагом: тянет свой torch/CUDA
```

## Быстрый старт (MoE 27B/A3B)

```bash
# 1) посмотреть план без импорта тяжёлых библиотек
python quant_pipeline.py --model /path/to/Qwen3-30B-A3B --dry-run

# 2) полный прогон: 3 варианта W4A16 + бенчмарк + ранжирование
python quant_pipeline.py --model /path/to/Qwen3-30B-A3B \
    --output-dir ./quant_out \
    --num-calibration-samples 256 --max-seq-length 512 \
    --bench-repeats 3 --bench-max-new-tokens 256

# 3) только квантизация (например, на одной машине, бенчмарк — на другой)
python quant_pipeline.py --model /path/to/Qwen3-30B-A3B \
    --recipes awq_gptq_w4a16 --steps quantize

# 4) только бенчмарк уже собранных вариантов + baseline исходной модели
python quant_pipeline.py --model /path/to/Qwen3-30B-A3B \
    --output-dir ./quant_out --steps bench --bench-include-base
```

Калибровочный датасет по умолчанию — `perfectblend` (как в официальных примерах).
Локальный файл тоже подойдёт: `--dataset /path/calib.jsonl` (jsonl/json/csv/txt с
полем `text`, либо папка-датасет). Формат jsonl:

```json
{"text": "Объясни, как работает MoE-архитектура."}
```

## Как сохраняются MoE-характеристики

- Роутеры экспертов **не квантуются**: в игнор-лист автоматически попадают
  `re:.*mlp\.gate$` (Qwen/DeepSeek/GLM/OLMoE), `re:.*block_sparse_moe\.gate$`
  (Mixtral), `re:.*\.router$`, `re:.*\.gating$`. Логика маршрутизации остаётся в
  BF16 — поведение MoE не меняется.
- Эксперты **квантуются** (цель `Linear` накрывает `gate_proj/up_proj/down_proj`
  всех экспертов и shared-эксперта).
- `oneshot` вызывается с `moe_calibrate_all_experts=True` (параметр v0.15):
  калибровочные токены прогоняются через всех экспертов.
- `lm_head` и `embed_tokens` всегда в игноре (стандарт официальных рецептов).
- Доп. игноры: `--ignore-extra "re:.*my_layer$,lm_head_2"`.

## Ключевые флаги

| Флаг | По умолчанию | Описание |
|---|---|---|
| `--recipes` | все 3 | кома-список: `awq_gptq_w4a16,awq_w4a16,gptq_w4a16` |
| `--group-size` | 128 | 128 — рекомендовано для Marlin; 64 — сильнее сжатие, но медленнее decode; размер группы обязан делить размерности слоёв |
| `--num-calibration-samples` | 256 | как в официальном MoE-примере |
| `--max-seq-length` | 512 | длина калибровочных последовательностей |
| `--device-map` | `auto` | для больших MoE на ограниченной VRAM: `auto_offload` |
| `--steps` | `all` | `quantize` / `bench` / `all` |
| `--bench-repeats` | 3 | повторов замера, берётся медиана |
| `--bench-include-base` | выкл | добавить исходную модель как baseline |
| `--kv-cache-dtype` | auto | `fp8` — экономия KV-памяти (Hopper/Ada) → больше контекст/батч |
| `--quantization-override` | авто | форс ядра: `gptq_marlin` / `awq_marlin` / `machete` |
| `--allow-cpu` | выкл | отладка квантизации без GPU (AWQ-путь на CPU автоматически включает обход пиннинга памяти) |
| `--dry-run` | — | показать план (детект MoE/VLM, игнор-лист, варианты) без torch/vllm |

## Результаты

```
quant_out/
├── quantized/
│   ├── awq_gptq_w4a16/     # compressed-tensors, safetensors, config.json c quantization_config
│   ├── awq_w4a16/
│   └── gptq_w4a16/
├── bench_results.json      # полные метрики, повторы, GPU, best
├── bench_results.csv       # таблица для Excel/Sheets
└── best_variant.txt        # лучший вариант + команда vllm serve
```

В конце печатается таблица:

```
Вариант                       decode tok/s  prefill tok/s   vs база  статус
awq_gptq_w4a16                       812.4         5210.0     3.71x  OK
awq_w4a16                            801.9         5105.3     3.66x  OK
base_fp16                            219.0         4950.7     1.00x  OK
```

## Почему это даёт максимум tok/s

- **W4A16** — минимально возможный трафик памяти на веса при сохранении 16-бит
  активаций: decode упирается в чтение весов, поэтому потолок ≈ 4× против FP16
  (подтверждённый максимум ядра Marlin — 3,87× при батчах до 16–32).
- **group=128, symmetric** — ровно та раскладка весов, под которую заточены
  Marlin/Machete (пресет `W4A16` compressed-tensors).
- **vLLM сам выбирает ядро**: Marlin на Ampere/Ada, Machete на Hopper (там он
  быстрее Marlin на больших батчах/prefill, +29–42% в serving).
- Каждый бенчмарк живёт в **своём подпроцессе** — нет утечек CUDA-памяти между
  вариантами, повторов чистые.

## Известные особенности / неполадки

- **`group_size` должен делить размерности всех квантуемых слоёв**. Реальные
  модели (hidden 2048–8192, expert-intermediate 768/896…) кратны 128. Для крошечных
  тестовых моделей подберите `--group-size` (например 16) или используйте
  `--bypass-divisibility-checks` (валидация отключается, но observer всё равно
  требует делимости — флаг не спасает от не кратных размеров).
- **AWQ на CPU**: в llmcompressor 0.15 сглаживание AWQ вызывает `pin_memory()`,
  требующий CUDA. Скрипт автоматически отключает пиннинг при отсутствии GPU
  (только для CPU-режима; на GPU поведение библиотеки не трогается).
- **OOM при калибровке** большого MoE: `--device-map auto_offload`
  (официальный способ из примера Qwen3-MoE) и/или `--batch-size 1`.
- **AWQ «зависает» на больших MoE** — известная проблема старых версий
  (llm-compressor issue #1406): обновите `pip install -U llmcompressor` либо
  используйте рецепт `gptq_w4a16`.
- **Бенчмарк**: `vllm serve`/`LLM` сам определяет формат чекпойнта; если нужен
  конкретный кернел — `--quantization-override machete` и т.п. Несовместимое
  сочетание (например, Machete не-Hopper GPU) vLLM сообщит при загрузке.

## Что проверено в песочнице (без GPU)

- `py_compile`, `--help`, `--dry-run` (детект MoE по config.json, план, коды выхода).
- 31 unit-тест логики (детект MoE/VLM, игнор-листы, имена вариантов, схемы
  group 128/16, фильтры kwargs на реальных классах llmcompressor, отчёты
  JSON/CSV/best, таблица с «vs база»).
- **Полный прогон квантизации** на крошечной модели в CPU-режиме: все три рецепта
  собрали чекпойнты `pack-quantized` (INT4, group), `transformers` загружает их и
  генерирует. Исполнение под vLLM (этап bench) требует машины с GPU — в песочнице
  проверен код до точки инициализации vLLM (нет vllm → чистое сообщение и exit 2).

## Источники рецептов

- Официальный пример llm-compressor «AWQ для Qwen3-30B-A3B (MoE, DDP)»:
  `github.com/vllm-project/llm-compressor/blob/main/examples/awq/qwen3_moe_example_ddp.py`
  (`AWQModifier()` + `QuantizationModifier(scheme="W4A16", targets=["Linear"],
  ignore=["lm_head", "re:.*mlp.gate$"])`).
- Пример 4-бит Qwen3-27B (AWQ→GPTQ, `duo_scaling`):
  `docs.vllm.ai/projects/llm-compressor/en/latest/key-models/qwen3.8/27b/4bit-example`.
- Kernel-логика vLLM: `docs.vllm.ai/en/latest/features/quantization`.
