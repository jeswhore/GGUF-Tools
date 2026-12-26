# Итоги доработки quant_awq.py

## Что было сделано

Полностью переписан скрипт квантизации нейросетей через AWQ с максимизацией скорости
обработки по токенам в секунду через machete-квантизацию, в стиле скрипта OpenVINO,
но БЕЗ использования библиотек OpenVINO и vLLM.

## Ключевые особенности

### 1. Две движка квантизации
- **autoawq**: классический AWQ (поддерживает модели до qwen3_moe/deepseek_v3)
- **gptqmodel**: AWQ через gptqmodel.quantization.awq (новые архитектуры: qwen3_5, qwen3_next, qwen4_exp, qwen4_moe)
- **auto**: автоматический выбор (autoawq если поддерживается, иначе gptqmodel)

### 2. Семь backend'ов для инференса
- **machete**: максимум tok/s на NVIDIA Hopper (SM90, H100/H200), Linux, JIT-сборка ядра
- **marlin**: Ampere SM80+, быстрые W4A16 без JIT-сборки
- **gemm**: классический AWQ GEMM (CUDA/Triton)
- **gemv**: batch-1 decode, старые GPU (SM75+)
- **gemv_fast**: batch-1 decode, int16-упаковка
- **auto**: gptqmodel выберет лучшее ядро под GPU
- **torch_awq**: портативный torch-деквант (CPU/отладка)

### 3. Оптимизация: общие веса для всех backend'ов
Ключевая идея: machete/marlin/gemm читают ОДИН И ТОТ ЖЕ AWQ GEMM-чекпоинт и
переупаковывают его при загрузке (quantization_config.backend в config.json).
Поэтому веса квантизируются один раз на комбинацию (bits, group_size),
а каждый бенчмарк-вариант меняет только backend.

### 4. Защита MoE-роутеров
Автоматическое обнаружение MoE-архитектур и защита роутеров/гейтов от квантизации:
- mlp.gate, block_sparse_moe.gate, mlp.router, router, gating, experts.gate
- lm_head, embed_tokens также защищены

### 5. Мультимодальная поддержка
Обнаружение VLM-архитектур (ForConditionalGeneration) и бенчмарк только по тексту (input_ids).

### 6. Бенчмарк tok/s
- Pre-fill и decode tok/s через transformers AutoModel.from_pretrained
- Замер TTFT (time to first token), TPOT (time per output token)
- Прогревочные запуски, медианы по повторам
- Сравнение с baseline (без квантизации) через --bench-include-base

### 7. Отчёты
- awq_results.json: полный результат с метаданными
- awq_results.csv: таблица для анализа
- best_variant.txt: лучший вариант с примером кода для запуска генерации

### 8. Dry-run режим
Показывает план без тяжёлых импортов (torch/transformers/awq/gptqmodel).

## Примеры использования

```bash
# План без тяжёлых импортов
python quant_awq.py --model Qwen/Qwen3-30B-A3B --dry-run

# Полный прогон: AWQ int4 g64 + бенчмарк machete/marlin/gemm + baseline
python quant_awq.py --model Qwen/Qwen3-30B-A3B \
    --output-dir ./awq_out \
    --variants awq_b4_g64_machete,awq_b4_g64_marlin,awq_b4_g64_gemm \
    --bench-repeats 3 --bench-max-new-tokens 256 --bench-include-base

# Только квантизация / только бенчмарк
python quant_awq.py --model <путь> --steps quantize
python quant_awq.py --model <путь> --steps bench

# Бенчмарк внешнего AWQ-чекпоинта
python quant_awq.py --model <путь> --steps bench \
    --bench-model-path ./my_awq_model --variants awq_b4_g64_machete
```

## Требования

```bash
pip install -U transformers accelerate safetensors
pip install autoawq                # движок квантизации AWQ
pip install -U gptqmodel           # awq-ядра для transformers 5.x (machete/marlin/gemm)
# machete: только Linux + NVIDIA Hopper (SM90); CUDA toolkit (nvcc) для JIT-сборки
```

## Верификация

✅ Синтаксис Python корректен
✅ Dry-run работает для MoE-моделей (Qwen4-35B-A3B)
✅ Обнаружение MoE: 41 роутер защищён
✅ Обнаружение мультимодальных моделей
✅ Выбор движка: autoawq для qwen3_moe, gptqmodel для qwen4_moe
✅ Исключения: lm_head, embed_tokens, MoE-роутеры корректно определяются
✅ Все 13 вариантов и 7 backend'ов доступны
✅ Структура скрипта полная (24 ключевые функции)

## Отличия от исходного скрипта

Исходный quant_awq.py был простым скриптом для квантизации через AutoAWQ.
Новая версия:
- Пайплайн в стиле quant_pipeline_openvino.py (варианты, этапы, отчёты)
- Движки квантизации: autoawq + gptqmodel (fallback для новых архитектур)
- Бенчмарк tok/s через transformers с выбором backend (machete/marlin/gemm)
- Оптимизация: общие веса для всех backend'ов (квантизация один раз)
- Защита MoE-роутеров, мультимодальная поддержка
- Полные отчёты (JSON/CSV/best_variant.txt)
- Dry-run режим
- БЕЗ OpenVINO и vLLM (как требовалось)
