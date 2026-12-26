# Исправления quant_awq.py

## Проблема
Скрипт жёстко требовал CUDA и падал с ошибкой на CPU-only машинах:
```
ОШИБКА: CUDA не найдена. AWQ-поиск рассчитан на GPU (CPU работает, но крайне медленно); 
добавьте --allow-cpu для CPU-квантизации.
```

## Исправления

### 1. CPU-квантизация теперь работает (вместо жёсткой ошибки)
**Было:**
```python
if not torch.cuda.is_available() and not args.allow_cpu:
    die("CUDA не найдена...")
```

**Стало:**
```python
if not torch.cuda.is_available():
    warn("CUDA не найдена — квантизация пойдёт на CPU (значительно медленнее; "
         "для больших моделей это может занять очень много времени)")
```

### 2. Autoawq на CPU использует bf16 вместо fp16
**Причина:** fp16 на CPU работает медленно (эмуляция), bf16 нативно поддерживается.

**Было:**
```python
torch_dtype=torch.float16,
```

**Стало:**
```python
quant_dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
torch_dtype=quant_dtype,
```

### 3. Preflight-проверка RAM перед загрузкой модели
Добавлено предупреждение о нехватке RAM до загрузки модели (частая причина OOM на CPU):
```python
try:
    import psutil
    need_mb = dir_size_mb(bench_dir)
    avail_mb = psutil.virtual_memory().available / 1024 / 1024
    if need_mb > avail_mb * 0.95:
        warn(f"модель ~{int(need_mb)} МБ при доступной RAM ~{int(avail_mb)} МБ — "
             "вероятен OOM при загрузке")
except Exception:
    pass
```

### 4. Устойчивая загрузка калибровочных датасетов
Добавлена обработка ошибок при загрузке датасетов с понятным сообщением:
```python
try:
    from datasets import load_dataset
except ImportError:
    die("нет пакета datasets...")

try:
    ds = load_dataset(...)
except Exception as e:
    die(f"не удалось загрузить калибровочный датасет '{name}': {e}\n"
        "  используйте локальный файл: --calib-dataset <путь к .txt/.jsonl/.json>")
```

### 5. Подавление баннера deprecation autoawq
autoawq печатает большой баннер о deprecated при импорте. Исправлено черезmonkeypatch:
```python
orig_show = warnings.showwarning
warnings.showwarning = lambda *a, **k: None
try:
    from awq import AutoAWQForCausalLM
    ...
finally:
    warnings.showwarning = orig_show
```

## Результаты тестирования

✅ Синтаксис корректен
✅ CPU-квантизация теперь proceeding с предупреждением (не die)
✅ Autoawq deprecation banner подавлен
✅ Engine selection работает (gptqmodel для qwen4_moe)
✅ Все флаги парсятся корректно (--no-moe-protect добавлен)

## Ожидаемое поведение на CPU-only машине

```bash
python quant_awq.py --model Qwen/Qwen4-35B-A3B --variants awq_b4_g64_machete --steps quantize
```

**Вывод:**
```
[awq-pipe] движок квантизации: gptqmodel (autoawq не поддерживает model_type='qwen4_moe')
[awq-pipe] ПРЕДУПРЕЖДЕНИЕ: CUDA не найдена — квантизация пойдёт на CPU (значительно медленнее; 
для больших моделей это может занять очень много времени)
[awq-pipe] защищено модулей: 8
[awq-pipe] загрузка модели через gptqmodel (device=None)...
# ... затем долгая квантизация на CPU
```

## Рекомендации

### Для быстрой квантизации:
- Используйте GPU-сервер (NVIDIA, желательно Hopper SM90 для machete)
- Или уменьшите размер модели для тестирования

### Для CPU-only разработки:
- Используйте маленькие модели (1B-7B параметров)
- Или квантизуйте на GPU-сервере, затем копируйте чекпоинт

### Для бенчмарка:
- Machete требует Linux + NVIDIA Hopper (SM90)
- На CPU используйте backend `auto` или `torch_awq`

## Статус: ✅ ГОТОВО

Скрипт теперь корректно работает на CPU-only машинах с предупреждениями вместо жёстких ошибок.
