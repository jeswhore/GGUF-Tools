#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quant_pipeline.py — многократная квантизация локальной safetensors-модели (любая
архитектура, включая MoE) с последующим бенчмарком скорости в vLLM (токены/сек).

Что делает:
  1. QUANTIZE: прогоняет несколько рецептов W4A16 (каждый — независимая квантизация
     из исходной FP16/BF16 модели) через llm-compressor:
       * awq_gptq_w4a16 — AWQ (сглаживание активаций) + GPTQ (компенсация ошибок);
       * awq_w4a16      — AWQ + квантование (быстрая калибровка, официальный MoE-рецепт);
       * gptq_w4a16     — чистый GPTQ (быстрая калибровка).
     Роутеры экспертов MoE (mlp.gate / block_sparse_moe.gate / router) и lm_head
     остаются в исходной точности — MoE-характеристики сохраняются; эксперты
     квантизуются (Linear). Результат — compressed-tensors (safetensors, ~4x сжатие).
  2. BENCH: запускает каждый вариант в vLLM и меряет токены/сек (decode-генерация
     фиксированной длины), включая опциональный baseline исходной модели. Каждый
     вариант бенчмарка/квантизации живёт в своём подпроцессе — без утечек памяти
     между запусками. Итог: ранжирование по tok/s, JSON/CSV-отчёт, рекомендация.

  Ядра исполнения выбирает vLLM автоматически: Marlin (Ampere/Ada, SM80/86/89)
  или Machete (Hopper, SM90) — оба дают почти «идеальные» ~3.9x на decode
  при малых/средних батчах. Принудительно задать ядро можно флагом
  --quantization-override (gptq_marlin / awq_marlin / machete).

Проверено на llmcompressor==0.15.0, compressed-tensors==0.20.1 (сигнатуры сняты
с установленной библиотеки), рецепты соответствуют официальным примерам
llm-compressor для Qwen3-30B-A3B (MoE) и Qwen3-27B.

Примеры:
  python quant_pipeline.py --model /path/to/Qwen3-30B-A3B --output-dir ./out
  python quant_pipeline.py --model ./model --recipes gptq_w4a16 --steps quantize
  python quant_pipeline.py --model ./model --steps bench --bench-include-base
  python quant_pipeline.py --model ./model --dry-run
"""

import argparse
import csv
import gc
import inspect
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from typing import Dict, List, Optional

# ────────────────────────────── константы ──────────────────────────────

RECIPES = ("awq_gptq_w4a16", "awq_w4a16", "gptq_w4a16")
DEFAULT_GROUP_SIZE = 128  # пресет W4A16 compressed-tensors: group=128 (идеально для Marlin)

# lm_head и эмбеддинги не квантуем (стандарт официальных рецептов)
BASE_IGNORES = ["lm_head", "re:.*embed_tokens$"]
# роутеры экспертов MoE остаются FP16/BF16 — сохраняются MoE-характеристики
ROUTER_IGNORES = [
    "re:.*mlp\\.gate$",                # Qwen3-MoE, DeepSeek-V2/V3, GLM-4-MoE, OLMoE
    "re:.*block_sparse_moe\\.gate$",   # Mixtral
    "re:.*\\.router$",                 # Granite/Phoenix MoE
    "re:.*\\.router\\.linear$",        # редкие роутеры с проекцией
    "re:.*\\.gating$",                 # старые Switch/MoE-архитектуры
]
# визуальные башни VLM не трогаем (скрипт ориентирован на текстовую часть)
VLM_IGNORES = ["re:visual.*", "re:model\\.visual.*"]

MOE_CONFIG_KEYS = (
    "num_experts", "num_local_experts", "n_routed_experts", "num_routed_experts",
    "moe_num_experts", "routed_expert_count", "num_experts_per_tok",
    "moe_intermediate_size", "n_shared_experts", "shared_expert_intermediate_size",
    "decoder_sparse_step", "moe_top_k",
)

DEFAULT_PROMPTS = [
    "Объясни, как работает квантизация нейросетей, простыми словами.",
    "Write a Python function that merges two sorted lists.",
    "Расскажи краткую историю появления трансформеров в машинном обучении.",
    "Summarize the plot of Hamlet in five sentences.",
    "Посчитай, сколько будет 17 * 23, и объясни шаги.",
    "List three practical uses of MoE (mixture of experts) architectures.",
    "Составь план статьи про ускорение инференса LLM на одной видеокарте.",
    "Translate to French: The weather is nice today, let's go for a walk.",
    "Напиши SQL-запрос: топ-10 клиентов по сумме заказов за 2025 год.",
    "Explain the difference between GPTQ and AWQ quantization methods.",
    "Придумай пять идей для проекта по автоматизации рутины в офисе.",
    "What are the main trade-offs of 4-bit weight quantization?",
    "Сделай краткое резюме текста: квантизация снижает объём памяти и ускоряет декодирование.",
    "Write a haiku about GPUs crunching matrices at night.",
    "Почему при батче 1 декодирование ограничено пропускной способностью памяти?",
    "Give a step-by-step plan to benchmark tokens per second with vLLM.",
]


# ────────────────────────────── утилиты ──────────────────────────────

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] WARNING: {msg}", flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def read_config(model_path: str) -> Dict:
    """Читает config.json чистым json (без transformers) — работает и в dry-run."""
    cfg_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(cfg_path):
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def detect_moe(config) -> Dict:
    """Определяет MoE/VLM-признаки. config — dict (config.json) или объект AutoConfig."""
    def get(key, default=None):
        if isinstance(config, dict):
            return config.get(key, default)
        return getattr(config, key, default)

    archs = get("architectures") or []
    if isinstance(archs, str):
        archs = [archs]

    signals = []
    for key in MOE_CONFIG_KEYS:
        val = get(key)
        if val is not None:
            signals.append(f"{key}={val}")

    name_hint = any(
        any(t in a.lower() for t in ("moe", "mixtral", "sparse", "switch"))
        for a in archs
    )
    if name_hint:
        signals.append("architecture-name-hint")

    is_moe = bool(signals)
    is_vlm = any(
        t in a for a in archs
        for t in ("ForConditionalGeneration", "Vision", "VL", "Omni")
    )
    max_pos = get("max_position_embeddings") or get("max_sequence_length")
    return {
        "is_moe": is_moe,
        "is_vlm": bool(is_vlm),
        "signals": signals,
        "architectures": archs,
        "max_position_embeddings": max_pos,
    }


def build_ignore_list(moe: Dict, protect_moe: bool = True,
                      extra: Optional[List[str]] = None) -> List[str]:
    """Список игноров: lm_head/embeddings + роутеры MoE + visual (VLM) + пользовательские."""
    ignores = list(BASE_IGNORES)
    if protect_moe:
        ignores += ROUTER_IGNORES
    if moe.get("is_vlm"):
        ignores += VLM_IGNORES
    if extra:
        ignores += extra
    # убираем дубли, сохраняя порядок
    seen, out = set(), []
    for item in ignores:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def variant_name(recipe: str, group_size: int) -> str:
    suffix = "" if group_size == DEFAULT_GROUP_SIZE else f"_g{group_size}"
    return recipe + suffix


def filter_kwargs_by_signature(func, kwargs: Dict, what: str) -> Dict:
    """Оставляет только kwargs, входящие в сигнатуру func (совместимость версий)."""
    try:
        params = set(inspect.signature(func).parameters.keys())
    except (TypeError, ValueError):
        return dict(kwargs)
    dropped = {k: v for k, v in kwargs.items() if k not in params}
    for k in dropped:
        warn(f"{what}: параметр '{k}' не поддерживается этой версией — пропущен")
    return {k: v for k, v in kwargs.items() if k in params}


def filter_kwargs_by_fields(cls, kwargs: Dict) -> Dict:
    """Фильтр kwargs для pydantic-модификаторов по model_fields (llm-compressor)."""
    fields = getattr(cls, "model_fields", None)
    if not fields:
        return filter_kwargs_by_signature(cls.__init__, kwargs, cls.__name__)
    dropped = {k for k in kwargs if k not in fields}
    for k in sorted(dropped):
        warn(f"{cls.__name__}: поле '{k}' отсутствует в этой версии — пропущено")
    return {k: v for k, v in kwargs.items() if k in fields}


# ───────────────────── импорт тяжёлых зависимостей ─────────────────────

def _resolve_class(module_paths: List[str], class_name: str):
    last_err = None
    for path in module_paths:
        try:
            mod = __import__(path, fromlist=[class_name])
            if hasattr(mod, class_name):
                return getattr(mod, class_name), path
        except Exception as err:  # noqa: BLE001
            last_err = err
    raise ImportError(
        f"Не найден {class_name} ни в одном из путей {module_paths}; "
        f"последняя ошибка: {last_err}. Обновите llm-compressor: "
        "pip install -U llmcompressor"
    )


def load_quant_classes():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import llmcompressor  # noqa: F401
    except ImportError as err:
        die(
            "Для квантизации нужны: torch, transformers, llmcompressor.\n"
            f"Причина: {err}\n"
            "Установка: pip install torch llmcompressor compressed-tensors "
            "transformers accelerate datasets"
        )
    gptq_cls, p1 = _resolve_class(
        ["llmcompressor.modifiers.gptq",
         "llmcompressor.modifiers.quantization.gptq",
         "llmcompressor.modifiers.quantization"], "GPTQModifier")
    awq_cls, p2 = _resolve_class(
        ["llmcompressor.modifiers.transform.awq",
         "llmcompressor.modifiers.quantization",
         "llmcompressor.modifiers.transform"], "AWQModifier")
    quant_cls, p3 = _resolve_class(
        ["llmcompressor.modifiers.quantization",
         "llmcompressor.modifiers"], "QuantizationModifier")
    log(f"llmcompressor: GPTQModifier<-{p1}, AWQModifier<-{p2}, "
        f"QuantizationModifier<-{p3}")
    return gptq_cls, awq_cls, quant_cls


def resolve_oneshot():
    try:
        from llmcompressor import oneshot  # типовые версии 0.4+
        return oneshot
    except ImportError:
        from llmcompressor.transformers import oneshot  # старые версии
        return oneshot


def build_scheme_kwargs(group_size: int) -> Dict:
    """kwargs схемы для модификатора.

    group_size=128 -> официальный пресет scheme="W4A16" (group=128, symmetric).
    Иной размер -> config_groups с явным QuantizationScheme (словарь scheme в
    llm-compressor принимает только имена пресетов, поэтому кастомизация
    возможна только через config_groups).
    """
    if group_size == DEFAULT_GROUP_SIZE:
        return {"targets": ["Linear"], "scheme": "W4A16"}
    from compressed_tensors.quantization import preset_name_to_scheme
    scheme = preset_name_to_scheme("W4A16", ["Linear"]).model_copy(deep=True)
    scheme.weights.group_size = int(group_size)
    scheme.weights.strategy = "group"
    return {"config_groups": {"default": scheme}}


def build_recipe(recipe: str, ignore: List[str], group_size: int,
                 bypass_divisibility: bool = False,
                 cpu_only: bool = False) -> List:
    gptq_cls, awq_cls, quant_cls = load_quant_classes()
    common = {"ignore": list(ignore), **build_scheme_kwargs(group_size)}
    if bypass_divisibility:
        common["bypass_divisibility_checks"] = True

    awq_kwargs = {}
    if cpu_only:
        # на CPU путь AWQ вызывает pin_memory: отдаём активации на CPU
        awq_kwargs = filter_kwargs_by_fields(
            awq_cls, {"offload_device": "cpu"})

    if recipe == "awq_gptq_w4a16":
        parts = [awq_cls(**awq_kwargs),
                 gptq_cls(**filter_kwargs_by_fields(gptq_cls, common))]
    elif recipe == "awq_w4a16":
        parts = [awq_cls(**awq_kwargs),
                 quant_cls(**filter_kwargs_by_fields(quant_cls, common))]
    elif recipe == "gptq_w4a16":
        parts = [gptq_cls(**filter_kwargs_by_fields(gptq_cls, common))]
    else:
        die(f"Неизвестный рецепт '{recipe}'. Доступны: {', '.join(RECIPES)}")
    return parts


def load_calibration_dataset(dataset: str, splits: str):
    """HF-имя или локальный файл/папка (json/jsonl/csv/txt) -> Dataset | str."""
    if not dataset:
        return None, None
    if os.path.exists(dataset):
        from datasets import load_dataset
        ext = os.path.splitext(dataset)[1].lower()
        if ext in (".json", ".jsonl"):
            ds = load_dataset("json", data_files=dataset, split="train")
        elif ext == ".csv":
            ds = load_dataset("csv", data_files=dataset, split="train")
        elif ext == ".txt":
            ds = load_dataset("text", data_files=dataset, split="train")
        else:  # папка-датасет в формате save_to_disk / HF-структуре
            ds = load_dataset(dataset, split=splits.split("[")[0] if "[" in splits else splits)
        log(f"Калибровочный датасет: локальный '{dataset}', {len(ds)} строк")
        return ds, None
    return None, dataset  # имя на HF Hub — передаём строкой в oneshot


# ─────────────────────────── режимы подпроцессов ───────────────────────────

def _patch_pin_memory_for_cpu() -> None:
    """На CPU-only машине llmcompressor 0.15 вызывает Tensor.pin_memory() при
    подготовке AWQ-сглаживания, что требует CUDA-контекст. Без ускорителя
    H2D-переносов нет, так что пиннинг можно безопасно отключить (no-op).
    Патч применяется ТОЛЬКО при отсутствии CUDA; на GPU поведение библиотеки
    не изменяется."""
    try:
        import torch
        if torch.cuda.is_available():
            return
        from llmcompressor.pipelines import cache as _cache

        target_cls = None
        for name in ("IntermediatesCache", "IntermediateCache"):
            if hasattr(_cache, name):
                target_cls = getattr(_cache, name)
                break
        if target_cls is None:
            warn("CPU-патч: класс кэша llmcompressor не найден — пиннинг "
                 "остался как есть")
            return

        def _noop(cls, intermediate):  # noqa: ANN001
            return None

        target_cls._pin_intermediate = classmethod(_noop)
        log(f"CPU-режим: пиннинг промежуточных тензоров отключен "
            f"(обход ограничения llmcompressor без CUDA, класс {target_cls.__name__})")
    except Exception as err:  # noqa: BLE001
        warn(f"Не удалось применить CPU-патч пиннинга: {err}")


def run_quantize_single(args, result_path: str) -> None:
    """Квантизация одного варианта (вызывается в подпроцессе). Пишет result JSON."""
    result = {"variant": args.quantize_variant_name, "path": args.output_variant_dir,
              "ok": False, "error": None}
    try:
        import torch
        from transformers import (AutoModelForCausalLM, AutoProcessor,
                                  AutoTokenizer)
        oneshot = resolve_oneshot()
        gptq_cls, awq_cls, quant_cls = None, None, None  # классы внутри recipe

        log(f"[{args.quantize_variant_name}] Загрузка модели: {args.model}")
        _patch_pin_memory_for_cpu()
        load_kw = {"device_map": args.device_map,
                   "trust_remote_code": args.trust_remote_code}
        try:
            model = AutoModelForCausalLM.from_pretrained(args.model,
                                                         dtype="auto", **load_kw)
        except TypeError:  # transformers < 5: параметр называется torch_dtype
            model = AutoModelForCausalLM.from_pretrained(args.model,
                                                         torch_dtype="auto",
                                                         **load_kw)
        tokenizer = AutoTokenizer.from_pretrained(args.model,
                                                  trust_remote_code=args.trust_remote_code)
        processor = None
        if args.vlm:
            try:
                processor = AutoProcessor.from_pretrained(
                    args.model, trust_remote_code=args.trust_remote_code)
            except Exception as err:  # noqa: BLE001
                warn(f"AutoProcessor не загрузился ({err}); калибровка по тексту")

        ignore = json.loads(args.ignore_json)
        cpu_only = False
        try:
            import torch
            cpu_only = not torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            pass
        recipe = build_recipe(args.recipe, ignore, args.group_size,
                              bypass_divisibility=args.bypass_divisibility_checks,
                              cpu_only=cpu_only)

        ds_obj, ds_name = load_calibration_dataset(args.dataset, args.splits)
        if ds_obj is None and ds_name is None:
            die("Не задан калибровочный датасет (--dataset)")

        moe = detect_moe(read_config(args.model))
        oneshot_kwargs = filter_kwargs_by_signature(oneshot, {
            "model": model,
            "tokenizer": tokenizer,
            "processor": processor,
            "recipe": recipe,
            "dataset": ds_obj if ds_obj is not None else ds_name,
            "splits": None if ds_obj is not None else args.splits,
            "num_calibration_samples": args.num_calibration_samples,
            "max_seq_length": args.max_seq_length,
            "batch_size": args.batch_size,
            "output_dir": args.output_variant_dir,
            "save_compressed": True,
            "trust_remote_code_model": args.trust_remote_code,
            "moe_calibrate_all_experts": args.moe_calibrate_all_experts,
            "text_column": args.text_column,
        }, "oneshot")
        if not moe["is_moe"]:
            oneshot_kwargs.pop("moe_calibrate_all_experts", None)

        log(f"[{args.quantize_variant_name}] Калибровка+квантование "
            f"({args.num_calibration_samples} сэмплов, seq={args.max_seq_length}, "
            f"group={args.group_size})...")
        t0 = time.time()
        model = oneshot(**oneshot_kwargs) or model
        log(f"[{args.quantize_variant_name}] oneshot завершён за "
            f"{time.time() - t0:.1f} c")

        os.makedirs(args.output_variant_dir, exist_ok=True)
        saved = False
        try:
            model.save_pretrained(args.output_variant_dir, save_compressed=True)
            saved = True
        except TypeError:
            model.save_pretrained(args.output_variant_dir)
            saved = True
        if not saved:
            raise RuntimeError("save_pretrained не выполнился")
        tokenizer.save_pretrained(args.output_variant_dir)
        if processor is not None:
            try:
                processor.save_pretrained(args.output_variant_dir)
            except Exception as err:  # noqa: BLE001
                warn(f"processor.save_pretrained пропущен: {err}")

        # контроль: safetensors-файлы реально записаны
        shards = [f for f in os.listdir(args.output_variant_dir)
                  if f.endswith(".safetensors")]
        if not shards:
            raise RuntimeError("В каталоге варианта нет .safetensors — сохранение "
                               "не удалось")
        cfg_out = read_config(args.output_variant_dir)
        qcfg = cfg_out.get("quantization_config")
        log(f"[{args.quantize_variant_name}] Готово: {len(shards)} sharding-файлов; "
            f"quantization_config: {'есть' if qcfg else 'НЕТ'}")
        result["ok"] = True
    except Exception as err:  # noqa: BLE001
        result["error"] = "".join(traceback.format_exception_only(type(err), err)).strip()
        traceback.print_exc()
    finally:
        try:
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


def run_bench_single(args, result_path: str) -> None:
    """Бенчмарк одного варианта (подпроцесс): LLM -> warmup -> N повторений."""
    result = {"variant": args.bench_variant_name, "path": args.bench_model_path,
              "ok": False, "error": None, "repeats": []}
    try:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as err:
            die(f"Для бенчмарка нужен vLLM: pip install vllm. Причина: {err}")

        prompts = load_prompts(args.bench_prompts_file)[:args.bench_num_prompts]
        if not prompts:
            die("Нет промптов для бенчмарка")

        llm_kwargs = filter_kwargs_by_signature(LLM.__init__, {
            "model": args.bench_model_path,
            "quantization": args.quantization_override or None,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.bench_max_model_len,
            "kv_cache_dtype": args.kv_cache_dtype,
            "enforce_eager": args.enforce_eager,
            "trust_remote_code": args.trust_remote_code,
        }, "LLM")
        llm_kwargs = {k: v for k, v in llm_kwargs.items() if v is not None
                      or k in ("gpu_memory_utilization", "max_model_len",
                               "enforce_eager")}
        log(f"[{args.bench_variant_name}] Инициализация vLLM: "
            f"{args.bench_model_path}")
        llm = LLM(**llm_kwargs)

        params = SamplingParams(temperature=0.0, top_p=1.0,
                                max_tokens=args.bench_max_new_tokens,
                                ignore_eos=True)

        if args.bench_warmup > 0:
            log(f"[{args.bench_variant_name}] Warmup "
                f"({args.bench_warmup} прогон(а))...")
            for _ in range(args.bench_warmup):
                llm.generate(prompts[:2],
                             SamplingParams(temperature=0.0, max_tokens=16,
                                            ignore_eos=True))

        gpu_name = ""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            pass

        log(f"[{args.bench_variant_name}] Замеры: {args.bench_repeats} x "
            f"{len(prompts)} промптов x {args.bench_max_new_tokens} токенов")
        for rep in range(args.bench_repeats):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, params)
            dt = time.perf_counter() - t0
            out_tokens = 0
            prompt_tokens = 0
            for o in outs:
                try:
                    out_tokens += len(o.outputs[0].token_ids)
                    prompt_tokens += len(o.prompt_token_ids)
                except AttributeError:
                    out_tokens += len(o.outputs[0].text.split())  # грубый fallback
                    prompt_tokens += 0
            row = {
                "repeat": rep + 1,
                "wall_s": round(dt, 3),
                "out_tokens": out_tokens,
                "prompt_tokens": prompt_tokens,
                "decode_tok_s": round(out_tokens / dt, 2) if dt > 0 else 0.0,
                "prefill_tok_s": round(prompt_tokens / dt, 2) if dt > 0 else 0.0,
            }
            result["repeats"].append(row)
            log(f"[{args.bench_variant_name}] прогон {rep + 1}: "
                f"{row['decode_tok_s']} tok/s (decode), "
                f"{row['out_tokens']} токенов за {row['wall_s']} c")

        decodes = [r["decode_tok_s"] for r in result["repeats"]]
        prefills = [r["prefill_tok_s"] for r in result["repeats"]]
        result["decode_tok_s_median"] = statistics.median(decodes)
        result["prefill_tok_s_median"] = statistics.median(prefills)
        result["gpu"] = gpu_name
        result["ok"] = True
    except SystemExit:
        raise
    except Exception as err:  # noqa: BLE001
        result["error"] = "".join(traceback.format_exception_only(type(err), err)).strip()
        traceback.print_exc()
    finally:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)


# ───────────────────────────── оркестрация ─────────────────────────────

def load_prompts(path: Optional[str]) -> List[str]:
    if path:
        with open(path, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
        return prompts
    return list(DEFAULT_PROMPTS)


def child_args_base(args) -> List[str]:
    base = ["--model", args.model,
            "--trust-remote-code" if args.trust_remote_code else "--no-trust-remote-code",
            "--allow-cpu" if args.allow_cpu else "--no-allow-cpu"]
    return base


def spawn_and_wait(cmd: List[str], result_path: str, stage: str) -> Dict:
    """Запускает подпроцесс с живым логом и ждёт; читает result JSON."""
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    log(f"  [subprocess] {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0 and not os.path.exists(result_path):
        return {"ok": False, "error": f"subprocess exit {proc.returncode}"}
    with open(result_path, "r", encoding="utf-8") as f:
        return json.load(f)


def stage_quantize(args, variants: List[Dict], moe: Dict) -> None:
    ignore = build_ignore_list(moe, protect_moe=not args.no_moe_protect,
                               extra=args.ignore_extra)
    log(f"Игнор-лист ({len(ignore)} записей): {ignore}")
    os.makedirs(args.output_dir, exist_ok=True)
    for v in variants:
        if v["recipe"] == "none":  # baseline исходной модели не квантизуется
            continue
        log(f"=== Квантизация: {v['name']} ===")
        result_path = os.path.join(args.output_dir, f".result_quant_{v['name']}.json")
        cmd = [sys.executable, os.path.abspath(__file__),
               "--_quantize-single",
               "--model", args.model,
               "--output-variant-dir", v["path"],
               "--quantize-variant-name", v["name"],
               "--recipe", v["recipe"],
               "--group-size", str(args.group_size),
               "--num-calibration-samples", str(args.num_calibration_samples),
               "--max-seq-length", str(args.max_seq_length),
               "--batch-size", str(args.batch_size),
               "--dataset", args.dataset or "",
               "--splits", args.splits,
               "--text-column", args.text_column,
               "--ignore-json", json.dumps(ignore, ensure_ascii=False),
               "--device-map", args.device_map,
               "--result-json", result_path,
               "--vlm" if moe.get("is_vlm") else "--no-vlm",
               "--moe-calibrate-all-experts" if args.moe_calibrate_all_experts
               else "--no-moe-calibrate-all-experts",
               "--bypass-divisibility-checks" if args.bypass_divisibility_checks
               else "--no-bypass-divisibility-checks",
               ] + child_args_base(args)
        res = spawn_and_wait(cmd, result_path, "quantize")
        v["quantized"] = bool(res.get("ok"))
        if not v["quantized"]:
            warn(f"Вариант {v['name']} не собран: {res.get('error')}")
        else:
            log(f"Вариант {v['name']} сохранён: {v['path']}")
        try:
            os.remove(result_path)
        except OSError:
            pass


def stage_benchmark(args, variants: List[Dict]) -> None:
    for v in variants:
        if not v.get("path") or not os.path.isdir(v["path"]):
            warn(f"Бенчмарк пропущен для {v['name']}: нет каталога {v.get('path')}")
            v["bench"] = {"ok": False, "error": "checkpoint missing"}
            continue
        log(f"=== Бенчмарк: {v['name']} ===")
        result_path = os.path.join(args.output_dir, f".result_bench_{v['name']}.json")
        cmd = [sys.executable, os.path.abspath(__file__),
               "--_bench-single",
               "--bench-model-path", v["path"],
               "--bench-variant-name", v["name"],
               "--bench-repeats", str(args.bench_repeats),
               "--bench-num-prompts", str(args.bench_num_prompts),
               "--bench-max-new-tokens", str(args.bench_max_new_tokens),
               "--bench-warmup", str(args.bench_warmup),
               "--bench-max-model-len", str(args.bench_max_model_len),
               "--gpu-memory-utilization", str(args.gpu_memory_utilization),
               "--result-json", result_path,
               ] + child_args_base(args)
        if args.bench_prompts_file:
            cmd += ["--bench-prompts-file", args.bench_prompts_file]
        if args.kv_cache_dtype:
            cmd += ["--kv-cache-dtype", args.kv_cache_dtype]
        if args.quantization_override:
            cmd += ["--quantization-override", args.quantization_override]
        if args.enforce_eager:
            cmd += ["--enforce-eager"]
        res = spawn_and_wait(cmd, result_path, "bench")
        res["name"] = v["name"]
        res["path"] = v["path"]
        res["recipe"] = v["recipe"]
        v["bench"] = res
        try:
            os.remove(result_path)
        except OSError:
            pass


def write_reports(args, variants: List[Dict], moe: Dict) -> Optional[Dict]:
    os.makedirs(args.output_dir, exist_ok=True)
    ok_rows = [v for v in variants if v.get("bench", {}).get("ok")]
    best = None
    if ok_rows:
        ok_rows.sort(key=lambda v: v["bench"]["decode_tok_s_median"], reverse=True)
        best = ok_rows[0]

    report = {
        "model": args.model,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "moe": moe,
        "group_size": args.group_size,
        "recipes": list(args.recipes),
        "variants": [],
        "best": None,
    }
    for v in variants:
        row = {"name": v["name"], "recipe": v["recipe"], "path": v.get("path"),
               "quantized": v.get("quantized", False)}
        bench = v.get("bench") or {}
        row.update({k: bench.get(k) for k in
                    ("ok", "error", "repeats", "decode_tok_s_median",
                     "prefill_tok_s_median", "gpu")})
        report["variants"].append(row)
    if best:
        report["best"] = {
            "name": best["name"],
            "path": best["path"],
            "decode_tok_s": best["bench"]["decode_tok_s_median"],
            "serve_cmd": f"vllm serve {best['path']}",
        }

    with open(os.path.join(args.output_dir, "bench_results.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.output_dir, "bench_results.csv"), "w",
              encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "recipe", "ok", "decode_tok_s_median",
                    "prefill_tok_s_median", "wall_s_median", "gpu", "path", "error"])
        for v in variants:
            bench = v.get("bench") or {}
            walls = [r.get("wall_s") for r in bench.get("repeats", [])
                     if r.get("wall_s")]
            wall_med = statistics.median(walls) if walls else ""
            w.writerow([v["name"], v["recipe"], bool(bench.get("ok")),
                        bench.get("decode_tok_s_median", ""),
                        bench.get("prefill_tok_s_median", ""),
                        wall_med, bench.get("gpu", ""), v.get("path", ""),
                        bench.get("error", "")])

    if best:
        with open(os.path.join(args.output_dir, "best_variant.txt"), "w",
                  encoding="utf-8") as f:
            f.write(f"{best['name']}\n{best['path']}\n"
                    f"decode: {best['bench']['decode_tok_s_median']} tok/s\n"
                    f"serve: vllm serve {best['path']}\n")
    return best


def print_table(variants: List[Dict], baseline_tok_s: Optional[float]) -> None:
    print("\n" + "=" * 78)
    print(f"{'Вариант':<28}{'decode tok/s':>14}{'prefill tok/s':>15}"
          f"{'vs база':>10}  статус")
    print("-" * 78)
    for v in variants:
        bench = v.get("bench") or {}
        if bench.get("ok"):
            dec = bench["decode_tok_s_median"]
            pre = bench.get("prefill_tok_s_median", 0)
            rel = f"{dec / baseline_tok_s:.2f}x" if baseline_tok_s else "-"
            status = "OK"
        else:
            dec, pre, rel = "-", "-", "-"
            status = f"ОШИБКА: {str(bench.get('error'))[:40]}"
        print(f"{v['name']:<28}{str(dec):>14}{str(pre):>15}{rel:>10}  {status}")
    print("=" * 78 + "\n")


# ──────────────────────────────── CLI ────────────────────────────────

def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quant_pipeline",
        description="Многократная W4A16-квантизация safetensors-модели (включая MoE) "
                    "llm-compressor'ом + бенчмарк tok/s в vLLM (ядра Marlin/Machete).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", help="путь к локальной модели (config.json + *.safetensors)")
    p.add_argument("--output-dir", default="./quant_out",
                   help="каталог результатов")
    p.add_argument("--recipes", default="awq_gptq_w4a16,awq_w4a16,gptq_w4a16",
                   help="кома-список рецептов из: " + ", ".join(RECIPES))
    p.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE,
                   help="размер группы весов (128 рекомендовано для Marlin; "
                        "64 даёт больше сжатия, но медленнее decode)")
    p.add_argument("--steps", choices=("all", "quantize", "bench"), default="all")
    p.add_argument("--dataset", default="perfectblend",
                   help="HF-имя калибровочного датасета или локальный "
                        "json/jsonl/csv/txt/папка")
    p.add_argument("--splits", default="train", help="срез сплитов для HF-датасета")
    p.add_argument("--text-column", default="text", help="колонка текста в датасете")
    p.add_argument("--num-calibration-samples", type=int, default=256)
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--ignore-extra", default="",
                   help="доп. игноры через запятую (имя модуля или re:паттерн)")
    p.add_argument("--no-moe-protect", action="store_true",
                   help="НЕ защищать роутеры MoE (не рекомендуется)")
    p.add_argument("--device-map", default="auto",
                   help="device_map transformers (для больших MoE: auto_offload)")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--no-trust-remote-code", dest="trust_remote_code",
                   action="store_false")
    p.add_argument("--moe-calibrate-all-experts", action="store_true", default=True)
    p.add_argument("--no-moe-calibrate-all-experts", dest="moe_calibrate_all_experts",
                   action="store_false")
    p.add_argument("--bypass-divisibility-checks", action="store_true",
                   help="разрешить квантование слоёв, не кратных group_size "
                        "(для маленьких/тестовых моделей)")
    p.add_argument("--no-bypass-divisibility-checks",
                   dest="bypass_divisibility_checks", action="store_false")
    p.add_argument("--allow-cpu", action="store_true",
                   help="разрешить квантизацию без GPU (очень медленно)")
    p.add_argument("--no-allow-cpu", dest="allow_cpu", action="store_false")
    # бенчмарк
    p.add_argument("--bench-repeats", type=int, default=3)
    p.add_argument("--bench-num-prompts", type=int, default=16)
    p.add_argument("--bench-max-new-tokens", type=int, default=256)
    p.add_argument("--bench-warmup", type=int, default=1)
    p.add_argument("--bench-max-model-len", type=int, default=4096)
    p.add_argument("--bench-prompts-file", default=None,
                   help="файл с промптами (по одному на строку)")
    p.add_argument("--bench-include-base", action="store_true",
                   help="добавить исходную модель как baseline в бенчмарк")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--kv-cache-dtype", default=None,
                   help="None (auto) | fp8 (Hopper/Ada: экономия памяти -> выше tok/s)")
    p.add_argument("--quantization-override", default=None,
                   help="форсировать ядро vLLM: gptq_marlin | awq_marlin | machete | "
                        "compressed-tensors (по умолчанию авто-выбор)")
    p.add_argument("--enforce-eager", action="store_true",
                   help="без CUDA-графов (медленнее, но надёжнее на экзотике)")
    p.add_argument("--dry-run", action="store_true",
                   help="показать план и выйти (без импорта torch/vllm)")
    # скрытые режимы подпроцессов
    p.add_argument("--_quantize-single", action="store_true",
                   help=argparse.SUPPRESS)
    p.add_argument("--_bench-single", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--output-variant-dir", default=None, help=argparse.SUPPRESS)
    p.add_argument("--quantize-variant-name", default=None, help=argparse.SUPPRESS)
    p.add_argument("--recipe", default=None, help=argparse.SUPPRESS)
    p.add_argument("--ignore-json", default=None, help=argparse.SUPPRESS)
    p.add_argument("--result-json", default=None, help=argparse.SUPPRESS)
    p.add_argument("--bench-model-path", default=None, help=argparse.SUPPRESS)
    p.add_argument("--bench-variant-name", default=None, help=argparse.SUPPRESS)
    p.add_argument("--vlm", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--no-vlm", dest="vlm", action="store_false", help=argparse.SUPPRESS)
    return p


def require_gpu(args) -> None:
    try:
        import torch
    except ImportError:
        return  # отсутствие torch обработается в load_quant_classes
    if not torch.cuda.is_available() and not args.allow_cpu:
        die("CUDA-устройство не найдено. Квантизация/бенчмарк требуют GPU "
            "(Marlin: SM>=8.0; Machete: SM 9.0). Для отладки на CPU добавьте "
            "--allow-cpu (очень медленно).")


def main() -> None:
    args = make_parser().parse_args()

    # ── скрытые режимы: запуск в подпроцессе ──
    if args._quantize_single:
        run_quantize_single(args, args.result_json)
        return
    if args._bench_single:
        run_bench_single(args, args.result_json)
        return

    if not args.model:
        die("Укажите --model /путь/к/модели (или --dry-run с --model)")
    args.model = os.path.abspath(os.path.expanduser(args.model))
    args.output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    if not os.path.isdir(args.model):
        die(f"Каталог модели не найден: {args.model}")
    if not os.path.isfile(os.path.join(args.model, "config.json")):
        die(f"В {args.model} нет config.json — это не каталог модели HF/safetensors?")

    recipes = [r.strip() for r in args.recipes.split(",") if r.strip()]
    for r in recipes:
        if r not in RECIPES:
            die(f"Неизвестный рецепт '{r}'. Доступны: {', '.join(RECIPES)}")
    args.recipes = recipes
    args.ignore_extra = [s.strip() for s in args.ignore_extra.split(",")
                         if s.strip()]

    moe = detect_moe(read_config(args.model))
    variants = []
    for r in recipes:
        variants.append({
            "name": variant_name(r, args.group_size),
            "recipe": r,
            "path": os.path.join(args.output_dir, "quantized",
                                 variant_name(r, args.group_size)),
        })
    if args.bench_include_base:
        variants.append({
            "name": "base_fp16",
            "recipe": "none",
            "path": args.model,
        })

    # ── план ──
    print("=" * 78)
    print("ПЛАН КОНВЕЙЕРА КВАНТИЗАЦИИ")
    print("=" * 78)
    print(f"Модель          : {args.model}")
    print(f"Архитектура     : {', '.join(moe['architectures']) or '?'}")
    print(f"MoE             : {'ДА — ' + ', '.join(moe['signals']) if moe['is_moe'] else 'нет'}")
    if moe["is_moe"]:
        print(f"Защита MoE      : роутеры в ignore ({'включена' if not args.no_moe_protect else 'ВЫКЛЮЧЕНА — --no-moe-protect'})")
    print(f"VLM             : {'да (visual в ignore)' if moe['is_vlm'] else 'нет'}")
    print(f"Рецепты         : {', '.join(recipes)} (W4A16, group={args.group_size})")
    print(f"Калибровка      : {args.dataset} | samples={args.num_calibration_samples}"
          f" | seq={args.max_seq_length}")
    print(f"Этапы           : {args.steps} | bench repeats={args.bench_repeats}"
          f" | {args.bench_num_prompts} промптов x {args.bench_max_new_tokens} токенов")
    for v in variants:
        print(f"  вариант {v['name']:<22} -> {v['path']}")
    print(f"Ядра vLLM       : авто (Marlin на Ampere/Ada; Machete на Hopper)"
          + (f" | override: {args.quantization_override}" if args.quantization_override else ""))
    print("=" * 78)

    if args.dry_run:
        print("DRY-RUN: план построен, тяжёлые библиотеки не импортировались. Выход.")
        return

    if args.steps in ("all", "quantize"):
        require_gpu(args)
        stage_quantize(args, variants, moe)
        produced = sum(1 for v in variants
                       if v.get("quantized") or v.get("recipe") == "none")
        if produced == 0:
            die("Ни один вариант не собран — смотреть логи выше", 1)

    if args.steps in ("all", "bench"):
        require_gpu(args)
        stage_benchmark(args, variants)
        best = write_reports(args, variants, moe)
        base_row = next((v for v in variants
                         if v.get("name") == "base_fp16"
                         and (v.get("bench") or {}).get("ok")), None)
        baseline = (base_row["bench"]["decode_tok_s_median"]
                    if base_row else None)
        print_table(variants, baseline_tok_s=baseline)
        if best:
            log(f"ЛУЧШИЙ вариант по decode tok/s: {best['name']} "
                f"({best['bench']['decode_tok_s_median']} tok/s)")
            log(f"Запуск в проде: vllm serve {best['path']}")
            log(f"Отчёты: {args.output_dir}/bench_results.json, "
                f"{args.output_dir}/bench_results.csv, "
                f"{args.output_dir}/best_variant.txt")
        else:
            warn("Бенчмарк не дал результатов — смотреть ошибки вариантов выше")
            sys.exit(1)


if __name__ == "__main__":
    main()
