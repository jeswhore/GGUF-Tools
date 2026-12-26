#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quant_awq.py — AWQ-квантизация LLM (INT4/INT8) + бенчмарк tok/s на transformers.

Пайплайн (vLLM и OpenVINO НЕ используются):
    transformers/AutoAWQ/gptqmodel -> AWQ int4 checkpoint (GEMM-упаковка, safetensors)
    -> бенчмарк decode/prefill tok/s через transformers AutoModel.from_pretrained
       с loading-backend ядра gptqmodel: machete (макс. скорость, Hopper SM90),
       marlin (Ampere+), gemm/gemv (классика AutoAWQ), auto (выбор лучшего ядра).

Ключевая идея: machete/marlin/gemm читают ОДИН И ТОТ ЖЕ AWQ GEMM-чекпоинт и
переупаковывают его при загрузке (quantization_config.backend в config.json).
Поэтому веса квантизируются один раз на комбинацию (bits, group_size),
а каждый бенчмарк-вариант меняет только backend.

Движок квантизации:
    - autoawq  — классический AWQ (по умолчанию; поддерживает модели до qwen3_moe/deepseek_v3)
    - gptqmodel — AWQ через gptqmodel.quantization.awq (support для новых архитектур:
                  qwen3_5, qwen3_next, qwen4_exp, qwen4_moe и любых через BaseQModel)
    - auto     — autoawq, если model_type поддерживается, иначе gptqmodel

Требования:
    pip install -U transformers accelerate safetensors
    pip install autoawq                # движок квантизации AWQ
    pip install -U gptqmodel           # awq-ядра для transformers 5.x (machete/marlin/gemm)
    # machete: только Linux + NVIDIA Hopper (SM90, H100/H200);
    # CUDA toolkit (nvcc) нужен для JIT-сборки machete-ядра при первом запуске.

Примеры:
    # план без тяжёлых импортов
    python quant_awq.py --model Qwen/Qwen3-30B-A3B --dry-run

    # полный прогон: AWQ int4 g64 + бенчмарк machete/marlin/gemm + baseline
    python quant_awq.py --model Qwen/Qwen3-30B-A3B \
        --output-dir ./awq_out \
        --variants awq_b4_g64_machete,awq_b4_g64_marlin,awq_b4_g64_gemm \
        --bench-repeats 3 --bench-max-new-tokens 256 --bench-include-base

    # только квантизация / только бенчмарк готовых вариантов
    python quant_awq.py --model <репо или путь> --steps quantize
    python quant_awq.py --model <репо или путь> --steps bench

    # бенчмарк внешнего AWQ-чекпоинта (без повторной квантизации)
    python quant_awq.py --model <репо или путь> --steps bench \
        --bench-model-path ./my_awq_model --variants awq_b4_g64_machete

Офлайн (модель уже в кэше `hf download`):
    HF_HUB_OFFLINE=1 python quant_awq.py --model <repo_id> ...
"""
from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_VERSION = "2.0-awq-machete"
BASE_VARIANT = "base"  # baseline: исходная модель без квантизации

# Пресеты bench-вариантов: quant-параметры (bits/group_size/zero_point) + loading-backend ядра.
# machete   — максимум tok/s на NVIDIA Hopper (SM90, H100/H200), Linux, JIT-сборка ядра
# marlin    — быстрые W4A16 на Ampere+ (SM80+), без JIT
# gemm      — классический AWQ GEMM (CUDA/Triton)
# gemv      — batch-1 decode (старые GPU, SM75+)
# auto      — gptqmodel сам выберет лучшее ядро под ваш GPU
BACKEND_HELP = {
    "machete": "максимум tok/s; NVIDIA Hopper SM90 (H100/H200), Linux, JIT-сборка ядра",
    "marlin":  "Ampere SM80+; быстрые W4A16 без JIT-сборки",
    "gemm":    "классический AWQ GEMM (CUDA/Triton)",
    "gemv":    "batch-1 decode, старые GPU (SM75+)",
    "gemv_fast": "batch-1 decode, int16-упаковка",
    "auto":    "gptqmodel выберет лучшее ядро под GPU (Hopper->machete, Blackwell->swordfish)",
    "torch_awq": "портативный torch-деквант (CPU/отладка)",
}

VARIANTS: Dict[str, Dict[str, Any]] = {
    "awq_b4_g64_machete":   dict(bits=4, group_size=64,  zero_point=True, backend="machete"),
    "awq_b4_g64_marlin":    dict(bits=4, group_size=64,  zero_point=True, backend="marlin"),
    "awq_b4_g64_gemm":      dict(bits=4, group_size=64,  zero_point=True, backend="gemm"),
    "awq_b4_g64_gemv":      dict(bits=4, group_size=64,  zero_point=True, backend="gemv"),
    "awq_b4_g64_gemv_fast": dict(bits=4, group_size=64,  zero_point=True, backend="gemv_fast"),
    "awq_b4_g64_auto":      dict(bits=4, group_size=64,  zero_point=True, backend="auto"),
    "awq_b4_g64_torch":     dict(bits=4, group_size=64,  zero_point=True, backend="torch_awq"),
    "awq_b4_g128_machete":  dict(bits=4, group_size=128, zero_point=True, backend="machete"),
    "awq_b4_g128_marlin":   dict(bits=4, group_size=128, zero_point=True, backend="marlin"),
    "awq_b4_g128_gemm":     dict(bits=4, group_size=128, zero_point=True, backend="gemm"),
    "awq_b4_g128_auto":     dict(bits=4, group_size=128, zero_point=True, backend="auto"),
    "awq_b8_g128_machete":  dict(bits=8, group_size=128, zero_point=True, backend="machete"),
    "awq_b8_g128_marlin":   dict(bits=8, group_size=128, zero_point=True, backend="marlin"),
}
DEFAULT_VARIANTS = "awq_b4_g64_machete,awq_b4_g64_marlin,awq_b4_g64_gemm"

# Роутеры/гейты MoE не квантуем (маршрутизация остаётся в полной точности).
ROUTER_EXCLUDES = [
    "mlp.gate",
    "block_sparse_moe.gate",
    "mlp.router",
    "router",
    "gating",
    "experts.gate",
]
BASE_EXCLUDES = ["lm_head", "embed_tokens"]

MOE_CONFIG_KEYS = (
    "num_experts", "num_local_experts", "n_routed_experts", "num_routed_experts",
    "moe_num_experts", "routed_expert_count", "num_experts_per_tok",
    "moe_intermediate_size", "n_shared_experts", "shared_expert_intermediate_size",
    "decoder_sparse_step", "moe_top_k",
)

VLM_ARCH_HINTS = ("vl", "vision", "omni", "video", "audio", "asr", "tts", "ocr", "image")

DEFAULT_PROMPTS = [
    "Объясни своими словами, чем MoE-модель отличается от плотной трансформер-модели "
    "и почему её декодирование быстрее при том же качестве.",
    "Write a short Python function that returns the median of a list without using statistics.median.",
    "Составь план из 5 шагов для миграции сервиса с NVIDIA GPU на Intel CPU.",
    "Name three common pitfalls when quantizing large language models to INT4 and how to mitigate each.",
    "Переведи на английский: «Квантизация весов ускоряет инференс за счёт уменьшения трафика памяти».",
    "Summarize in 2 sentences why weight-only INT4 quantization speeds up LLM decoding more than prefill.",
]


# --------------------------------------------------------------------------- utils

def log(msg: str) -> None:
    print(f"[awq-pipe] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[awq-pipe] ПРЕДУПРЕЖДЕНИЕ: {msg}", flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"[awq-pipe] ОШИБКА: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def configure_quant_logging(level: str = "WARNING") -> None:
    """Не даю transformers/gptqmodel печатать повторяющийся шум; прогресс-бар оставляю."""
    import logging
    numeric = getattr(logging, level.upper(), logging.WARNING)
    if not isinstance(numeric, int):
        numeric = logging.WARNING
    for name in ("transformers", "gptqmodel", "gptqmodel.utils", "datasets", "awq"):
        logging.getLogger(name).setLevel(numeric)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.enable_progress_bar()
    except Exception:
        pass


def read_config_json(model_ref: str, resolved_path: Optional[str]) -> Dict[str, Any]:
    """config.json без transformers: локальный путь или снапшот из кэша HF."""
    if resolved_path:
        cfg_path = Path(resolved_path) / "config.json"
    else:
        cfg_path = Path(model_ref).expanduser() / "config.json"
    if not cfg_path.exists():
        die(f"не найден config.json (модель: {model_ref})")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_model(model_ref: str, local_files_only: bool) -> Tuple[str, Optional[str], str]:
    """repo id ИЛИ локальный путь -> (ref, путь к снапшоту|None, источник).

    Локальный путь (в т.ч. из `hf download`) используется как есть; repo id
    проверяется через кэш/сеть по config.json и разрешается в снапшот.
    """
    p = Path(model_ref).expanduser()
    if p.is_dir():
        if not (p / "config.json").exists():
            die(f"в папке {p} нет config.json — это не чекпойнт модели")
        return str(p.resolve()), str(p.resolve()), "local"

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        die("нет пакета huggingface_hub: pip install -U huggingface_hub")

    if os.environ.get("HF_HUB_OFFLINE") in ("1", "true", "True"):
        local_files_only = True
    try:
        cfg_file = hf_hub_download(model_ref, "config.json", local_files_only=local_files_only)
    except Exception as e:
        hint = "" if local_files_only else (
            "\n  если модель уже скачана (`hf download <repo>`), запустите с "
            "HF_HUB_OFFLINE=1 или передайте путь к снапшоту напрямую"
        )
        die(f"не удалось получить config.json для '{model_ref}': {e}{hint}")
    snapshot_dir = str(Path(cfg_file).parent.resolve())
    return model_ref, snapshot_dir, "hub"


def detect_moe(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Детект MoE по config.json (без загрузки модели)."""
    archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
    experts = None
    for key in ("num_experts", "n_routed_experts", "num_local_experts",
                "moe_num_experts", "num_routed_experts"):
        if isinstance(cfg.get(key), int) and cfg[key] > 1:
            experts = cfg[key]
            break
    per_tok = None
    for key in ("num_experts_per_tok", "moe_num_experts_per_tok", "num_experts_per_token"):
        if isinstance(cfg.get(key), int):
            per_tok = cfg[key]
            break
    is_moe = bool(experts) or any("moe" in a or "mixtral" in a for a in archs)
    return {
        "is_moe": is_moe,
        "experts": experts,
        "experts_per_tok": per_tok,
        "architectures": cfg.get("architectures") or [],
    }


def is_multimodal_cfg(cfg: Dict[str, Any]) -> bool:
    """Мультимодальный чекпойнт (VLM): есть vision/audio конфиг или *ForConditionalGeneration."""
    if any(k in cfg for k in ("vision_config", "audio_config")):
        return True
    return any("ForConditionalGeneration" in str(a) for a in (cfg.get("architectures") or []))


def parse_variants(spec: str) -> List[Dict[str, Any]]:
    """'awq_b4_g64_machete,awq_b4_g64_marlin' -> [{'name': ..., ...}, ...]"""
    names = [n.strip() for n in spec.split(",") if n.strip()]
    if not names:
        die("пустой список --variants")
    out = []
    for n in names:
        if n == BASE_VARIANT:
            die(f"имя '{BASE_VARIANT}' зарезервировано под baseline")
        if n not in VARIANTS:
            die(f"неизвестный вариант '{n}'. Доступны: {', '.join(VARIANTS)}")
        out.append(dict(name=n, **VARIANTS[n]))
    return out


def qkey_of(params: Dict[str, Any]) -> str:
    """Ключ квант-комбинации: веса общие для всех backend-вариантов с одинаковыми параметрами."""
    suffix = "" if params.get("zero_point", True) else "_sym"
    return f"awq_b{params['bits']}_g{params['group_size']}{suffix}"


def dir_size_mb(path: str) -> float:
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return round(total / 1024 / 1024, 1)


def _write_result(path: str, data: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- excludes

def normalize_exclude_patterns(patterns: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for p in patterns:
        p = p.strip()
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def build_excludes(moe: Dict[str, Any], protect_moe: bool, extra: List[str]) -> List[str]:
    patterns = list(BASE_EXCLUDES)
    if protect_moe and moe.get("is_moe"):
        patterns += ROUTER_EXCLUDES
    patterns += extra
    return normalize_exclude_patterns(patterns)


def _matches_exclude(module: str, pattern: str) -> bool:
    if pattern.startswith("re:"):
        try:
            return re.fullmatch(pattern[3:], module) is not None
        except re.error as e:
            raise ValueError(f"неверный regex-исключение '{pattern}': {e}")
    return module == pattern or module.endswith("." + pattern)


def _safe_open(path: Path):
    try:
        from safetensors import safe_open
        return safe_open(str(path), framework="pt")
    except Exception:
        return None


def _module_name_from_key(key: str) -> str:
    if key.endswith(".weight") or key.endswith(".bias"):
        return key[: key.rfind(".")]
    return key


def collect_weight_module_names(model_path: str) -> List[str]:
    """Читает только имена тензоров из safetensors, не загружая веса в память."""
    names: set = set()
    for shard in sorted(Path(model_path).glob("*.safetensors")):
        ctx = _safe_open(shard)
        if ctx is None:
            continue
        with ctx:
            for key in ctx.keys():
                names.add(_module_name_from_key(key))
    return sorted(names)


def resolve_exclude_modules(model_path: str, patterns: List[str]) -> List[str]:
    modules = collect_weight_module_names(model_path)
    if not modules:
        warn("не удалось прочитать имена safetensors-модулей; использую только базовые исключения")
        return [p for p in patterns if not p.startswith("re:")]
    excluded = set()
    for module in modules:
        if any(_matches_exclude(module, p) for p in patterns):
            excluded.add(module)
    return sorted(excluded)


# --------------------------------------------------------------------------- calib data

def load_calib_texts(path: str, limit: int = 4096) -> List[str]:
    """Локальный калибровочный файл: jsonl/json/csv (поле text) или txt."""
    p = Path(path)
    texts: List[str] = []
    if p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            texts = [d.get("text", "") if isinstance(d, dict) else str(d) for d in data]
    elif p.suffix in (".jsonl", ".csv"):
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t" if p.suffix == ".jsonl" else None)
            for row in reader:
                texts.append((row.get("text") or "").strip() if isinstance(row, dict) else str(row).strip())
    else:  # txt: по абзацу на строку
        texts = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    texts = [t for t in texts if t][:limit]
    if not texts:
        die(f"в калибровочном файле {p} не найдено текстов (нужно поле 'text')")
    return texts


def load_prompts(path: Optional[str]) -> List[str]:
    if not path:
        return list(DEFAULT_PROMPTS)
    p = Path(path)
    if not p.exists():
        die(f"--bench-prompts-file: файл {p} не найден")
    prompts: List[str] = []
    if p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("prompts", [])
        for it in items:
            prompts.append(it.get("text") or it.get("prompt") or str(it) if isinstance(it, dict) else str(it))
    else:
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    obj = json.loads(ln)
                    if isinstance(obj, dict):
                        ln = obj.get("text") or obj.get("prompt") or ln
                except Exception:
                    pass
                prompts.append(ln)
    if not prompts:
        die(f"в {p} не найдено промптов")
    return prompts


def resolve_calib_data(args: argparse.Namespace, engine: str) -> Tuple[Any, str]:
    """Калибровочные данные: локальный файл -> список текстов; иначе имя HF-датасета.

    Возвращает (данные, описание источника). Для autoawq можно передать строку-имя
    датасета (он грузит сам); для gptqmodel нужен явный список текстов.
    """
    ref = args.calib_dataset
    if Path(ref).is_file():
        texts = load_calib_texts(ref)[: max(args.num_samples, 1)]
        return texts, f"local:{ref}"

    name = ref
    if engine == "autoawq":
        # autoawq сам загружает датасет (pileval -> mit-han-lab/pile-val-backup)
        return name, f"datasets:{name}"

    # gptqmodel: грузим тексты сами
    try:
        from datasets import load_dataset
    except ImportError:
        die("нет пакета datasets. Установка:\n    pip install datasets")

    try:
        if name == "pileval":
            ds = load_dataset("mit-han-lab/pile-val-backup", split="validation")
            col = "text" if "text" in ds.column_names else ("content" if "content" in ds.column_names
                                                             else ds.column_names[0])
        else:
            ds = load_dataset(name, split=args.split)
            if args.text_column not in ds.column_names:
                die(f"в датасете '{name}' нет колонки '{args.text_column}'; колонки: {ds.column_names}")
            col = args.text_column
    except Exception as e:
        die(f"не удалось загрузить калибровочный датасет '{name}': {e}\n"
            "  используйте локальный файл: --calib-dataset <путь к .txt/.jsonl/.json>")

    ds = ds.shuffle(seed=42)
    n = min(len(ds), max(args.num_samples, 1))
    texts = [str(ds[i][col]).strip() for i in range(n) if str(ds[i][col]).strip()]
    if not texts:
        die(f"в датасете '{name}' не найдено текстов")
    return texts, f"datasets:{name}"


# --------------------------------------------------------------------------- imports

def import_torch():
    try:
        import torch
        return torch
    except Exception as e:
        die(f"нет torch. Установка:\n    pip install torch\nпричина: {e}")


def import_transformers():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer
    except Exception as e:
        die(f"нет transformers. Установка:\n    pip install -U transformers\nпричина: {e}")


def import_awqconfig():
    try:
        from transformers import AwqConfig
        return AwqConfig
    except Exception:
        pass
    try:
        from transformers.utils.quantization_config import AwqConfig
        return AwqConfig
    except Exception as e:
        die(f"transformers без AwqConfig. Обновите: pip install -U transformers\nпричина: {e}")


def import_autoawq():
    """Возвращает (AutoAWQForCausalLM, supported_model_types|None, error|None).

    autoawq сбрасывает warning-фильтры своим `simplefilter("default")` прямо при
    импорте, поэтому баннер deprecation глушу через showwarning, а не фильтрами.
    """
    orig_show = warnings.showwarning
    warnings.showwarning = lambda *a, **k: None
    try:
        try:
            from awq import AutoAWQForCausalLM  # autoawq >= 0.2
            from awq.models.auto import AWQ_CAUSAL_LM_MODEL_MAP
            return AutoAWQForCausalLM, set(AWQ_CAUSAL_LM_MODEL_MAP.keys()), None
        except Exception:
            pass
        try:
            from awq import AutoAWQ  # старый API
            return AutoAWQ, None, None
        except Exception as e:
            return None, None, str(e)
    finally:
        warnings.showwarning = orig_show


def import_gptqmodel():
    try:
        import gptqmodel  # noqa: F401
        return True
    except Exception:
        return False


def filter_signature_kwargs(func, kwargs: Dict[str, Any], what: str) -> Dict[str, Any]:
    try:
        params = set(inspect.signature(func).parameters.keys())
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(func).parameters.values()):
        return dict(kwargs)
    dropped = {k: v for k, v in kwargs.items() if k not in params}
    for k in dropped:
        warn(f"{what}: параметр '{k}' не поддерживается этой версией — пропущен")
    return {k: v for k, v in kwargs.items() if k in params}


# --------------------------------------------------------------------------- quantize (child)

def normalize_checkpoint_config(out_dir: str, bits: int, group_size: int,
                                zero_point: bool, excluded: List[str]) -> None:
    """Приводит quantization_config в config.json к каноничному HF-AWQ виду.

    Гарантирует bits/group_size/zero_point/version и modules_to_not_convert —
    независимо от того, какой движок квантизации сохранил чекпоинт.
    """
    cfg_path = Path(out_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    q = cfg.get("quantization_config") or {}
    q["quant_method"] = "awq"
    q["bits"] = bits
    q["group_size"] = group_size
    q["zero_point"] = zero_point
    q.setdefault("version", "gemm")
    if excluded:
        q["modules_to_not_convert"] = excluded
    cfg["quantization_config"] = q
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def save_tokenizer_and_genconfig(src: str, out_dir: str, trust_remote_code: bool,
                                 local_files_only: bool) -> None:
    AutoTokenizer = import_transformers()
    try:
        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code,
                                            local_files_only=local_files_only)
        tok.save_pretrained(out_dir)
    except Exception as e:
        warn(f"токенизатор не сохранён из {src}: {e}")
    gen_src = Path(src) / "generation_config.json"
    gen_dst = Path(out_dir) / "generation_config.json"
    if gen_src.is_file() and not gen_dst.exists():
        shutil.copyfile(gen_src, gen_dst)


def run_quantize_autoawq(args, resolved: str, quant_config: Dict[str, Any],
                         calib_data: Any, out_dir: str, torch) -> None:
    AutoAWQForCausalLM, supported, err = import_autoawq()
    if AutoAWQForCausalLM is None:
        die("не найдена библиотека AutoAWQ. Установка:\n"
            "    pip install autoawq\n"
            f"причина: {err}")
    AutoTokenizer = import_transformers()

    device_map = "auto"
    # На CPU fp16 работает плохо (многие операции эмулируются) — берём bf16.
    quant_dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
    load_kwargs = dict(
        torch_dtype=quant_dtype,
        trust_remote_code=args.trust_remote_code,
        safetensors=True,
        device_map=device_map,
        low_cpu_mem_usage=True,
        use_cache=False,
    )
    load_kwargs = filter_signature_kwargs(AutoAWQForCausalLM.from_pretrained, load_kwargs,
                                          "AutoAWQ.from_pretrained")
    log(f"загрузка модели в {quant_dtype} для AWQ-поиска...")
    awq_model = AutoAWQForCausalLM.from_pretrained(resolved, **load_kwargs)

    # объединяю исключения уровня model-класса (mixtral и т.п.) с моими
    existing = list(getattr(awq_model, "modules_to_not_convert", None) or [])
    merged = normalize_exclude_patterns(existing + list(quant_config.get("modules_to_not_convert") or []))
    if merged:
        awq_model.modules_to_not_convert = merged
    quant_config["modules_to_not_convert"] = merged or None

    tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=args.trust_remote_code,
                                              local_files_only=args.local_files_only)
    q_kwargs: Dict[str, Any] = {
        "quant_config": quant_config,
        "calib_data": calib_data,
        "split": args.split,
        "text_column": args.text_column,
        "max_calib_samples": args.num_samples,
        "max_calib_seq_len": args.max_seq_length,
    }
    if args.batch_size > 0:
        q_kwargs["n_parallel_calib_samples"] = args.batch_size
    q_kwargs = filter_signature_kwargs(awq_model.quantize, q_kwargs, "AutoAWQ.quantize")
    log(f"AWQ-поиск и квантизация ({args.num_samples} примеров, seq={args.max_seq_length})...")
    awq_model.quantize(tokenizer, **q_kwargs)

    os.makedirs(out_dir, exist_ok=True)
    awq_model.save_quantized(out_dir)
    save_tokenizer_and_genconfig(resolved, out_dir, args.trust_remote_code, args.local_files_only)


def run_quantize_gptqmodel(args, resolved: str, bits: int, group_size: int,
                           zero_point: bool, excluded: List[str], calib_data: Any,
                           out_dir: str, torch) -> None:
    try:
        from gptqmodel import GPTQModel, AWQConfig, CalibrationConfig
    except Exception as e:
        die("не найден gptqmodel. Установка:\n"
            "    pip install -U gptqmodel\n"
            "gptqmodel содержит AWQ-реализацию и awq-ядра (machete/marlin/gemm) для transformers 5.x\n"
            f"причина: {e}")

    try:
        qc = AWQConfig(bits=bits, group_size=group_size, sym=not zero_point,
                       format="gemm", modules_to_not_convert=excluded or None)
    except TypeError:
        qc = AWQConfig(bits=bits, group_size=group_size, format="gemm",
                       modules_to_not_convert=excluded or None)

    device = "cuda:0" if torch.cuda.is_available() else None
    log(f"загрузка модели через gptqmodel (device={device or 'cpu'})...")
    if args.trust_remote_code:
        os.environ["GPTQ_BYPASS_SAFETY_CHECKS"] = "1"
    model = GPTQModel.load(resolved, quantize_config=qc,
                           trust_remote_code=args.trust_remote_code,
                           device=device)
    batch = args.batch_size if args.batch_size > 0 else "auto"
    calib = CalibrationConfig(dataset=calib_data, batch_size=batch)
    log(f"AWQ-поиск и квантизация ({len(calib_data) if isinstance(calib_data, list) else 'dataset'} "
        f"примеров, batch={batch})...")
    model.quantize(calibration=calib)
    os.makedirs(out_dir, exist_ok=True)
    model.save(out_dir)
    save_tokenizer_and_genconfig(resolved, out_dir, args.trust_remote_code, args.local_files_only)


def run_quantize_single(args: argparse.Namespace, result_path: Optional[str]) -> None:
    result: Dict[str, Any] = {
        "variant": args.qkey, "path": args.quant_dir, "ok": False,
        "error": None, "engine": args.quant_engine,
    }
    t0 = time.perf_counter()
    try:
        configure_quant_logging(args.log_level)
        torch = import_torch()
        resolved, snapshot, source = resolve_model(args.model, args.local_files_only)
        model_path = snapshot or resolved  # локальный снапшот: без HTTP-обращений к HF

        cfg = read_config_json(args.model, snapshot)
        moe = detect_moe(cfg)
        log(f"[{args.qkey}] модель: {model_path} ({source})")
        log(f"[{args.qkey}] архитектура: {', '.join(str(a) for a in moe['architectures']) or '?'}")
        if moe["is_moe"]:
            log(f"[{args.qkey}] MoE: да (экспертов: {moe.get('experts')}) — "
                f"роутеры {'защищены' if not args.moe_no_protect else 'НЕ защищены (--moe-no-protect)'}")

        engine = args.quant_engine
        if engine == "auto":
            model_type = str(cfg.get("model_type", ""))
            awq_cls, supported, err = import_autoawq()
            if awq_cls is not None and supported and model_type in supported:
                engine = "autoawq"
            else:
                engine = "gptqmodel"
            log(f"[{args.qkey}] движок квантизации: {engine}"
                + ("" if engine != "gptqmodel" else f" (autoawq не поддерживает model_type='{model_type}')"))
        result["engine"] = engine

        if not torch.cuda.is_available():
            warn("CUDA не найдена — квантизация пойдёт на CPU (значительно медленнее; "
                 "для больших моделей это может занять очень много времени)")

        exclude_patterns = build_excludes(moe, protect_moe=not args.moe_no_protect,
                                          extra=args.ignore_extra)
        excluded_modules = resolve_exclude_modules(model_path, exclude_patterns)
        log(f"[{args.qkey}] защищено модулей: {len(excluded_modules)}")
        if args.verbose and excluded_modules:
            shown = excluded_modules[:20]
            log("примеры: " + ", ".join(shown) + ("..." if len(excluded_modules) > 20 else ""))

        zero_point = not args.symmetric
        calib_data, calib_desc = resolve_calib_data(args, engine)
        log(f"[{args.qkey}] калибровка: {calib_desc}")

        out_dir = args.quant_dir
        marker = Path(out_dir) / "config.json"
        if marker.is_file() and not args.force:
            log(f"[{args.qkey}] уже собран: {out_dir} (--force для пересборки)")
            result.update(ok=True, skipped=True, sec=0.0, size_mb=dir_size_mb(out_dir))
            _write_result(result_path, result)
            return

        bits, group_size = args.bits, args.group_size
        if engine == "autoawq":
            quant_config = {
                "zero_point": zero_point,
                "q_group_size": group_size,
                "w_bit": bits,
                "version": "gemm",
                "modules_to_not_convert": excluded_modules or None,
            }
            run_quantize_autoawq(args, model_path, quant_config, calib_data, out_dir, torch)
        else:
            run_quantize_gptqmodel(args, model_path, bits, group_size, zero_point,
                                   excluded_modules, calib_data, out_dir, torch)

        normalize_checkpoint_config(out_dir, bits, group_size, zero_point, excluded_modules)

        out_cfg = read_config_json(out_dir, out_dir)
        if not out_cfg.get("quantization_config"):
            warn("quantization_config отсутствует в config.json; "
                 "checkpoint сохранён, но проверьте совместимость загрузчика")
        shards = list(Path(out_dir).glob("*.safetensors"))
        if not shards:
            raise RuntimeError("сохранение не дало *.safetensors")

        sec = round(time.perf_counter() - t0, 1)
        result.update(ok=True, sec=sec, size_mb=dir_size_mb(out_dir),
                      shards=len(shards),
                      quant_config={"bits": bits, "group_size": group_size,
                                    "zero_point": zero_point, "version": "gemm",
                                    "modules_to_not_convert": excluded_modules})
        log(f"[{args.qkey}] готово за {sec}s, {result['size_mb']} МБ -> {out_dir}")
    except SystemExit:
        raise
    except Exception as e:
        result["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()
        traceback.print_exc()
    finally:
        try:
            gc.collect()
            torch_ = import_torch()
            if torch_ is not None and torch_.cuda.is_available():
                torch_.cuda.empty_cache()
        except Exception:
            pass
        if result_path:
            _write_result(result_path, result)


# --------------------------------------------------------------------------- bench (child)

def resolve_device(device: str, torch) -> str:
    if device != "auto":
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def resolve_dtype(dtype: str, device: str, torch):
    import torch as _t
    if dtype != "auto":
        mapping = {"fp16": _t.float16, "bf16": _t.bfloat16, "fp32": _t.float32}
        if dtype not in mapping:
            die(f"неизвестный --dtype '{dtype}'; доступно: auto, fp16, bf16, fp32")
        return mapping[dtype]
    return _t.float16 if device.startswith("cuda") else _t.bfloat16


def machete_preflight(device: str, torch) -> None:
    """Мachete: Linux + CUDA + Hopper SM90; предупреждаю про JIT-сборку ядра."""
    if platform.system() != "Linux":
        die(f"machete-ядро собрано под Linux (CUTLASS SM90); на '{platform.system()}' "
            "используйте backend marlin/gemm/auto или перенос на Linux GPU-хост")
    if not torch.cuda.is_available():
        die("machete требует CUDA; используйте --device cpu и backend auto/torch_awq (отладка)")
    idx = 0
    try:
        if ":" in device:
            idx = int(device.split(":")[1])
        torch.cuda.get_device_properties(idx)
    except Exception:
        idx = 0
    try:
        cap = torch.cuda.get_device_capability(idx)
    except Exception:
        cap = (0, 0)
    if cap < (9, 0):
        die(f"machete требует NVIDIA Hopper (SM90+); найден SM{cap[0]}{cap[1]} — "
            "используйте backend marlin (SM80+) или auto")
    if not import_gptqmodel():
        die("machete-ядро живёт в gptqmodel: pip install -U gptqmodel")
    warn("первый запуск machete может собрать JIT-ядро (nvcc + загрузка CUTLASS, несколько минут; "
         "кэш: GPTQMODEL_CACHE_DIR)")


def resolve_model_class(cfg: Dict[str, Any]):
    """Auto-класс под architecture: ForCausalLM / ForConditionalGeneration (VLM) / точный класс."""
    import transformers
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    for a in archs:
        if a.endswith("ForCausalLM"):
            return transformers.AutoModelForCausalLM
    for a in archs:
        if "ForConditionalGeneration" in a or "ForImageTextToText" in a:
            for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
                cls = getattr(transformers, name, None)
                if cls is not None:
                    return cls
    for a in archs:
        cls = getattr(transformers, a, None)
        if cls is not None:
            return cls
    return transformers.AutoModelForCausalLM


def _apply_chat_template(prompt: str, tok) -> str:
    try:
        if getattr(tok, "chat_template", None):
            msgs = [{"role": "user", "content": prompt}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        warn(f"chat template недоступен ({e}); использую сырой промпт")
    return prompt


def run_bench_single(args: argparse.Namespace, result_path: Optional[str]) -> None:
    result: Dict[str, Any] = {
        "variant": args.bench_variant_name, "backend": args.backend,
        "qkey": args.qkey, "ok": False, "error": None,
        "engine": "transformers+gptqmodel", "device": args.device,
    }
    t0 = time.perf_counter()
    try:
        configure_quant_logging(args.log_level)
        torch = import_torch()
        device = resolve_device(args.device, torch)
        result["device"] = device
        if device.startswith("cuda") and not torch.cuda.is_available():
            die(f"--device {device}: CUDA недоступна (используйте --device cpu)")
        dtype = resolve_dtype(args.dtype, device, torch)

        bench_dir = args.bench_model_path
        cfg = read_config_json(bench_dir, bench_dir)
        is_base = args.bench_variant_name == BASE_VARIANT
        multimodal = is_multimodal_cfg(cfg)
        if multimodal:
            warn("мультимодальный чекпойнт: бенчмарк только по тексту (input_ids)")

        # Предупреждаю о нехватке RAM до загрузки модели (частая причина OOM на CPU).
        try:
            import psutil
            need_mb = dir_size_mb(bench_dir)
            avail_mb = psutil.virtual_memory().available / 1024 / 1024
            if need_mb > avail_mb * 0.95:
                warn(f"модель ~{int(need_mb)} МБ при доступной RAM ~{int(avail_mb)} МБ — "
                     "вероятен OOM при загрузке")
        except Exception:
            pass

        if args.backend == "machete" and not is_base:
            machete_preflight(device, torch)
        elif args.backend in ("marlin", "gemm", "gemv", "gemv_fast") and not torch.cuda.is_available():
            warn(f"backend '{args.backend}' рассчитан на CUDA; на CPU работает только auto/torch_awq")
        if not torch.cuda.is_available() and device.startswith("cuda"):
            die(f"--device {device}: CUDA недоступна")

        prompts = load_prompts(args.bench_prompts_file)[: max(args.bench_num_prompts, 1)]
        log(f"[{args.bench_variant_name}] backend={args.backend}, device={device}, dtype={dtype}, "
            f"промптов={len(prompts)}, max_new_tokens={args.bench_max_new_tokens}, "
            f"повторов={args.bench_repeats} (+{args.bench_warmup} прогрев)")

        AutoTokenizer = import_transformers()
        from transformers import TextIteratorStreamer
        tok = AutoTokenizer.from_pretrained(bench_dir, trust_remote_code=args.trust_remote_code,
                                            local_files_only=args.local_files_only)
        ModelCls = resolve_model_class(cfg)

        load_kwargs: Dict[str, Any] = dict(
            dtype=dtype,
            device_map=device,
            trust_remote_code=args.trust_remote_code,
            local_files_only=args.local_files_only,
        )
        if not is_base:
            q = cfg.get("quantization_config") or {}
            if not q:
                die(f"в {bench_dir} нет quantization_config — это не AWQ-чекпоинт "
                    "(или квантизация ещё не завершена)")
            AwqConfig = import_awqconfig()
            override = AwqConfig(
                bits=int(q.get("bits", 4)),
                group_size=int(q.get("group_size", 128)),
                zero_point=bool(q.get("zero_point", True)),
                backend=args.backend,
                modules_to_not_convert=q.get("modules_to_not_convert") or None,
                version=q.get("version", q.get("format", "gemm")),
            )
            load_kwargs["quantization_config"] = override
            # Store quant params for the report snippet
            result["bits"] = int(q.get("bits", 4))
            result["group_size"] = int(q.get("group_size", 128))
            if not import_gptqmodel():
                die("AWQ-загрузка в transformers 5.x требует gptqmodel: "
                    "pip install -U gptqmodel (machete/marlin/gemm-ядра)")

        t_load = time.perf_counter()
        model = ModelCls.from_pretrained(bench_dir, **load_kwargs)
        load_sec = round(time.perf_counter() - t_load, 1)
        result["load_sec"] = load_sec

        applied_backend = None
        try:
            applied_backend = str(model.config.quantization_config.backend)
        except Exception:
            pass
        if not is_base and args.backend != "auto" and applied_backend != args.backend:
            warn(f"transformers применил backend={applied_backend} вместо '{args.backend}' "
                 "(проверьте quantization_config.backend)")

        runs: List[Dict[str, Any]] = []
        sample_text = ""
        with torch.inference_mode():
            for repeat in range(args.bench_repeats + args.bench_warmup):
                for i, prompt in enumerate(prompts):
                    templated = _apply_chat_template(prompt, tok)
                    inputs = tok(templated, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    n_in = int(inputs["input_ids"].shape[1])
                    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
                    gen_kwargs = dict(max_new_tokens=args.bench_max_new_tokens, do_sample=False)
                    if args.temperature and args.temperature > 0:
                        gen_kwargs = dict(max_new_tokens=args.bench_max_new_tokens,
                                          do_sample=True, temperature=args.temperature, top_p=args.top_p)
                    if getattr(tok, "pad_token_id", None) is None:
                        eos = getattr(tok, "eos_token_id", None)
                        if eos is not None:
                            gen_kwargs["pad_token_id"] = eos
                    thread = threading.Thread(target=model.generate,
                                              kwargs={**inputs, **gen_kwargs, "streamer": streamer})
                    ts = time.perf_counter()
                    thread.start()
                    first_t = None
                    parts: List[str] = []
                    for piece in streamer:
                        if first_t is None:
                            first_t = time.perf_counter()
                        parts.append(piece)
                    thread.join()
                    total_s = time.perf_counter() - ts
                    n_out = len(parts)
                    ttft_s = (first_t - ts) if first_t else total_s
                    prefill = n_in / ttft_s if ttft_s > 0 else 0.0
                    decode = (n_out - 1) / (total_s - ttft_s) if total_s - ttft_s > 0 else 0.0
                    if repeat == 0 and i == 0:
                        sample_text = "".join(parts)
                    if repeat < args.bench_warmup:
                        continue
                    runs.append(dict(prompt_idx=i, repeat=repeat, n_in=n_in, n_out=n_out,
                                     ttft_ms=round(ttft_s * 1000, 1), gen_ms=round(total_s * 1000, 1),
                                     prefill_tok_s=round(prefill, 1), decode_tok_s=round(decode, 1),
                                     tpot_ms=round(1000.0 / decode if decode > 0 else 0.0, 1)))

        if sample_text:
            log(f"[{args.bench_variant_name}] пример ответа: {sample_text.strip()[:400]!r}")
        agg = _aggregate_runs(runs)
        result.update(ok=True, runs=runs, agg=agg, sample_text=sample_text[:800],
                      size_mb=dir_size_mb(bench_dir))
        if not is_base:
            result["size_mb"] = dir_size_mb(bench_dir)
    except SystemExit:
        raise
    except Exception as e:
        result["error"] = "".join(traceback.format_exception_only(type(e), e)).strip()
        traceback.print_exc()
    finally:
        try:
            gc.collect()
            torch_ = import_torch()
            if torch_ is not None and torch_.cuda.is_available():
                torch_.cuda.empty_cache()
        except Exception:
            pass
        if result_path:
            _write_result(result_path, result)


def _aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, float]:
    if not runs:
        return {}
    def med(key: str) -> float:
        vals = [r[key] for r in runs if r.get(key) is not None]
        return round(statistics.median(vals), 1) if vals else 0.0
    return {
        "prefill_tok_s": med("prefill_tok_s"),
        "decode_tok_s": med("decode_tok_s"),
        "ttft_ms": med("ttft_ms"),
        "tpot_ms": med("tpot_ms"),
        "gen_ms": med("gen_ms"),
        "n_in_median": med("n_in"),
        "n_out_median": med("n_out"),
    }


# --------------------------------------------------------------------------- reports

def apply_best_backend(args: argparse.Namespace, best: Dict[str, Any]) -> None:
    """Записывает победивший backend в config.json квант-каталога (--apply-best-backend)."""
    if best.get("variant") == BASE_VARIANT:
        warn("победил baseline — backend не применим")
        return
    qdir = Path(args.output_dir) / best.get("qkey", "")
    cfg_path = qdir / "config.json"
    if not cfg_path.is_file():
        warn(f"нет {cfg_path} — backend не записан")
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    q = cfg.setdefault("quantization_config", {})
    q["backend"] = best.get("backend")
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"backend '{q['backend']}' записан в {cfg_path} quantization_config")


def write_reports(args: argparse.Namespace, results: List[Dict[str, Any]],
                  moe: Dict[str, Any], source: str, snapshot: Optional[str]) -> Optional[Dict]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "script": Path(__file__).name, "version": SCRIPT_VERSION,
        "model": args.model, "model_source": source, "snapshot": snapshot,
        "engine": args.quant_engine, "device": args.device, "dtype": args.dtype,
        "moe": moe, "bench_repeats": args.bench_repeats,
        "bench_num_prompts": args.bench_num_prompts,
        "bench_max_new_tokens": args.bench_max_new_tokens,
    }
    payload = {"meta": meta, "results": results}
    (out_dir / "awq_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = ["variant", "backend", "ok", "prefill_tok_s", "decode_tok_s", "ttft_ms", "tpot_ms",
            "n_in_median", "n_out_median", "size_mb", "quant_sec", "engine", "device"]
    with open(out_dir / "awq_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            agg = r.get("agg") or {}
            w.writerow([
                r.get("variant"), r.get("backend", ""), bool(r.get("ok")),
                agg.get("prefill_tok_s", ""), agg.get("decode_tok_s", ""),
                agg.get("ttft_ms", ""), agg.get("tpot_ms", ""),
                agg.get("n_in_median", ""), agg.get("n_out_median", ""),
                r.get("size_mb", ""), r.get("sec", r.get("quant_sec", "")),
                r.get("engine", ""), r.get("device", ""),
            ])

    ok_rows = [r for r in results if r.get("ok") and (r.get("agg") or {}).get("decode_tok_s")]
    best = None
    if ok_rows:
        base_row = next((r for r in ok_rows if r["variant"] == BASE_VARIANT), None)
        base_decode = (base_row["agg"]["decode_tok_s"] if base_row else None)
        best = max(ok_rows, key=lambda r: r["agg"]["decode_tok_s"])
        is_base_best = best["variant"] == BASE_VARIANT
        # For baseline, use the source model path; for quantized, use the qkey dir
        if is_base_best:
            best_dir = snapshot or Path(args.output_dir) / BASE_VARIANT
        else:
            best_dir = Path(args.output_dir) / best.get("qkey", best["variant"])
        
        # Determine model class based on architecture
        archs = [str(a) for a in (moe.get("architectures") or [])]
        is_vlm = any("ForConditionalGeneration" in a or "ForImageTextToText" in a for a in archs)
        model_cls = "AutoModelForImageTextToText" if is_vlm else "AutoModelForCausalLM"
        
        lines = [
            f"Лучший вариант: {best['variant']} (backend={best.get('backend', '-')}, "
            f"decode {best['agg']['decode_tok_s']} tok/s, prefill {best['agg']['prefill_tok_s']} tok/s)",
            f"Модель: {best_dir}",
            f"Движок загрузки: transformers + gptqmodel (backend={best.get('backend', '-')}) на {best.get('device')}",
            "",
            "Запуск генерации (transformers):",
            "",
            "    import torch",
            "    from transformers import AutoTokenizer",
            f"    from transformers import {model_cls}",
        ]
        
        if not is_base_best:
            # Quantized model - include quantization_config
            bits = best.get("bits", 4)
            group_size = best.get("group_size", 64)
            backend = best.get("backend", "machete")
            lines.extend([
                "    from transformers.utils.quantization_config import AwqConfig",
                "",
                f"    tok = AutoTokenizer.from_pretrained(r\"{best_dir}\")",
                f"    model = {model_cls}.from_pretrained(",
                f"        r\"{best_dir}\", dtype=torch.float16, device_map=\"cuda:0\",",
                f"        quantization_config=AwqConfig(bits={bits}, group_size={group_size},",
                f"                                     zero_point=True, backend=\"{backend}\")",
                "    )",
            ])
        else:
            # Baseline - no quantization_config
            lines.extend([
                "",
                f"    tok = AutoTokenizer.from_pretrained(r\"{best_dir}\")",
                f"    model = {model_cls}.from_pretrained(",
                f"        r\"{best_dir}\", dtype=torch.float16, device_map=\"cuda:0\")",
            ])
        
        lines.extend([
            "    inputs = tok(\"Привет!\", return_tensors=\"pt\").to(\"cuda\")",
            "    print(tok.decode(model.generate(**inputs, max_new_tokens=128)[0]))",
            "",
        ])
        
        if args.apply_best_backend and not is_base_best:
            lines.insert(2, f"quantization_config.backend уже записан в config.json ({best_dir})")
        if base_decode and not is_base_best:
            speedup = round(best["agg"]["decode_tok_s"] / base_decode, 2) if base_decode else None
            lines.insert(1, f"Ускорение decode против baseline ({BASE_VARIANT}): {speedup}x")
        
        (out_dir / "best_variant.txt").write_text("\n".join(lines), encoding="utf-8")
    return best


def print_table(results: List[Dict[str, Any]]) -> None:
    rows = []
    base_decode = None
    for r in results:
        agg = r.get("agg") or {}
        d = agg.get("decode_tok_s") or 0.0
        if r.get("variant") == BASE_VARIANT and d:
            base_decode = d
    for r in results:
        agg = r.get("agg") or {}
        d = agg.get("decode_tok_s")
        status = "OK" if r.get("ok") else f"ОШИБКА: {str(r.get('error'))[:60]}"
        if r.get("ok") and d:
            vs = f"{d / base_decode:.2f}x" if base_decode else "-"
            rows.append((r["variant"], r.get("backend", "-"), agg.get("prefill_tok_s", "-"), d, vs,
                         r.get("size_mb", "-"), status))
        else:
            rows.append((r["variant"], r.get("backend", "-"), "-", "-", "-",
                         r.get("size_mb", "-"), status))
    print("\n[awq-pipe] Итоги (медианы):")
    print(f"{'Вариант':<22} {'backend':<10} {'prefill tok/s':>14} {'decode tok/s':>13} "
          f"{'vs base':>8} {'размер, МБ':>11}  статус")
    for v, b, p, d, vs, s, st in rows:
        print(f"{v:<22} {str(b):<10} {str(p):>14} {str(d):>13} {vs:>8} {str(s):>11}  {st}")


# --------------------------------------------------------------------------- orchestration

def spawn_and_wait(cmd: List[str], stage: str, name: str) -> Dict[str, Any]:
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        warn(f"этап {stage} для '{name}' завершился с кодом {proc.returncode}")
        return {"variant": name, "ok": False, "error": f"{stage}: rc={proc.returncode}"}
    return {"variant": name, "ok": True}


def do_dry_run(args: argparse.Namespace) -> None:
    resolved, snapshot, source = resolve_model(args.model, args.local_files_only)
    cfg = read_config_json(args.model, snapshot)
    moe = detect_moe(cfg)
    variants = parse_variants(args.variants)
    combos = {}
    for v in variants:
        combos.setdefault(qkey_of(v), v)
    print("[awq-pipe] ПЛАН (dry-run, без torch/transformers/awq/gptqmodel):")
    print(f"  модель:      {args.model} ({source})")
    print(f"  снапшот:     {snapshot or '-'}")
    print(f"  архитектура: {', '.join(str(a) for a in moe['architectures']) or '—'}")
    print(f"  MoE:         {'да' if moe['is_moe'] else 'нет'}"
          + (f" (экспертов: {moe['experts']}, активных/токен: {moe['experts_per_tok']})"
             if moe.get("experts") else ""))
    print(f"  мультимод.:  {'да (benching text-only)' if is_multimodal_cfg(cfg) else 'нет'}")
    print(f"  движок квант.: {args.quant_engine} "
          "(auto: autoawq если model_type поддерживается, иначе gptqmodel)")
    print(f"  калибровка:  {args.calib_dataset} (samples={args.num_samples}, "
          f"seq={args.max_seq_length}, batch={args.batch_size})")
    print(f"  квант-комбинации (общие веса): {', '.join(combos)}")
    print(f"  этапы:       {args.steps}")
    print(f"  варианты:")
    for v in variants:
        help_txt = BACKEND_HELP.get(v["backend"], "")
        print(f"    - {v['name']}: bits={v['bits']}, group_size={v['group_size']}, "
              f"backend={v['backend']} [{help_txt}]")
    if args.bench_include_base:
        print(f"    - {BASE_VARIANT}: baseline, исходная модель без квантизации")
    print(f"  бенчмарк:    device={args.device}, dtype={args.dtype}, "
          f"промптов={args.bench_num_prompts}, max_new_tokens={args.bench_max_new_tokens}, "
          f"повторов={args.bench_repeats}")
    print(f"  защита MoE:  {'ВЫКЛ (--moe-no-protect)' if args.moe_no_protect else 'роутеры не квантуются'}")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quant_awq.py",
        description="AWQ-квантизация LLM + бенчмарк tok/s через transformers "
                    "(backend machete/marlin/gemm; vLLM и OpenVINO не используются).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", help="repo id HF Hub ИЛИ локальный путь/снапшот из `hf download`")
    p.add_argument("--output-dir", default="./awq_out", help="куда складывать варианты и отчёты")
    p.add_argument("--steps", choices=("all", "quantize", "bench"), default="all")
    p.add_argument("--variants", default=DEFAULT_VARIANTS,
                   help=f"кома-список пресетов из: {', '.join(VARIANTS)}")
    p.add_argument("--engine", choices=("auto", "autoawq", "gptqmodel"), default="auto",
                   help="движок квантизации AWQ: autoawq (до qwen3_moe) или gptqmodel "
                        "(новые архитектуры, awq-ядра)")
    # калибровка
    p.add_argument("--calib-dataset", default="pileval",
                   help="имя HF-датасета (pileval/wikitext) или локальный jsonl/json/txt")
    p.add_argument("--split", default="train", help="split калибровочного датасета")
    p.add_argument("--text-column", default="text", help="колонка текста в датасете")
    p.add_argument("--max-seq-length", type=int, default=512, help="макс. длина калибровки")
    p.add_argument("--num-samples", type=int, default=128, help="сколько калибровочных примеров")
    p.add_argument("--batch-size", type=int, default=0,
                   help="batch калибровки (0 = auto; для autoawq — n_parallel_calib_samples)")
    # устройство / dtype
    p.add_argument("--device", default="auto", help="устройство бенчмарка: auto/cuda:0/cpu")
    p.add_argument("--dtype", default="auto", help="dtype бенчмарка: auto/fp16/bf16/fp32")
    # бенчмарк
    p.add_argument("--bench-repeats", type=int, default=3, help="повторов замера, медиана")
    p.add_argument("--bench-num-prompts", type=int, default=6, help="сколько промптов из набора")
    p.add_argument("--bench-max-new-tokens", type=int, default=256)
    p.add_argument("--bench-warmup", type=int, default=1, help="прогревочных запусков (не считаются)")
    p.add_argument("--bench-prompts-file", default=None,
                   help="файл промптов: txt построчно / jsonl с полем text|prompt / json-массив")
    p.add_argument("--bench-model-path", default=None,
                   help="бенчмаркать внешний AWQ-чекпоинт (пропуская квантизацию qkey-каталогов)")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = жадная генерация (детерминированный бенчмарк)")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--bench-include-base", action="store_true",
                   help="добавить baseline (без квантизации) для расчёта ускорения")
    # прочее
    p.add_argument("--ignore-extra", default="",
                   help="доп. исключения через запятую (имя модуля или паттерн, re:<regex>)")
    p.add_argument("--moe-no-protect", action="store_true",
                   help="НЕ защищать роутеры/гейты MoE (по умолчанию защищены)")
    p.add_argument("--no-moe-protect", dest="moe_no_protect", action="store_false",
                   help=argparse.SUPPRESS)
    p.add_argument("--allow-cpu", action="store_true",
                   help="разрешить квантизацию без CUDA (медленно)")
    p.add_argument("--no-allow-cpu", dest="allow_cpu", action="store_false", help=argparse.SUPPRESS)
    p.add_argument("--apply-best-backend", action="store_true",
                   help="записать победивший backend в config.json квант-чекпоинта")
    p.add_argument("--trust-remote-code", action="store_true", default=True)
    p.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")
    p.add_argument("--local-files-only", action="store_true", default=False,
                   help="не ходить в сеть: только кэш HF/локальные пути (или HF_HUB_OFFLINE=1)")
    p.add_argument("--no-local-files-only", dest="local_files_only", action="store_false")
    p.add_argument("--force", action="store_true", default=False,
                   help="пересобрать квант-чекпоинт, даже если уже есть")
    p.add_argument("--no-force", dest="force", action="store_false", help=argparse.SUPPRESS)
    p.add_argument("--verbose", action="store_true", help="показывать примеры защищённых модулей")
    p.add_argument("--no-verbose", dest="verbose", action="store_false", help=argparse.SUPPRESS)
    p.add_argument("--log-level", choices=("warning", "info", "debug"), default="warning",
                   help="подробность логов transformers/gptqmodel")
    p.add_argument("--dry-run", action="store_true",
                   help="показать план (детект MoE, варианты, backend-ы) без тяжёлых импортов")
    # скрытые (child-режим)
    p.add_argument("--_quantize-single", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_bench-single", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--qkey", default=None, help=argparse.SUPPRESS)
    p.add_argument("--quant-dir", default=None, help=argparse.SUPPRESS)
    p.add_argument("--quant-engine", default="auto", help=argparse.SUPPRESS)
    p.add_argument("--bits", type=int, default=4, help=argparse.SUPPRESS)
    p.add_argument("--group-size", type=int, default=64, help=argparse.SUPPRESS)
    p.add_argument("--symmetric", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--bench-variant-name", default=None, help=argparse.SUPPRESS)
    p.add_argument("--backend", default="auto", help=argparse.SUPPRESS)
    p.add_argument("--result-json", default=None, help=argparse.SUPPRESS)
    return p


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()

    if args._quantize_single:
        run_quantize_single(args, args.result_json)
        return
    if args._bench_single:
        run_bench_single(args, args.result_json)
        return

    if not args.model:
        die("укажите --model (repo id с HF Hub или локальный путь/снапшот из `hf download`)")

    resolved, snapshot, source = resolve_model(args.model, args.local_files_only)
    cfg = read_config_json(args.model, snapshot)
    moe = detect_moe(cfg)
    variants = parse_variants(args.variants)

    print("=" * 72)
    print("AWQ КВАНТИЗАЦИЯ + БЕНЧМАРК TOK/S (transformers, без vLLM/OpenVINO)")
    print("=" * 72)
    print(f"Модель     : {args.model} ({source})")
    print(f"Архитектура: {', '.join(str(a) for a in moe['architectures']) or '?'}")
    print(f"MoE        : {'ДА — роутеры защищены' if moe['is_moe'] and not args.moe_no_protect else 'нет'}")
    print(f"Варианты   : {', '.join(v['name'] for v in variants)}")
    print(f"Результат  : {args.output_dir}")
    print("=" * 72)

    if args.dry_run:
        log("DRY-RUN: тяжёлые библиотеки не импортированы.")
        do_dry_run(args)
        return

    self_exe = [sys.executable, str(Path(__file__).resolve())]
    results: List[Dict[str, Any]] = []

    if args.steps in ("quantize", "all"):
        combos: Dict[str, Dict[str, Any]] = {}
        for v in variants:
            combos.setdefault(qkey_of(v), v)
        for qkey, params in combos.items():
            qdir = Path(args.output_dir) / qkey
            rj = Path(args.output_dir) / f".result_quant_{qkey}.json"
            cmd = self_exe + [
                "--model", args.model, "--output-dir", args.output_dir,
                "--_quantize-single", "--qkey", qkey, "--quant-dir", str(qdir),
                "--quant-engine", args.engine,
                "--bits", str(params["bits"]), "--group-size", str(params["group_size"]),
            ]
            if not params.get("zero_point", True):
                cmd += ["--symmetric"]
            cmd += [
                "--calib-dataset", args.calib_dataset, "--split", args.split,
                "--text-column", args.text_column,
                "--num-samples", str(args.num_samples), "--max-seq-length", str(args.max_seq_length),
                "--batch-size", str(args.batch_size),
                "--ignore-extra", args.ignore_extra,
                "--trust-remote-code" if args.trust_remote_code else "--no-trust-remote-code",
                "--local-files-only" if args.local_files_only else "--no-local-files-only",
                "--allow-cpu" if args.allow_cpu else "--no-allow-cpu",
                "--force" if args.force else "--no-force",
                "--verbose" if args.verbose else "--no-verbose",
                "--moe-no-protect" if args.moe_no_protect else "--no-moe-protect",
                "--log-level", args.log_level,
                "--result-json", str(rj),
            ]
            log(f">>> квантизация '{qkey}' в подпроцессе (engine={args.engine})...")
            res = spawn_and_wait(cmd, "quantize", qkey)
            if rj.exists():
                results.append(json.loads(rj.read_text(encoding="utf-8")))
            elif not res["ok"]:
                results.append(res)

    if args.steps in ("bench", "all"):
        bench_names = [v["name"] for v in variants]
        if args.bench_include_base:
            bench_names.append(BASE_VARIANT)
        for name in bench_names:
            v = next((x for x in variants if x["name"] == name), None)
            if v is None:
                qdir = resolved  # baseline: исходная модель
            else:
                qdir = args.bench_model_path or str(Path(args.output_dir) / qkey_of(v))
            if name != BASE_VARIANT and not (Path(qdir) / "config.json").exists():
                warn(f"нет {qdir} — вариант '{name}' пропущен (сначала --steps quantize)")
                results.append({"variant": name, "ok": False, "qkey": qkey_of(v) if v else None,
                                "backend": v["backend"] if v else None,
                                "error": "нет собранного квант-чекпоинта"})
                continue
            rj = Path(args.output_dir) / f".result_bench_{name}.json"
            cmd = self_exe + [
                "--model", args.model, "--output-dir", args.output_dir,
                "--_bench-single", "--bench-model-path", qdir,
                "--bench-variant-name", name, "--qkey", qkey_of(v) if v else None,
                "--backend", v["backend"] if v else "auto",
                "--device", args.device, "--dtype", args.dtype,
                "--bench-repeats", str(args.bench_repeats),
                "--bench-num-prompts", str(args.bench_num_prompts),
                "--bench-max-new-tokens", str(args.bench_max_new_tokens),
                "--bench-warmup", str(args.bench_warmup),
                "--bench-prompts-file", args.bench_prompts_file or "",
                "--temperature", str(args.temperature), "--top-p", str(args.top_p),
                "--trust-remote-code" if args.trust_remote_code else "--no-trust-remote-code",
                "--local-files-only" if args.local_files_only else "--no-local-files-only",
                "--log-level", args.log_level,
                "--result-json", str(rj),
            ]
            cmd = [c for c in cmd if c is not None]
            log(f">>> бенчмарк '{name}' (backend={v['backend'] if v else '-'}) в подпроцессе...")
            spawn_and_wait(cmd, "bench", name)
            if rj.exists():
                results.append(json.loads(rj.read_text(encoding="utf-8")))
            else:
                results.append({"variant": name, "ok": False, "error": "bench: нет результата"})

    results = _dedupe_by_variant(results)
    best = write_reports(args, results, moe, source, snapshot)
    print_table(results)
    if best:
        print(f"\n[awq-pipe] Лучший вариант: {best['variant']} -> "
              f"{best.get('qkey') or best['variant']} (подробности в best_variant.txt)")
        if args.apply_best_backend:
            apply_best_backend(args, best)
    if not any(r.get("ok") for r in results):
        sys.exit(1)


def _dedupe_by_variant(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for r in results:
        name = r.get("variant")
        if not name:
            continue
        prev = seen.get(name)
        # предпочитаем результат с метриками
        if prev is None or (r.get("agg") and not prev.get("agg")):
            seen[name] = r
    return list(seen.values())


if __name__ == "__main__":
    main()