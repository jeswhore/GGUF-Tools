#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quant_pipeline_openvino.py — квантизация LLM (INT4/INT8, NNCF) + бенчмарк tok/s на OpenVINO.

Пайплайн (vLLM НЕ используется):
    transformers (HF) -> экспорт в OpenVINO IR + NNCF weight-compression (INT4/INT8)
    -> бенчмарк decode/prefill tok/s через openvino_genai.LLMPipeline (fallback: optimum)

Модель задаётся либо локальным путём (в т.ч. снапшот из кэша `hf download`,
просто скопируйте путь снапшота), либо repo id с HF Hub — тогда модель берётся
из кэша `hf download`/`huggingface-cli download`, а недостающие файлы докачиваются.

Примеры:
    # план без тяжёлых импортов
    python quant_pipeline_openvino.py --model Qwen/Qwen3.5-27B-A3B --dry-run

    # полный прогон: INT4 + бенчмарк + baseline
    python quant_pipeline_openvino.py --model Qwen/Qwen3.5-27B-A3B \
        --output-dir ./quant_out --variants int4_g64,int4_g128,int4_g64_gptq \
        --bench-repeats 3 --bench-max-new-tokens 256 --bench-include-base

    # только квантизация / только бенчмарк готовых вариантов
    python quant_pipeline_openvino.py --model <репо или путь> --steps quantize
    python quant_pipeline_openvino.py --model <репо или путь> --steps bench

Офлайн (модель уже в кэше `hf download`):
    HF_HUB_OFFLINE=1 python quant_pipeline_openvino.py --model <repo_id> ...
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_VERSION = "1.0-ov"
DEFAULT_GROUP_SIZE = 64
BASE_VARIANT = "base"  # baseline: IR без сжатия весов (fp32/fp16 как экспортирует optimum)

# Пресеты weight-compression (NNCF). needs_dataset -> требуется калибровочный датасет.
VARIANTS: Dict[str, Dict[str, Any]] = {
    "int4_g64":      dict(bits=4, group_size=64, sym=False),
    "int4_g128":     dict(bits=4, group_size=128, sym=False),
    "int4_g64_sym":  dict(bits=4, group_size=64, sym=True),
    "int4_g64_gptq": dict(bits=4, group_size=64, sym=False, gptq=True, needs_dataset=True),
    "int4_g64_se":   dict(bits=4, group_size=64, sym=False, scale_estimation=True, needs_dataset=True),
    "int8_sym":      dict(bits=8, sym=True),
}
DEFAULT_VARIANTS = "int4_g64"

# Роутеры/гейты экспертов MoE не квантуем (маршрутизация остаётся в полной точности).
MOE_ROUTER_PATTERNS = [
    r"re:.*mlp\.gate$",               # Qwen2/3 MoE, DeepSeek-V2/V3, GLM-4-MoE, OLMoE
    r"re:.*block_sparse_moe\.gate$",  # Mixtral
    r"re:.*mlp\.router$",
    r"re:.*\.router$",
    r"re:.*\.gating$",
    r"re:.*experts\.gate$",
]

VLM_ARCH_HINTS = ("vl", "vision", "omni", "video", "audio", "asr", "tts", "ocr", "image")

DEFAULT_PROMPTS = [
    "Объясни своими словами, чем MoE-модель отличается от плотной трансформер-модели "
    "и почему её декодирование быстрее при том же качестве.",
    "Write a short Python function that returns the median of a list without using statistics.median.",
    "Составь план из 5 шагов для миграции сервиса с NVIDIA GPU на Intel CPU с OpenVINO.",
    "Name three common pitfalls when quantizing large language models to INT4 and how to mitigate each.",
    "Переведи на английский: «Квантизация весов ускоряет инференс за счёт уменьшения трафика памяти».",
    "Summarize in 2 sentences why weight-only INT4 quantization speeds up LLM decoding more than prefill.",
]


# --------------------------------------------------------------------------- utils

def log(msg: str) -> None:
    print(f"[ov-pipe] {msg}", flush=True)


def configure_quant_logging(level: str = "WARNING") -> None:
    """Не даю NNCF/Optimum печатать повторяющийся прогресс при импорте и сжатии.

    По умолчанию остаются только предупреждения и ошибки. Отдельный шумный tqdm-виджет
    NNCF может писать напрямую в stderr во время импорта, поэтому его тоже скрываем.
    """
    numeric = getattr(logging, level.upper(), logging.WARNING)
    if not isinstance(numeric, int):
        numeric = logging.WARNING
    for logger_name in ("nncf", "optimum", "optimum.intel", "transformers"):
        logging.getLogger(logger_name).setLevel(numeric)
    # Прогресс-бар оставляем: сейчас он перерисовывается по месту, а не дублирует строки.
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.enable_progress_bar()
    except Exception:
        pass

def warn(msg: str) -> None:
    print(f"[ov-pipe] ПРЕДУПРЕЖДЕНИЕ: {msg}", flush=True)


def die(msg: str, code: int = 2) -> None:
    print(f"[ov-pipe] ОШИБКА: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def read_config_json(model_ref: str, resolved_path: Optional[str]) -> Dict[str, Any]:
    """config.json без transformers: локальный путь или снапшот из кэша HF."""
    if resolved_path:
        cfg_path = Path(resolved_path) / "config.json"
    else:
        cand = Path(model_ref).expanduser() / "config.json"
        cfg_path = cand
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
    cfg_d = cfg
    experts = None
    for key in ("num_experts", "n_routed_experts", "num_local_experts",
                "moe_num_experts", "num_routed_experts"):
        if isinstance(cfg_d.get(key), int) and cfg_d[key] > 1:
            experts = cfg_d[key]
            break
    per_tok = None
    for key in ("num_experts_per_tok", "moe_num_experts_per_tok", "num_experts_per_token"):
        if isinstance(cfg_d.get(key), int):
            per_tok = cfg_d[key]
            break
    is_moe = bool(experts) or any("moe" in a for a in archs)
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


def check_text_llm(cfg: Dict[str, Any]) -> None:
    """Скрипт про текстовые LLM; мультимодальные архитектуры — не наш путь."""
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    for a in archs:
        low = a.lower()
        if any(h in low for h in VLM_ARCH_HINTS):
            die(f"архитектура {a} — мультимодальная (VL/Omni/ASR и т.п.). "
                "Скрипт рассчитан на текстовые LLM; для VLM экспортируйте текстовую "
                "часть отдельным чекпойнтом или используйте VLMPipeline из openvino-genai.")


def parse_variants(spec: str) -> List[Dict[str, str]]:
    """'int4_g64,int4_g128' -> [{'name': 'int4_g64', ...}, ...]"""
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


def build_quant_kwargs(variant: Dict[str, Any], args: argparse.Namespace,
                       moe: Dict[str, Any]) -> Dict[str, Any]:
    """kwargs для OVWeightQuantizationConfig из пресета + CLI-переопределений."""
    kw: Dict[str, Any] = dict(
        bits=variant["bits"],
        sym=variant["sym"],
        ratio=args.ratio,
        all_layers=None,  # по умолчанию NNCF держит вход/выход (embeddings/lm_head) в высокой точности
    )
    gs = args.group_size or variant.get("group_size")
    if gs:
        kw["group_size"] = gs
    if variant.get("gptq"):
        kw["gptq"] = True
    if variant.get("scale_estimation"):
        kw["scale_estimation"] = True
    if variant.get("needs_dataset") or args.dataset is not None:
        ds = args.dataset or "wikitext2"
        if os.path.exists(ds):
            kw["dataset"] = load_calib_texts(ds)
        else:
            # строковые датасеты optimum-intel поддерживают опцию seq_len
            kw["dataset"] = f"{ds}:seq_len={args.max_seq_length}"
        kw["num_samples"] = args.num_samples
    if kw.get("gptq") or kw.get("scale_estimation"):
        kw.setdefault("dataset", f"wikitext2:seq_len={args.max_seq_length}")
        kw.setdefault("num_samples", args.num_samples)
    kw["tokenizer"] = args.model
    kw["processor"] = args.model

    # игнор-скоуп: роутеры MoE + пользовательские паттерны
    patterns: List[str] = []
    if moe.get("is_moe") and not args.moe_no_protect:
        patterns += MOE_ROUTER_PATTERNS
    for extra in (args.ignore_extra or "").split(","):
        extra = extra.strip()
        if extra:
            patterns.append(extra if extra.startswith("re:") else f"re:{extra}")
    if patterns:
        kw["ignored_scope"] = {"patterns": patterns}
    return kw


def load_calib_texts(path: str, limit: int = 4096) -> List[str]:
    """Локальный калибровочный файл: jsonl/json/csv (поле text) или txt."""
    p = Path(path)
    texts: List[str] = []
    if p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            texts = [d.get("text", "") if isinstance(d, dict) else str(d) for d in data]
    elif p.suffix in (".jsonl", ".csv"):
        import csv as _csv
        with open(p, newline="", encoding="utf-8") as f:
            reader = _csv.DictReader(f, delimiter="\t" if p.suffix == ".jsonl" else None)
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


def dir_size_mb(path: str) -> float:
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return round(total / 1024 / 1024, 1)


def mean_of(x) -> float:
    """PerfMetrics-величина может быть MeanStd(.mean) или скаляром."""
    return float(getattr(x, "mean", x))


# --------------------------------------------------------------------------- lazy imports

def import_optimum():
    try:
        from optimum.intel import OVModelForCausalLM
        from optimum.intel.openvino import OVWeightQuantizationConfig
        try:
            from optimum.intel import OVModelForVisualCausalLM
        except ImportError:
            OVModelForVisualCausalLM = None  # старый optimum-intel без VLM-класса
        return OVModelForCausalLM, OVWeightQuantizationConfig, OVModelForVisualCausalLM
    except Exception as e:
        msg = str(e)
        if "huggingface-hub" in msg and "found huggingface-hub" in msg:
            die("конфликт версий: transformers требует huggingface-hub<2.0, а установлен "
                "huggingface-hub==2.7.0\n"
                "    pip install \"huggingface-hub>=1.5.0,<2.0\" \"transformers<5\"\n"
                "    pip install -U 'optimum-intel[openvino,nncf]'\n"
                f"исходная причина: {e}")
        die("нет optimum-intel/openvino. Установка:\n"
            "    pip install -U 'optimum-intel[openvino,nncf]'\n"
            f"причина: {e}")


def import_genai():
    try:
        import openvino_genai  # noqa: F401
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- stage: quantize (child)

def run_quantize_single(args: argparse.Namespace, result_path: str) -> None:
    t0 = time.perf_counter()
    configure_quant_logging(args.log_level)
    OVModelForCausalLM, OVWeightQuantizationConfig, OVModelForVisualCausalLM = import_optimum()
    resolved, snapshot, source = resolve_model(args.model, args.local_files_only)
    cfg = read_config_json(args.model, snapshot)
    moe = detect_moe(cfg)
    multimodal = is_multimodal_cfg(cfg)
    ModelCls = OVModelForCausalLM
    if multimodal:
        if OVModelForVisualCausalLM is None:
            die("мультимодальный чекпойнт, но в установленном optimum-intel нет "
                "OVModelForVisualCausalLM; обновите: pip install -U optimum-intel")
        ModelCls = OVModelForVisualCausalLM
    is_base = args.variant == BASE_VARIANT

    if is_base:
        qconf = None
        qcfg_dump: Dict[str, Any] = {"variant": BASE_VARIANT, "note": "IR без сжатия весов"}
    else:
        kw = build_quant_kwargs(VARIANTS[args.variant] if args.variant in VARIANTS else {}, args, moe)
        qconf = OVWeightQuantizationConfig(**kw)
        qcfg_dump = qconf.to_dict()

    out_dir = args.output_variant_dir
    marker = Path(out_dir) / "model.xml"
    if marker.exists() and not args.force:
        log(f"[{args.variant}] уже собран ({out_dir}) — пропускаю (--force чтобы пересобрать)")
        _write_result(result_path, {"variant": args.variant, "ok": True, "skipped": True,
                                    "out_dir": out_dir, "sec": 0.0,
                                    "size_mb": dir_size_mb(out_dir), "quant_config": qcfg_dump})
        return

    log(f"[{args.variant}] модель: {resolved} ({source}); класс={ModelCls.__name__}; "
        f"экспорт в OpenVINO IR + "
        f"{'сжатие ' + str(args.variant) if not is_base else 'конверсия baseline'}...")
    load_kwargs: Dict[str, Any] = dict(
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        device="cpu",  # экспорт и сжатие всегда на CPU; бенчмарк — на --device
    )
    if args.threads:
        load_kwargs["ov_config"] = {"INFERENCE_NUM_THREADS": args.threads}
    if qconf is not None:
        load_kwargs["quantization_config"] = qconf

    ov_model = ModelCls.from_pretrained(resolved, **load_kwargs)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ov_model.save_pretrained(out_dir)
    del ov_model

    # токенизатор и generation_config — обязателен для openvino_genai
    from transformers import AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(resolved, trust_remote_code=args.trust_remote_code,
                                        local_files_only=args.local_files_only)
    tok.save_pretrained(out_dir)
    try:
        GenerationConfig.from_pretrained(resolved, local_files_only=args.local_files_only).save_pretrained(out_dir)
    except Exception:
        pass

    sec = round(time.perf_counter() - t0, 1)
    _write_result(result_path, {"variant": args.variant, "ok": True, "out_dir": out_dir,
                                "sec": sec, "size_mb": dir_size_mb(out_dir), "quant_config": qcfg_dump})
    log(f"[{args.variant}] готово за {sec}s, {dir_size_mb(out_dir)} МБ -> {out_dir}")


# --------------------------------------------------------------------------- stage: bench (child)

class _Collector:
    """Стример genai: копит текст генерации."""

    def __init__(self, og):
        self._og = og
        self.parts: List[str] = []
        self.n_chunks = 0
        inner = self

        class _S(og.StreamerBase):
            def write(self, chunk) -> bool:
                inner.parts.append(chunk)
                inner.n_chunks += 1
                return False

            def end(self):
                pass

        self._cls = _S

    def instance(self):
        return self._cls()


def _apply_chat_template(prompt: str, tok_dir: str, trust_remote_code: bool,
                         local_files_only: bool) -> str:
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=trust_remote_code,
                                            local_files_only=local_files_only)
        if getattr(tok, "chat_template", None):
            msgs = [{"role": "user", "content": prompt}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        warn(f"chat template недоступен ({e}); использую сырой промпт")
    return prompt


def bench_genai(bench_dir: str, prompts: List[str], args: argparse.Namespace) -> Dict[str, Any]:
    import openvino_genai as og
    ov_props: Dict[str, Any] = {}
    if args.threads:
        ov_props["INFERENCE_NUM_THREADS"] = args.threads
    t0 = time.perf_counter()
    pipe = og.LLMPipeline(bench_dir, args.device, ov_props if ov_props else None)
    load_sec = round(time.perf_counter() - t0, 1)

    gcfg = og.GenerationConfig()
    gcfg.max_new_tokens = args.bench_max_new_tokens
    if args.temperature and args.temperature > 0:
        gcfg.do_sample = True
        gcfg.temperature = args.temperature
        gcfg.top_p = args.top_p

    runs: List[Dict[str, Any]] = []
    sample_text = ""
    for repeat in range(args.bench_repeats + args.bench_warmup):
        for i, prompt in enumerate(prompts):
            templated = _apply_chat_template(prompt, bench_dir, args.trust_remote_code,
                                             args.local_files_only)
            collector = _Collector(og)
            streamer = collector.instance() if (repeat == 0 and i == 0) else None
            result = pipe.generate(templated, gcfg, streamer)
            pm = result.perf_metrics
            n_in = int(mean_of(pm.get_num_input_tokens()))
            n_out = int(mean_of(pm.get_num_generated_tokens()))
            ttft_ms = mean_of(pm.get_ttft())
            gen_ms = mean_of(pm.get_generate_duration())
            tps_genai = mean_of(pm.get_throughput())
            ttft_s = ttft_ms / 1000.0
            gen_s = gen_ms / 1000.0
            prefill = n_in / ttft_s if ttft_s > 0 else 0.0
            decode = (n_out - 1) / (gen_s - ttft_s) if gen_s - ttft_s > 0 else 0.0
            tpot_ms = 1000.0 / decode if decode > 0 else 0.0
            if repeat == 0 and i == 0:
                if streamer is not None:
                    sample_text = "".join(collector.parts)
            if repeat < args.bench_warmup:
                continue  # прогрев не считаем
            runs.append(dict(prompt_idx=i, repeat=repeat, n_in=n_in, n_out=n_out,
                             ttft_ms=round(ttft_ms, 1), gen_ms=round(gen_ms, 1),
                             prefill_tok_s=round(prefill, 1), decode_tok_s=round(decode, 1),
                             tpot_ms=round(tpot_ms, 1), throughput_genai=round(tps_genai, 1)))
    agg = _aggregate_runs(runs)
    return dict(engine="genai", device=args.device, load_sec=load_sec,
                runs=runs, agg=agg, sample_text=sample_text[:800])


def bench_optimum(bench_dir: str, prompts: List[str], args: argparse.Namespace) -> Dict[str, Any]:
    import threading
    import torch
    from transformers import AutoTokenizer, TextIteratorStreamer
    from optimum.intel import OVModelForCausalLM
    try:
        from optimum.intel import OVModelForVisualCausalLM
    except ImportError:
        OVModelForVisualCausalLM = None
    cfg_b = read_config_json(bench_dir, bench_dir)
    ModelCls = (OVModelForVisualCausalLM
                if (OVModelForVisualCausalLM is not None and is_multimodal_cfg(cfg_b))
                else OVModelForCausalLM)
    ov_cfg = {"INFERENCE_NUM_THREADS": args.threads} if args.threads else None
    t0 = time.perf_counter()
    ov_model = ModelCls.from_pretrained(bench_dir, device=args.device,
                                                  ov_config=ov_cfg,
                                                  trust_remote_code=args.trust_remote_code,
                                                  local_files_only=args.local_files_only)
    load_sec = round(time.perf_counter() - t0, 1)
    tok = AutoTokenizer.from_pretrained(bench_dir, trust_remote_code=args.trust_remote_code,
                                        local_files_only=args.local_files_only)

    runs: List[Dict[str, Any]] = []
    sample_text = ""
    for repeat in range(args.bench_repeats + args.bench_warmup):
        for i, prompt in enumerate(prompts):
            templated = _apply_chat_template(prompt, bench_dir, args.trust_remote_code,
                                             args.local_files_only)
            inputs = tok(templated, return_tensors="pt")
            n_in = int(inputs["input_ids"].shape[1])
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            gen_kwargs = dict(max_new_tokens=args.bench_max_new_tokens, do_sample=False)
            if args.temperature and args.temperature > 0:
                gen_kwargs = dict(max_new_tokens=args.bench_max_new_tokens,
                                  do_sample=True, temperature=args.temperature, top_p=args.top_p)
            thread = threading.Thread(target=ov_model.generate, kwargs={**inputs, **gen_kwargs,
                                                                        "streamer": streamer})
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
            n_out = len(parts)  # 1 чанк ≈ 1 токен (аппроксимация)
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
                             tpot_ms=round(1000.0 / decode if decode > 0 else 0.0, 1),
                             throughput_genai=None))
    agg = _aggregate_runs(runs)
    return dict(engine="optimum", device=args.device, load_sec=load_sec,
                runs=runs, agg=agg, sample_text=sample_text[:800])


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
        "throughput_genai": med("throughput_genai"),
    }


def run_bench_single(args: argparse.Namespace, result_path: str) -> None:
    bench_dir = args.bench_model_path
    if not (Path(bench_dir) / "model.xml").exists():
        die(f"в {bench_dir} нет model.xml — сначала этап quantize")
    if args.engine == "auto":
        args.engine = "genai" if import_genai() else "optimum"
        if args.engine == "optimum":
            warn("openvino-genai не установлен; бенчмарк через optimum (медленнее decode, "
                 "установка: pip install openvino-genai)")
    if args.engine == "genai" and is_multimodal_cfg(read_config_json(bench_dir, bench_dir)):
        warn("мультимодальный IR: openvino_genai.LLMPipeline не грузит VLM-граф; "
             "бенчмарк через optimum (OVModelForVisualCausalLM)")
        args.engine = "optimum"
    prompts = load_prompts(args.bench_prompts_file)[: max(args.bench_num_prompts, 1)]
    log(f"[{args.bench_variant_name}] движок={args.engine}, устройство={args.device}, "
        f"промптов={len(prompts)}, max_new_tokens={args.bench_max_new_tokens}, "
        f"повторов={args.bench_repeats} (+{args.bench_warmup} прогрев)")
    if args.engine == "genai":
        res = bench_genai(bench_dir, prompts, args)
    else:
        res = bench_optimum(bench_dir, prompts, args)
    res.update(variant=args.bench_variant_name, ok=True,
               size_mb=dir_size_mb(bench_dir))
    if res.get("sample_text"):
        shown = res["sample_text"].strip()[:400]
        log(f"[{args.bench_variant_name}] пример ответа: {shown!r}")
    _write_result(result_path, res)


# --------------------------------------------------------------------------- reports

def _write_result(path: str, data: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_reports(args: argparse.Namespace, results: List[Dict[str, Any]],
                  moe: Dict[str, Any], source: str, snapshot: Optional[str]) -> Optional[Dict]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "script": Path(__file__).name, "version": SCRIPT_VERSION,
        "model": args.model, "model_source": source, "snapshot": snapshot,
        "engine": args.engine, "device": args.device,
        "moe": moe, "bench_repeats": args.bench_repeats,
        "bench_num_prompts": args.bench_num_prompts,
        "bench_max_new_tokens": args.bench_max_new_tokens,
    }
    payload = {"meta": meta, "results": results}
    json_path = out_dir / "bench_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "bench_results.csv"
    cols = ["variant", "ok", "prefill_tok_s", "decode_tok_s", "ttft_ms", "tpot_ms",
            "n_in_median", "n_out_median", "size_mb", "quant_sec", "engine", "device"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            agg = r.get("agg") or {}
            w.writerow([
                r.get("variant"), bool(r.get("ok")),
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
        lines = [
            f"Лучший вариант: {best['variant']} "
            f"(decode {best['agg']['decode_tok_s']} tok/s, prefill {best['agg']['prefill_tok_s']} tok/s)",
            f"Модель (OpenVINO IR): {best.get('out_dir') or Path(args.output_dir) / best['variant']}",
            f"Движок: {best.get('engine')} на {best.get('device')}",
            "",
            "Запуск генерации:",
            "",
            "    import openvino_genai",
            "    from transformers import AutoTokenizer",
            "",
            f"    tok = AutoTokenizer.from_pretrained(r\"{best.get('out_dir') or ''}\")",
            f"    pipe = openvino_genai.LLMPipeline(r\"{best.get('out_dir') or ''}\", \"{best.get('device')}\")",
            "    cfg = openvino_genai.GenerationConfig(max_new_tokens=256)",
            "    prompt = tok.apply_chat_template([{'role': 'user', 'content': 'Привет!'}],",
            "                                     tokenize=False, add_generation_prompt=True)",
            "    print(pipe.generate(prompt, cfg))",
            "",
        ]
        if base_decode:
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
            rows.append((r["variant"], agg.get("prefill_tok_s", "-"), d, vs,
                         r.get("size_mb", "-"), status))
        else:
            rows.append((r["variant"], "-", "-", "-", r.get("size_mb", "-"), status))
    print("\n[ov-pipe] Итоги (медианы):")
    print(f"{'Вариант':<16} {'prefill tok/s':>14} {'decode tok/s':>13} {'vs base':>8} "
          f"{'размер, МБ':>11}  статус")
    for v, p, d, vs, s, st in rows:
        print(f"{v:<16} {str(p):>14} {str(d):>13} {vs:>8} {str(s):>11}  {st}")


# --------------------------------------------------------------------------- orchestration

def spawn_and_wait(cmd: List[str], stage: str, variant: str) -> Dict[str, Any]:
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        warn(f"этап {stage} для '{variant}' завершился с кодом {proc.returncode}")
        return {"variant": variant, "ok": False, "error": f"{stage}: rc={proc.returncode}"}
    return {"variant": variant, "ok": True}


def do_dry_run(args: argparse.Namespace) -> None:
    resolved, snapshot, source = resolve_model(args.model, args.local_files_only)
    cfg = read_config_json(args.model, snapshot)
    moe = detect_moe(cfg)
    check_text_llm(cfg)
    variants = parse_variants(args.variants)
    print("[ov-pipe] ПЛАН (dry-run, без torch/openvino):")
    print(f"  модель:      {args.model} ({source})")
    print(f"  снапшот:     {snapshot or '-'}")
    print(f"  архитектура: {', '.join(moe['architectures']) or '—'}")
    print(f"  MoE:         {'да' if moe['is_moe'] else 'нет'}"
          + (f" (экспертов: {moe['experts']}, активных/токен: {moe['experts_per_tok']})"
             if moe.get("experts") else ""))
    print(f"  режим:       {'VLM -> OVModelForVisualCausalLM' if is_multimodal_cfg(cfg) else 'LLM -> OVModelForCausalLM'}")
    print(f"  варианты:    {', '.join(v['name'] for v in variants)}")
    for v in variants:
        extra = []
        if v.get("needs_dataset"):
            extra.append(f"калибровка: {args.dataset or 'wikitext2'}")
        if args.group_size:
            extra.append(f"group_size={args.group_size} (переопределён)")
        print(f"    - {v['name']}: {v} {' '.join('[' + e + ']' for e in extra)}")
    if args.bench_include_base:
        print(f"    - {BASE_VARIANT}: baseline, IR без сжатия (диск ~2x размера bf16 модели)")
    print(f"  этапы:       {args.steps}")
    print(f"  бенчмарк:    движок={args.engine}, устройство={args.device}, "
          f"промптов={args.bench_num_prompts}, max_new_tokens={args.bench_max_new_tokens}, "
          f"повторов={args.bench_repeats}")
    print(f"  игнор MoE:   {'нет (--moe-no-protect)' if args.moe_no_protect else 'роутеры/гейты не квантуются'}")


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
    if args.dry_run:
        do_dry_run(args)
        return

    resolved, snapshot, source = resolve_model(args.model, args.local_files_only)
    cfg = read_config_json(args.model, snapshot)
    moe = detect_moe(cfg)
    check_text_llm(cfg)
    variants = parse_variants(args.variants)
    log(f"модель: {args.model} ({source}); снапшот: {snapshot or resolved}")
    log(f"архитектура: {', '.join(moe['architectures']) or '—'}; "
        f"MoE: {'да' if moe['is_moe'] else 'нет'}"
        + (f" ({moe['experts']} экспертов)" if moe.get("experts") else ""))

    self_exe = [sys.executable, str(Path(__file__).resolve())]
    results: List[Dict[str, Any]] = []

    if args.steps in ("quantize", "all"):
        q_variants = list(variants)
        if args.bench_include_base:
            q_variants.append({"name": BASE_VARIANT})
        for v in q_variants:
            name = v["name"]
            rj = Path(args.output_dir) / f".result_quant_{name}.json"
            cmd = self_exe + [
                "--model", args.model, "--output-dir", args.output_dir,
                "--_quantize-single", "--variant", name,
                "--output-variant-dir", str(Path(args.output_dir) / name),
                "--result-json", str(rj),
                "--dataset", args.dataset or "", "--max-seq-length", str(args.max_seq_length),
                "--num-samples", str(args.num_samples), "--ratio", str(args.ratio),
                "--trust-remote-code" if args.trust_remote_code else "--no-trust-remote-code",
                "--local-files-only" if args.local_files_only else "--no-local-files-only",
                "--force" if args.force else "--no-force",
                "--log-level", args.log_level,
            ]
            if args.group_size:
                cmd += ["--group-size", str(args.group_size)]
            if args.ignore_extra:
                cmd += ["--ignore-extra", args.ignore_extra]
            if args.moe_no_protect:
                cmd += ["--moe-no-protect"]
            if args.threads:
                cmd += ["--threads", str(args.threads)]
            log(f">>> квантизация '{name}' в подпроцессе...")
            res = spawn_and_wait(cmd, "quantize", name)
            if rj.exists():
                results.append(json.loads(rj.read_text(encoding="utf-8")))
            elif not res["ok"]:
                results.append(res)

    if args.steps in ("bench", "all"):
        bench_names = [v["name"] for v in variants]
        if args.bench_include_base:
            bench_names.append(BASE_VARIANT)
        for name in bench_names:
            bdir = Path(args.output_dir) / name
            if not (bdir / "model.xml").exists():
                warn(f"нет {bdir / 'model.xml'} — вариант '{name}' пропущен")
                results.append({"variant": name, "ok": False,
                                "error": "нет собранной модели (model.xml)"})
                continue
            rj = Path(args.output_dir) / f".result_bench_{name}.json"
            cmd = self_exe + [
                "--model", args.model, "--output-dir", args.output_dir,
                "--_bench-single", "--bench-model-path", str(bdir),
                "--bench-variant-name", name, "--result-json", str(rj),
                "--engine", args.engine, "--device", args.device,
                "--bench-repeats", str(args.bench_repeats),
                "--bench-num-prompts", str(args.bench_num_prompts),
                "--bench-max-new-tokens", str(args.bench_max_new_tokens),
                "--bench-warmup", str(args.bench_warmup),
                "--bench-prompts-file", args.bench_prompts_file or "",
                "--temperature", str(args.temperature), "--top-p", str(args.top_p),
                "--trust-remote-code" if args.trust_remote_code else "--no-trust-remote-code",
                "--local-files-only" if args.local_files_only else "--no-local-files-only",
            ]
            if args.threads:
                cmd += ["--threads", str(args.threads)]
            log(f">>> бенчмарк '{name}' в подпроцессе...")
            spawn_and_wait(cmd, "bench", name)
            if rj.exists():
                results.append(json.loads(rj.read_text(encoding="utf-8")))
            else:
                results.append({"variant": name, "ok": False, "error": "bench: нет результата"})

    results = _dedupe_by_variant(results)
    best = write_reports(args, results, moe, source, snapshot)
    print_table(results)
    if best:
        print(f"\n[ov-pipe] Лучший вариант: {best['variant']} -> "
              f"{Path(args.output_dir) / best['variant']} (подробности в best_variant.txt)")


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


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quant_pipeline_openvino.py",
        description="Квантизация LLM (NNCF, INT4/INT8) + бенчмарк tok/s на OpenVINO (без vLLM).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", help="repo id HF Hub ИЛИ локальный путь/снапшот из `hf download`")
    p.add_argument("--output-dir", default="./quant_out", help="куда складывать варианты и отчёты")
    p.add_argument("--log-level", choices=("warning", "info", "debug"), default="warning",
                   help="подробность логов NNCF/Optimum при квантизации")
    p.add_argument("--variants", default=DEFAULT_VARIANTS,
                   help=f"кома-список пресетов из: {', '.join(VARIANTS)}")
    p.add_argument("--group-size", type=int, default=None,
                   help="переопределить group_size для всех int4-вариантов (64/128; -1 = per-column)")
    p.add_argument("--ratio", type=float, default=1.0,
                   help="доля весов в целевой точности (0.9 -> 90%% INT4 + 10%% INT8)")
    p.add_argument("--steps", choices=("all", "quantize", "bench"), default="all")
    # калибровка
    p.add_argument("--dataset", default=None,
                   help="имя датасета (wikitext2/c4/c4-new/auto) или локальный jsonl/json/txt")
    p.add_argument("--max-seq-length", type=int, default=512, help="seq_len калибровки")
    p.add_argument("--num-samples", type=int, default=32, help="сколько калибровочных примеров")
    # устройство / движок
    p.add_argument("--device", default="CPU", help="устройство бенчмарка: CPU / GPU / AUTO")
    p.add_argument("--engine", choices=("auto", "genai", "optimum"), default="auto",
                   help="движок бенчмарка: genai (openvino_genai, быстрый decode) или optimum")
    p.add_argument("--threads", type=int, default=None, help="INFERENCE_NUM_THREADS (по умолчанию все ядра)")
    # бенчмарк
    p.add_argument("--bench-repeats", type=int, default=3, help="повторов замера, медиана")
    p.add_argument("--bench-num-prompts", type=int, default=6, help="сколько промптов из набора")
    p.add_argument("--bench-max-new-tokens", type=int, default=256)
    p.add_argument("--bench-warmup", type=int, default=1, help="прогревочных запусков (не считаются)")
    p.add_argument("--bench-prompts-file", default=None,
                   help="файл промптов: txt построчно / jsonl с полем text|prompt / json-массив")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0 = жадная генерация (детерминированный бенчмарк)")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--bench-include-base", action="store_true",
                   help="добавить baseline (IR без сжатия весов) для расчёта ускорения")
    # прочее
    p.add_argument("--ignore-extra", default="",
                   help="доп. игнор-паттерны через запятую (re:... или имена слоёв)")
    p.add_argument("--moe-no-protect", action="store_true",
                   help="НЕ защищать роутеры/гейты MoE (по умолчанию защищены)")
    p.add_argument("--trust-remote-code", action="store_true", default=True)
    p.add_argument("--no-trust-remote-code", dest="trust_remote_code", action="store_false")
    p.add_argument("--local-files-only", action="store_true", default=False,
                   help="не ходить в сеть: только кэш HF/локальные пути (или HF_HUB_OFFLINE=1)")
    p.add_argument("--no-local-files-only", dest="local_files_only", action="store_false")
    p.add_argument("--force", action="store_true", default=False,
                   help="пересобрать вариант, даже если model.xml уже есть")
    p.add_argument("--no-force", dest="force", action="store_false", help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true",
                   help="показать план (детект MoE, варианты, движок) без torch/openvino")
    # скрытые (child-режим)
    p.add_argument("--_quantize-single", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_bench-single", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--variant", default=None, help=argparse.SUPPRESS)
    p.add_argument("--output-variant-dir", default=None, help=argparse.SUPPRESS)
    p.add_argument("--result-json", default=None, help=argparse.SUPPRESS)
    p.add_argument("--bench-model-path", default=None, help=argparse.SUPPRESS)
    p.add_argument("--bench-variant-name", default=None, help=argparse.SUPPRESS)
    return p


if __name__ == "__main__":
    main()