#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_handler.py — COMPREHENSIVE GGUF ускорение: измерение, тюнинг, трансформации
и генерация launcher-скрипта. Объединяет методы всех скриптов репозитория.

ФИЗИКА (честные рамки): tok/s на CPU упирается в пропускную способность памяти.
Скорость ~ обратна байтам на токен. Файл модели здесь НЕ изменяется (кроме
режима transform), качество ответов сохраняется. Рычаги делятся на:

1) RUNTIME levers (флаги запуска, файл не меняется):
   -t             физические потоки (обычно быстрее логических)
   -fa            flash attention (ускоряет KV-cache)
   --cache-type-* q8_0/q4_0 вместо f16 (до -50% трафика KV на токен)
   -b/-ub         размеры батчей
   -ngl/--n-cpu-moe гибрид CPU+GPU (если есть GPU-VRAM)
   --device none  forced CPU (если Vulkan allocation fails)

2) FILE-LEVEL transformations (меняют файл, но lossless или сTrade-off):
   -fast          requantization к меньшей разрядности (gguf_speedup.py)
   -fastlane      lossless cleanup: dead blocks, zero-slim, F32->F16 (gguf_fastlane.py)
   -mtp           activation встроенного MTP-черновика (gguf_mtp_pack.py) — x1.5-x3 lossless
   -selfspec      self-draft carving из префикса слоёв (gguf_selfspec.py)
   -blackbox      байтовые трансформации: dedup, align, order, permute (gguf_blackbox.py)

3) SPECULATIVE DECODING (runtime + file-level, lossless):
   -mtp + ngram-mod поверх любой модели — типично x1.5-x3 tok/s

Режимы:
  bench      замер baseline tok/s (llama-bench, CPU device)
  tune       жадный подбор runtime-рычагов (как gguf_autofit, но с детальным sweep)
  transform  применить файл-level трансформацию (fast|fastlane|mtp|selfspec|blackbox)
  pipeline   полный пайплайн: трансформация + runtime tune + launch
  launch     запуск llama-cli/llama-server с оптимальными флагами
  report     отчёт по результатам
  selftest   самотест без llama.cpp

Примеры:
  python gguf_handler.py bench model.gguf
  python gguf_handler.py tune model.gguf
  python gguf_handler.py transform model.gguf --fastlane
  python gguf_handler.py pipeline model.gguf --mtp
  python gguf_handler.py launch model.gguf --server
  python gguf_handler.py report model.gguf
  python gguf_handler.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, NoReturn, Optional, Tuple

# ---- file-level transforms: standalone scripts live next to this file ----
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

ROOT_CANDIDATES = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
    Path(r"C:\Windows\System32\llama.cpp"),
]

LEVER_NAMES = ["t-phys", "t-log", "t-half", "fa", "kv-q8", "kv-q4",
               "b2048", "ub512", "ngl99", "ncm999", "mtp"]

# ---- общие константы (вместо дублирующихся литералов) ----
CPU_DEVICE = "none"
CPU_ARGS = ["--device", CPU_DEVICE]
CPU_CFG: Dict[str, object] = {"device": CPU_DEVICE}
KV_Q8 = "q8_0"
KV_Q4 = "q4_0"
FA_ON = "on"
FA_ONE = "1"
BENCH_REPS = "1"
SPEC_TYPE = "draft-mtp,ngram-mod"
SPEC_N_MATCH = "24"
SPEC_N_MIN = "48"
SPEC_N_MAX = "64"
BASELINE = "baseline"
DEFAULT_PROMPT = "тест"
DEFAULT_N_TOK = 256
DEFAULT_HOST = "127.0.0.1"
BLACKBOX_DEFAULT = "dedup"
REQUANT_DEFAULT = "fast"
DRAFT_N_MAX_DEFAULT = 16
GIB = 2 ** 30
TRANSFORM_TIMEOUT_SEC = 3600
ERR_TAIL_CHARS = 500
GPU_REGEX = r"ggml_vulkan|ggml_cuda|CUDA0"
NGL_MAX = 99
NCM_MAX = 999
BATCH_MAX = 2048
UBATCH_MAX = 512
HELP_MODEL = "входной GGUF"
ENCODING = "utf-8"
ERRORS_REPLACE = "replace"


def log(msg: str) -> None:
    print(f"[handler] {msg}")


def warn(msg: str) -> None:
    print(f"[handler] ПРЕДУПРЕЖДЕНИЕ: {msg}", file=sys.stderr)


def die(msg: str) -> NoReturn:
    print(f"[handler] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)


class Lever(NamedTuple):
    name: str
    desc: str
    patch: Dict[str, object]


def spec_args() -> List[str]:
    """Аргументы спекулятивного декодинга (mtp + ngram-mod)."""
    return ["--spec-type", SPEC_TYPE,
            "--spec-ngram-mod-n-match", SPEC_N_MATCH,
            "--spec-ngram-mod-n-min", SPEC_N_MIN,
            "--spec-ngram-mod-n-max", SPEC_N_MAX]


def speedup_ratio(best: float, baseline: float) -> float:
    """Отношение скоростей; защита от деления на ноль."""
    return best / baseline if baseline > 0 else float("inf")


# ---- llama.cpp discovery ----

def find_root() -> Path:
    for root in ROOT_CANDIDATES:
        if root.is_dir():
            for pkg in sorted(root.glob("ggml.llamacpp*")):
                if (pkg / "llama-bench.exe").is_file() or (pkg / "llama-bench").is_file():
                    return pkg
            if (root / "llama-bench.exe").is_file() or (root / "llama-bench").is_file():
                return root
    die("llama-bench не найден — установите llama.cpp (winget install ggml.llamacpp)")


def tool(root: Path, name: str) -> str:
    p = root / (name + (".exe" if os.name == "nt" else ""))
    return str(p) if p.is_file() else ""


def llama_bench_help(root: Path) -> str:
    """Возвращает --help llama-bench (для определения поддерживаемых флагов)."""
    bench = tool(root, "llama-bench")
    if not bench:
        return ""
    try:
        r = subprocess.run([bench, "--help"], capture_output=True, text=True,
                           timeout=30, errors=ERRORS_REPLACE)
        return (r.stdout or "") + (r.stderr or "")
    except (subprocess.TimeoutExpired, OSError):
        return ""


def physical_threads() -> int:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Processor).NumberOfCores"],
                           capture_output=True, text=True, timeout=30, errors=ERRORS_REPLACE)
        return max(1, int((r.stdout or "").strip() or os.cpu_count() or 8))
    except Exception:
        return max(1, os.cpu_count() or 8)


# ---- benchmark ----

def parse_bench(out: str, test: str) -> Optional[float]:
    vals: List[float] = []
    for ln in out.splitlines():
        if not ln.strip().startswith("|"):
            continue
        cols = [c.strip() for c in ln.strip().strip("|").split("|")]
        if test not in cols:
            continue
        try:
            vals.append(float(cols[-1].split("±")[0].strip()))
        except ValueError:
            continue
    return sum(vals) / len(vals) if vals else None


def run_bench(root: Path, model: str, extra: List[str], label: str,
              p: int, n: int, timeout: int) -> Optional[dict]:
    bench = tool(root, "llama-bench")
    cmd = [bench, "-m", model, "-p", str(p), "-n", str(n), "-r", BENCH_REPS] + extra
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, errors=ERRORS_REPLACE)
    except subprocess.TimeoutExpired:
        warn(f"{label}: таймаут {timeout} с")
        return None
    except OSError as e:
        warn(f"{label}: не удалось запустить: {e}")
        return None
    out = (r.stdout or "") + (r.stderr or "")
    tg = parse_bench(out, f"tg{n}")
    if tg is None:
        tail_lines = [l.strip() for l in out.splitlines() if l.strip()][-2:]
        tail = "; ".join(t[:120] for t in tail_lines)
        warn(f"{label}: нет результата tg{n}" + (f" ({tail})" if tail else ""))
        return None
    pp = parse_bench(out, f"pp{n}")
    log(f"{label}: tg = {tg:.2f} t/s" + (f", pp = {pp:.1f} t/s" if pp else ""))
    return {"tg": tg, "pp": pp, "out": out}


# ---- lever definitions ----

def build_args(cfg: Dict[str, object]) -> List[str]:
    args: List[str] = []
    if cfg.get("device") == CPU_DEVICE:
        args += CPU_ARGS
    if cfg.get("mtp"):
        args += spec_args()
    if cfg.get("threads"):
        args += ["-t", str(cfg["threads"])]
    if cfg.get("batch"):
        args += ["-b", str(cfg["batch"])]
    if cfg.get("ubatch"):
        args += ["-ub", str(cfg["ubatch"])]
    if cfg.get("fa"):
        args += ["-fa", str(cfg["fa"])]
    if cfg.get("ctk"):
        args += ["--cache-type-k", str(cfg["ctk"])]
    if cfg.get("ctv"):
        args += ["--cache-type-v", str(cfg["ctv"])]
    if cfg.get("ngl") is not None:
        args += ["-ngl", str(cfg["ngl"])]
    if cfg.get("ncpu_moe") is not None:
        args += ["--n-cpu-moe", str(cfg["ncpu_moe"])]
    return args


def build_levers(phys: int, logical: int, fa_val: Optional[str],
                 has_gpu: bool, have_mtp: bool) -> List[Lever]:
    levers: List[Lever] = []
    # thread levers — всегда, если есть хотя бы 1 ядро
    levers.append(Lever("t-phys", f"-t {phys} (физические ядра)",
                        {**CPU_CFG, "threads": phys}))
    if logical > phys:
        levers.append(Lever("t-log", f"-t {logical} (все логические)",
                            {**CPU_CFG, "threads": logical}))
    if phys // 2 >= 1:
        levers.append(Lever("t-half", f"-t {max(1, phys // 2)} (половина ядер)",
                            {**CPU_CFG, "threads": max(1, phys // 2)}))
    # flash attention + KV cache quant
    if fa_val:
        levers.append(Lever("fa", f"-fa {fa_val} (flash attention)",
                            {**CPU_CFG, "fa": fa_val}))
        levers.append(Lever("kv-q8", f"KV q8_0 + -fa {fa_val}",
                            {**CPU_CFG, "ctk": KV_Q8, "ctv": KV_Q8, "fa": fa_val}))
        levers.append(Lever("kv-q4", f"KV q4_0 + -fa {fa_val}",
                            {**CPU_CFG, "ctk": KV_Q4, "ctv": KV_Q4, "fa": fa_val}))
    # batch sizes
    levers.append(Lever("b2048", f"-b {BATCH_MAX} (батч промпта)",
                        {**CPU_CFG, "batch": BATCH_MAX}))
    levers.append(Lever("ub512", f"-ub {UBATCH_MAX} (физический батч)",
                        {**CPU_CFG, "ubatch": UBATCH_MAX}))
    # GPU offload
    if has_gpu:
        levers.append(Lever("ngl99", f"-ngl {NGL_MAX} (слои на GPU)",
                            {"device": None, "ngl": NGL_MAX}))
        levers.append(Lever("ncm999", f"--n-cpu-moe {NCM_MAX} (MoE-эксперты в RAM)",
                            {"device": None, "ngl": NGL_MAX, "ncpu_moe": NCM_MAX}))
    # speculative MTP
    if have_mtp:
        levers.append(Lever("mtp", "MTP activation (спекулятивный декодинг)",
                            {"mtp": True}))
    return levers


def greedy_tune(bench_fn, base_cfg, base_tg, levers, max_rounds, min_gain_pct,
                log_fn=log) -> Tuple[Dict[str, object], float, List[dict]]:
    current = dict(base_cfg)
    best_tg = base_tg
    remaining = list(levers)
    history: List[dict] = [{"round": 0, "lever": BASELINE, "tg": base_tg,
                            "applied": True}]
    for rnd in range(1, max_rounds + 1):
        if not remaining:
            break
        trials: List = []
        for i, lv in enumerate(remaining):
            trial = dict(current)
            trial.update(lv.patch)
            tg = bench_fn(trial, f"[раунд {rnd}, {i + 1}/{len(remaining)}] {lv.name}")
            history.append({"round": rnd, "lever": lv.name, "tg": tg,
                            "applied": False})
            if tg is not None and tg > best_tg * (1 + min_gain_pct / 100.0):
                trials.append((tg, lv))
        if not trials:
            break
        tg, lv = max(trials, key=lambda x: x[0])
        current.update(lv.patch)
        best_tg = tg
        remaining.remove(lv)
        for h in history:
            if h["round"] == rnd and h["lever"] == lv.name:
                h["applied"] = True
        log_fn(f"раунд {rnd}: применён '{lv.name}' -> {best_tg:.2f} t/s")
    return current, best_tg, history


def json_path(model: str) -> Path:
    return Path(model).parent / (Path(model).stem + "-handler.json")


def cmd_path(model: str) -> Path:
    return Path(model).parent / (Path(model).stem + "-handler.cmd")


def save_results(model: str, baseline: float, best_cfg: Dict[str, object],
                 best_tg: float, history: List[dict], p: int, n: int) -> None:
    data = {"model": os.path.abspath(model), "baseline_tg": baseline,
            "best_tg": best_tg, "best_config": best_cfg, "history": history,
            "bench": {"p": p, "n": n},
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    json_path(model).write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                encoding=ENCODING)


def write_cmd(root: Path, model: str, best_cfg: Dict[str, object],
              best_tg: float, baseline: float) -> None:
    cli = tool(root, "llama-cli")
    m = os.path.abspath(model)
    flags = build_args(best_cfg)
    lines = ["@echo off",
             f"rem == handler: победитель {best_tg:.2f} t/s "
             f"(baseline {baseline:.2f}, x{speedup_ratio(best_tg, baseline):.2f}) =="]
    if cli:
        lines.append(" ".join([f'"{cli}"', "-m", f'"{m}"'] + flags +
                              ["-p", DEFAULT_PROMPT, "-n", str(DEFAULT_N_TOK)]))
        lines.append("rem == спекуляция (mtp+ngram) поверх (если поддерживает сборка) ==")
        lines.append("rem " + " ".join(
            [f'"{cli}"', "-m", f'"{m}"'] + flags + spec_args()))
    cmd_path(model).write_text("\r\n".join(lines) + "\r\n", encoding=ENCODING)


# ---- file-level transform helpers ----

def apply_requant(model: str, level: str = REQUANT_DEFAULT) -> Optional[Path]:
    """Применить gguf_speedup.py requantization."""
    out = Path(model).parent / (Path(model).stem + f"-{level}.gguf")
    try:
        r = subprocess.run([sys.executable, str(SCRIPTS_DIR / "gguf_speedup.py"),
                            model, str(out), "--level", level],
                           capture_output=True, text=True,
                           timeout=TRANSFORM_TIMEOUT_SEC, errors=ERRORS_REPLACE)
        if r.returncode != 0:
            warn(f"requant ошибка: {r.stderr[-ERR_TAIL_CHARS:]}")
            return None
        if not out.is_file():
            warn("requant не создал выходной файл")
            return None
        log(f"requant ({level}): готово {out} ({os.path.getsize(out)/GIB:.2f} ГБ)")
        return out
    except Exception as e:
        warn(f"requant exception: {e}")
        return None


def apply_fastlane(model: str) -> Optional[Path]:
    """Применить gguf_fastlane.py transform."""
    out = Path(model).parent / (Path(model).stem + "-fastlane.gguf")
    try:
        r = subprocess.run([sys.executable, str(SCRIPTS_DIR / "gguf_fastlane.py"),
                            model, "-o", str(out)],
                           capture_output=True, text=True,
                           timeout=TRANSFORM_TIMEOUT_SEC, errors=ERRORS_REPLACE)
        if r.returncode != 0:
            warn(f"fastlane ошибка: {r.stderr[-ERR_TAIL_CHARS:]}")
            return None
        if not out.is_file():
            warn("fastlane не создал выходной файл")
            return None
        log(f"fastlane: готово {out} ({os.path.getsize(out)/GIB:.2f} ГБ)")
        return out
    except Exception as e:
        warn(f"fastlane exception: {e}")
        return None


def apply_mtp(model: str, donor: Optional[str] = None) -> Optional[Path]:
    """Применить gguf_mtp_pack.py pack mode. Активирует MTP-черновик."""
    out = Path(model).parent / (Path(model).stem + "-mtp.gguf")
    try:
        extra = ["pack", model, "-o", str(out)]
        if donor:
            extra += ["--donor", donor]
        r = subprocess.run([sys.executable, str(SCRIPTS_DIR / "gguf_mtp_pack.py")] + extra,
                           capture_output=True, text=True,
                           timeout=TRANSFORM_TIMEOUT_SEC, errors=ERRORS_REPLACE)
        if r.returncode != 0:
            warn(f"mtp_pack ошибка: {r.stderr[-ERR_TAIL_CHARS:]}")
            return None
        if not out.is_file():
            warn("mtp_pack не создал выходной файл")
            return None
        log(f"mtp_pack: готово {out}")
        return out
    except Exception as e:
        warn(f"mtp_pack exception: {e}")
        return None


def apply_selfspec(model: str, draft_n_max: int = DRAFT_N_MAX_DEFAULT) -> Optional[Path]:
    """Применить gguf_selfspec.py draft mode (вырезка черновика)."""
    out = Path(model).parent / (Path(model).stem + "-selfspec.gguf")
    try:
        r = subprocess.run([sys.executable, str(SCRIPTS_DIR / "gguf_selfspec.py"),
                            "draft", model,
                            "-o", str(out), "--draft-n-max", str(draft_n_max)],
                           capture_output=True, text=True,
                           timeout=TRANSFORM_TIMEOUT_SEC, errors=ERRORS_REPLACE)
        if r.returncode != 0:
            warn(f"selfspec ошибка: {r.stderr[-ERR_TAIL_CHARS:]}")
            return None
        if not out.is_file():
            warn("selfspec не создал выходной файл")
            return None
        log(f"selfspec: готово {out}")
        return out
    except Exception as e:
        warn(f"selfspec exception: {e}")
        return None


def apply_blackbox_transform(model: str, transform: str = BLACKBOX_DEFAULT) -> Optional[Path]:
    """Применить gguf_blackbox.py lab transform."""
    out = Path(model).parent / (Path(model).stem + f"-blackbox-{transform}.gguf")
    try:
        r = subprocess.run([sys.executable, str(SCRIPTS_DIR / "gguf_blackbox.py"),
                            "lab", model,
                            "-o", str(out), "--transform", transform],
                           capture_output=True, text=True,
                           timeout=TRANSFORM_TIMEOUT_SEC, errors=ERRORS_REPLACE)
        if r.returncode != 0:
            warn(f"blackbox ошибка: {r.stderr[-ERR_TAIL_CHARS:]}")
            return None
        if not out.is_file():
            warn("blackbox не создал выходной файл")
            return None
        log(f"blackbox ({transform}): готово {out}")
        return out
    except Exception as e:
        warn(f"blackbox exception: {e}")
        return None


def run_transform(transform: str, model: str, donor: Optional[str],
                  draft_n_max: int, blackbox_transform: str,
                  level: str) -> Optional[Path]:
    """Диспетчер файл-level трансформаций (choices ограничены argparse)."""
    if transform == "fastlane":
        return apply_fastlane(model)
    if transform == "mtp":
        return apply_mtp(model, donor)
    if transform == "selfspec":
        return apply_selfspec(model, draft_n_max)
    if transform == "blackbox":
        return apply_blackbox_transform(model, blackbox_transform)
    if transform == "requant":
        return apply_requant(model, level)
    return None


# ---- modes ----

def check_model(model: str) -> None:
    if not os.path.isfile(model):
        die(f"файл не найден: {model}")


def mode_bench(args) -> None:
    check_model(args.model)
    root = find_root()
    res = run_bench(root, args.model, CPU_ARGS, BASELINE,
                    args.p, args.n, args.timeout)
    if res is None:
        die("baseline не замерился")
    log(f"ИТОГ baseline: tg{args.n} = {res['tg']:.2f} tok/s"
        + (f", pp{args.p} = {res['pp']:.1f} tok/s" if res["pp"] else ""))


def mode_tune(args) -> None:
    check_model(args.model)
    root = find_root()
    help_text = llama_bench_help(root)
    base = run_bench(root, args.model, CPU_ARGS, BASELINE,
                     args.p, args.n, args.timeout)
    if base is None:
        die("baseline не замерился")

    has_gpu = bool(re.search(GPU_REGEX, base["out"], re.I))
    log(f"GPU-бэкенд: {'есть' if has_gpu else 'не найден'}")

    fa_val = resolve_fa(root, args.model, help_text, args.timeout)
    if fa_val:
        log(f"-fa поддерживается, рабочее значение: {fa_val}")

    phys = physical_threads()
    logical = os.cpu_count() or phys * 2
    have_mtp = check_mtp_support(args.model)
    levers = build_levers(phys, logical, fa_val, has_gpu, have_mtp)
    if args.levers:
        wanted = {s.strip() for s in args.levers.split(",") if s.strip()}
        unknown = wanted - {l.name for l in levers}
        if unknown:
            warn(f"неизвестные рычаги пропущены: {', '.join(sorted(unknown))}")
        levers = [l for l in levers if l.name in wanted]
    if not levers:
        die("нет применимых рычагов")

    def bench_fn(cfg, label):
        res = run_bench(root, args.model, build_args(cfg), label,
                        args.p, args.n, args.timeout)
        return res["tg"] if res is not None else None

    try:
        best_cfg, best_tg, history = greedy_tune(
            bench_fn, dict(CPU_CFG), base["tg"], levers,
            args.max_rounds, args.min_gain)
    except KeyboardInterrupt:
        log("прервано; сохраняю baseline")
        save_results(args.model, base["tg"], dict(CPU_CFG), base["tg"],
                     history=[], p=args.p, n=args.n)
        write_cmd(root, args.model, dict(CPU_CFG), base["tg"], base["tg"])
        sys.exit(130)

    save_results(args.model, base["tg"], best_cfg, best_tg, history,
                 p=args.p, n=args.n)
    write_cmd(root, args.model, best_cfg, best_tg, base["tg"])
    log(f"ИТОГ: baseline {base['tg']:.2f} -> {best_tg:.2f} tok/s "
        f"(x{speedup_ratio(best_tg, base['tg']):.2f})")
    flags = " ".join(build_args(best_cfg))
    log(f"флаги-победитель: {flags if flags else '(дефолты)'}")
    log(f"конфиг : {json_path(args.model)}")
    log(f"команда: {cmd_path(args.model)}")


def check_mtp_support(model: str) -> bool:
    """Проверяет, поддерживает ли модель MTP (есть ли nextn_predict_layers)."""
    try:
        import importlib
        gguf_mod = importlib.import_module("gguf")
        reader = gguf_mod.GGUFReader(model)
        arch = str(reader.get_field("general.architecture") or "")
        return reader.get_field(f"{arch}.nextn_predict_layers") is not None
    except Exception:
        return False


def resolve_fa(root: Path, model: str, help_text: str, timeout: int) -> Optional[str]:
    if "--flash-attn" not in help_text:
        return None
    cands: List[str] = []
    m = re.search(r"--flash-attn[^\n\[]*\[([^\]]*)\]", help_text)
    if m:
        if FA_ON in m.group(1):
            cands.append(FA_ON)
        if "0|1" in m.group(1) or "1|0" in m.group(1):
            cands.append(FA_ONE)
    for c in (FA_ONE, FA_ON):
        if c not in cands:
            cands.append(c)
    for c in cands:
        if run_bench(root, model, ["-fa", c] + CPU_ARGS,
                      f"probe -fa {c}", 8, 8, min(timeout, 600)) is not None:
            return c
    return None


def mode_transform(args) -> None:
    """Применить файл-level трансформацию."""
    check_model(args.model)
    out = run_transform(args.transform, args.model, args.donor,
                        args.draft_n_max, args.blackbox_transform, args.level)
    if out is None:
        die(f"трансформация {args.transform} не сработала")
    log(f"трансформация {args.transform}: {out} — готов к следующему этапу")


def mode_pipeline(args) -> None:
    """Полный пайплайн: трансформация + runtime tune + launch config."""
    check_model(args.model)
    model = args.model

    # Шаг 1: трансформация
    transformed = run_transform(args.transform, model, args.donor,
                                args.draft_n_max, args.blackbox_transform,
                                args.level)
    if transformed is None or not transformed.is_file():
        die("трансформация не удалась")

    transformed_path = str(transformed)

    # Шаг 2: tune на трансформированном файле
    root = find_root()
    help_text = llama_bench_help(root)
    base = run_bench(root, transformed_path, CPU_ARGS, BASELINE,
                     args.p, args.n, args.timeout)
    if base is None:
        die("baseline на трансформированной модели не замерился")

    has_gpu = bool(re.search(GPU_REGEX, base["out"], re.I))
    fa_val = resolve_fa(root, transformed_path, help_text, args.timeout)
    phys = physical_threads()
    logical = os.cpu_count() or phys * 2
    have_mtp = check_mtp_support(transformed_path)
    levers = build_levers(phys, logical, fa_val, has_gpu, have_mtp)

    def bench_fn(cfg, label):
        res = run_bench(root, transformed_path, build_args(cfg), label,
                        args.p, args.n, args.timeout)
        return res["tg"] if res is not None else None

    try:
        best_cfg, best_tg, history = greedy_tune(
            bench_fn, dict(CPU_CFG), base["tg"], levers,
            args.max_rounds, args.min_gain)
    except KeyboardInterrupt:
        log("прервано")
        sys.exit(130)

    # Шаг 3: сохранить результаты с указанием исходного и трансформированного
    best_cfg2 = dict(best_cfg)
    best_cfg2["transform"] = args.transform
    best_cfg2["transformed_from"] = model
    best_cfg2["transformed_path"] = transformed_path

    save_results(model, base["tg"], best_cfg2, best_tg, history,
                 p=args.p, n=args.n)

    # Шаг 4: сгенерировать cmd
    cli = tool(root, "llama-cli")
    flags_list = build_args(best_cfg2)
    lines = ["@echo off",
             f"rem == pipeline: {args.transform} + tune {best_tg:.2f} t/s =="]
    if cli:
        lines.append(" ".join([f'"{cli}"', "-m", f'"{transformed_path}"'] +
                              flags_list +
                              ["-p", DEFAULT_PROMPT, "-n", str(DEFAULT_N_TOK)]))
        lines.append("rem == спекуляция (mtp+ngram) поверх ==")
        lines.append("rem " + " ".join(
            [f'"{cli}"', "-m", f'"{transformed_path}"'] +
            flags_list + spec_args()))
    pipeline_cmd = Path(model).parent / (Path(model).stem + "-pipeline.cmd")
    pipeline_cmd.write_text("\r\n".join(lines) + "\r\n", encoding=ENCODING)

    log(f"pipeline: baseline {base['tg']:.2f} -> {best_tg:.2f} tok/s "
        f"(x{speedup_ratio(best_tg, base['tg']):.2f})")
    flags_str = " ".join(flags_list)
    log(f"флаги: {flags_str if flags_str else '(дефолты)'}")
    log(f"конфиг : {json_path(model)}")
    log(f"команда: {cmd_path(model)}")


def mode_launch(args) -> None:
    check_model(args.model)
    root = find_root()
    data: Optional[dict] = None
    jp = json_path(args.model)
    if jp.is_file():
        try:
            data = json.loads(jp.read_text(encoding=ENCODING))
        except Exception as e:
            warn(f"конфиг tune не прочитан ({e}); запускаю с дефолтами")
    cfg = dict((data or {}).get("best_config") or {})
    if args.threads is not None:
        cfg["threads"] = args.threads
    if args.fa is not None:
        cfg["fa"] = args.fa
    if not cfg.get("threads"):
        cfg["threads"] = physical_threads()
    if not cfg.get("ngl") and not cfg.get("ncpu_moe"):
        cfg["device"] = CPU_DEVICE
    flags = build_args(cfg)
    if args.server:
        srv = tool(root, "llama-server")
        if not srv:
            die("llama-server не найден")
        cmd = ([srv, "-m", os.path.abspath(args.model)] + flags +
               ["--host", args.host, "--port", str(args.port)])
    else:
        cli = tool(root, "llama-cli")
        if not cli:
            die("llama-cli не найден")
        cmd = ([cli, "-m", os.path.abspath(args.model)] + flags +
               ["-p", args.prompt, "-n", str(args.n_tok)])
    log(f"запуск: {' '.join(cmd)}")
    try:
        subprocess.call(cmd)
    except KeyboardInterrupt:
        log("запуск прерван пользователем")


def mode_report(args) -> None:
    jp = json_path(args.model)
    if not jp.is_file():
        die(f"нет результатов tune ({jp}); сначала: python gguf_handler.py tune {args.model}")
    try:
        data = json.loads(jp.read_text(encoding=ENCODING))
    except (OSError, ValueError) as e:
        die(f"конфиг tune не прочитан ({e})")
    log(f"модель  : {data['model']}")
    log(f"оригинал: {os.path.basename(data['model'])}")
    tr = data.get("transform", "none")
    log(f"трансформация: {tr}")
    if data.get("transformed_from"):
        log(f"преобразовано из: {os.path.basename(data['transformed_from'])}")
    log(f"baseline: {data['baseline_tg']:.2f} tok/s")
    log(f"лучший  : {data['best_tg']:.2f} tok/s "
        f"(x{speedup_ratio(data['best_tg'], data['baseline_tg']):.2f})")
    flags = " ".join(build_args(data["best_config"]))
    log(f"флаги   : {flags if flags else '(дефолты)'}")
    log("история попыток (t/s):")
    for h in data["history"]:
        tg = f"{h['tg']:.2f}" if h["tg"] is not None else "нет"
        state = "ПРИМЕНЕНО" if h["applied"] else "отклонено/провал"
        log(f"  раунд {h['round']}: {h['lever']:8s} {tg:>8s}  {state}")


def mode_selftest(_args) -> None:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            log(f"ok: {msg}")
        else:
            failures.append(msg)
            log(f"FAIL: {msg}")

    def close(a: Optional[float], b: float) -> bool:
        return a is not None and abs(a - b) < 1e-9

    # parse_bench
    sample = ("| config | model | backend | threads | test | t/s |\n"
              "|---:|---:|---:|---:|---:|---:|\n"
              "| 64 | m.gguf | CPU | 8 | pp64 | 100.5 ± 1.0 |\n"
              "| 64 | m.gguf | CPU | 8 | tg64 | 12.5 ± 0.5 |\n")
    check(close(parse_bench(sample, "tg64"), 12.5), "parse: tg64 с ±")
    check(close(parse_bench(sample, "pp64"), 100.5), "parse: pp64 с ±")
    check(close(parse_bench("| 64 | m.gguf | CPU | 8 | tg64 | 13.75 |", "tg64"), 13.75),
          "parse: без ±")
    check(parse_bench(sample, "tg32") is None, "parse: отсутствующий тест -> None")

    # build_args
    cfg = {"threads": 8, "fa": FA_ON, "ctk": KV_Q8, "ctv": KV_Q8,
           "batch": 2048, "ngl": 99}
    check(build_args(cfg) == ["-t", "8", "-b", "2048", "-fa", FA_ON,
                              "--cache-type-k", KV_Q8, "--cache-type-v", KV_Q8,
                              "-ngl", "99"],
          "build_args: порядок и состав")
    check(build_args({}) == [], "build_args: пустая конфигурация")
    cfg2 = {"device": CPU_DEVICE, "threads": 8}
    check(build_args(cfg2) == ["--device", CPU_DEVICE, "-t", "8"],
          "build_args: device none")

    # resolve_fa
    h_new = "  -fa, --flash-attn [on|off|auto]  flash attention (default: auto)\n"
    m = re.search(r"--flash-attn[^\n\[]*\[([^\]]*)\]", h_new)
    check(m is not None and FA_ON in m.group(1), "resolve_fa: [on|off|auto]")
    h_old = "  -fa, --flash-attn [0|1]  flash attention (default: 0)\n"
    m2 = re.search(r"--flash-attn[^\n\[]*\[([^\]]*)\]", h_old)
    check(m2 is not None and ("0|1" in m2.group(1) or "1|0" in m2.group(1)),
          "resolve_fa: [0|1]")

    # build_levers
    names = [l.name for l in build_levers(8, 16, FA_ON, True, True)]
    for want in ("t-phys", "t-log", "t-half", "fa", "kv-q8", "kv-q4",
                 "b2048", "ub512", "ngl99", "ncm999", "mtp"):
        check(want in names, f"levers(full): {want}")
    names2 = [l.name for l in build_levers(8, 8, None, False, False)]
    check(names2 == ["t-phys", "t-half", "b2048", "ub512"],
          "levers(minimal): потоки + батчи")

    # greedy_tune на заглушке
    def fake(cfg, label):
        if cfg.get("ctk"):
            return 14.3
        if cfg.get("fa"):
            return 13.0
        return 10.0

    levers = [Lever("fa", "", {"fa": FA_ON}),
              Lever("kv-q8", "", {"ctk": KV_Q8, "ctv": KV_Q8, "fa": FA_ON}),
              Lever("t-phys", "", {"threads": 8})]
    best_cfg, best_tg, hist = greedy_tune(fake, {}, 10.0, levers, 3, 2.0,
                                          log_fn=lambda s: None)
    check(close(best_tg, 14.3), "greedy: найден лучший tg")
    check(best_cfg.get("ctk") == KV_Q8, "greedy: kv-q8 в конфиге")
    applied = [h["lever"] for h in hist if h["applied"] and h["round"] > 0]
    check(applied == ["kv-q8"], "greedy: применён только kv-q8")

    if failures:
        die(f"selftest провален: {len(failures)} проверок: {failures}")
    log("SELFTEST: PASS")


# ---- CLI ----

def main() -> None:
    ap = argparse.ArgumentParser(
        description="COMPREHENSIVE GGUF ускорение: замер, тюнинг, трансформации "
                    "и launcher-скрипт (объединяет методы gguf_speedup, fastlane, "
                    "mtp_pack, selfspec, blackbox, autofit)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Режимы:")[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_bench_args(p) -> None:
        p.add_argument("model", help=HELP_MODEL)
        p.add_argument("-p", type=int, default=64, help="токенов промпта в бенче (pp)")
        p.add_argument("-n", type=int, default=64, help="токенов генерации в бенче (tg)")
        p.add_argument("--timeout", type=int, default=1200,
                       help="таймаут одного бенча, с (по умолчанию 1200)")

    p = sub.add_parser("bench", help="один замер baseline tok/s")
    add_bench_args(p)
    p.set_defaults(func=mode_bench)

    p = sub.add_parser("tune", help="жадный подбор runtime-рычагов llama.cpp")
    add_bench_args(p)
    p.add_argument("--max-rounds", type=int, default=2,
                   help="жадных итераций (по умолчанию 2)")
    p.add_argument("--min-gain", type=float, default=2.0,
                   help="минимальный прирост рычага, %% (по умолчанию 2)")
    p.add_argument("--levers", default=None,
                   help=f"только эти рычаги через запятую: {','.join(LEVER_NAMES)}")
    p.set_defaults(func=mode_tune)

    p = sub.add_parser("transform", help="применить файл-level трансформацию")
    p.add_argument("model", help=HELP_MODEL)
    p.add_argument("--transform", required=True,
                   choices=["fastlane", "mtp", "selfspec", "blackbox", "requant"],
                   help="тип трансформации")
    p.add_argument("--donor", default=None,
                   help="донор для MTP трансформации (путь к оригинальному GGUF)")
    p.add_argument("--draft-n-max", type=int, default=DRAFT_N_MAX_DEFAULT,
                   help="максимальное число draft-токенов (selfspec)")
    p.add_argument("--blackbox-transform", default=BLACKBOX_DEFAULT,
                   choices=["dedup", "align64", "align4096", "order-hot",
                            "order-layer", "order-reverse", "permute-experts"],
                   help="трансформация blackbox")
    p.add_argument("--level", default=REQUANT_DEFAULT,
                   choices=["fast", "faster", "max"],
                   help="уровень requant (fast=Q3_K_M, faster=Q3_K_S, max=Q2_K)")
    p.set_defaults(func=mode_transform)

    p = sub.add_parser("pipeline", help="полный пайплайн: трансформация + runtime tune")
    p.add_argument("model", help=HELP_MODEL)
    p.add_argument("--transform", required=True,
                   choices=["fastlane", "mtp", "selfspec", "blackbox", "requant"],
                   help="тип трансформации")
    p.add_argument("--donor", default=None,
                   help="донор для MTP трансформации")
    p.add_argument("--draft-n-max", type=int, default=DRAFT_N_MAX_DEFAULT,
                   help="максимальное число draft-токенов (selfspec)")
    p.add_argument("--blackbox-transform", default=BLACKBOX_DEFAULT,
                   choices=["dedup", "align64", "align4096", "order-hot",
                            "order-layer", "order-reverse", "permute-experts"],
                   help="трансформация blackbox")
    p.add_argument("--level", default=REQUANT_DEFAULT,
                   choices=["fast", "faster", "max"],
                   help="уровень requant (fast=Q3_K_M, faster=Q3_K_S, max=Q2_K)")
    p.add_argument("--max-rounds", type=int, default=2,
                   help="жадных итераций tune (по умолчанию 2)")
    p.add_argument("--min-gain", type=float, default=2.0,
                   help="минимальный прирост, %% (по умолчанию 2)")
    p.add_argument("-p", type=int, default=64, help="токенов промпта в бенче (pp)")
    p.add_argument("-n", type=int, default=64, help="токенов генерации в бенче (tg)")
    p.add_argument("--timeout", type=int, default=1200,
                   help="таймаут одного бенча, с (по умолчанию 1200)")
    p.set_defaults(func=mode_pipeline)

    p = sub.add_parser("launch", help="запуск llama-cli/llama-server")
    p.add_argument("model", help=HELP_MODEL)
    p.add_argument("--server", action="store_true", help="llama-server вместо llama-cli")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="промпт для llama-cli")
    p.add_argument("--n-tok", type=int, default=DEFAULT_N_TOK, help="токенов генерации")
    p.add_argument("--threads", type=int, default=None, help="переопределить -t")
    p.add_argument("--fa", default=None, help="переопределить -fa")
    p.set_defaults(func=mode_launch)

    p = sub.add_parser("report", help="отчёт по результатам tune/pipeline")
    p.add_argument("model", help=HELP_MODEL)
    p.set_defaults(func=mode_report)

    p = sub.add_parser("selftest", help="самотест без llama.cpp")
    p.set_defaults(func=mode_selftest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()