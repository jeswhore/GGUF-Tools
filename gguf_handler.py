#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_handler.py — обработчик исполнения GGUF: замер tok/s (llama-bench) и
жадный авто-подбор runtime-рычагов llama.cpp с реальным приростом токенов
в секунду + готовая команда запуска.

ФИЗИКА (честные рамки): tok/s на CPU упирается в пропускную способность
памяти: скорость ~ обратна байтам на вес + байтам KV-кэша на токен. Файл
модели здесь НЕ изменяется — поднимаются только настройки запуска, поэтому
качество ответов остаётся ровно тем же. Рычаги, которые реально двигают tok/s:
  -t             потоки (физические ядра обычно быстрее логических);
  -fa            flash attention (меньше трафика KV; обязателен для кванта KV);
  --cache-type-* KV-кэш q8_0/q4_0 вместо f16 (до -50% трафика KV на токен);
  -b/-ub         размеры батчей (скорость обработки промпта pp);
  -ngl/--n-cpu-moe гибрид CPU+GPU (если есть GPU-бэкенд).
Рычаги взаимодействуют (квант KV требует -fa и зависит от потоков), поэтому
подбор ЖАДНЫЙ: каждая итерация пробует все рычаги поверх текущей лучшей
конфигурации и оставляет самый выгодный. Решение принимает только замер
(метод чёрного ящика, как в gguf_blackbox.py): неподдерживаемый данной
сборкой флаг просто проваливает бенч и отбрасывается.

Режимы:
  bench      один замер baseline: pp/tg tok/s «как есть»
  tune       жадный подбор рычагов; сохраняет <модель>-handler.json и
             <модель>-handler.cmd с командой-победителем
  launch     запуск llama-cli/llama-server с конфигурацией из tune
             (или с разумными дефолтами: -t физические ядра)
  report     отчёт по результатам tune (история попыток, приросты)
  selftest   самотест парсера и логики подбора без запуска llama.cpp

Примеры:
  python gguf_handler.py bench model.gguf
  python gguf_handler.py tune model.gguf
  python gguf_handler.py tune model.gguf --levers fa,kv-q8 --max-rounds 1
  python gguf_handler.py launch model.gguf --server --port 8080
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
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

ROOT_CANDIDATES = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
    Path(r"C:\Windows\System32\llama.cpp"),
]

LEVER_NAMES = ["t-phys", "t-log", "t-half", "fa", "kv-q8", "kv-q4",
               "b2048", "ub512", "ngl99", "ncm999"]


def log(msg: str) -> None:
    print(f"[handler] {msg}")


def warn(msg: str) -> None:
    print(f"[handler] ПРЕДУПРЕЖДЕНИЕ: {msg}", file=sys.stderr)


def die(msg: str) -> None:
    print(f"[handler] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)


class Lever(NamedTuple):
    name: str
    desc: str
    patch: Dict[str, object]


# ---------- llama.cpp обнаружение ----------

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


def physical_threads() -> int:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Processor).NumberOfCores"],
                           capture_output=True, text=True, timeout=30, errors="replace")
        return max(1, int((r.stdout or "").strip() or os.cpu_count() or 8))
    except Exception:
        return max(1, os.cpu_count() or 8)


# ---------- бенчмарк ----------

def parse_bench(out: str, test: str) -> Optional[float]:
    """Среднее t/s по строкам таблицы llama-bench для теста (pp64/tg64...).
    Значение — последняя колонка строки; формат '123.45 ± 1.2' допустим."""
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


def llama_bench_help(root: Path) -> str:
    bench = tool(root, "llama-bench")
    if not bench:
        return ""
    try:
        r = subprocess.run([bench, "--help"], capture_output=True, text=True,
                           timeout=60, errors="replace")
        return (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""


def run_bench(root: Path, model: str, extra: List[str], label: str,
              p: int, n: int, timeout: int) -> Optional[dict]:
    bench = tool(root, "llama-bench")
    cmd = [bench, "-m", model, "-p", str(p), "-n", str(n), "-r", "1"] + extra
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout, errors="replace")
    except subprocess.TimeoutExpired:
        warn(f"{label}: таймаут {timeout} с — рычаг отброшен")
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


# ---------- рычаги ----------

def build_args(cfg: Dict[str, object]) -> List[str]:
    args: List[str] = []
    if cfg.get("device") == "none":
        args += ["--device", "none"]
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


def resolve_fa(root: Path, model: str, help_text: str, timeout: int) -> Optional[str]:
    """Рабочее значение -fa для этой сборки ('1' в старых, 'on' в новых).
    Определяется по --help, проверяется коротким бенчем (чёрный ящик)."""
    if "--flash-attn" not in help_text:
        return None
    cands: List[str] = []
    m = re.search(r"--flash-attn[^\n]*?\[([^\]]*)\]", help_text)
    if m:
        if "on" in m.group(1):
            cands.append("on")
        if re.search(r"0\|1|1\|0", m.group(1)):
            cands.append("1")
    for c in ("1", "on"):
        if c not in cands:
            cands.append(c)
    for c in cands:
        if run_bench(root, model, ["-fa", c, "--device", "none"],
                      f"probe -fa {c}", 8, 8, min(timeout, 600)) is not None:
            return c
    return None


def build_levers(phys: int, logical: int, fa_val: Optional[str],
                 has_gpu: bool, help_text: str) -> List[Lever]:
    levers: List[Lever] = []
    if "--threads" in help_text or "-t," in help_text:
        levers.append(Lever("t-phys", f"-t {phys} (физические ядра)",
                            {"device": "none", "threads": phys}))
        if logical > phys:
            levers.append(Lever("t-log", f"-t {logical} (все логические)",
                                {"device": "none", "threads": logical}))
        if phys // 2 >= 1:
            levers.append(Lever("t-half", f"-t {max(1, phys // 2)} (половина ядер)",
                                {"device": "none", "threads": max(1, phys // 2)}))
    if fa_val and "--flash-attn" in help_text:
        levers.append(Lever("fa", f"-fa {fa_val} (flash attention)",
                            {"device": "none", "fa": fa_val}))
        if "--cache-type-k" in help_text:
            levers.append(Lever("kv-q8", f"KV-кэш q8_0 + -fa {fa_val}",
                                {"device": "none", "ctk": "q8_0", "ctv": "q8_0", "fa": fa_val}))
            levers.append(Lever("kv-q4", f"KV-кэш q4_0 + -fa {fa_val}",
                                {"device": "none", "ctk": "q4_0", "ctv": "q4_0", "fa": fa_val}))
    if "--batch-size" in help_text:
        levers.append(Lever("b2048", "-b 2048 (батч промпта)",
                            {"device": "none", "batch": 2048}))
    if "--ubatch-size" in help_text:
        levers.append(Lever("ub512", "-ub 512 (физический батч)",
                            {"device": "none", "ubatch": 512}))
    if has_gpu and "--n-gpu-layers" in help_text:
        levers.append(Lever("ngl99", "-ngl 99 (слои на GPU)",
                            {"device": None, "ngl": 99}))
        if "--n-cpu-moe" in help_text:
            levers.append(Lever("ncm999", "--n-cpu-moe 999 (MoE-эксперты в RAM)",
                                {"device": None, "ngl": 99, "ncpu_moe": 999}))
    return levers


def greedy_tune(bench_fn, base_cfg, base_tg, levers, max_rounds, min_gain_pct,
                log_fn=log) -> Tuple[Dict[str, object], float, List[dict]]:
    """Жадный подбор: в каждом раунде пробует все оставшиеся рычаги поверх
    текущей лучшей конфигурации; оставляет самый выгодный (>= min_gain_pct).
    Возвращает (лучшая конфигурация, лучший tg, история всех попыток)."""
    current = dict(base_cfg)
    best_tg = base_tg
    remaining = list(levers)
    history: List[dict] = [{"round": 0, "lever": "baseline", "tg": base_tg,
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


# ---------- результаты ----------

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
                                encoding="utf-8")


def write_cmd(root: Path, model: str, best_cfg: Dict[str, object],
              best_tg: float, baseline: float) -> None:
    cli = tool(root, "llama-cli")
    server = tool(root, "llama-server")
    m = os.path.abspath(model)
    flags = build_args(best_cfg)
    lines = ["@echo off",
             f"rem == handler: победитель {best_tg:.2f} t/s "
             f"(baseline {baseline:.2f}, x{best_tg / baseline:.2f}) =="]
    if cli:
        lines.append(" ".join([f'"{cli}"', "-m", f'"{m}"'] + flags +
                              ["-p", "тест", "-n", "256"]))
    if server:
        lines.append("rem == сервер ==")
        lines.append(" ".join([f'"{server}"', "-m", f'"{m}"'] + flags +
                              ["--host", "127.0.0.1", "--port", "8080"]))
    if cli:
        lines.append("rem == спекуляция поверх (если поддерживает сборка) ==")
        lines.append("rem " + " ".join(
            [f'"{cli}"', "-m", f'"{m}"'] + flags +
            ["--spec-type", "draft-mtp,ngram-mod",
             "--spec-ngram-mod-n-match", "24",
             "--spec-ngram-mod-n-min", "48",
             "--spec-ngram-mod-n-max", "64"]))
    cmd_path(model).write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")


# ---------- режимы ----------

def check_model(model: str) -> None:
    if not os.path.isfile(model):
        die(f"файл не найден: {model}")


def mode_bench(args) -> None:
    check_model(args.model)
    root = find_root()
    res = run_bench(root, args.model, ["--device", "none"], "baseline",
                    args.p, args.n, args.timeout)
    if res is None:
        die("baseline не замерился — проверьте модель и llama-bench")
    log(f"ИТОГ baseline: tg{args.n} = {res['tg']:.2f} tok/s"
        + (f", pp{args.p} = {res['pp']:.1f} tok/s" if res["pp"] else ""))


def mode_tune(args) -> None:
    check_model(args.model)
    root = find_root()
    help_text = llama_bench_help(root)
    base = run_bench(root, args.model, ["--device", "none"], "baseline",
                     args.p, args.n, args.timeout)
    if base is None:
        die("baseline не замерился — проверьте модель и llama-bench")

    has_gpu = bool(re.search(r"ggml_vulkan|ggml_cuda|CUDA0", base["out"], re.I))
    log(f"GPU-бэкенд: {'есть' if has_gpu else 'не найден'}")

    fa_val = resolve_fa(root, args.model, help_text, args.timeout)
    if fa_val:
        log(f"-fa поддерживается, рабочее значение: {fa_val}")

    phys = physical_threads()
    logical = os.cpu_count() or phys * 2
    levers = build_levers(phys, logical, fa_val, has_gpu, help_text)
    if args.levers:
        wanted = {s.strip() for s in args.levers.split(",") if s.strip()}
        unknown = wanted - {l.name for l in levers}
        if unknown:
            warn(f"неизвестные/неподдерживаемые рычаги пропущены: "
                 f"{', '.join(sorted(unknown))}")
        levers = [l for l in levers if l.name in wanted]
    if not levers:
        die("нет применимых рычагов (старая сборка llama.cpp или фильтр --levers)")
    log(f"рычагов к перебору: {len(levers)}: {', '.join(l.name for l in levers)}")

    def bench_fn(cfg: Dict[str, object], label: str) -> Optional[float]:
        res = run_bench(root, args.model, build_args(cfg), label,
                        args.p, args.n, args.timeout)
        return res["tg"] if res else None

    try:
        best_cfg, best_tg, history = greedy_tune(
            bench_fn, {"device": "none"}, base["tg"], levers,
            args.max_rounds, args.min_gain)
    except KeyboardInterrupt:
        log("прервано; сохраняю baseline как лучший результат")
        save_results(args.model, base["tg"], {"device": "none"}, base["tg"],
                     history=[], p=args.p, n=args.n)
        write_cmd(root, args.model, {"device": "none"}, base["tg"], base["tg"])
        sys.exit(130)

    save_results(args.model, base["tg"], best_cfg, best_tg, history,
                 p=args.p, n=args.n)
    write_cmd(root, args.model, best_cfg, best_tg, base["tg"])
    log(f"ИТОГ: baseline {base['tg']:.2f} -> {best_tg:.2f} tok/s "
        f"(x{best_tg / base['tg']:.2f})")
    flags = " ".join(build_args(best_cfg))
    log(f"флаги-победитель: {flags if flags else '(дефолты уже оптимальны)'}")
    log(f"конфиг : {json_path(args.model)}")
    log(f"команда: {cmd_path(args.model)}")


def mode_launch(args) -> None:
    check_model(args.model)
    root = find_root()
    data: Optional[dict] = None
    if json_path(args.model).is_file():
        try:
            data = json.loads(json_path(args.model).read_text(encoding="utf-8"))
        except Exception as e:
            warn(f"конфиг tune не прочитан ({e}); запускаю с дефолтами")
    cfg = dict((data or {}).get("best_config") or {})
    if args.threads:
        cfg["threads"] = args.threads
    if args.fa:
        cfg["fa"] = args.fa
    if not cfg.get("threads"):
        cfg["threads"] = physical_threads()
    if not cfg.get("ngl") and not cfg.get("ncpu_moe"):
        cfg["device"] = "none"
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
        pass


def mode_report(args) -> None:
    jp = json_path(args.model)
    if not jp.is_file():
        die(f"нет результатов tune ({jp}); сначала: "
            f"python gguf_handler.py tune {args.model}")
    data = json.loads(jp.read_text(encoding="utf-8"))
    log(f"модель  : {data['model']}")
    log(f"baseline: {data['baseline_tg']:.2f} tok/s")
    log(f"лучший  : {data['best_tg']:.2f} tok/s "
        f"(x{data['best_tg'] / data['baseline_tg']:.2f})")
    flags = " ".join(build_args(data["best_config"]))
    log(f"флаги   : {flags if flags else '(дефолты)'}")
    log("история попыток (t/s):")
    for h in data["history"]:
        tg = f"{h['tg']:.2f}" if h["tg"] is not None else "нет"
        state = "ПРИМЕНЕНО" if h["applied"] else "отклонено/провал"
        log(f"  раунд {h['round']}: {h['lever']:8s} {tg:>8s}  {state}")


def mode_selftest(args) -> None:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            log(f"ok: {msg}")
        else:
            failures.append(msg)
            log(f"FAIL: {msg}")

    # parse_bench: таблица llama-bench с ± и без
    sample = ("| config | model | backend | threads | test | t/s |\n"
              "|---:|---:|---:|---:|---:|---:|\n"
              "| 64 | m.gguf | CPU | 8 | pp64 | 100.5 ± 1.0 |\n"
              "| 64 | m.gguf | CPU | 8 | tg64 | 12.5 ± 0.5 |\n")
    check(parse_bench(sample, "tg64") == 12.5, "parse: tg64 с ±")
    check(parse_bench(sample, "pp64") == 100.5, "parse: pp64 с ±")
    check(parse_bench("| 64 | m.gguf | CPU | 8 | tg64 | 13.75 |", "tg64") == 13.75,
          "parse: без ±")
    check(parse_bench(sample, "tg32") is None, "parse: отсутствующий тест -> None")

    # build_args: порядок и состав
    cfg = {"threads": 8, "fa": "on", "ctk": "q8_0", "ctv": "q8_0",
           "batch": 2048, "ngl": 99}
    check(build_args(cfg) == ["-t", "8", "-b", "2048", "-fa", "on",
                              "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
                              "-ngl", "99"],
          "build_args: порядок и состав")
    check(build_args({}) == [], "build_args: пустая конфигурация")
    cfg2 = {"device": "none", "threads": 8}
    check(build_args(cfg2) == ["--device", "none", "-t", "8"],
          "build_args: device none")

    # resolve_fa: парсинг подсказки --help
    h_new = "  -fa, --flash-attn [on|off|auto]  flash attention (default: auto)\n"
    m = re.search(r"--flash-attn[^\n]*?\[([^\]]*)\]", h_new)
    check(m is not None and "on" in m.group(1), "resolve_fa: [on|off|auto]")
    h_old = "  -fa, --flash-attn [0|1]  flash attention (default: 0)\n"
    m2 = re.search(r"--flash-attn[^\n]*?\[([^\]]*)\]", h_old)
    check(m2 is not None and bool(re.search(r"0\|1|1\|0", m2.group(1))),
          "resolve_fa: [0|1]")

    # build_levers: фильтрация по возможностям сборки
    full = ("--threads, -t N\n--flash-attn [on|off]\n--cache-type-k F16\n"
            "--cache-type-v F16\n--batch-size, -b N\n--ubatch-size, -ub N\n"
            "--n-gpu-layers, -ngl N\n--n-cpu-moe N\n")
    names = [l.name for l in build_levers(8, 16, "on", True, full)]
    for want in ("t-phys", "t-log", "t-half", "fa", "kv-q8", "kv-q4",
                 "b2048", "ub512", "ngl99", "ncm999"):
        check(want in names, f"levers(full): {want}")
    minimal = "--threads, -t N\n"
    names2 = [l.name for l in build_levers(8, 8, None, False, minimal)]
    check(names2 == ["t-phys", "t-half"], "levers(minimal): только потоки")

    # greedy_tune на заглушке бенча
    def fake(cfg: Dict[str, object], label: str) -> float:
        if cfg.get("ctk"):
            return 14.3
        if cfg.get("fa"):
            return 13.0
        return 10.0

    levers = [Lever("fa", "", {"fa": "on"}),
              Lever("kv-q8", "", {"ctk": "q8_0", "ctv": "q8_0", "fa": "on"}),
              Lever("t-phys", "", {"threads": 8})]
    best_cfg, best_tg, hist = greedy_tune(fake, {}, 10.0, levers, 3, 2.0,
                                          log_fn=lambda s: None)
    check(best_tg == 14.3, "greedy: найден лучший tg")
    check(best_cfg.get("ctk") == "q8_0", "greedy: kv-q8 в конфиге")
    applied = [h["lever"] for h in hist if h["applied"] and h["round"] > 0]
    check(applied == ["kv-q8"], "greedy: применён только kv-q8")

    if failures:
        die(f"selftest провален: {len(failures)} проверок: {failures}")
    log("SELFTEST: PASS")


# ---------- CLI ----------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Обработчик исполнения GGUF: замер tok/s и жадный "
                    "авто-подбор runtime-рычагов llama.cpp (файл не меняется)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Режимы:")[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_bench_args(p) -> None:
        p.add_argument("model", help="входной GGUF")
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

    p = sub.add_parser("launch", help="запуск llama-cli/llama-server "
                                      "с конфигурацией из tune")
    p.add_argument("model", help="входной GGUF")
    p.add_argument("--server", action="store_true", help="llama-server вместо llama-cli")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--prompt", default="тест", help="промпт для llama-cli")
    p.add_argument("--n-tok", type=int, default=256, help="токенов генерации")
    p.add_argument("--threads", type=int, default=None, help="переопределить -t")
    p.add_argument("--fa", default=None, help="переопределить -fa (on|1|off|auto)")
    p.set_defaults(func=mode_launch)

    p = sub.add_parser("report", help="отчёт по результатам tune")
    p.add_argument("model", help="входной GGUF")
    p.set_defaults(func=mode_report)

    p = sub.add_parser("selftest", help="самотест без запуска llama.cpp")
    p.set_defaults(func=mode_selftest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
