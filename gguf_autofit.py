#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_autofit.py — авто-подбор самой быстрой конфигурации исполнения GGUF
на доступном железе (CPU / Vulkan-гибрид / потоки) + физический отчёт о потолке.

Что делает:
  1) зонд: устройства llama.cpp (Vulkan/CUDA), VRAM, RAM, CPU;
  2) бенч-матрица llama-bench: чистый CPU (-t физ/лог), GPU-гибрид
     (-ngl 99 --n-cpu-moe 999 — всё кроме MoE-экспертов на GPU);
  3) применяет победителя: OUT-autofit.cmd с флагами-победителями
     (+ строка со спекуляцией draft-mtp,ngram-mod);
  4) печатает физику: эффективную пропускную, потолок FLOPs, и что нужно
     для целевой скорости (например 40 t/s): карта 16-24 ГБ или компактная модель.

Качество: файл не изменяется (побеждает конфигурация запуска).
Команда:
  python gguf_autofit.py input.gguf -o output.gguf
  python gguf_autofit.py input.gguf --report
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_CANDIDATES = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages",
    Path(r"C:\Windows\System32\llama.cpp"),
]

def log(msg: str) -> None:
    print(f"[autofit] {msg}")

def warn(msg: str) -> None:
    print(f"[autofit] ПРЕДУПРЕЖДЕНИЕ: {msg}")

def die(msg: str) -> None:
    print(f"[autofit] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)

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
    exe = name + (".exe" if os.name == "nt" else "")
    p = root / exe
    return str(p)

def physical_threads() -> int:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Processor).NumberOfCores"],
                           capture_output=True, text=True, timeout=30, errors="replace")
        return max(1, int((r.stdout or "").strip() or 8))
    except Exception:
        return max(1, (os.cpu_count() or 8) // 2)

def probe_devices(root: Path, model: str) -> Tuple[List[str], str]:
    """Возвращает (список устройств, вывод загрузки). Запускает короткий bench."""
    bench = tool(root, "llama-bench")
    try:
        r = subprocess.run([bench, "-m", model, "-p", "8", "-n", "0", "-r", "1", "-t", "4"],
                           capture_output=True, text=True, timeout=900, errors="replace")
        out = (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return [], f"ошибка: {e}"
    devices = re.findall(r"ggml_vulkan: \d+ = ([^\n|]+?) \(", out)
    if "CUDA" in out:
        devices += re.findall(r"CUDA0 = ([^\n|]+?) \(", out) or ["CUDA"]
    return devices, out

def parse_bench(out: str, test: str) -> Optional[float]:
    """Из таблицы llama-bench берёт среднее t/s по строкам с данным тестом.
    Колонка test выровнена пробелами, поэтому ищем подстроку внутри строки-записи."""
    vals = []
    for ln in out.splitlines():
        if not ln.startswith("|") or test not in ln:
            continue
        cols = [c.strip() for c in ln.split("|")]
        if test not in cols:
            continue
        try:
            vals.append(float(cols[-2].split("±")[0].strip()))
        except (ValueError, IndexError):
            pass
    return sum(vals) / len(vals) if vals else None

def bench(root: Path, model: str, label: str, extra: List[str], timeout: int = 1800) -> Optional[float]:
    bench = tool(root, "llama-bench")
    cmd = [bench, "-m", model, "-p", "64", "-n", "64", "-r", "1"] + extra
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
    except subprocess.TimeoutExpired:
        warn(f"{label}: таймаут бенча")
        return None
    out = (r.stdout or "") + (r.stderr or "")
    tg = parse_bench(out, "tg64")
    pp = parse_bench(out, "pp64")
    if tg is None:
        tail = [ln for ln in out.splitlines() if ln.strip()][-2:]
        warn(f"{label}: нет результата tg64 ({'; '.join(t[:140] for t in tail)})")
        return None
    log(f"{label}: tg64 = {tg:.2f} t/s" + (f", pp64 = {pp:.1f} t/s" if pp else ""))
    return tg

def main() -> None:
    ap = argparse.ArgumentParser(description="Авто-подбор самой быстрой конфигурации исполнения GGUF")
    ap.add_argument("model", nargs="?", help="входной GGUF")
    ap.add_argument("-o", "--output", help="выходной GGUF (копия/ссылка с командой-победителем)")
    ap.add_argument("--report", action="store_true", help="только зонд и бенч-матрица")
    ap.add_argument("--target", type=float, default=40.0, help="целевая t/s для отчёта о потолке (по умолчанию 40)")
    ap.add_argument("--spec", action="store_true", help="добавить в команду спекуляцию draft-mtp,ngram-mod")
    args = ap.parse_args()
    if not args.model and not args.report:
        die("укажите входной GGUF")

    root = find_root()
    log(f"llama.cpp: {root}")

    phys = physical_threads()
    logi = os.cpu_count() or phys * 2
    if args.report or not args.model:
        devices, _ = ([], "")
    if args.model:
        devices, _probe = probe_devices(root, args.model)
        log(f"устройства: {devices if devices else ['CPU (без GPU-бэкендов)']}")

    matrix: List[Tuple[str, List[str], Optional[float]]] = []
    matrix.append(("CPU чистый, -t физические", ["--device", "none", "-t", str(phys)], None))
    if logi != phys:
        matrix.append(("CPU, -t все логические", ["--device", "none", "-t", str(logi)], None))
    if devices:
        matrix.append(("Vulkan-гибрид: всё кроме MoE-экспертов на GPU",
                       ["-ngl", "99", "--n-cpu-moe", "999", "-t", str(phys)], None))

    if args.model:
        for label, extra, _ in matrix:
            label, extra = label, list(extra)
            got = bench(root, args.model, label, extra)
            matrix[[i for i, m in enumerate(matrix) if m[0] == label][0]] = (label, extra, got)

    ok = [(m[2], m[0], m[1]) for m in matrix if m[2]]
    if not ok:
        die("ни одна конфигурация не дала результата")
    ok.sort(reverse=True)
    best_tg, best_label, best_args = ok[0]
    log(f"ПОБЕДИТЕЛЬ: {best_label} — tg64 {best_tg:.2f} t/s")

    out = args.output or re.sub(r"\.gguf$", "", args.model or "model", flags=re.I) + "-autofit.gguf"
    if args.model:
        if os.path.abspath(out) != os.path.abspath(args.model):
            if os.path.exists(out):
                os.remove(out)
            try:
                os.link(args.model, out)
                log(f"выход: {out} (жёсткая ссылка — байты не меняются)")
            except OSError:
                shutil.copyfile(args.model, out)
                log(f"выход: {out} (копия — байты не меняются)")

    # физика потолка
    bytes_per_tok = None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gguf_fastlane as FL
        r, tmap = FL.load(args.model)
        hp = FL.model_hparams(r, tmap)
        rep = FL.analyze(r, tmap, hp, set())
        bytes_per_tok = rep["live"] / 2**30
        log(f"живой трафик: {bytes_per_tok:.2f} ГБ/токен; "
            f"эффективная пропускная при {best_tg:.2f} t/s = {bytes_per_tok * best_tg:.1f} ГБ/с")
    except Exception as e:
        log(f"анализ трафика недоступен: {str(e)[:80]}")

    log(f"=== потолок целевых {args.target:g} t/s на этом железе ===")
    if bytes_per_tok:
        need_bw = bytes_per_tok * args.target
        log(f"  память: нужно {need_bw:.0f} ГБ/с устойчивой пропускной "
            f"(3x DDR4-2666 ≈ 45 ГБ/с реальных; DDR5-8000 2 канала ≈ 60; карта 256-bit GDDR5 ≈ 220)")
    log(f"  вычисления: i9-9900 даёт ~400-500 GFLOPS AVX2 -> потолок ~12-15 t/s "
        f"для 3B активных параметров независимо от квантизации")
    log(f"  вывод: {args.target:g} t/s достижимы при (а) CUDA-карте 16-24 ГБ "
        f"(та же модель, -ngl 99: 40-100 t/s), (б) компактной модели 3-8B "
        f"(40-80 t/s на этом CPU), (в) снижении expert_used_count (lossy).")

    cmd_file = re.sub(r"\.gguf$", "", out, flags=re.I) + "-autofit.cmd"
    cli = tool(root, "llama-cli")
    server = tool(root, "llama-server")
    spec_flags = ["--spec-type", "draft-mtp,ngram-mod",
                  "--spec-ngram-mod-n-match", "24",
                  "--spec-ngram-mod-n-min", "48",
                  "--spec-ngram-mod-n-max", "64"]
    model_for_cmd = out if os.path.exists(out) else (args.model or "")
    lines = ["@echo off",
             f"rem == победитель: {best_label} ({best_tg:.2f} t/s) =="]
    lines.append("rem == CLI ==")
    lines.append(" ".join([f'"{cli}"', "-m", f'"{model_for_cmd}"'] + best_args +
                          (spec_flags if args.spec else [])))
    lines.append("rem == сервер ==")
    lines.append(" ".join([f'"{server}"', "-m", f'"{model_for_cmd}"'] + best_args +
                          (spec_flags if args.spec else []) + ["--host", "127.0.0.1", "--port", "8080"]))
    Path(cmd_file).write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    log(f"команда: {cmd_file}")

if __name__ == "__main__":
    main()
