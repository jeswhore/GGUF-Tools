#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_selfspec.py — Self-Speculative Layer Surgery: ускорение tok/s любой рабочей
GGUF-модели ЧИСТОЙ байтовой хирургией файла — без реквантизации, без деквантования,
без safetensors и без обучения.

Идея (уникальная для этого стека скриптов): модель сама вырабатывает себе черновое
(черновую) копию из собственного префикса слоёв. Данные тензоров копируются
байт-в-байт как есть (какая квантизация была — такая и остаётся), выбор слоёв
делается ТОЛЬКО по именам тензоров (blk.N.*), а метаданные правятся только через
ключи *.block_count. Поэтому операция одинаково валидна для любой архитектуры
(dense/MoE/Gemma/Qwen/DeepSeek...), любой разрядности и GGUF v2/v3: содержимое
весов никогда не интерпретируется, а значит не может «сломаться».

ФИЗИКА (почему именно так): одинаковые веса и одинаковый размер на одном
бэкенде = одинаковый tok/s; file-encoded runtime-ручек скорости в llama.cpp нет.
Любая правка ФАЙЛА, повышающая tok/s, уменьшает байт/работу на токен (размер или
разрядность), т.е. меняет сеть. Lossless-множитель ~x2 существует только один:
speculative decoding, где ОРИГИНАЛ остаётся нетронутым (полный размер, полное
качество), а скорость добавляется runtime через дешёвый черновик.

Два режима:
  draft    — ВСПОМОГАТЕЛЬНЫЙ черновик из первых K слоёв; оригинальный файл НЕ
             изменяется и запускается как есть. Черновик нельзя запускать через
             -m (он намеренно поверхностный); запуск только через -md вместе с
             оригиналом: выход ИДЕНТИЧЕН оригиналу (lossless), на повторяющихся/
             структурных текстах типично x1.5-x2.5; коэффициент меряет bench;
  truncate — автономная модель из K = L/2 слоёв: ~x2 гарантированно (физика
             памяти), но это ДРУГАЯ, более поверхностная сеть — ценой качества.

Режимы:
  info      диагностика: архитектура, слои, доминирующий квант, MoE, рекомендованные K
  draft     вырезать draft GGUF + напечатать готовую команду запуска с -md
  truncate  вырезать быстрый автономный GGUF (~x2, ценой качества)
  bench     замерить tok/s: baseline против speculative decoding, дать коэффициент
  speedup   авто-подбор рантайм-конфига (ngram-mod, flash-attn, draft-пара) на
            НЕизменённом файле: байты, размер и качество модели остаются прежними,
            растёт только tok/s
  selftest  самотест на синтетических GGUF (dense F32 + квантованные + MoE)

Требования: pip install gguf numpy
Примеры:
  python gguf_selfspec.py info model.gguf
  python gguf_selfspec.py draft model.gguf -o model-draft.gguf
  python gguf_selfspec.py draft model.gguf -o model-draft.gguf --layers 6 --cmd-file run.cmd
  python gguf_selfspec.py truncate model.gguf -o model-fast.gguf
  python gguf_selfspec.py bench model.gguf model-draft.gguf -n 128
  python gguf_selfspec.py selftest
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from gguf import (GGUFReader, GGUFWriter, GGUFValueType,
                      GGMLQuantizationType, GGML_QUANT_SIZES)
except ImportError:
    sys.exit("нет пакета gguf: pip install gguf")

WINGET_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
SYSTEM_LLAMA = Path(r"C:\Windows\System32\llama.cpp")

BLK_RE = re.compile(r"^(?:blk|layers|h)\.(\d+)\.(.+)$")
BC_RE = re.compile(r"^(.+)\.block_count$")
DROP_NONBLOCK_RE = re.compile(r"(?:^|\.)(?:mtp|nextn)(?:\.|$)")
LAYER_IDS_RE = re.compile(r"(?:layer_ids|layers)$")

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
    13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
    18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ2_S",
    28: "IQ4_XS", 29: "I8", 30: "I16", 31: "I32", 32: "I64", 33: "F64",
    34: "IQ1_M", 35: "BF16",
}

QUANT_BITS = {
    "F32": 32.0, "F16": 16.0, "BF16": 16.0, "Q8_0": 8.5, "Q8_1": 9.5,
    "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5, "Q5_0": 5.5, "Q5_1": 6.0,
    "Q4_K_M": 4.85, "Q4_K_S": 4.6, "Q4_0": 4.5, "Q4_1": 5.0,
    "Q3_K_L": 3.9, "Q3_K_M": 3.9, "Q3_K_S": 3.5, "IQ3_XS": 3.3,
    "IQ3_XXS": 3.06, "IQ3_S": 3.44, "IQ3_M": 3.66,
    "Q2_K": 3.35, "Q2_K_S": 3.0, "IQ2_XS": 2.31, "IQ2_XXS": 2.06,
    "IQ2_S": 2.5, "IQ2_M": 2.7, "IQ1_S": 1.56, "IQ1_M": 1.75,
    "IQ4_NL": 4.5, "IQ4_XS": 4.25,
}


def log(msg: str) -> None:
    print(f"[selfspec] {msg}")


def warn(msg: str) -> None:
    print(f"[selfspec] ПРЕДУПРЕЖДЕНИЕ: {msg}")


def die(msg: str) -> None:
    print(f"[selfspec] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)


def fmt_size(n: float) -> str:
    n = float(n)
    for unit in ("Б", "КиБ", "МиБ", "ГиБ", "ТиБ"):
        if abs(n) < 1024 or unit == "ТиБ":
            return f"{int(n)} {unit}" if unit == "Б" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} ТиБ"


# ---------- чтение / диагностика ----------

def load(path: str) -> Tuple[GGUFReader, Dict[str, object]]:
    if not os.path.isfile(path):
        die(f"файл не найден: {path}")
    try:
        reader = GGUFReader(path)
    except Exception as e:
        die(f"не удалось прочитать GGUF {path}: {e}")
    return reader, {t.name: t for t in reader.tensors}


def kv(reader: GGUFReader, key: str):
    f = reader.get_field(key)
    return f.contents() if f else None


def split_layers(tmap: Dict[str, object]):
    layers: Dict[int, Dict[str, object]] = {}
    other: Dict[str, object] = {}
    for name, t in tmap.items():
        m = BLK_RE.match(name)
        if m:
            layers.setdefault(int(m.group(1)), {})[m.group(2)] = t
        else:
            other[name] = t
    return layers, other


def block_count_keys(reader: GGUFReader) -> List[str]:
    return [k for k in reader.fields if BC_RE.match(k)]


def model_info(reader: GGUFReader, tmap: Dict[str, object]) -> dict:
    layers, other = split_layers(tmap)
    ids = sorted(layers)
    if not ids:
        die("в файле не найдены тензоры слоёв (blk.N.* / layers.N.* / h.N.*) — "
            "эта операция хирургии слоёв к данной модели неприменима")
    bc_keys = block_count_keys(reader)
    bc_val = None
    if bc_keys:
        try:
            bc_val = int(kv(reader, bc_keys[0]))
        except Exception:
            bc_val = None
    n_layers = bc_val if bc_val else ids[-1] + 1
    hist: Dict[int, int] = {}
    for t in tmap.values():
        tt = int(t.tensor_type)
        hist[tt] = hist.get(tt, 0) + 1
    dom_id = max(hist, key=hist.get)
    dom = GGML_TYPE_NAMES.get(dom_id, f"ggml#{dom_id}")
    experts: Optional[int] = None
    for name in tmap:
        if name.endswith("_exps") or "_exps." in name:
            sh = tuple(int(x) for x in tmap[name].shape)
            if len(sh) >= 2:
                experts = max(experts or 0, sh[-1])
        elif ".experts." in name:
            sh = tuple(int(x) for x in tmap[name].shape)
            if len(sh) >= 1:
                experts = max(experts or 0, sh[0])
    return {
        "arch": kv(reader, "general.architecture") or "?",
        "n_layers": n_layers,
        "n_tensors": len(tmap),
        "n_nonblock": len(other),
        "dominant_type": dom,
        "dominant_bits": QUANT_BITS.get(dom),
        "experts": experts,
        "bc_keys": bc_keys,
    }


def draft_layers_auto(n_layers: int) -> int:
    return max(2, min(8, n_layers // 6))


def trunc_layers_default(n_layers: int) -> int:
    return max(1, n_layers // 2)


# ---------- байт-точная хирургия ----------

def quant_info(tt):
    try:
        if tt == GGMLQuantizationType.F32:
            return 1, 4
        if tt in (GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
            return 1, 2
        s = GGML_QUANT_SIZES.get(tt)
        if not s:
            return None
        return int(s[0]), int(s[1])
    except AttributeError:
        return None


def add_raw(writer: GGUFWriter, name: str, t) -> None:
    g = tuple(int(x) for x in t.shape)
    data = np.ascontiguousarray(t.data)
    if data.dtype in (np.uint8, np.int8):
        info = quant_info(t.tensor_type)
        if info is None:
            die(f"неизвестный квантованный тип {t.tensor_type} (тензор {name})")
        be, bb = info
        raw_shape = tuple(reversed(g[1:])) + (g[0] // be * bb,)
    else:
        raw_shape = tuple(reversed(g))
    writer.add_tensor(name, data, raw_shape=raw_shape, raw_dtype=t.tensor_type)


def copy_metadata(reader: GGUFReader, writer: GGUFWriter,
                  overrides: Dict[str, Tuple[object, GGUFValueType]],
                  slice_map: Optional[Dict[str, int]] = None,
                  filt_map: Optional[Dict[str, int]] = None) -> List[str]:
    failed: List[str] = []
    for name, f in reader.fields.items():
        if name in overrides or name.startswith("GGUF.") or name == "general.architecture":
            continue
        try:
            val = f.contents()
            if val is None:
                raise ValueError("пустое поле")
        except Exception:
            failed.append(name)
            continue
        try:
            if f.types[0] == GGUFValueType.ARRAY and len(f.types) > 1:
                if slice_map and name in slice_map and isinstance(val, list):
                    val = val[:slice_map[name]]
                if filt_map and name in filt_map and isinstance(val, list):
                    val = [v for v in val if isinstance(v, int) and v < filt_map[name]]
                writer.add_key_value(name, val, f.types[0], sub_type=f.types[1])
            else:
                writer.add_key_value(name, val, f.types[0])
        except Exception:
            failed.append(name)
    for name, (val, vtype) in overrides.items():
        writer.add_key_value(name, val, vtype)
    return failed


def plan_carve(tmap: Dict[str, object], keep_ids: set):
    kept: List[str] = []
    dropped: List[str] = []
    for name in tmap:
        m = BLK_RE.match(name)
        if m:
            (kept if int(m.group(1)) in keep_ids else dropped).append(name)
        elif DROP_NONBLOCK_RE.search(name):
            dropped.append(name)
        else:
            kept.append(name)
    return kept, dropped


def carve(reader: GGUFReader, tmap: Dict[str, object], path: str,
          n_layers: int, keep_ids: set, overrides_extra: Dict[str, Tuple[object, GGUFValueType]]) -> int:
    arch = str(model_info(reader, tmap)["arch"])
    kept, dropped = plan_carve(tmap, keep_ids)
    overrides: Dict[str, Tuple[object, GGUFValueType]] = dict(overrides_extra)
    bc_keys = block_count_keys(reader)
    if bc_keys:
        for k in bc_keys:
            overrides[k] = (len(keep_ids), GGUFValueType.UINT32)
    else:
        overrides[f"{arch}.block_count"] = (len(keep_ids), GGUFValueType.UINT32)
        warn(f"в метаданных нет ключа *.block_count — добавлен {arch}.block_count={len(keep_ids)}")
    name_old = kv(reader, "general.name")
    if name_old is not None:
        overrides["general.name"] = (f"{name_old} [{overrides_extra.get('_tag', 'carve')}]",
                                     GGUFValueType.STRING)
    slice_map: Dict[str, int] = {}
    filt_map: Dict[str, int] = {}
    for name, f in reader.fields.items():
        if name.startswith("GGUF.") or name.startswith("tokenizer."):
            continue
        try:
            if f.types[0] != GGUFValueType.ARRAY or len(f.types) < 2:
                continue
            val = f.contents()
            if not isinstance(val, list) or not val:
                continue
            if len(val) == n_layers:
                slice_map[name] = len(keep_ids)
            elif (all(isinstance(v, int) for v in val) and max(val) < n_layers
                  and LAYER_IDS_RE.search(name)):
                filt_map[name] = len(keep_ids)
        except Exception:
            continue
    if slice_map:
        log(f"послойные массивы метаданных урезаются до {len(keep_ids)}: "
            f"{', '.join(sorted(slice_map)[:6])}{'...' if len(slice_map) > 6 else ''}")
    if filt_map:
        log(f"массивы id слоёв фильтруются по K: {', '.join(sorted(filt_map)[:6])}")
    writer = GGUFWriter(path, arch)
    failed = copy_metadata(reader, writer,
                           {k: v for k, v in overrides.items() if not k.startswith("_")},
                           slice_map, filt_map)
    if "tokenizer.ggml.tokens" in failed:
        die("не скопировано критическое поле метаданных tokenizer.ggml.tokens")
    for name in kept:
        add_raw(writer, name, tmap[name])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    dropped_mtp = [n for n in dropped if DROP_NONBLOCK_RE.search(n)]
    if dropped_mtp:
        warn(f"отброшены MTP/nextn-тензоры (не нужны черновику/обрезку): {len(dropped_mtp)}")
    log(f"записано: {path} ({fmt_size(os.path.getsize(path))}); "
        f"тензоров сохранено {len(kept)}, отброшено {len(dropped)}")
    return len(kept)


# ---------- поиск бинарников llama.cpp и флаги ----------

def find_tools() -> Dict[str, Optional[str]]:
    names = ["llama-cli", "llama-server", "llama-speculative"]
    if os.name == "nt":
        names = [n + ".exe" for n in names]
    out: Dict[str, Optional[str]] = {}
    for name in names:
        found: Optional[str] = None
        cands: List[Path] = []
        w = shutil.which(name)
        if w:
            cands.append(Path(w))
        if WINGET_DIR.is_dir():
            for pkg in sorted(WINGET_DIR.glob("ggml.llamacpp*")):
                cands.append(pkg / name)
                cands.append(pkg / "bin" / name)
                cands.append(pkg / "build" / "bin" / name)
        cands.append(SYSTEM_LLAMA / "build" / "bin" / "Release" / name)
        cands.append(SYSTEM_LLAMA / "build" / "bin" / name)
        for c in cands:
            try:
                if c.is_file():
                    found = str(c)
                    break
            except OSError:
                pass
        out[name.rsplit(".", 1)[0]] = found
    return out


def probe_flags(help_text: str) -> Dict[str, Optional[str]]:
    def pick(cands: List[str]) -> Optional[str]:
        for c in cands:
            if c in help_text:
                return c
        return None
    return {
        "max": pick(["--spec-draft-n-max", "--draft-max"]),
        "min": pick(["--spec-draft-n-min", "--draft-n-min", "--draft-min"]),
        "pmin": pick(["--spec-draft-p-min", "--draft-p-min"]),
        "type": pick(["--spec-type"]),
        "ngram_match": pick(["--spec-ngram-mod-n-match", "--spec-ngram-size-n"]),
        "ngram_min": pick(["--spec-ngram-mod-n-min", "--draft-n-min", "--draft-min"]),
        "ngram_max": pick(["--spec-ngram-mod-n-max", "--draft-max"]),
    }


def build_spec_cmd(tool: str, target: str, draft: str, flags: Dict[str, Optional[str]],
                   nmax: int, nmin: int, pmin: float, threads: Optional[int]) -> List[str]:
    cmd = [tool, "-m", target, "-md", draft]
    if flags.get("type"):
        cmd += ["--spec-type", "draft-simple"]
    if flags.get("max"):
        cmd += [flags["max"], str(nmax)]
    if flags.get("min"):
        cmd += [flags["min"], str(nmin)]
    if flags.get("pmin"):
        cmd += [flags["pmin"], f"{pmin}"]
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def build_ngram_cmd(tool: str, target: str, flags: Dict[str, Optional[str]],
                    match: int, nmin: int, nmax: int, threads: Optional[int]) -> List[str]:
    cmd = [tool, "-m", target]
    if flags.get("type"):
        cmd += ["--spec-type", "ngram-mod"]
    if flags.get("ngram_match"):
        cmd += [flags["ngram_match"], str(match)]
    if flags.get("ngram_min"):
        cmd += [flags["ngram_min"], str(nmin)]
    if flags.get("ngram_max"):
        cmd += [flags["ngram_max"], str(nmax)]
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def fmt_cmd(cmd: List[str]) -> str:
    return " ".join(f'"{c}"' if (" " in c or c.endswith((".gguf", ".exe"))) else c for c in cmd)


def run_capture(cmd: List[str], timeout: int) -> Tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "таймаут выполнения"
    except OSError as e:
        return 127, f"не удалось запустить: {e}"


def parse_tps(text: str) -> Optional[float]:
    m = re.findall(r"([\d.]+)\s+tokens per second", text)
    return float(m[-1]) if m else None


# ---------- режимы ----------

def mode_info(args) -> None:
    reader, tmap = load(args.model)
    info = model_info(reader, tmap)
    log(f"файл          : {args.model}")
    log(f"архитектура   : {info['arch']}")
    log(f"слоёв         : {info['n_layers']}  (вне слоёв тензоров: {info['n_nonblock']})")
    log(f"тензоров      : {info['n_tensors']}")
    bits = f", ~{info['dominant_bits']} бит/вес" if info["dominant_bits"] else ""
    log(f"домин. квант  : {info['dominant_type']}{bits}")
    if info["experts"]:
        log(f"MoE           : experts = {info['experts']}")
    else:
        log("MoE           : нет (dense)")
    log(f"размер файла  : {fmt_size(os.path.getsize(args.model))}")
    log(f"рекоменд. draft K    : {draft_layers_auto(info['n_layers'])} (авто)")
    log(f"рекоменд. truncate K : {trunc_layers_default(info['n_layers'])} (авто, ~x2)")
    log("реквантизация и safetensors при этом НЕ используются — только байтовая хирургия слоёв")


def resolve_layers(args, n_layers: int, kind: str) -> int:
    val = getattr(args, "layers", None)
    if val is None or val == "auto":
        k = draft_layers_auto(n_layers) if kind == "draft" else trunc_layers_default(n_layers)
    else:
        k = int(val)
    if k < 1 or k > n_layers:
        die(f"число слоёв K={k} вне диапазона 1..{n_layers}")
    return k


def mode_carve(args, kind: str) -> None:
    if os.path.abspath(args.output) == os.path.abspath(args.model):
        die("выходной файл совпадает с входным: скрипт никогда не перезаписывает исходную модель")
    reader, tmap = load(args.model)
    info = model_info(reader, tmap)
    n_layers = info["n_layers"]
    k = resolve_layers(args, n_layers, kind)
    if kind == "draft" and k >= n_layers:
        die(f"draft из {k} из {n_layers} слоёв совпадает с оригиналом — укажите --layers меньше {n_layers}")
    keep_ids = set(sorted(split_layers(tmap)[0])[:k])
    tag = f"draft K={k}" if kind == "draft" else f"trunc K={k}"
    log(f"модель: {info['n_layers']} слоёв, {info['arch']}, {info['dominant_type']}; режим {tag}")
    if kind == "truncate":
        warn(f"truncate K={k} из {n_layers}: tok/s вырастет примерно вдвое, "
            f"но модель станет реально более поверхностной — качество деградирует. "
            f"Lossless-путь — режим draft + speculative decoding.")
    if args.dry_run:
        kept, dropped = plan_carve(tmap, keep_ids)
        log(f"dry-run: сохранено бы {len(kept)} тензоров, отброшено {len(dropped)}; выход не записан")
        return
    overrides_extra: Dict[str, Tuple[object, GGUFValueType]] = {"_tag": tag}
    carve(reader, tmap, args.output, n_layers, keep_ids, overrides_extra)
    if kind == "draft":
        warn("черновик НЕ запускается автономно через -m: это поверхностный черновик. "
             "Запуск только через -md вместе с оригиналом; оригинальный файл не изменяется "
             "и остаётся полным по размеру и качеству.")
        tools = find_tools()
        tool = tools.get("llama-cli")
        lines: List[str] = []
        if tool:
            help_text = run_capture([tool, "--help"], 60)[1]
            flags = probe_flags(help_text)
            spec = build_spec_cmd(tool, os.path.abspath(args.model), os.path.abspath(args.output),
                                  flags, args.draft_n_max, max(1, args.draft_n_max // 4), 0.0, None)
            lines.append(fmt_cmd(spec + ["-p", "привет", "-n", "128"]))
            if flags.get("type"):
                ng = build_ngram_cmd(tool, os.path.abspath(args.model), flags,
                                     24, 16, 32, None)
                lines.append("# альтернатива без draft-файла (ngram-mod):")
                lines.append(fmt_cmd(ng + ["-p", "привет", "-n", "128"]))
        else:
            lines.append("# llama-cli не найден; шаблон запуска:")
            lines.append(f'llama-cli -m "{os.path.abspath(args.model)}" '
                         f'-md "{os.path.abspath(args.output)}" '
                         f'--spec-type draft-simple --spec-draft-n-max {args.draft_n_max} '
                         f'--spec-draft-n-min {max(1, args.draft_n_max // 4)} -p "привет" -n 128')
        log("запуск спекулятивного инференса (выход идентичен оригиналу):")
        for ln in lines:
            log("  " + ln)
        if args.cmd_file:
            Path(args.cmd_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
            log(f"команды записаны в {args.cmd_file}")
        log("замер коэффициента: python gguf_selfspec.py bench "
            f"{args.model} {args.output}")


def mode_bench(args) -> None:
    tools = find_tools()
    tool = tools.get("llama-cli")
    if not tool:
        die("llama-cli не найден (WinGet ggml.llamacpp или C:\\Windows\\System32\\llama.cpp); "
            "bench невозможен — запускайте вручную командой из вывода режима draft")
    if not os.path.isfile(args.target) or not os.path.isfile(args.draft):
        die("не найдены target или draft файл")
    help_text = run_capture([tool, "--help"], 60)[1]
    flags = probe_flags(help_text)
    base = [tool, "-m", args.target, "-p", args.prompt, "-n", str(args.n)]
    if args.threads:
        base += ["-t", str(args.threads)]
    log(f"baseline: {fmt_cmd(base)}")
    rc, out = run_capture(base, args.timeout)
    tps0 = parse_tps(out)
    if tps0 is None:
        die(f"baseline не дал tok/s (rc={rc}):\n{out[-1500:]}")
    spec = build_spec_cmd(tool, args.target, args.draft, flags,
                          args.draft_n_max, max(1, args.draft_n_max // 4), 0.0, args.threads)
    spec += ["-p", args.prompt, "-n", str(args.n)]
    log(f"spec    : {fmt_cmd(spec)}")
    rc, out2 = run_capture(spec, args.timeout)
    tps1 = parse_tps(out2)
    if tps1 is None:
        die(f"speculative-прогон не дал tok/s (rc={rc}):\n{out2[-1500:]}")
    ratio = tps1 / tps0
    log(f"baseline tok/s: {tps0:.2f}")
    log(f"spec     tok/s: {tps1:.2f}")
    log(f"коэффициент   : x{ratio:.2f}")
    if ratio >= 1.9:
        log("цель ~x2 достигнута")
    elif ratio >= 1.3:
        log("частичный прирост: попробуйте --draft-n-max 4/16 или ngram-mod команду из режима draft")
    else:
        log("прироста нет: на таком тексте черновик редко угадывает; "
            "попробуйте --spec-type ngram-mod или другой промпт (код/повторы)")


def mode_speedup(args) -> None:
    tools = find_tools()
    tool = tools.get("llama-cli")
    if not tool:
        die("llama-cli не найден; speedup невозможен")
    if not os.path.isfile(args.model):
        die(f"файл не найден: {args.model}")
    help_text = run_capture([tool, "--help"], 60)[1]
    flags = probe_flags(help_text)
    base = [tool, "-m", args.model, "-p", args.prompt, "-n", str(args.n)]
    if args.threads:
        base += ["-t", str(args.threads)]
    configs: List[Tuple[str, List[str]]] = [("baseline", base)]
    if flags.get("type"):
        ng = build_ngram_cmd(tool, args.model, flags, 24, 16, 32, args.threads)
        ng += ["-p", args.prompt, "-n", str(args.n)]
        configs.append(("ngram-mod", ng))
        if "-fa" in help_text or "--flash-attn" in help_text:
            configs.append(("ngram-mod + flash-attn", ng + ["-fa", "on"]))
    if args.draft and os.path.isfile(args.draft):
        for nmax in (8, 16):
            sp = build_spec_cmd(tool, args.model, args.draft, flags, nmax,
                                max(1, nmax // 4), 0.0, args.threads)
            sp += ["-p", args.prompt, "-n", str(args.n)]
            configs.append((f"draft n-max={nmax}", sp))
    elif args.draft:
        warn(f"draft-файл не найден: {args.draft} — пары пропущены")
    log("байты модели не изменяются: подбирается только рантайм-конфигурация "
        "(размер и качество модели остаются прежними)")
    results: List[Tuple[str, float, List[str]]] = []
    for name, cmd in configs:
        log(f"прогон '{name}': {fmt_cmd(cmd)}")
        rc, out = run_capture(cmd, args.timeout)
        tps = parse_tps(out)
        if tps is None:
            warn(f"'{name}' не дал tok/s (rc={rc}), пропущен")
            continue
        results.append((name, tps, cmd))
        log(f"  '{name}': {tps:.2f} tok/s")
    if not results:
        die("ни одна конфигурация не дала tok/s")
    best = max(results, key=lambda r: r[1])
    ratio = best[1] / results[0][1]
    log(f"лучшая конфигурация: '{best[0]}' — {best[1]:.2f} tok/s "
        f"(baseline {results[0][1]:.2f} tok/s, коэффициент x{ratio:.2f})")
    log("команда: " + fmt_cmd(best[2]))
    if args.out:
        Path(args.out).write_text(fmt_cmd(best[2]) + "\n", encoding="utf-8")
        log(f"команда сохранена в {args.out}")
    if ratio < 1.3:
        log("прироста нет: на таком промпте speculation не угадывает; "
            "повторите на коде/повторяющемся тексте или увеличьте -n")


class FakeTensor:
    def __init__(self, shape: Tuple[int, ...], data: np.ndarray, tensor_type):
        self.shape = shape
        self.data = data
        self.tensor_type = tensor_type


def build_synth_gguf(path: str, n_layers: int) -> None:
    Q = GGMLQuantizationType
    writer = GGUFWriter(path, "testarch")
    writer.add_key_value("testarch.block_count", n_layers, GGUFValueType.UINT32)
    writer.add_key_value("testarch.embedding_length", 128, GGUFValueType.UINT32)
    writer.add_key_value("tokenizer.ggml.tokens", ["а", "б", "в"],
                         GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING)
    writer.add_key_value("testarch.attention.layer_arr", list(range(n_layers)),
                         GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT32)
    writer.add_key_value("testarch.full_attention_layer_ids", [0, 2, 4],
                         GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT32)
    add_raw(writer, "token_embd.weight",
            FakeTensor((128, 64), np.arange(128 * 64, dtype=np.float32), Q.F32))
    add_raw(writer, "output_norm.weight",
            FakeTensor((64,), np.ones(64, dtype=np.float32), Q.F32))
    add_raw(writer, "mtp.weight", FakeTensor((64,), np.ones(64, np.float32), Q.F32))
    be, bb = quant_info(Q.Q4_0)
    for i in range(n_layers):
        add_raw(writer, f"blk.{i}.attn_norm.weight",
                FakeTensor((64,), np.ones(64, np.float32), Q.F32))
        add_raw(writer, f"blk.{i}.attn_q.weight",
                FakeTensor((64, 64), np.arange(64 * 64, dtype=np.float32) + i, Q.F32))
        add_raw(writer, f"blk.{i}.ffn_gate.weight",
                FakeTensor((128, 64), np.arange(128 * 64, dtype=np.float32) * (i + 1), Q.F32))
        up = np.full(64 * (64 // be * bb), 7, dtype=np.uint8)
        add_raw(writer, f"blk.{i}.ffn_up.weight", FakeTensor((64, 64), up, Q.Q4_0))
        add_raw(writer, f"blk.{i}.ffn_down.weight",
                FakeTensor((64, 128), np.arange(64 * 128, dtype=np.float32) + 2 * i, Q.F32))
        if i in (1, 4):
            exp = np.full(4 * 64 * (64 // be * bb), 9, dtype=np.uint8)
            add_raw(writer, f"blk.{i}.ffn_gate_exps.weight",
                    FakeTensor((64, 64, 4), exp, Q.Q4_0))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def mode_selftest(args) -> None:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            log(f"ok: {msg}")
        else:
            failures.append(msg)
            log(f"FAIL: {msg}")

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "synth.gguf")
        build_synth_gguf(src, 6)
        reader, tmap = load(src)
        info = model_info(reader, tmap)
        check(info["n_layers"] == 6, "info: слоёв 6")
        check(info["experts"] == 4, "info: MoE experts=4")
        check(info["dominant_type"] in ("F32", "Q4_0"), "info: доминирующий квант определён")

        orig_bytes = {n: np.ascontiguousarray(t.data).tobytes() for n, t in tmap.items()}

        out = os.path.join(td, "draft.gguf")
        keep_ids = set(range(3))
        carve(reader, tmap, out, 6, keep_ids, {"_tag": "selftest"})
        r2, t2 = load(out)
        i2 = model_info(r2, t2)
        check(i2["n_layers"] == 3, "draft: block_count=3")
        expected = {"token_embd.weight", "output_norm.weight"}
        expected |= {n for n in tmap if BLK_RE.match(n) and int(BLK_RE.match(n).group(1)) < 3}
        check(set(t2) == expected, "draft: сохранены ровно слои 0..2 + не-слои")
        check("mtp.weight" not in t2, "draft: mtp-тензор отброшен")
        check("blk.3.attn_q.weight" not in t2 and "blk.5.ffn_down.weight" not in t2,
              "draft: хвост слоёв отброшен")
        bad = [n for n in expected
               if np.ascontiguousarray(t2[n].data).tobytes() != orig_bytes[n]]
        check(not bad, f"draft: байтовая идентичность ({len(expected)} тензоров, bad={bad[:3]})")
        check(kv(r2, "tokenizer.ggml.tokens") == ["а", "б", "в"], "draft: токенизатор скопирован")
        check(kv(r2, "testarch.attention.layer_arr") == [0, 1, 2],
              "draft: послойный массив метаданных урезан до K")
        check(kv(r2, "testarch.full_attention_layer_ids") == [0, 2],
              "draft: массив id слоёв отфильтрован по K")

        out2 = os.path.join(td, "trunc.gguf")
        carve(reader, tmap, out2, 6, set(range(3)), {"_tag": "selftest-trunc"})
        r3, t3 = load(out2)
        check(model_info(r3, t3)["n_layers"] == 3, "truncate: block_count=3")
        check("blk.1.ffn_gate_exps.weight" in t3, "truncate: MoE-тензоры выживающих слоёв на месте")

        tools = find_tools()
        check(all(v is None or os.path.isfile(v) for v in tools.values()),
              "tools: пути к llama.cpp валидны")
        flags = probe_flags("--spec-draft-n-max N --spec-type t --draft-max M")
        check(flags["max"] == "--spec-draft-n-max" and flags["type"] == "--spec-type",
              "flags: probe выбирает новые --spec-* имена")
        flags_old = probe_flags("--draft-max M --draft-n-min m --draft-p-min p")
        check(flags_old["max"] == "--draft-max", "flags: probe находит старые имена")

    if failures:
        die(f"selftest провален: {len(failures)} проверок: {failures}")
    log("SELFTEST: PASS")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Self-Speculative Layer Surgery: ускорение tok/s любой GGUF без "
                    "реквантизации и safetensors",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Режимы:")[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("info", help="диагностика модели")
    p.add_argument("model")
    p.set_defaults(func=mode_info)

    p = sub.add_parser("draft", help="вырезать draft GGUF (lossless спекулятивный черновик)")
    p.add_argument("model")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--layers", default="auto",
                   help="число слоёв черновика: auto или целое (auto = L//6, 2..8)")
    p.add_argument("--draft-n-max", type=int, default=8,
                   help="длина черновика в токенах для команды запуска (default 8)")
    p.add_argument("--cmd-file", default=None, help="записать готовые команды в файл")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=mode_carve)

    p = sub.add_parser("truncate", help="вырезать быстрый автономный GGUF (~x2, ценой качества)")
    p.add_argument("model")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--layers", default="auto", help="auto = L//2 или целое")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=mode_carve)

    p = sub.add_parser("bench", help="замер tok/s baseline против speculative decoding")
    p.add_argument("target")
    p.add_argument("draft")
    p.add_argument("-n", type=int, default=128)
    p.add_argument("-p", "--prompt", default="Расскажи подробно, как устроен транзформер.")
    p.add_argument("-t", "--threads", type=int, default=None)
    p.add_argument("--draft-n-max", type=int, default=8)
    p.add_argument("--timeout", type=int, default=900)
    p.set_defaults(func=mode_bench)

    p = sub.add_parser("speedup", help="авто-подбор рантайм-конфига на НЕизменённом файле "
                                       "(те же размер и качество, только tok/s)")
    p.add_argument("model")
    p.add_argument("-n", type=int, default=128)
    p.add_argument("-p", "--prompt", default="Расскажи подробно, как устроен транзформер.")
    p.add_argument("-t", "--threads", type=int, default=None)
    p.add_argument("--draft", default=None, help="путь к draft.gguf для парных прогонов")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("-o", "--out", default=None, help="сохранить лучшую команду в файл")
    p.set_defaults(func=mode_speedup)

    p = sub.add_parser("selftest", help="самотест на синтетических GGUF")
    p.set_defaults(func=mode_selftest)

    args = ap.parse_args()
    if args.mode in ("draft", "truncate"):
        args.func(args, args.mode)
    else:
        args.func(args)


if __name__ == "__main__":
    main()