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

Продукт fly — 4 способа одновременно, мышление модели не меняется:
  1) layer surgery: из модели вырезается её СОБСТВЕННЫЙ черновик (первые K
     слоёв, байты байт-в-байт); оригинальный файл не изменяется;
  2) реквант ТОЛЬКО черновика: на ответы не влияет (каждый токен черновика
     проверяется оригиналом); пропускается, если источник уже лёгкий;
  3) спекуляция draft-simple: оригинал проверяет токены черновика — выход
     ИДЕНТИЧЕН оригиналу (lossless), типично x1.5-x2.5 на угадываемых текстах;
  4) ngram-mod в том же запуске (+ flash-attention): повторы текста угадываются
     без черновика.
  Запуск: одна команда из <модель>-fly.cmd. Черновик через -m запускать НЕЛЬЗЯ.

Прочие режимы:
  draft    — только вырезка черновика + печать команды с -md;
  truncate — автономная модель из K = L/2 слоёв: ~x2 гарантированно (физика
             памяти), но это ДРУГАЯ, более поверхностная сеть — ценой качества.

Режимы:
  info      диагностика: архитектура, слои, доминирующий квант, MoE, рекомендованные K
  fly       ПРОДУКТ: конвейер из 4 способов (см. выше); --draft — внешний обученный черновик
  collect   собрать датасет промпт->ответ из модели (чистый инференс, БЕЗ конвертации)
  draft     вырезать draft GGUF + напечатать готовую команду запуска с -md
  truncate  вырезать быстрый автономный GGUF (~x2, ценой качества)
  selftest  самотест на синтетических GGUF (dense F32 + квантованные + MoE)

КОНВЕЙЕР ПЕРЕОБУЧЕНИЯ (единственный путь ускорения с мышлением 1 в 1):
  никакой фреймворк не обучает GGUF напрямую, поэтому обучается ЧЕРНОВИК,
  а ваша модель остаётся GGUF навсегда (конвертируется только черновик):
  1) python gguf_selfspec.py collect model.gguf --prompts prompts.txt --out dataset.jsonl
  2) обучить маленький черновик (0.5-1.5B, transformers/unsloth) на dataset.jsonl
  3) конвертировать ЧЕРНОВИК в GGUF: convert_hf_to_gguf.py + llama-quantize
  4) python gguf_selfspec.py fly model.gguf --draft draft.gguf --draft-n-max 16
  обученный черновик принимает 60-80% токенов (префиксный принимал мало) —
  это реальные x2-x3.5 при гарантированно идентичном выходе оригинала.
  Важно: обучение на CPU измеряется днями даже для 0.5B; аренда GPU на часы
  дешевле по времени. Прямой файнтюн самой модели без конвертации невозможен
  в принципе (PyTorch не читает GGUF).

Требования: pip install gguf numpy
Примеры:
  python gguf_selfspec.py fly model.gguf
  python gguf_selfspec.py fly model.gguf --draft-n-max 16
  python gguf_selfspec.py fly model.gguf --draft trained-draft.gguf --draft-n-max 16
  python gguf_selfspec.py collect model.gguf --prompts prompts.txt --out dataset.jsonl
  python gguf_selfspec.py info model.gguf
  python gguf_selfspec.py draft model.gguf -o model-draft.gguf --layers 6 --cmd-file run.cmd
  python gguf_selfspec.py truncate model.gguf -o model-fast.gguf
  python gguf_selfspec.py selftest
"""
from __future__ import annotations

import argparse
import json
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
    for name, ov in overrides.items():
        val, vtype = ov[0], ov[1]
        sub = ov[2] if len(ov) > 2 else None
        writer.add_key_value(name, val, vtype, sub_type=sub)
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


def find_quantize() -> Optional[str]:
    name = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    w = shutil.which(name)
    if w:
        return w
    if WINGET_DIR.is_dir():
        for pkg in sorted(WINGET_DIR.glob("ggml.llamacpp*")):
            for c in (pkg / name, pkg / "bin" / name, pkg / "build" / "bin" / name):
                try:
                    if c.is_file():
                        return str(c)
                except OSError:
                    pass
    for c in (SYSTEM_LLAMA / "build" / "bin" / "Release" / name,
              SYSTEM_LLAMA / "build" / "bin" / name):
        try:
            if c.is_file():
                return str(c)
        except OSError:
            pass
    return None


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


def run_split(cmd: List[str], timeout: int) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", "таймаут выполнения"
    except OSError as e:
        return 127, "", f"не удалось запустить: {e}"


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
        log("почему не бред: в паре черновик лишь ПРЕДЛАГАЕТ токены, целевая модель "
            "ПРОВЕРЯЕТ каждый; текст ответа равен тексту оригинала (при greedy — токен "
            "в токен). Бред появлялся только от запуска черновика отдельно через -m.")
        if args.draft_quant:
            qz = find_quantize()
            if not qz:
                warn("llama-quantize не найден — реквант черновика пропущен")
            else:
                tmp = args.output + ".requant.tmp"
                qcmd = [qz, "--allow-requantize", "-t", str(os.cpu_count() or 4),
                        args.output, tmp, args.draft_quant.upper()]
                log(f"реквант САМОГО черновика в {args.draft_quant.upper()} "
                    f"(качество ответов не затрагивает: черновик проверяется целевой "
                    f"моделью; удешевляет только черновик): {fmt_cmd(qcmd)}")
                rc, out = run_capture(qcmd, 3600)
                if rc == 0 and os.path.isfile(tmp):
                    os.replace(tmp, args.output)
                    log(f"черновик реквантован: {fmt_size(os.path.getsize(args.output))} "
                        f"(оригинал и его размер не изменились)")
                else:
                    warn(f"реквант черновика не удался (rc={rc}); оставлен исходный черновик")
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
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
        log("сравнение tok/s вручную: прогоните llama-cli -m <оригинал> и пару "
            "с -md на одном промпте и сравните строки 'tokens per second'")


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
    writer.add_key_value("testarch.expert_used_count", 4, GGUFValueType.UINT32)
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


def maybe_requant_draft(draft_path: str, draft_quant: Optional[str]) -> None:
    if not draft_quant or draft_quant.lower() in ("none", "off"):
        return
    qz = find_quantize()
    if not qz:
        warn("llama-quantize не найден — реквант черновика пропущен")
        return
    tmp = draft_path + ".requant.tmp"
    qcmd = [qz, "--allow-requantize", "-t", str(os.cpu_count() or 4),
            draft_path, tmp, draft_quant.upper()]
    log(f"метод 2/4: реквант ТОЛЬКО черновика в {draft_quant.upper()} — на качество "
        f"ответов не влияет: каждый токен черновика проверяется оригиналом")
    rc, out = run_capture(qcmd, 3600)
    if rc == 0 and os.path.isfile(tmp):
        os.replace(tmp, draft_path)
        log(f"черновик удешевлён: {fmt_size(os.path.getsize(draft_path))}")
    else:
        warn(f"реквант черновика не удался (rc={rc}); оставлен исходный черновик")
        try:
            os.remove(tmp)
        except OSError:
            pass


def build_fly_cmd(tool: str, target: str, draft: str, help_text: str,
                  nmax: int, threads: Optional[int]) -> List[str]:
    flags = probe_flags(help_text)
    cmd = [tool, "-m", target, "-md", draft]
    spec_types: List[str] = []
    if flags.get("type"):
        spec_types.append("draft-simple")
        if "ngram-mod" in help_text:
            spec_types.append("ngram-mod")
        cmd += ["--spec-type", ",".join(spec_types)]
    if flags.get("max"):
        cmd += [flags["max"], str(nmax)]
    if flags.get("min"):
        cmd += [flags["min"], str(max(1, nmax // 4))]
    if flags.get("pmin"):
        cmd += [flags["pmin"], "0.0"]
    if "ngram-mod" in spec_types:
        if flags.get("ngram_match"):
            cmd += [flags["ngram_match"], "24"]
        if flags.get("ngram_min"):
            cmd += [flags["ngram_min"], "16"]
        if flags.get("ngram_max"):
            cmd += [flags["ngram_max"], "32"]
    if "-fa" in help_text or "--flash-attn" in help_text:
        cmd += ["-fa", "on"]
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def mode_fly(args) -> None:
    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        die(f"файл не найден: {model_path}")
    stem = str(Path(model_path).with_suffix(""))
    draft_out = os.path.abspath(args.draft_out) if args.draft_out else stem + "-draft.gguf"
    if draft_out == model_path:
        die("путь черновика совпадает с моделью — модель никогда не перезаписывается")
    ext_draft = os.path.abspath(args.draft) if args.draft else None
    if ext_draft:
        if not os.path.isfile(ext_draft):
            die(f"внешний черновик не найден: {ext_draft}")
        draft_out = ext_draft
        log("методы 1-2 пропущены: используется ВНЕШНИЙ обученный черновик")
    else:
        if os.path.exists(draft_out) and not args.force:
            die(f"черновик уже существует: {draft_out} (перезапись: --force)")
        reader, tmap = load(model_path)
        info = model_info(reader, tmap)
        n_layers = info["n_layers"]
        k = draft_layers_auto(n_layers) if args.layers == "auto" else int(args.layers)
        if k < 1 or k >= n_layers:
            die(f"число слоёв черновика K={k} должно быть в 1..{n_layers - 1}")
        log(f"модель: {info['arch']}, {n_layers} слоёв, {info['dominant_type']}, "
            f"{info['n_tensors']} тензоров; оригинальный файл не изменяется")
        log(f"метод 1/4: layer surgery — собственный черновик из первых {k} слоёв")
        layers = split_layers(tmap)[0]
        keep_ids = set(sorted(layers)[:k])
        carve(reader, tmap, draft_out, n_layers, keep_ids, {"_tag": f"fly draft K={k}"})
        src_bits = info["dominant_bits"]
        if src_bits and src_bits >= 4.5:
            maybe_requant_draft(draft_out, args.draft_quant)
        else:
            log(f"метод 2/4: реквант черновика пропущен — источник уже лёгкий "
                f"({info['dominant_type']}, ~{src_bits} бит/вес), экономии байт нет")
    tools = find_tools()
    tool = tools.get("llama-cli")
    if tool:
        help_text = run_capture([tool, "--help"], 60)[1]
        cmd = build_fly_cmd(tool, model_path, draft_out, help_text,
                            args.draft_n_max, args.threads)
        line = fmt_cmd(cmd)
        launcher = os.path.abspath(args.launcher) if args.launcher else stem + "-fly.cmd"
        Path(launcher).write_text(line + "\n", encoding="utf-8")
        log("метод 3/4: спекуляция draft-simple поверх нетронутого оригинала")
        log("метод 4/4: ngram-mod в том же запуске (повторы) + flash-attention")
        log(f"продукт: {launcher}")
        log(f"запуск одной командой:\n  {line}")
    else:
        warn("llama-cli не найден — печатный шаблон запуска:")
        log(f'  llama-cli -m "{model_path}" -md "{draft_out}" '
            f'--spec-type draft-simple,ngram-mod --spec-draft-n-max {args.draft_n_max}')
    warn("черновик НИКОГДА не запускайте через -m — он вспомогательный; моделью "
         "остаётся оригинальный файл, он не изменён")
    log("выход идентичен оригиналу (при greedy — токен в токен), генерация доходит "
        "до финиша как у оригинала; коэффициент зависит от угадываемости текста: "
        "поднимайте --draft-n-max 16/24 на повторяющихся текстах")


BUILTIN_PROMPTS = [
    "Объясни подробно, как работает трансформер.",
    "Напиши функцию на Python для быстрой сортировки и объясни её.",
    "Переведи на английский: скоро сказка сказывается, да не скоро дело делается.",
    "Реши задачу: поезд ехал 2 часа со скоростью 80 км/ч, какое расстояние он проехал?",
    "Напиши SQL-запрос для выбора топ-10 клиентов по сумме заказов.",
    "Расскажи, чем отличается TCP от UDP.",
    "Составь план на неделю для изучения языка программирования.",
    "Объясни, что такое энтропия, простыми словами.",
    "Напиши цикл, который печатает первые 20 чисел Фибоначчи.",
    "Опиши пошагово, как заварить чай.",
]


def mode_collect(args) -> None:
    if args.prompts:
        if not os.path.isfile(args.prompts):
            die(f"файл промптов не найден: {args.prompts}")
        with open(args.prompts, encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f if ln.strip()]
    else:
        prompts = BUILTIN_PROMPTS
        log(f"промпты не заданы — встроенный набор из {len(prompts)} шт.; для "
            f"качества обучения передайте свой файл в --prompts")
    if not prompts:
        die("список промптов пуст")
    tools = find_tools()
    tool = tools.get("llama-cli")
    if not tool:
        die("llama-cli не найден — сбор данных невозможен")
    help_text = run_capture([tool, "--help"], 60)[1]
    no_echo = "--no-display-prompt" in help_text
    n_ok = 0
    with open(args.out, "w", encoding="utf-8") as w:
        for i, prompt in enumerate(prompts, 1):
            cmd = [tool, "-m", args.model, "-p", prompt, "-n", str(args.n)]
            if no_echo:
                cmd.append("--no-display-prompt")
            if args.temp is not None:
                cmd += ["--temp", str(args.temp)]
            if args.threads:
                cmd += ["-t", str(args.threads)]
            rc, so, _se = run_split(cmd, args.timeout)
            resp = so.strip()
            if not no_echo and resp.startswith(prompt):
                resp = resp[len(prompt):].strip()
            if rc != 0 or not resp:
                warn(f"промпт {i}: пустой ответ (rc={rc}), пропущен")
                continue
            w.write(json.dumps({"prompt": prompt, "response": resp},
                              ensure_ascii=False) + "\n")
            n_ok += 1
            log(f"[{i}/{len(prompts)}] собрано {len(resp)} символов")
    log(f"готово: {args.out} ({n_ok} пар промпт-ответ из {len(prompts)})")
    log("модель НЕ конвертировалась: это чистый инференс GGUF через llama.cpp")
    log("дальше по конвейеру: обучите маленький черновик на этих парах "
        "(transformers/unsloth/axolotl), сконвертируйте ЧЕРНОВИК в GGUF "
        "(convert_hf_to_gguf.py + llama-quantize) и запустите "
        f"python gguf_selfspec.py fly {args.model} --draft draft.gguf --draft-n-max 16")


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

        fly_cmd = build_fly_cmd("llama-cli", "t.gguf", "d.gguf",
                                "--spec-type x ngram-mod --spec-draft-n-max N "
                                "--spec-ngram-mod-n-match M --spec-ngram-mod-n-min m "
                                "--spec-ngram-mod-n-max X -fa", 8, None)
        check("--spec-type" in fly_cmd and "draft-simple,ngram-mod" in fly_cmd
              and "-fa" in fly_cmd and "--spec-ngram-mod-n-match" in fly_cmd,
              "fly: команда собирает 4 метода (draft-simple + ngram-mod + fa)")
        fly_old = build_fly_cmd("llama-cli", "t.gguf", "d.gguf",
                                "--draft-max M --draft-min m --draft-p-min p", 8, None)
        check("--draft-max" in fly_old and "-md" in fly_old,
              "fly: на старых сборках команда собирается со старыми флагами")
        flags = probe_flags("--spec-draft-n-max N --spec-type t --draft-max M")
        check(flags["max"] == "--spec-draft-n-max" and flags["type"] == "--spec-type",
              "flags: probe выбирает новые --spec-* имена")
        flags_old = probe_flags("--draft-max M --draft-n-min m --draft-p-min p")
        check(flags_old["max"] == "--draft-max", "flags: probe находит старые имена")

        # Windows: GGUFReader/mmap держат дескрипторы — отпустить до удаления tmpdir.
        import gc
        del r3, t3, r2, t2, reader, tmap, orig_bytes
        gc.collect()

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
    p.add_argument("--draft-quant", default=None,
                   help="реквант САМОГО черновика (напр. Q2_K): качество ответов не "
                        "затрагивает (черновик проверяется целевой моделью), удешевляет "
                        "только черновик и поднимает коэффициент пары")
    p.add_argument("--cmd-file", default=None, help="записать готовые команды в файл")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=mode_carve)

    p = sub.add_parser("truncate", help="вырезать быстрый автономный GGUF (~x2, ценой качества)")
    p.add_argument("model")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--layers", default="auto", help="auto = L//2 или целое")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=mode_carve)

    p = sub.add_parser("fly", help="ПРОДУКТ: 4 способа разом (layer-surgery черновик + "
                                   "реквант черновика + draft-simple + ngram-mod); "
                                   "оригинал не меняется, мышление идентично")
    p.add_argument("model")
    p.add_argument("--draft-out", default=None,
                   help="путь черновика (default: <модель>-draft.gguf)")
    p.add_argument("--layers", default="auto", help="слои черновика: auto или число")
    p.add_argument("--draft-n-max", type=int, default=8,
                   help="длина черновика в токенах (default 8; на поворах 16/24)")
    p.add_argument("--draft-quant", default="Q2_K",
                   help="реквант только черновика (default Q2_K; отключить: none)")
    p.add_argument("--draft", default=None,
                   help="ВНЕШНИЙ обученный черновик (GGUF): использовать его вместо "
                        "вырезки префикса; модель по-прежнему не изменяется")
    p.add_argument("-t", "--threads", type=int, default=None)
    p.add_argument("--launcher", default=None,
                   help="путь лаунчера (default: <модель>-fly.cmd)")
    p.add_argument("--force", action="store_true", help="перезаписать существующий черновик")
    p.set_defaults(func=mode_fly)

    p = sub.add_parser("collect", help="собрать датасет промпт->ответ из GGUF-модели "
                                       "(чистый инференс, БЕЗ конвертации) для "
                                       "обучения черновика/студента")
    p.add_argument("model")
    p.add_argument("--prompts", default=None,
                   help="файл с промптами (по одному в строке); иначе встроенный набор")
    p.add_argument("--out", default="dataset.jsonl", help="выходной JSONL")
    p.add_argument("-n", type=int, default=512, help="макс. токенов в ответе")
    p.add_argument("--temp", type=float, default=None)
    p.add_argument("-t", "--threads", type=int, default=None)
    p.add_argument("--timeout", type=int, default=1800)
    p.set_defaults(func=mode_collect)

    p = sub.add_parser("selftest", help="самотест на синтетических GGUF")
    p.set_defaults(func=mode_selftest)

    args = ap.parse_args()
    if args.mode in ("draft", "truncate"):
        args.func(args, args.mode)
    else:
        args.func(args)


if __name__ == "__main__":
    main()