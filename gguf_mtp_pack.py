#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_mtp_pack.py — MTP-Fly-Pack: активация ВСТРОЕННОГО MTP-черновика модели
чистой байтовой хирургией GGUF — без реквантизации, без деквантования, без
safetensors и без обучения.

ИДЕЯ. Многие современные модели (qwen4exp/Qwen4, DeepSeek, GLM, Qwen3-Next...)
уже содержат внутри файла MTP/NextN-блок — обученный вместе с моделью
однослойный черновик. llama.cpp умеет использовать его для speculative decoding
(`--spec-type draft-mtp`): черновик берётся ИЗ ГЛАВНОГО файла, -md не нужен,
каждый токен черновика проверяется полным оригиналом, выход бит-в-бит
идентичен (lossless), типично x1.5-x3 tok/s. Файл при этом может быть ЛЮБОЙ
квантизации — веса MTP-блока копируются байт-в-байт как есть.

ЧТО МЕШАЕТ. llama.cpp включает MTP-блок только при наличии метаданных
  {arch}.nextn_predict_layers = K   (число ХВОСТОВЫХ блоков, являющихся MTP)
  {arch}.block_count = транк + K    (block_count ВКЛЮЧАЕТ MTP-блоки)
Тензоры MTP-блока называются blk.N.* + blk.N.nextn.* (N >= числа слоёв транка).
Если файл был собран/перепакован без ключа nextn_predict_layers (свои
конвейеры, старые конвертеры, редакторы метаданных) или block_count не покрывает
MTP-блок — llama.cpp черновик не видит: в лучшем случае блок мёртвым грузом,
в худшем — загружается как лишний обычный слой. ЭТА УПАКОВКА ЧИНИТ МЕТАДАННЫЕ,
НЕ ТРОГАЯ НИ ОДНОГО БАЙТА ВЕСОВ.

РЕЖИМЫ:
  info    <model.gguf>                        диагностика MTP-состояния файла
  pack    <model.gguf> -o <out.gguf> [--donor <donor.gguf>] [--force]
          активация: выставить nextn_predict_layers / добить block_count;
          --donor — вживить MTP-блок(и) из исходного GGUF той же модели, если
          в квантизованном файле их нет вовсе (байт-в-байт из донора);
          после записи печатает готовую команду llama-server
  selftest                                  самотест на синтетических GGUF

ПОЧЕМУ ЭТО ДЁШЕВО И БЕЗОПАСНО:
  - содержимое весов никогда не интерпретируется (какая квантизация была —
    такая и осталась), поэтому операция валидна для любой архитектуры,
    разрядности и GGUF v2/v3 и не может «сломать» модель;
  - без --spec-type draft-mtp файл ведёт себя ровно как исходный: MTP-тензоры
    пропускаются лоадером (TENSOR_SKIP);
  - с --spec-type draft-mtp выход идентичен запуску без спекуляции
    (в llama.cpp есть тест test_mtp_draft_matches_target);
  - ngram-mod подключается в той же команде: --spec-type draft-mtp,ngram-mod.

ФИЗИКА СКОРОСТИ: tok/s на memory-bound CPU = пропускная способность памяти /
байт-работа на токен; file-encoded ручек скорости в llama.cpp нет. Реквант
всего файла даёт лишь x1.15-x1.34. Единственный lossless-множитель ~x2 —
speculative decoding; MTP-черновик уже оплачен размером файла и обучен вместе
с моделью (acceptance выше, чем у self-draft из префикса слоёв), поэтому
активация — самый дешёвый ток/s на байт файла.

Требования: pip install gguf numpy
Примеры:
  python gguf_mtp_pack.py info model.gguf
  python gguf_mtp_pack.py pack model.gguf -o model-mtp.gguf
  python gguf_mtp_pack.py pack model.gguf -o model-mtp.gguf --donor original.gguf
  python gguf_mtp_pack.py selftest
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
from typing import Dict, List, Optional, Set, Tuple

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
NEXTN_SUFFIX_RE = re.compile(r"^(?:nextn|mtp)\.")
NEXTN_ORPHAN_RE = re.compile(r"^(?:nextn|mtp)\.")

# команды для MoE: llama.cpp docs — «MoEs require long drafts»; для dense —
# короче (проверено на этом стеке: match 16-24, 16/32 для dense)
NGRAM_MOE = (24, 48, 64)
NGRAM_DENSE = (24, 16, 32)

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
    13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
    18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ2_S",
    28: "IQ4_XS", 29: "I8", 30: "I16", 31: "I32", 32: "I64", 33: "F64",
    34: "IQ1_M", 35: "BF16",
}


def log(msg: str) -> None:
    print(f"[mtpack] {msg}")


def warn(msg: str) -> None:
    print(f"[mtpack] ПРЕДУПРЕЖДЕНИЕ: {msg}")


def die(msg: str, code: int = 1) -> None:
    print(f"[mtpack] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(code)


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


def get_arch(reader: GGUFReader) -> str:
    arch = kv(reader, "general.architecture")
    if not arch:
        die("в метаданных нет general.architecture")
    return str(arch)


def get_block_count(reader: GGUFReader, arch: str) -> Optional[int]:
    val = kv(reader, f"{arch}.block_count")
    try:
        return int(val) if val is not None else None
    except Exception:
        return None


def split_blocks(tmap: Dict[str, object]):
    blocks: Dict[int, Dict[str, str]] = {}
    other: Dict[str, object] = {}
    for name, t in tmap.items():
        m = BLK_RE.match(name)
        if m:
            blocks.setdefault(int(m.group(1)), {})[m.group(2)] = name
        else:
            other[name] = t
    return blocks, other


def mtp_block_ids(blocks: Dict[int, Dict[str, str]]) -> Set[int]:
    return {i for i, suffixes in blocks.items()
            if any(NEXTN_SUFFIX_RE.match(s) for s in suffixes)}


def mtp_orphans(other: Dict[str, object]) -> List[str]:
    return [n for n in other if NEXTN_ORPHAN_RE.match(n)]


VERDICT_ALREADY = "ALREADY_ENABLED"
VERDICT_MISSING_KEY = "MISSING_KEY"
VERDICT_NEEDS_EXTEND = "NEEDS_EXTEND"
VERDICT_NO_TENSORS = "ENABLED_NO_TENSORS"
VERDICT_NO_MTP = "NO_MTP"
VERDICT_MTP_ONLY = "MTP_ONLY"


class MtpState:
    def __init__(self, reader: GGUFReader, tmap: Dict[str, object]):
        self.reader = reader
        self.tmap = tmap
        self.arch = get_arch(reader)
        self.bc = get_block_count(reader, self.arch)
        self.blocks, self.other = split_blocks(tmap)
        self.mtp_ids = mtp_block_ids(self.blocks)
        self.orphans = mtp_orphans(self.other)
        self.nextn_key = f"{self.arch}.nextn_predict_layers"
        raw = kv(reader, self.nextn_key)
        try:
            self.nextn_val = int(raw) if raw is not None else None
        except Exception:
            self.nextn_val = None
        self.verdict = self._classify()

    def _classify(self) -> str:
        if not self.mtp_ids and not self.orphans:
            return VERDICT_NO_MTP
        trunk_ids = set(self.blocks) - self.mtp_ids
        if trunk_ids == set() and self.mtp_ids:
            return VERDICT_MTP_ONLY
        if self.nextn_val:
            expected = set(range((self.bc or 0) - self.nextn_val, self.bc or 0))
            if self.mtp_ids == expected and self.bc:
                return VERDICT_ALREADY
            return VERDICT_NO_TENSORS
        if not self.mtp_ids:
            return VERDICT_NO_MTP
        if self.bc is not None and min(self.mtp_ids) >= self.bc:
            return VERDICT_NEEDS_EXTEND
        return VERDICT_MISSING_KEY

    def summary_lines(self) -> List[str]:
        lines = [f"архитектура: {self.arch}",
                 f"block_count: {self.bc if self.bc is not None else 'нет ключа'}"]
        if self.nextn_val is not None:
            lines.append(f"{self.nextn_key}: {self.nextn_val}")
        else:
            lines.append(f"{self.nextn_key}: отсутствует")
        lines.append(f"MTP-блоки (blk.N.nextn.*): {sorted(self.mtp_ids) if self.mtp_ids else 'нет'}")
        if self.orphans:
            lines.append(f"внеслоевые nextn/mtp-тензоры: {len(self.orphans)}")
        experts = None
        for name, t in self.tmap.items():
            if name.endswith("_exps") or "_exps." in name:
                sh = tuple(int(x) for x in t.shape)
                if len(sh) >= 2:
                    experts = max(experts or 0, sh[-1])
        lines.append("MoE: да (экспертов {} в слое)".format(experts) if experts else "MoE: нет")
        verdict_text = {
            VERDICT_ALREADY: "УЖЕ АКТИВИРОВАН — файл готов к --spec-type draft-mtp",
            VERDICT_MISSING_KEY: "АКТИВИРУЕМ: MTP-тензоры в файле, но нет ключа nextn_predict_layers",
            VERDICT_NEEDS_EXTEND: "АКТИВИРУЕМ: MTP-тензоры за пределами block_count — нужно расширить block_count",
            VERDICT_NO_TENSORS: "БИТЫЕ МЕТАДАННЫЕ: ключ nextn_predict_layers есть, тензоров MTP-блоков нет",
            VERDICT_NO_MTP: "В ФАЙЛЕ НЕТ MTP-БЛОКА — активировать нечего (см. pack --donor)",
            VERDICT_MTP_ONLY: "ФАЙЛ СОДЕРЖИТ ТОЛЬКО MTP-БЕЗ ТРАНКА — это черновик, не цель",
        }[self.verdict]
        lines.append(f"вердикт: {verdict_text}")
        return lines


def check_contiguous(state: MtpState, first: int, last_excl: int) -> None:
    want = set(range(first, last_excl))
    if not state.mtp_ids:
        die("MTP-блоки не найдены")
    if not state.mtp_ids.issubset(want) or not want.issubset(state.mtp_ids | (set(state.blocks) - state.mtp_ids)):
        missing = sorted(want - state.mtp_ids)
        if missing:
            die(f"ожидались MTP-тензоры в блоках {missing}, но их там нет — "
                f"топология файла не соответствует хвостовым MTP-блокам")
    gaps = sorted(i for i in want if i not in state.mtp_ids)
    if gaps:
        die(f"дыры в MTP-диапазоне [{first}, {last_excl}): блоки {gaps} без nextn-тензоров")


def target_nextn(state: MtpState) -> Tuple[int, int]:
    """возвращает (n_nextn, new_block_count) для pack без донора"""
    first = min(state.mtp_ids)
    last = max(state.mtp_ids)
    if last - first + 1 != len(state.mtp_ids):
        die(f"MTP-блоки {sorted(state.mtp_ids)} не образуют непрерывного диапазона")
    if state.bc is not None and last < state.bc:
        check_contiguous(state, first, state.bc)
        return state.bc - first, state.bc
    if state.bc is not None and first >= state.bc:
        check_contiguous(state, first, last + 1)
        return last + 1 - first, last + 1
    die("в метаданных нет block_count и не удалось определить топологию слоёв")


# ---------- байт-точная запись ----------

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
                  grow_map: Optional[Dict[str, int]] = None) -> List[str]:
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
                if grow_map and name in grow_map and isinstance(val, list):
                    new_len = grow_map[name]
                    if len(val) < new_len and val:
                        val = val + [val[-1]] * (new_len - len(val))
                    elif len(val) > new_len:
                        val = val[:new_len]
                writer.add_key_value(name, val, f.types[0], sub_type=f.types[1])
            else:
                writer.add_key_value(name, val, f.types[0])
        except Exception:
            failed.append(name)
    for name, (val, vtype) in overrides.items():
        writer.add_key_value(name, val, vtype)
    return failed


def tensor_sig(t) -> Tuple:
    return (tuple(int(x) for x in t.shape), int(t.tensor_type), int(t.data.nbytes))


def verify_output(path: str, expect_tensors: Dict[str, Tuple],
                  expect_kv: Dict[str, Optional[int]]) -> None:
    reader, tmap = load(path)
    missing = set(expect_tensors) - set(tmap)
    extra = set(tmap) - set(expect_tensors)
    if missing or extra:
        die(f"проверка вывода не прошла: не хватает {sorted(missing)[:4]}, лишние {sorted(extra)[:4]}")
    for name, sig in expect_tensors.items():
        got = tensor_sig(tmap[name])
        if got != sig:
            die(f"проверка вывода не прошла: {name} изменился: {got} != {sig}")
    for key, val in expect_kv.items():
        got = kv(reader, key)
        if val is not None and (got is None or int(got) != int(val)):
            die(f"проверка вывода не прошла: {key} = {got}, ожидалось {val}")


# ---------- вживление донора ----------

def donor_dims(reader: GGUFReader, tmap: Dict[str, object], label: str) -> Tuple[Optional[int], Optional[int]]:
    n_embd = n_vocab = None
    te = tmap.get("token_embd.weight")
    if te is not None:
        sh = tuple(int(x) for x in te.shape)
        if len(sh) >= 2:
            n_embd, n_vocab = sh[0], sh[1]
    if n_embd is None:
        val = kv(reader, "general.embedding_length") or kv(reader, "*.embedding_length")
        try:
            n_embd = int(val) if val else None
        except Exception:
            pass
    if n_embd is None:
        warn(f"{label}: не удалось определить n_embd")
    return n_embd, n_vocab


def donor_graft_tensors(tmap_donor: Dict[str, object], trunk_end: int) -> List[str]:
    out = []
    for name in tmap_donor:
        m = BLK_RE.match(name)
        if m and int(m.group(1)) >= trunk_end:
            out.append(name)
        elif NEXTN_ORPHAN_RE.match(name):
            out.append(name)
    return sorted(out)


# ---------- pack ----------

def pack(model_path: str, out_path: str, donor_path: Optional[str],
         force: bool, cmd_file: Optional[str], threads: Optional[int]) -> None:
    reader, tmap = load(model_path)
    state = MtpState(reader, tmap)
    for line in state.summary_lines():
        log(line)
    arch = state.arch
    overrides: Dict[str, Tuple[object, GGUFValueType]] = {}
    grafted: List[str] = []
    donor_tmap: Dict[str, object] = {}

    if state.verdict == VERDICT_ALREADY and not force:
        log("файл уже активирован, запись не требуется (--force — перезаписать)")
        return
    if state.verdict == VERDICT_MTP_ONLY:
        die("файл содержит только MTP-блок без транка — это черновик, упаковывать нечего")
    if state.verdict == VERDICT_NO_TENSORS and not donor_path:
        die(f"ключ {state.nextn_key} указывает на MTP-блоки, которых в файле нет; "
            f"передайте исходный GGUF той же модели через --donor")
    if state.verdict == VERDICT_NO_MTP and not donor_path:
        die("в файле нет MTP-тензоров; если есть исходный (неквантизованный) GGUF "
            "той же модели с MTP-блоком — передайте его через --donor")

    if donor_path:
        r_d, tmap_donor = load(donor_path)
        s_donor = MtpState(r_d, tmap_donor)
        if s_donor.verdict == VERDICT_NO_MTP:
            die(f"в доноре {donor_path} нет MTP-тензоров")
        if s_donor.verdict == VERDICT_MTP_ONLY:
            die(f"донор {donor_path} содержит только MTP-блок без транка — "
                f"нужен полный файл")
        if s_donor.arch != arch:
            die(f"архитектура донора {s_donor.arch} не совпадает с {arch}")
        base_n_embd, base_n_vocab = donor_dims(reader, tmap, "база")
        don_n_embd, don_n_vocab = donor_dims(r_d, tmap_donor, "донор")
        if base_n_embd and don_n_embd and base_n_embd != don_n_embd:
            die(f"ширина донора {don_n_embd} != ширине базы {base_n_embd} — это другая модель")
        if base_n_vocab and don_n_vocab and base_n_vocab != don_n_vocab:
            die(f"словарь донора {don_n_vocab} != словарю базы {base_n_vocab} — это другая модель")
        d_first = min(s_donor.mtp_ids)
        d_trunk_end = d_first
        grafted = donor_graft_tensors(tmap_donor, d_trunk_end)
        if not grafted:
            die("в доноре не нашлось тензоров для вживления")
        collide = [n for n in grafted if n in tmap]
        if collide:
            warn(f"пропущены тензоры, уже есть в базе: {len(collide)} (первые: {collide[:3]})")
            grafted = [n for n in grafted if n not in tmap]
        n_nextn = len(s_donor.mtp_ids)
        new_bc = (state.bc if state.bc is not None else len(set(state.blocks))) + n_nextn
        log(f"донор: вживляется {len(grafted)} тензоров MTP-блоков {sorted(s_donor.mtp_ids)} "
            f"({fmt_size(sum(int(tmap_donor[n].data.nbytes) for n in grafted))})")
    else:
        n_nextn, new_bc = target_nextn(state)
        empty = [i for i in range(new_bc - n_nextn, new_bc) if i not in state.mtp_ids]
        if empty:
            die(f"блоки {empty} попадают в MTP-диапазон, но не содержат nextn-тензоров")

    old_bc = state.bc
    if old_bc is not None and new_bc != old_bc:
        overrides[f"{arch}.block_count"] = (new_bc, GGUFValueType.UINT32)
    overrides[state.nextn_key] = (n_nextn, GGUFValueType.UINT32)

    grow_map: Dict[str, int] = {}
    if old_bc is not None and new_bc != old_bc:
        for name, f in reader.fields.items():
            if name.startswith("GGUF.") or f.types[0] != GGUFValueType.ARRAY:
                continue
            try:
                val = f.contents()
                if isinstance(val, list) and len(val) == old_bc:
                    grow_map[name] = new_bc
            except Exception:
                continue
    if grow_map:
        log(f"послойные массивы метаданных удлиняются до {new_bc}: "
            f"{', '.join(sorted(grow_map)[:6])}{'...' if len(grow_map) > 6 else ''}")

    name_old = kv(reader, "general.name")
    if name_old is not None:
        tag = "mtp-graft" if grafted else "mtp"
        if f" [{tag}]" not in str(name_old):
            overrides["general.name"] = (f"{name_old} [{tag}]", GGUFValueType.STRING)

    writer = GGUFWriter(out_path, arch)
    failed = copy_metadata(reader, writer, overrides, grow_map)
    if "tokenizer.ggml.tokens" in failed:
        die("не скопировано критическое поле метаданных tokenizer.ggml.tokens")
    if failed:
        warn(f"не скопированы поля метаданных: {failed[:6]}")
    for name, t in tmap.items():
        add_raw(writer, name, t)
    for name in grafted:
        add_raw(writer, name, tmap_donor[name])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    expect = {name: tensor_sig(t) for name, t in tmap.items()}
    expect.update({name: tensor_sig(tmap_donor[name]) for name in grafted})
    expect_kv = {state.nextn_key: n_nextn}
    if f"{arch}.block_count" in overrides:
        expect_kv[f"{arch}.block_count"] = new_bc
    verify_output(out_path, expect, expect_kv)

    total = len(tmap) + len(grafted)
    log(f"записано: {out_path} ({fmt_size(os.path.getsize(out_path))}); "
        f"тензоров {total} (вживлено {len(grafted)}), "
        f"{state.nextn_key}={n_nextn}, block_count={new_bc}")
    print_cmd(out_path, experts=len([n for n in (list(tmap) + grafted) if n.endswith("_exps") or "_exps." in n]) > 0,
              cmd_file=cmd_file, threads=threads)


# ---------- команда запуска ----------

def find_server() -> Optional[str]:
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    cands = []
    w = shutil.which(name)
    if w:
        return w
    if WINGET_DIR.is_dir():
        for pkg in sorted(WINGET_DIR.glob("ggml.llamacpp*")):
            cands += [pkg / name, pkg / "bin" / name, pkg / "build" / "bin" / name]
    cands += [SYSTEM_LLAMA / "build" / "bin" / "Release" / name,
              SYSTEM_LLAMA / "build" / "bin" / name]
    for c in cands:
        try:
            if c.is_file():
                return str(c)
        except OSError:
            pass
    return None


def probe_spec_flags(server: Optional[str]) -> Dict[str, bool]:
    flags = {"type": False, "ngram": False}
    if not server:
        return flags
    try:
        r = subprocess.run([server, "--help"], capture_output=True, text=True,
                           timeout=30, errors="replace")
        text = (r.stdout or "") + (r.stderr or "")
        flags["type"] = "--spec-type" in text
        flags["ngram"] = "--spec-ngram-mod-n-match" in text
        flags["mtp"] = "draft-mtp" in text
    except Exception:
        pass
    return flags


def build_server_cmd(server: Optional[str], model: str, moe: bool,
                     flags: Dict[str, bool], threads: Optional[int]) -> List[str]:
    cmd = [server or "llama-server", "-m", model]
    if flags.get("type"):
        cmd += ["--spec-type", "draft-mtp,ngram-mod"]
        if flags.get("ngram"):
            match, nmin, nmax = NGRAM_MOE if moe else NGRAM_DENSE
            cmd += ["--spec-ngram-mod-n-match", str(match),
                    "--spec-ngram-mod-n-min", str(nmin),
                    "--spec-ngram-mod-n-max", str(nmax)]
    else:
        warn("в llama-server не найден флаг --spec-type — обновите llama.cpp "
             "(нужна сборка с draft-mtp)")
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def fmt_cmd(cmd: List[str]) -> str:
    return " ".join(f'"{c}"' if (" " in c or c.endswith((".gguf", ".exe"))) else c for c in cmd)


def print_cmd(model: str, experts: bool, cmd_file: Optional[str], threads: Optional[int]) -> None:
    server = find_server()
    flags = probe_spec_flags(server)
    cmd = build_server_cmd(server, model, experts, flags, threads)
    text = fmt_cmd(cmd)
    log("запуск (lossless, выход идентичен модели без спекуляции):")
    print(f"  {text}")
    if cmd_file:
        Path(cmd_file).write_text("@echo off\r\n" + text + "\r\n", encoding="utf-8")
        log(f"команда сохранена: {cmd_file}")


# ---------- selftest ----------

def make_test_gguf(path: str, arch: str = "mtpack", n_trunk: int = 4,
                   block_count: Optional[int] = None, nextn_key: Optional[int] = None,
                   mtp_at: Optional[int] = None, quant_mtp: bool = False,
                   per_layer_array: Optional[List[int]] = None,
                   seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    n_embd, n_vocab, n_ff = 64, 96, 128
    w = GGUFWriter(path, arch)
    w.add_key_value("general.name", "mtpack-test", GGUFValueType.STRING)
    w.add_key_value(f"{arch}.embedding_length", n_embd, GGUFValueType.UINT32)
    bc = block_count if block_count is not None else n_trunk
    w.add_key_value(f"{arch}.block_count", bc, GGUFValueType.UINT32)
    if nextn_key:
        w.add_key_value(f"{arch}.nextn_predict_layers", nextn_key, GGUFValueType.UINT32)
    if per_layer_array is not None:
        w.add_key_value(f"{arch}.expert_used_count", per_layer_array,
                        GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT32)
    w.add_key_value("tokenizer.ggml.tokens", [f"<t{i}>" for i in range(n_vocab)],
                    GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING)

    def f32(name: str, shape: Tuple[int, ...]) -> None:
        w.add_tensor(name, rng.standard_normal(shape, dtype=np.float32))

    def q4_0(name: str, ne0: int, ne1: int) -> None:
        assert ne0 % 32 == 0
        n_blocks = (ne0 // 32) * ne1
        data = np.zeros(n_blocks * 18, dtype=np.uint8)
        data[::18] = np.arange(n_blocks, dtype=np.uint8) + seed
        w.add_tensor(name, data, raw_shape=(ne1, ne0 // 32 * 18),
                     raw_dtype=GGMLQuantizationType.Q4_0)

    f32("token_embd.weight", (n_vocab, n_embd))
    f32("output_norm.weight", (n_embd,))
    f32("output.weight", (n_vocab, n_embd))
    last = max([n_trunk - 1] + ([mtp_at] if mtp_at is not None else []))
    for i in range(last + 1):
        f32(f"blk.{i}.attn_norm.weight", (n_embd,))
        f32(f"blk.{i}.attn_q.weight", (n_embd, n_embd))
        f32(f"blk.{i}.ffn_down.weight", (n_ff, n_embd))
        if mtp_at is not None and i == mtp_at:
            if quant_mtp:
                q4_0(f"blk.{i}.nextn.eh_proj.weight", 2 * n_embd, n_embd)
            else:
                f32(f"blk.{i}.nextn.eh_proj.weight", (2 * n_embd, n_embd))
            f32(f"blk.{i}.nextn.enorm.weight", (n_embd,))
            f32(f"blk.{i}.nextn.hnorm.weight", (n_embd,))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def check(cond: bool, msg: str) -> None:
    if not cond:
        die(f"selftest: {msg}")


def tensor_bytes(path: str, name: str) -> bytes:
    r = GGUFReader(path)
    tmap = {t.name: t for t in r.tensors}
    data = tmap[name].data.tobytes()
    del tmap, r
    return data


def selftest() -> None:
    log("самотест на синтетических GGUF")
    with tempfile.TemporaryDirectory(prefix="mtpack-") as tmp:
        arch = "mtpack"

        def names(path: str) -> Set[str]:
            r = GGUFReader(path)
            out = {t.name for t in r.tensors}
            del r
            return out

        def kvv(path: str, key: str):
            r = GGUFReader(path)
            f = r.get_field(key)
            val = f.contents() if f else None
            del r
            return val

        # 1. активация: MTP-тензоры внутри block_count, ключа нет
        src = os.path.join(tmp, "a-in.gguf")
        out = os.path.join(tmp, "a-out.gguf")
        make_test_gguf(src, arch, n_trunk=4, block_count=5, mtp_at=4, nextn_key=0)
        pack(src, out, None, force=False, cmd_file=None, threads=None)
        check(kvv(out, f"{arch}.nextn_predict_layers") == 1, "1: ключ nextn не выставлен")
        check(kvv(out, f"{arch}.block_count") == 5, "1: block_count изменился")
        check(names(out) == names(src), "1: набор тензоров изменился")
        for n in ("blk.4.nextn.eh_proj.weight", "token_embd.weight"):
            check(tensor_bytes(src, n) == tensor_bytes(out, n),
                  f"1: байты тензора {n} изменились")

        # 2. расширение: block_count=4, MTP-тензоры как blk.4
        src = os.path.join(tmp, "b-in.gguf")
        out = os.path.join(tmp, "b-out.gguf")
        make_test_gguf(src, arch, n_trunk=4, block_count=4, mtp_at=4,
                       per_layer_array=[8, 8, 4, 4])
        pack(src, out, None, force=False, cmd_file=None, threads=None)
        check(kvv(out, f"{arch}.block_count") == 5, "2: block_count не расширен")
        check(kvv(out, f"{arch}.nextn_predict_layers") == 1, "2: ключ nextn не выставлен")
        arr = kvv(out, f"{arch}.expert_used_count")
        check(isinstance(arr, list) and len(arr) == 5 and arr[-1] == 4,
              f"2: послойный массив не удлинён: {arr}")

        # 3. вживление донора: база без MTP, донор полный (квантованный MTP)
        base = os.path.join(tmp, "c-base.gguf")
        don = os.path.join(tmp, "c-don.gguf")
        out = os.path.join(tmp, "c-out.gguf")
        make_test_gguf(base, arch, n_trunk=4, block_count=4, seed=1)
        make_test_gguf(don, arch, n_trunk=4, block_count=5, mtp_at=4,
                       nextn_key=1, quant_mtp=True, seed=2)
        pack(base, out, don, force=False, cmd_file=None, threads=None)
        check(kvv(out, f"{arch}.block_count") == 5, "3: block_count не расширен")
        check(kvv(out, f"{arch}.nextn_predict_layers") == 1, "3: ключ nextn не выставлен")
        for n in ("blk.4.nextn.eh_proj.weight", "blk.4.nextn.enorm.weight",
                  "blk.4.attn_q.weight", "blk.4.ffn_down.weight"):
            check(n in names(out), f"3: нет вживлённого тензора {n}")
            check(tensor_bytes(don, n) == tensor_bytes(out, n),
                  f"3: байты донора изменились: {n}")
        r_mtp = GGUFReader(out)
        tmap_mtp = {t.name: t for t in r_mtp.tensors}
        mtp_type = tmap_mtp["blk.4.nextn.eh_proj.weight"].tensor_type
        del tmap_mtp, r_mtp
        check(mtp_type == GGMLQuantizationType.Q4_0, "3: квантизация донора не сохранена")
        for n in ("token_embd.weight", "blk.0.attn_q.weight"):
            check(tensor_bytes(base, n) == tensor_bytes(out, n),
                  f"3: байты базы изменились: {n}")

        # 4. уже активирован: pack без --force — no-op, с --force — перезапись
        src = os.path.join(tmp, "d-in.gguf")
        make_test_gguf(src, arch, n_trunk=4, block_count=5, mtp_at=4, nextn_key=1)
        out = os.path.join(tmp, "d-out.gguf")
        try:
            pack(src, out, None, force=False, cmd_file=None, threads=None)
            check(not os.path.exists(out), "4: файл записан без --force")
        except SystemExit as e:
            die(f"4: no-op упал с кодом {e.code}")
        pack(src, out, None, force=True, cmd_file=None, threads=None)
        check(names(out) == names(src), "4: --force изменил набор тензоров")
        check(kvv(out, f"{arch}.nextn_predict_layers") == 1, "4: ключ потерян")

        # 5. нет MTP и нет донора — ошибка
        src = os.path.join(tmp, "e-in.gguf")
        make_test_gguf(src, arch, n_trunk=4, block_count=4)
        try:
            pack(src, os.path.join(tmp, "e-out.gguf"), None,
                 force=False, cmd_file=None, threads=None)
            die("5: pack без MTP должен был упасть")
        except SystemExit as e:
            check(e.code == 1, f"5: неверный код выхода {e.code}")

        # 6. info-вердикты
        cases = [
            (dict(block_count=5, mtp_at=4, nextn_key=1), VERDICT_ALREADY),
            (dict(block_count=5, mtp_at=4, nextn_key=0), VERDICT_MISSING_KEY),
            (dict(block_count=4, mtp_at=4), VERDICT_NEEDS_EXTEND),
            (dict(block_count=4), VERDICT_NO_MTP),
            (dict(block_count=5, mtp_at=4, nextn_key=2), VERDICT_NO_TENSORS),
        ]
        for kwargs, want in cases:
            p = os.path.join(tmp, f"v-{want}.gguf")
            make_test_gguf(p, arch, n_trunk=4, **kwargs)
            got = MtpState(*load(p)).verdict
            check(got == want, f"6: вердикт {got} != {want} для {kwargs}")

        # 7. MTP-only файл
        p = os.path.join(tmp, "g.gguf")
        make_test_gguf(p, arch, n_trunk=1, block_count=1, mtp_at=0)
        check(MtpState(*load(p)).verdict == VERDICT_MTP_ONLY, "7: MTP-only не распознан")

    log("selftest: все проверки пройдены")


# ---------- main ----------

def main() -> None:
    p = argparse.ArgumentParser(
        description="MTP-Fly-Pack: активация встроенного MTP-черновика GGUF "
                    "(метаданные + байт-точное вживление, без деквантования)")
    sub = p.add_subparsers(dest="mode", required=True)

    pi = sub.add_parser("info", help="диагностика MTP-состояния файла")
    pi.add_argument("model", help="входной GGUF")

    pp = sub.add_parser("pack", help="активировать MTP-черновик (и/или вживить из донора)")
    pp.add_argument("model", help="входной GGUF (квантизованный)")
    pp.add_argument("-o", "--out", help="выходной GGUF (по умолчанию <модель>-mtp.gguf)")
    pp.add_argument("--donor", help="исходный GGUF той же модели с MTP-блоком")
    pp.add_argument("--force", action="store_true", help="перезаписать даже уже активированный файл")
    pp.add_argument("--cmd-file", help="сохранить готовую команду llama-server в .cmd")
    pp.add_argument("-t", "--threads", type=int, help="потоки для команды запуска")

    sub.add_parser("selftest", help="самотест на синтетических GGUF")

    args = p.parse_args()
    if args.mode == "info":
        reader, tmap = load(args.model)
        state = MtpState(reader, tmap)
        for line in state.summary_lines():
            log(line)
        if state.verdict in (VERDICT_ALREADY, VERDICT_MISSING_KEY, VERDICT_NEEDS_EXTEND):
            print_cmd(args.model,
                      experts=any(n.endswith("_exps") or "_exps." in n for n in tmap),
                      cmd_file=None, threads=None)
    elif args.mode == "pack":
        out = args.out or str(Path(args.model).with_suffix("")) + "-mtp.gguf"
        if os.path.abspath(out) == os.path.abspath(args.model):
            die("выход не может совпадать со входом")
        pack(args.model, out, args.donor, args.force, args.cmd_file, args.threads)
    else:
        selftest()


if __name__ == "__main__":
    main()
