#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_blackbox.py — лаборатория чёрного ящика для байт-кода GGUF.

Методология ВХОД -> ЧЁРНЫЙ ЯЩИК -> ВЫХОД: модель не интерпретируется — она
чёрный ящик. Кандидат-трансформация байтов допускается только по результатам
чёрного ящика, а не по обещаниям:
  ВХОД  : оригинальный GGUF;
  ЯЩИК  : байтовая трансформация; в основе — собственный НИЗКОУРОВНЕВЫЙ
          писатель GGUF v3 (ручная сериализация заголовка, KV и tensor-info
          с полным контролем смещений, выравнивания, порядка и РАЗДЕЛЯЕМЫХ
          смещений — то, что скрывает gguf-py);
  ВЫХОД : кандидат-файл; чёрный ящик сравнивает пару (оригинал, кандидат)
          на одинаковых промптах при greedy: текст должен совпасть, tok/s не
          упасть, файл должен загрузиться. Вердикты: PASS / EQUIV / SLOWER /
          FAIL / BROKEN. Никакой теории о внутренностях модели — только замер.

Батарея трансформаций (кардинально новые рычаги байт-кода):
  copy           контроль: байт-в-байт копия — валидирует сам чёрный ящик
                 (если контроль расходится — детерминизм не подтверждён);
  dedup          байт-идентичные тензоры получают ОДНО смещение (разделяемое
                 хранилище) — меньше байт на диске и в page cache;
  align64/4096    выравнивание границ тензоров и старта секции данных
                 (general.alignment обязан быть степенью двойки — спецификация);
  order-*        порядок тензоров в файле: hot-first / по слоям / reverse;
  permute-experts лосслес-перестановка экспертов по аффинности байтов
                 (роутер и эксперты переставляются согласованно; RAM ~2x).

Что говорит теория (исследование темы, чтобы не ждать чудес): decode читает
каждый тензор один раз (embedding — одну строку), поэтому tok/s в RAM =
пропускная способность / байты на токен; раскладка файла влияет на mmap,
загрузку и стриминг (модель > RAM), но не на стационарный decode (подтверждено
обсуждением llama.cpp #29347: mmap ускоряет загрузку, decode не меняет).
Единственный честный ответ на «есть ли правильная обработка байт-кода для
ускорения» — экспериментальный: лаборатория измеряет это на вашей машине.
Runtime-альтернативы, найденные в исследовании (влияют на загрузку/память,
не на файл): -lm mmap|mlock|dio и -lzm lazy-mode (послойные embedding >4 ГиБ
читаются с диска по требованию).

Режимы:
  probe    байтовый аудит: дубликаты, нулевые тензоры, выравнивание, профиль байт
  lab      прогнать батарею трансформаций с чёрно-ящичной проверкой (таблица)
  verify   проверить ЛЮБОЙ кандидат (в т.ч. ваш собственный hex-edit) против входа
  selftest самотест писателя и трансформаций на синтетических GGUF

Требования: pip install gguf numpy
Примеры:
  python gguf_blackbox.py probe model.gguf
  python gguf_blackbox.py lab model.gguf -o lab_out
  python gguf_blackbox.py lab model.gguf --transforms copy,dedup,align4096
  python gguf_blackbox.py verify model.gguf my-hex-edit.gguf -n 128
  python gguf_blackbox.py selftest
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from gguf import GGUFReader, GGUFValueType
except ImportError:
    sys.exit("нет пакета gguf: pip install gguf")

WINGET_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
SYSTEM_LLAMA = Path(r"C:\Windows\System32\llama.cpp")

BLK_RE = re.compile(r"^(?:blk|layers|h)\.(\d+)\.(.+)$")
GGUF_MAGIC = 0x46554747
CHUNK = 1 << 22

VT_FMT = {
    GGUFValueType.UINT8: "B", GGUFValueType.INT8: "b",
    GGUFValueType.UINT16: "H", GGUFValueType.INT16: "h",
    GGUFValueType.UINT32: "I", GGUFValueType.INT32: "i",
    GGUFValueType.FLOAT32: "f", GGUFValueType.BOOL: "B",
    GGUFValueType.UINT64: "Q", GGUFValueType.INT64: "q",
    GGUFValueType.FLOAT64: "d",
}


def log(msg: str) -> None:
    print(f"[blackbox] {msg}")


def warn(msg: str) -> None:
    print(f"[blackbox] ПРЕДУПРЕЖДЕНИЕ: {msg}")


def die(msg: str) -> None:
    print(f"[blackbox] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)


def fmt_size(n: float) -> str:
    n = float(n)
    for unit in ("Б", "КиБ", "МиБ", "ГиБ", "ТиБ"):
        if abs(n) < 1024 or unit == "ТиБ":
            return f"{int(n)} {unit}" if unit == "Б" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} ТиБ"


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


def find_llama_cli() -> Optional[str]:
    name = "llama-cli.exe" if os.name == "nt" else "llama-cli"
    cands: List[Path] = []
    w = shutil.which(name)
    if w:
        cands.append(Path(w))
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


def run_split(cmd: List[str], timeout: int) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired:
        return 124, "", "таймаут выполнения"
    except OSError as e:
        return 127, "", f"не удалось запустить: {e}"


def parse_tps(text: str) -> Optional[float]:
    m = re.findall(r"([\d.]+)\s*tokens per second", text)
    return float(m[-1]) if m else None


def ab_run(tool: str, path: str, prompt: str, n: int, threads: Optional[int],
           timeout: int, no_echo: bool) -> Tuple[int, str, Optional[float], str]:
    cmd = [tool, "-m", path, "-p", prompt, "-n", str(n), "--temp", "0"]
    if no_echo:
        cmd.append("--no-display-prompt")
    if threads:
        cmd += ["-t", str(threads)]
    rc, so, se = run_split(cmd, timeout)
    text = so.strip()
    if not no_echo and text.startswith(prompt):
        text = text[len(prompt):].strip()
    return rc, text, parse_tps(so + se), se


def classify(rc: int, tps: Optional[float], text: str, base_text: str,
             base_tps: float, control_ok: bool) -> str:
    if rc != 0 or tps is None:
        return "BROKEN"
    if control_ok:
        eq = text == base_text
    else:
        eq = difflib.SequenceMatcher(None, text, base_text).ratio() >= 0.98
    if not eq:
        return "FAIL"
    if tps >= base_tps * 1.05:
        return "PASS"
    if tps < base_tps * 0.95:
        return "SLOWER"
    return "EQUIV"


# ---------- байтовые утилиты ----------

def tensor_chunks(t, chunk: int = CHUNK):
    arr = np.ascontiguousarray(t.data)
    mv = memoryview(arr).cast("B")
    for i in range(0, len(mv), chunk):
        yield bytes(mv[i:i + chunk])


def tensor_nbytes(t) -> int:
    if isinstance(t, LazyTensor):
        return t.nbytes
    return int(np.asarray(t.data).nbytes)


def tensor_hash(t) -> str:
    h = hashlib.blake2b(digest_size=16)
    for chunk in tensor_chunks(t):
        h.update(chunk)
    return h.hexdigest()


def tensor_is_zero(t) -> bool:
    for chunk in tensor_chunks(t):
        if chunk.count(b"\x00") != len(chunk):
            return False
    return True


class LazyTensor:
    def __init__(self, src, perm: List[int]):
        self.src = src
        self.perm = perm
        self.shape = src.shape
        self.tensor_type = src.tensor_type
        self.nbytes = int(np.asarray(src.data).nbytes)
        self._data = None

    @property
    def data(self):
        if self._data is None:
            arr = np.ascontiguousarray(self.src.data)
            flat = arr.ravel()
            n = len(self.perm)
            cs = flat.size // n if n else 0
            if cs * n != flat.size:
                die("перестановка: размер тензора не делится на число экспертов")
            self._data = np.concatenate([flat[e * cs:(e + 1) * cs] for e in self.perm])
            self._data = np.ascontiguousarray(self._data.reshape(arr.shape))
        return self._data

    def release(self) -> None:
        self._data = None


def expert_fp(t, n_expert: int) -> Optional[np.ndarray]:
    arr = np.ascontiguousarray(t.data)
    mv = memoryview(arr).cast("B")
    if len(mv) == 0 or len(mv) % n_expert != 0:
        return None
    cs = len(mv) // n_expert
    fp = np.zeros((n_expert, 256), dtype=np.float64)
    for e in range(n_expert):
        seg = mv[e * cs:(e + 1) * cs]
        for i in range(0, len(seg), CHUNK):
            fp[e] += np.bincount(
                np.frombuffer(seg[i:i + CHUNK], dtype=np.uint8), minlength=256)
    norms = np.linalg.norm(fp, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return fp / norms


def greedy_order(fp: np.ndarray) -> List[int]:
    n = fp.shape[0]
    sim = fp @ fp.T
    used = [False] * n
    order = [0]
    used[0] = True
    while len(order) < n:
        last = order[-1]
        cand = sorted((-float(sim[last, j]), j) for j in range(n) if not used[j])
        order.append(cand[0][1])
        used[cand[0][1]] = True
    return order


def infer_experts(tmap: Dict[str, object]) -> Optional[int]:
    e = None
    for name, t in tmap.items():
        if "_exps." in name:
            sh = tuple(int(x) for x in t.shape)
            if len(sh) >= 2:
                e = max(e or 0, sh[-1])
    return e


def permute_experts(tmap: Dict[str, object], experts: int) -> Dict[str, object]:
    provider: Dict[str, object] = dict(tmap)
    by_layer: Dict[int, object] = {}
    for name, t in tmap.items():
        m = BLK_RE.match(name)
        if not m or "_exps." not in m.group(2):
            continue
        sh = tuple(int(x) for x in t.shape)
        if len(sh) >= 2 and sh[-1] == experts:
            cur = by_layer.get(int(m.group(1)))
            if cur is None or tensor_nbytes(t) > tensor_nbytes(cur):
                by_layer[int(m.group(1))] = t
    for lid, ref in by_layer.items():
        fp = expert_fp(ref, experts)
        if fp is None:
            continue
        perm = greedy_order(fp)
        for name, t in tmap.items():
            m = BLK_RE.match(name)
            if not m or int(m.group(1)) != lid:
                continue
            suf = m.group(2)
            sh = tuple(int(x) for x in t.shape)
            if not (sh and sh[-1] == experts):
                continue
            if "_exps." in suf or suf == "ffn_gate_inp.weight" or suf == "exp_probs_b.bias":
                provider[name] = LazyTensor(t, perm)
    return provider


# ---------- низкоуровневый писатель GGUF v3 ----------

def write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def enc_value(buf: bytearray, vt, val, sub=None) -> None:
    if vt == GGUFValueType.ARRAY:
        et = sub if sub is not None else GGUFValueType.INT32
        buf += struct.pack("<I", int(et))
        buf += struct.pack("<Q", len(val))
        for v in val:
            enc_value(buf, et, v)
    elif vt == GGUFValueType.STRING:
        write_str(buf, str(val))
    elif vt == GGUFValueType.BOOL:
        buf += struct.pack("<B", 1 if val else 0)
    elif vt in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64):
        buf += struct.pack("<" + VT_FMT[vt], float(val))
    else:
        buf += struct.pack("<" + VT_FMT[vt], int(val))


def add_kv(kv_blob: bytearray, name: str, vt, val, sub, counter: List[int]) -> None:
    entry = bytearray()
    write_str(entry, name)
    entry += struct.pack("<I", int(vt))
    enc_value(entry, vt, val, sub)
    kv_blob += entry
    counter[0] += 1


def src_alignment(reader: GGUFReader) -> int:
    v = kv(reader, "general.alignment")
    try:
        a = int(v) if v else 32
    except Exception:
        a = 32
    if a <= 0 or (a & (a - 1)) != 0:
        a = 32
    return a


def write_gguf(path: str, reader: GGUFReader, provider: Dict[str, object],
               order: List[str], alignment: int, dedup: bool,
               tag: Optional[str] = None) -> dict:
    arch = kv(reader, "general.architecture")
    if not arch:
        die("в источнике нет general.architecture")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        die(f"alignment должен быть степенью двойки: {alignment}")
    kv_blob = bytearray()
    counter = [0]
    failed: List[str] = []
    skip = {"general.architecture", "general.alignment"}
    if tag:
        skip.add("general.name")
    for name, fld in reader.fields.items():
        if name.startswith("GGUF.") or name in skip:
            continue
        try:
            val = fld.contents()
            vt = fld.types[0]
            sub = fld.types[1] if (vt == GGUFValueType.ARRAY and len(fld.types) > 1) else None
            entry = bytearray()
            write_str(entry, name)
            entry += struct.pack("<I", int(vt))
            enc_value(entry, vt, val, sub)
        except Exception:
            failed.append(name)
            continue
        kv_blob += entry
        counter[0] += 1
    if "tokenizer.ggml.tokens" in failed:
        die("не прочитано критическое поле tokenizer.ggml.tokens")
    if failed:
        warn(f"не скопировано KV-полей: {len(failed)} ({', '.join(failed[:5])}...)")
    add_kv(kv_blob, "general.architecture", GGUFValueType.STRING, str(arch), None, counter)
    add_kv(kv_blob, "general.alignment", GGUFValueType.UINT32, alignment, None, counter)
    if tag:
        old = kv(reader, "general.name")
        add_kv(kv_blob, "general.name", GGUFValueType.STRING,
               f"{old or os.path.basename(path)} [{tag}]", None, counter)
    placed: Dict[str, int] = {}
    first_by_hash: Dict[str, str] = {}
    pos = 0
    for nm in order:
        t = provider[nm]
        nb = tensor_nbytes(t)
        if nb <= 0:
            die(f"тензор нулевого размера: {nm}")
        if dedup:
            h = tensor_hash(t)
            prev = first_by_hash.get(h)
            if prev is not None:
                placed[nm] = placed[prev]
                continue
            first_by_hash[h] = nm
        placed[nm] = pos
        pos += nb
        pos = (pos + alignment - 1) // alignment * alignment
    info_blob = bytearray()
    for nm in order:
        t = provider[nm]
        shp = tuple(int(x) for x in t.shape)
        write_str(info_blob, nm)
        info_blob += struct.pack("<I", len(shp))
        for d in shp:
            info_blob += struct.pack("<Q", d)
        info_blob += struct.pack("<I", int(t.tensor_type))
        info_blob += struct.pack("<Q", placed[nm])
    written_offsets: set = set()
    shared = 0
    try:
        with open(path, "wb") as fh:
            fh.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(order), counter[0]))
            fh.write(kv_blob)
            fh.write(info_blob)
            data_start = (fh.tell() + alignment - 1) // alignment * alignment
            fh.write(b"\x00" * (data_start - fh.tell()))
            for nm in order:
                off = placed[nm]
                if off in written_offsets:
                    shared += 1
                    continue
                target = data_start + off
                if fh.tell() > target:
                    die("внутренняя ошибка раскладки тензоров")
                fh.write(b"\x00" * (target - fh.tell()))
                t = provider[nm]
                for chunk in tensor_chunks(t):
                    fh.write(chunk)
                end = (target + tensor_nbytes(t) + alignment - 1) // alignment * alignment
                fh.write(b"\x00" * (end - fh.tell()))
                written_offsets.add(off)
                if isinstance(t, LazyTensor):
                    t.release()
    except Exception:
        try:
            os.remove(path)
        except OSError:
            pass
        raise
    return {"shared": shared, "size": os.path.getsize(path)}


# ---------- трансформации ----------

HOT = {"token_embd.weight": 0, "output_norm.weight": 1, "output.weight": 2}


def hot_key(nm: str):
    if nm in HOT:
        return (0, HOT[nm], 0, nm)
    m = BLK_RE.match(nm)
    if m:
        idx = int(m.group(1))
        suf = m.group(2)
        if "attn_" in suf or suf.endswith("_norm.weight"):
            pri = 1
        elif "_exps." in suf:
            pri = 3
        else:
            pri = 2
        return (1, idx, pri, suf)
    return (2, 0, 0, nm)


def order_layer(tmap: Dict[str, object]) -> List[str]:
    def key(nm: str):
        m = BLK_RE.match(nm)
        if m:
            return (1, int(m.group(1)), m.group(2))
        return (0, 0, nm)
    return sorted(tmap, key=key)


def make_transform(name: str):
    def t_copy(reader, tmap, src, out):
        write_gguf(out, reader, tmap, list(tmap), src_alignment(reader), False)
        return "контроль: байт-в-байт копия"

    def t_dedup(reader, tmap, src, out):
        st = write_gguf(out, reader, tmap, list(tmap), src_alignment(reader), True, tag="dedup")
        return f"разделяемых смещений: {st['shared']}"

    def t_align(a: int):
        def t(reader, tmap, src, out):
            write_gguf(out, reader, tmap, list(tmap), a, False, tag=f"align{a}")
            return f"выравнивание {a}"
        return t

    def t_order(kind: str):
        def t(reader, tmap, src, out):
            if kind == "hot":
                order = sorted(tmap, key=hot_key)
            elif kind == "layer":
                order = order_layer(tmap)
            else:
                order = list(reversed(list(tmap)))
            write_gguf(out, reader, tmap, order, src_alignment(reader), False,
                       tag=f"order-{kind}")
            return f"порядок: {kind}"
        return t

    def t_permute(reader, tmap, src, out):
        experts = infer_experts(tmap)
        if not experts:
            raise RuntimeError("модель не MoE: экспертные тензоры не найдены")
        provider = permute_experts(tmap, experts)
        write_gguf(out, reader, provider, list(tmap), src_alignment(reader), False,
                   tag="permute-experts")
        return f"переставлены эксперты (experts={experts})"

    if name == "copy":
        return t_copy
    if name == "dedup":
        return t_dedup
    if name == "align64":
        return t_align(64)
    if name == "align4096":
        return t_align(4096)
    if name in ("order-hot", "order-layer", "order-reverse"):
        return t_order(name.split("-", 1)[1])
    if name == "permute-experts":
        return t_permute
    return None


TRANSFORM_NAMES = ["copy", "dedup", "align64", "align4096",
                   "order-hot", "order-layer", "order-reverse", "permute-experts"]


# ---------- режимы ----------

def byte_profile(tmap: Dict[str, object], experts: Optional[int]) -> Dict[str, int]:
    prof = {"embedding": 0, "attention": 0, "norms": 0, "router": 0,
            "shared-experts": 0, "experts-total": 0, "ffn-dense": 0, "прочее": 0}
    for name, t in tmap.items():
        b = tensor_nbytes(t)
        if name in ("token_embd.weight", "output.weight"):
            prof["embedding"] += b
        elif "attn_" in name:
            prof["attention"] += b
        elif "_norm" in name:
            prof["norms"] += b
        elif "ffn_gate_inp" in name or "exp_probs" in name:
            prof["router"] += b
        elif "shexp" in name:
            prof["shared-experts"] += b
        elif "_exps." in name:
            prof["experts-total"] += b
        elif "ffn_" in name:
            prof["ffn-dense"] += b
        else:
            prof["прочее"] += b
    return prof


def mode_probe(args) -> None:
    reader, tmap = load(args.model)
    with open(args.model, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
    log(f"файл        : {args.model} ({fmt_size(os.path.getsize(args.model))})")
    log(f"магия/версия: {'GGUF' if magic == GGUF_MAGIC else hex(magic)} v{version}")
    log(f"выравнивание: {kv(reader, 'general.alignment') or 32} (default 32)")
    log(f"тензоров     : {len(tmap)}")
    experts = infer_experts(tmap)
    log(f"MoE          : {'experts=' + str(experts) if experts else 'нет'}")
    prof = byte_profile(tmap, experts)
    total = sum(prof.values()) or 1
    for k, v in prof.items():
        log(f"  байты {k:16s}: {fmt_size(v)} ({100 * v / total:.1f}%)")
    if args.dedup_scan:
        groups: Dict[str, List[str]] = {}
        for nm, t in tmap.items():
            groups.setdefault(tensor_hash(t), []).append(nm)
        dups = [g for g in groups.values() if len(g) > 1]
        dup_bytes = 0
        for g in dups:
            dup_bytes += tensor_nbytes(tmap[g[0]]) * (len(g) - 1)
            log(f"  дубликаты ({fmt_size(tensor_nbytes(tmap[g[0]]))}): {', '.join(g)}")
        log(f"итого дублируемых байт: {fmt_size(dup_bytes)} "
            f"({100 * dup_bytes / total:.2f}% файла); прогоните lab-трансформацию dedup")
    zeros = [nm for nm, t in tmap.items() if tensor_is_zero(t)]
    if zeros:
        warn(f"полностью нулевые тензоры ({len(zeros)}): {', '.join(zeros[:8])}")
    log("напоминание: decode в RAM = пропускная способность / байты на токен; "
        "раскладка файла влияет на загрузку/стриминг — проверяется режимом lab")


def mode_verify(args) -> None:
    tool = find_llama_cli()
    if not tool:
        die("llama-cli не найден — verify невозможен")
    if not os.path.isfile(args.candidate):
        die(f"кандидат не найден: {args.candidate}")
    help_out = run_split([tool, "--help"], 60)
    no_echo = "--no-display-prompt" in (help_out[1] + help_out[2])
    rc0, text0, tps0, _ = ab_run(tool, os.path.abspath(args.model), args.prompt,
                                 args.n, args.threads, args.timeout, no_echo)
    if tps0 is None:
        die(f"вход не дал tok/s (rc={rc0})")
    rc1, text1, tps1, se1 = ab_run(tool, os.path.abspath(args.candidate), args.prompt,
                                  args.n, args.threads, args.timeout, no_echo)
    if tps1 is None:
        die(f"кандидат не дал tok/s (rc={rc1}); хвост stderr:\n{se1[-800:]}")
    same = text1 == text0
    ratio = tps1 / tps0
    pref = os.path.commonprefix([text0, text1])
    log(f"вход     : {tps0:.2f} tok/s")
    log(f"кандидат : {tps1:.2f} tok/s (x{ratio:.2f})")
    log(f"текст    : {'ИДЕНТИЧЕН' if same else 'РАСХОДИТСЯ'}"
        + ("" if same else f" (совпадает до символа {len(pref)})"))
    log(f"вердикт   : {classify(rc1, tps1, text1, text0, tps0, True)}")


def mode_lab(args) -> None:
    src = os.path.abspath(args.model)
    reader, tmap = load(src)
    in_size = os.path.getsize(src)
    stem = str(Path(src).with_suffix(""))
    outdir = os.path.abspath(args.out) if args.out else stem + "-lab"
    os.makedirs(outdir, exist_ok=True)
    tool = find_llama_cli()
    no_echo = False
    base_text: Optional[str] = None
    base_tps: Optional[float] = None
    if tool:
        help_out = run_split([tool, "--help"], 60)
        no_echo = "--no-display-prompt" in (help_out[1] + help_out[2])
        log("чёрный ящик: замер входа (greedy, одинаковые промпты для всех кандидатов)")
        rc0, text0, tps0, se0 = ab_run(tool, src, args.prompt, args.n, args.threads,
                                       args.timeout, no_echo)
        if tps0 is None:
            die(f"вход не дал tok/s (rc={rc0}); хвост stderr:\n{se0[-800:]}")
        base_text, base_tps = text0, tps0
        log(f"вход: {tps0:.2f} tok/s")
    else:
        warn("llama-cli не найден: лаборатория работает в режиме сборки (без A/B)")
    names = [n.strip() for n in args.transforms.split(",") if n.strip()]
    unknown = [n for n in names if n not in TRANSFORM_NAMES]
    if unknown:
        die(f"неизвестные трансформации: {', '.join(unknown)}; доступны: "
            f"{', '.join(TRANSFORM_NAMES)}")
    control_ok = True
    results: List[Tuple[str, str, float, float, str]] = []
    for name in names:
        fn = make_transform(name)
        out = os.path.join(outdir, f"{Path(src).stem}-{name}.gguf")
        info = ""
        try:
            info = fn(reader, tmap, src, out)
        except Exception as e:
            results.append((name, "BROKEN", 0.0, 0.0, f"сборка не удалась: {e}"))
            log(f"{name}: BROKEN (сборка: {e})")
            continue
        size_delta = 100 * (os.path.getsize(out) - in_size) / (in_size or 1)
        if tool and base_tps is not None:
            rc, text, tps, se = ab_run(tool, out, args.prompt, args.n, args.threads,
                                       args.timeout, no_echo)
            verdict = classify(rc, tps, text or "", base_text, base_tps, control_ok)
            if name == "copy":
                control_ok = verdict not in ("FAIL", "BROKEN")
                if not control_ok:
                    warn("контроль copy разошёлся: детерминизм не подтверждён — "
                         "дальнейшие сравнения текста по нечёткому порогу")
                if verdict == "BROKEN":
                    die(f"контроль copy BROKEN — писатель байтов даёт невалидный файл; "
                        f"хвост stderr:\n{se[-800:]}")
            ratio = (tps / base_tps) if tps is not None else 0.0
            results.append((name, verdict, size_delta, ratio, info))
            log(f"{name}: {verdict} (x{ratio:.2f}, размер {size_delta:+.1f}%) {info}")
        else:
            results.append((name, "BUILT", size_delta, 0.0, info))
            log(f"{name}: BUILT (размер {size_delta:+.1f}%) {info}")
    log("итоговая таблица (по tok/s):")
    for name, verdict, size_delta, ratio, info in sorted(
            results, key=lambda r: -r[3]):
        log(f"  {name:16s} {verdict:7s} x{ratio:.2f}  размер {size_delta:+.1f}%  {info}")
    if args.cleanup:
        for name, verdict, _, _, _ in results:
            if verdict not in ("PASS", "EQUIV"):
                p = os.path.join(outdir, f"{Path(src).stem}-{name}.gguf")
                try:
                    os.remove(p)
                    log(f"удалён непрошедший: {p}")
                except OSError:
                    pass
    log("PASS = эквивалентно и быстрее; EQUIV = эквивалентно без прироста; "
        "SLOWER/FAIL/BROKEN отбракованы чёрным ящиком")


def mode_selftest(args) -> None:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if cond:
            log(f"ok: {msg}")
        else:
            failures.append(msg)
            log(f"FAIL: {msg}")

    from gguf_selfspec import FakeTensor, add_raw
    from gguf import GGUFWriter, GGMLQuantizationType as Q
    import gc
    import tempfile
    td = tempfile.mkdtemp(prefix="gguf_blackbox_")
    reader = tmap = r2 = t2 = r3 = t3 = r4 = t4 = orig = provider = r = None
    try:
        src = os.path.join(td, "synth.gguf")
        w = GGUFWriter(src, "bbtest")
        w.add_key_value("bbtest.block_count", 4, GGUFValueType.UINT32)
        w.add_key_value("bbtest.freq", 12.5, GGUFValueType.FLOAT32)
        w.add_key_value("bbtest.flag", True, GGUFValueType.BOOL)
        w.add_key_value("bbtest.big", 1 << 40, GGUFValueType.INT64)
        w.add_key_value("general.name", "synth", GGUFValueType.STRING)
        w.add_key_value("tokenizer.ggml.tokens", ["x", "y"],
                        GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING)
        w.add_key_value("bbtest.arr", [1, 2, 3],
                        GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT32)
        w.add_key_value("bbtest.farr", [0.5, 1.5],
                        GGUFValueType.ARRAY, sub_type=GGUFValueType.FLOAT32)
        add_raw(w, "token_embd.weight",
                FakeTensor((64, 32), np.arange(64 * 32, dtype=np.float32), Q.F32))
        add_raw(w, "output_norm.weight",
                FakeTensor((32,), np.ones(32, dtype=np.float32), Q.F32))
        add_raw(w, "dup.a.weight", FakeTensor((32,), np.ones(32, np.float32), Q.F32))
        add_raw(w, "dup.b.weight", FakeTensor((32,), np.ones(32, np.float32), Q.F32))
        be, bb = 32, 18
        for i in range(4):
            add_raw(w, f"blk.{i}.attn_q.weight",
                    FakeTensor((32, 32), np.arange(32 * 32, dtype=np.float32) + i, Q.F32))
            add_raw(w, f"blk.{i}.attn_norm.weight",
                    FakeTensor((32,), np.ones(32, np.float32), Q.F32))
            if i in (1, 3):
                exp = np.full(4 * 32 * (32 // be * bb), 9, dtype=np.uint8)
                add_raw(w, f"blk.{i}.ffn_gate_exps.weight",
                        FakeTensor((32, 32, 4), exp, Q.Q4_0))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

        reader, tmap = load(src)
        orig = {n: np.ascontiguousarray(t.data).tobytes() for n, t in tmap.items()}
        check(len(tmap) == 14, "synth: тензоров 14")
        check(infer_experts(tmap) == 4, "synth: experts=4")

        out_copy = os.path.join(td, "copy.gguf")
        st = write_gguf(out_copy, reader, tmap, list(tmap), 32, False)
        r2, t2 = load(out_copy)
        check(kv(r2, "bbtest.block_count") == 4, "copy: block_count")
        check(kv(r2, "bbtest.freq") == 12.5, "copy: f32 KV")
        check(kv(r2, "bbtest.flag") is True, "copy: bool KV")
        check(kv(r2, "bbtest.big") == 1 << 40, "copy: i64 KV")
        check(kv(r2, "tokenizer.ggml.tokens") == ["x", "y"], "copy: строковый массив")
        check(kv(r2, "bbtest.arr") == [1, 2, 3], "copy: u32 массив")
        check(kv(r2, "bbtest.farr") == [0.5, 1.5], "copy: f32 массив")
        check(kv(r2, "general.alignment") == 32, "copy: alignment KV")
        check([t.name for t in r2.tensors] == list(tmap), "copy: порядок тензоров")
        bad = [n for n in t2 if np.ascontiguousarray(t2[n].data).tobytes() != orig[n]]
        check(not bad, f"copy: байтовая идентичность (bad={bad[:3]})")

        out_dup = os.path.join(td, "dedup.gguf")
        st = write_gguf(out_dup, reader, tmap, list(tmap), 32, True, tag="dedup")
        r3, t3 = load(out_dup)
        check(st["shared"] >= 5, f"dedup: разделяемых смещений >= 5 ({st['shared']})")
        check(os.path.getsize(out_dup) < os.path.getsize(out_copy), "dedup: файл меньше")
        bad = [n for n in t3 if np.ascontiguousarray(t3[n].data).tobytes() != orig[n]]
        check(not bad, "dedup: байтовая идентичность с разделяемыми смещениями")

        out_al = os.path.join(td, "align4096.gguf")
        write_gguf(out_al, reader, tmap, list(tmap), 4096, False, tag="align4096")
        r4, t4 = load(out_al)
        check(kv(r4, "general.alignment") == 4096, "align4096: alignment KV")
        bad = [n for n in t4 if np.ascontiguousarray(t4[n].data).tobytes() != orig[n]]
        check(not bad, "align4096: байтовая идентичность")

        provider = permute_experts(tmap, 4)
        perm_names = [n for n in provider if isinstance(provider[n], LazyTensor)]
        check(set(provider) == set(tmap), "permute: состав тензоров не изменён")
        check(len(perm_names) >= 2, f"permute: переставлены экспертные тензоры ({len(perm_names)})")
        bad = [n for n in perm_names
               if np.ascontiguousarray(provider[n].data).tobytes() != orig[n]]
        check(not bad, "permute: на однородных байтах перестановка идентична")

        check(classify(0, 11.0, "a", "a", 10.0, True) == "PASS", "classify: PASS")
        check(classify(0, 10.0, "a", "a", 10.0, True) == "EQUIV", "classify: EQUIV")
        check(classify(0, 8.0, "a", "a", 10.0, True) == "SLOWER", "classify: SLOWER")
        check(classify(0, 10.0, "a", "b", 10.0, True) == "FAIL", "classify: FAIL")
        check(classify(1, None, "", "", 10.0, True) == "BROKEN", "classify: BROKEN")
        check(classify(0, 10.0, "ab", "ab", 10.0, False) == "EQUIV",
              "classify: нечёткий режим при непрошедшем контроле")
        for r in (reader, r2, r3, r4):
            try:
                r.close()
            except Exception:
                pass
    finally:
        reader = tmap = r2 = t2 = r3 = t3 = r4 = t4 = orig = provider = r = None
        gc.collect()
        shutil.rmtree(td, ignore_errors=True)
    if failures:
        die(f"selftest провален: {len(failures)} проверок: {failures}")
    log("SELFTEST: PASS")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Лаборатория чёрного ящика: байтовые трансформации GGUF, "
                    "допускаемые только по результатам замера вход-выход",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Режимы:")[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("probe", help="байтовый аудит файла")
    p.add_argument("model")
    p.add_argument("--dedup-scan", action="store_true",
                   help="полное сканирование дубликатов (читает весь файл)")
    p.set_defaults(func=mode_probe)

    p = sub.add_parser("lab", help="батарея трансформаций с чёрно-ящичной проверкой")
    p.add_argument("model")
    p.add_argument("-o", "--out", default=None, help="каталог кандидатов (default <модель>-lab)")
    p.add_argument("--transforms", default=",".join(TRANSFORM_NAMES),
                   help=f"список через запятую (default: все — {', '.join(TRANSFORM_NAMES)})")
    p.add_argument("-p", "--prompt", default="Расскажи подробно, как устроен транзистор.")
    p.add_argument("-n", type=int, default=128)
    p.add_argument("-t", "--threads", type=int, default=None)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--cleanup", action="store_true", help="удалить непрошедших кандидатов")
    p.set_defaults(func=mode_lab)

    p = sub.add_parser("verify", help="проверить произвольный кандидат против входа")
    p.add_argument("model")
    p.add_argument("candidate")
    p.add_argument("-p", "--prompt", default="Расскажи подробно, как устроен транзистор.")
    p.add_argument("-n", type=int, default=128)
    p.add_argument("-t", "--threads", type=int, default=None)
    p.add_argument("--timeout", type=int, default=1800)
    p.set_defaults(func=mode_verify)

    p = sub.add_parser("selftest", help="самотест писателя и трансформаций")
    p.set_defaults(func=mode_selftest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
