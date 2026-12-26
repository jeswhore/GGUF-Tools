#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_width_expand.py — расширение ШИРИНЫ модели (n_embd / embedding_length)
квантованного GGUF. БЕЗ деквантования, БЕЗ переквантования существующих весов,
БЕЗ safetensors и промежуточных файлов.

Метод — zero-init widening (Net2Net / LLaMA Pro / width-up-scaling):
новые нейроны инициализируются нулями, поэтому сразу после расширения функция
модели идентична исходной; новая ширина становится полезной после дообучения.

Как расширяются тензоры (существующие блоки копируются байт-в-байт):
  ось ne[0] (вход, скрытое состояние) — token_embd, output, attn_q/k/v,
      ffn_gate/ffn_up (и *_exps), ffn_gate_inp: в каждую строку вставляются
      нулевые блоки кванта (все байты блока = 0 -> деквантуется в 0 при любом
      типе квантизации); требуется delta % block_size == 0;
  ось ne[1] (выход) — ffn_down, ffn_down_exps, attn_output: в конец
      добавляются нулевые строки;
  1-D нормы (*_norm.weight размера n_embd) — дополняются нулями;
  attn_q_norm/attn_k_norm (head_dim), exp_probs_b.bias (n_expert) и прочие
      тензоры без измерения n_embd — не трогаются;
  {arch}.embedding_length обновляется.

attn_q/attn_k/attn_v расширяются ТОЛЬКО по входу ne[0]: их выход
(n_head*head_dim) не зависит от ширины модели. attn_output — только по выходу
ne[1] (его вход — n_head*head_dim).

Запись потоковая (чанки из mmap), RAM ~ десятки МБ независимо от размера модели.
Размер файла растёт только на добавленные нулевые блоки/строки — квантизация и
байт-точность существующих весов сохраняются полностью, F16-раздувания нет.

Требования: pip install gguf numpy
Примеры:
  python gguf_width_expand.py model.gguf --target 8192
  python gguf_width_expand.py model.gguf --add 256
  python gguf_width_expand.py model.gguf --align 256
  python gguf_width_expand.py model.gguf --add 256 --dry-run
  python gguf_width_expand.py model.gguf --add 64 --expand "attn_q_a.weight:0"
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType, GGML_QUANT_SIZES
except ImportError:
    sys.exit("нет пакета gguf: pip install gguf")

CHUNK_BYTES = 32 << 20
ZBUF_BYTES = 4 << 20

# суффикс тензора (после blk.N.) -> какие оси GGML-формы содержат n_embd
# (0 = вход/скрытое состояние, 1 = выход). Сверено с create_tensor в llama.cpp.
EXPANSION_TABLE: Dict[str, Tuple[int, ...]] = {
    "token_embd.weight": (0,),
    "output.weight": (0,),
    "output_norm.weight": (0,),
    "attn_q.weight": (0,),
    "attn_k.weight": (0,),
    "attn_v.weight": (0,),
    "attn_output.weight": (1,),
    "ffn_gate.weight": (0,),
    "ffn_up.weight": (0,),
    "ffn_down.weight": (1,),
    "ffn_gate_exps.weight": (0,),
    "ffn_up_exps.weight": (0,),
    "ffn_down_exps.weight": (1,),
    "ffn_gate_inp.weight": (0,),
    "position_embd.weight": (0,),
    "token_types.weight": (0,),
    "token_embd_norm.weight": (0,),
}


def log(msg: str) -> None:
    print(f"[widthext] {msg}")


def warn(msg: str) -> None:
    print(f"[widthext] ПРЕДУПРЕЖДЕНИЕ: {msg}")


def die(msg: str) -> None:
    print(f"[widthext] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)


def fmt_size(n: float) -> str:
    n = float(n)
    for unit in ("Б", "КиБ", "МиБ", "ГиБ", "ТиБ"):
        if abs(n) < 1024 or unit == "ТиБ":
            return f"{int(n)} {unit}" if unit == "Б" else f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} ТиБ"


def kv(reader: GGUFReader, key: str):
    f = reader.get_field(key)
    return f.contents() if f else None


def quant_info(tt) -> Tuple[int, int]:
    """(элементов в блоке, байт в блоке); для F-типов — (1, размер элемента)."""
    if tt == GGMLQuantizationType.F32:
        return 1, 4
    if tt in (GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
        return 1, 2
    if tt == GGMLQuantizationType.F64:
        return 1, 8
    s = GGML_QUANT_SIZES.get(tt)
    if not s:
        die(f"неизвестный тип квантизации {tt}")
    return int(s[0]), int(s[1])


def tensor_suffix(name: str) -> str:
    """blk.12.attn_q.weight -> attn_q.weight; иначе имя целиком."""
    if name.startswith("blk."):
        parts = name.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            return parts[2]
    return name


def safe_replace(src: str, dst: str) -> None:
    """os.replace с паузами: на Windows свежезаписанные файлы бывает
    транзиентно держит антивирус/индексатор."""
    last = None
    for _ in range(20):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last = e
            gc.collect()
            time.sleep(0.5)
    die(f"не удалось заменить файл (занят другим процессом): {last}")


# ---------- спецификация тензора (только простые данные, без mmap) ----------

class TSpec:
    __slots__ = ("name", "kind", "g_old", "g_new", "delta", "qtype",
                 "itemsize", "old_lb", "z_lb", "new_lb", "lines", "rows_old",
                 "outer", "nbytes_old", "nbytes_new")

    def __init__(self) -> None:
        self.kind = "plain"     # plain | interleave | append | both | append1d
        self.g_old = ()
        self.g_new = ()
        self.delta = 0
        self.qtype = None
        self.itemsize = 1
        self.old_lb = 0         # байт в одной строке (по ne[0]) исходного тензора
        self.z_lb = 0           # байт нулей на строку (вставка по ne[0])
        self.new_lb = 0         # old_lb + z_lb
        self.lines = 0          # строк (для interleave: prod(g_old[1:]))
        self.rows_old = 0       # строк по ne[1] исходного
        self.outer = 1          # внешние измерения (ne[2]*...) для append
        self.nbytes_old = 0
        self.nbytes_new = 0


def build_spec(name: str, t, old_n: int, delta: int, axes: Set[int]) -> TSpec:
    g = tuple(int(x) for x in t.shape)
    be, bb = quant_info(t.tensor_type)
    is_f = t.tensor_type in (GGMLQuantizationType.F32, GGMLQuantizationType.F16,
                             GGMLQuantizationType.BF16, GGMLQuantizationType.F64)
    itemsize = bb if is_f else 1
    sp = TSpec()
    sp.name, sp.g_old, sp.qtype, sp.itemsize = name, g, t.tensor_type, itemsize
    sp.nbytes_old = int(t.n_bytes)
    if not axes:
        sp.kind, sp.g_new, sp.nbytes_new = "plain", g, sp.nbytes_old
        return sp
    if len(g) == 1:
        if is_f:
            sp.kind, sp.delta = "append1d", delta
            sp.g_new = (g[0] + delta,)
            sp.nbytes_new = sp.nbytes_old + delta * itemsize
            return sp
        if delta % be != 0:
            die(f"тензор {name}: delta={delta} не кратна block_size={be} "
                f"({t.tensor_type.name}); используйте delta, кратную 256")
        sp.kind, sp.delta = "append1d", delta
        sp.g_new = (g[0] + delta,)
        sp.nbytes_new = sp.nbytes_old + (delta // be) * bb
        return sp

    axis0 = 0 in axes
    axis1 = 1 in axes
    if axis0 and is_f:
        pass
    elif axis0 and delta % be != 0:
        die(f"тензор {name}: delta={delta} не кратна block_size={be} "
            f"({t.tensor_type.name}) для расширения по ne[0]; "
            f"используйте delta, кратную 256")
    sp.delta = delta if (axis0 or axis1) else 0
    if not (axis0 or axis1):
        sp.kind, sp.g_new, sp.nbytes_new = "plain", g, sp.nbytes_old
        return sp

    d0 = g[0] + (delta if axis0 else 0)
    d1 = g[1] + (delta if axis1 else 0)
    sp.g_new = (d0, d1) + g[2:]
    sp.old_lb = g[0] // be * bb if not is_f else g[0] * itemsize
    sp.z_lb = (delta // be * bb) if (axis0 and not is_f) else \
              (delta * itemsize if axis0 else 0)
    sp.new_lb = sp.old_lb + sp.z_lb
    sp.rows_old = g[1]
    sp.outer = 1
    for x in g[2:]:
        sp.outer *= x
    if axis0 and axis1:
        sp.kind = "both"
        sp.lines = sp.rows_old * sp.outer
        sp.nbytes_new = (sp.rows_old + delta) * sp.new_lb * sp.outer
    elif axis0:
        sp.kind = "interleave"
        sp.lines = sp.rows_old * sp.outer
        sp.nbytes_new = sp.lines * sp.new_lb
    else:
        sp.kind = "append"
        sp.nbytes_new = sp.outer * (sp.rows_old + delta) * sp.old_lb
    # контроль согласованности геометрии (для квантов байты считаются блоками)
    if is_f:
        vol = itemsize
        for x in sp.g_new:
            vol *= x
    else:
        vol = 1
        for x in sp.g_new[1:]:
            vol *= x
        vol *= sp.g_new[0] // be * bb
    if sp.nbytes_new != vol:
        die(f"внутренняя ошибка геометрии тензора {name}: "
            f"{sp.nbytes_new} != {vol}")
    return sp


def build_plan(reader: GGUFReader, old_n: int, delta: int,
               extra: Dict[str, Set[int]], allow_unknown: bool):
    specs: List[TSpec] = []
    warns: List[str] = []
    unknown: List[str] = []
    n0 = n1 = 0
    for t in reader.tensors:
        g = tuple(int(x) for x in t.shape)
        name = t.name
        suf = tensor_suffix(name)
        entry = EXPANSION_TABLE.get(suf)
        axes: Set[int] = set()
        if entry is not None:
            for i in entry:
                if i < len(g) and g[i] == old_n:
                    axes.add(i)
                elif i < len(g):
                    warns.append(f"{name}: ось {i} по таблице, но размер "
                                 f"{g[i]} != n_embd {old_n} — ось пропущена")
        if suf in extra:
            for i in extra[suf]:
                if i < len(g) and g[i] == old_n:
                    axes.add(i)
        if entry is None and not axes:
            if len(g) == 1 and name.endswith("norm.weight") and g[0] == old_n:
                axes.add(0)
            elif any(d == old_n for d in g):
                unknown.append(f"{name} {g}")
        sp = build_spec(name, t, old_n, delta, axes)
        if sp.kind == "interleave" or (sp.kind == "both" and sp.z_lb):
            n0 += 1
        if sp.kind == "append":
            n1 += 1
        specs.append(sp)
    if unknown and not allow_unknown:
        die("найдены тензоры с измерением n_embd, отсутствующие в таблице "
            "расширения — продолжение дало бы несогласованную модель:\n  "
            + "\n  ".join(unknown)
            + "\n  добавьте их через --expand 'суффикс:оси' (например "
              "--expand 'attn_q_a.weight:0') или повторите с --allow-unknown")
    for u in unknown:
        warns.append(f"{u} — не расширен (--allow-unknown)")
    return specs, warns, n0, n1


# ---------- потоковая генерация байтов выходного тензора ----------

def zero_pieces(zbuf: np.ndarray, total: int):
    while total > 0:
        n = min(total, zbuf.nbytes)
        yield zbuf[:n]
        total -= n


def slice_chunks(arr: np.ndarray, total: int, chunk: int = CHUNK_BYTES):
    i = 0
    while i < total:
        j = min(i + chunk, total)
        yield arr[i:j]
        i = j


def gen_chunks(raw: np.ndarray, sp: TSpec, zbuf: np.ndarray):
    """Байты выходного тензора в точном порядке файла (лениво, чанками)."""
    if sp.kind == "plain":
        yield from slice_chunks(raw, sp.nbytes_old)
        return
    if sp.kind == "append1d":
        yield from slice_chunks(raw, sp.nbytes_old)
        yield from zero_pieces(zbuf, sp.nbytes_new - sp.nbytes_old)
        return
    if sp.kind in ("interleave", "both"):
        # [строка i | нулевые блоки] для каждой строки: батчами через буфер
        lb, zb = sp.old_lb, sp.z_lb
        per = max(1, CHUNK_BYTES // max(1, lb + zb))
        raw2d = raw.reshape(sp.lines, lb)
        for i in range(0, sp.lines, per):
            n = min(per, sp.lines - i)
            buf = np.empty(n * (lb + zb), dtype=np.uint8)
            b2 = buf.reshape(n, lb + zb)
            b2[:, :lb] = raw2d[i:i + n]
            if zb:
                b2[:, lb:] = 0
            yield buf
        if sp.kind == "both":
            yield from zero_pieces(zbuf, sp.delta * sp.new_lb * sp.outer)
        return
    # append: по внешним срезам (эксперты) — старые строки + delta нулевых строк
    blk_old = sp.rows_old * sp.old_lb
    for o in range(sp.outer):
        base = o * blk_old
        yield from slice_chunks(raw[base:base + blk_old], blk_old)
        yield from zero_pieces(zbuf, sp.delta * sp.old_lb)


# ---------- метаданные ----------

def copy_metadata(reader: GGUFReader, writer: GGUFWriter,
                  overrides: Dict[str, Tuple[object, GGUFValueType]]) -> List[str]:
    """Перенос KV, кроме GGUF.*, general.architecture (у конструктора writer)
    и *.embedding_length (перезаписывается). Выравнивание файла сохраняется."""
    failed: List[str] = []
    al = reader.get_field("general.alignment")
    if al is not None:
        try:
            writer.set_alignment(int(al.contents()))
        except Exception:
            pass
    for name, f in reader.fields.items():
        if name in overrides or name.startswith("GGUF.") or name == "general.architecture":
            continue
        if name.endswith(".embedding_length"):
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
                writer.add_key_value(name, val, f.types[0], sub_type=f.types[1])
            else:
                writer.add_key_value(name, val, f.types[0])
        except Exception:
            failed.append(name)
    for name, (val, vtype) in overrides.items():
        writer.add_key_value(name, val, vtype)
    return failed


# ---------- запись ----------

def write_output(tmp_path: str, in_path: str, arch: str, specs: List[TSpec],
                 new_n: int, overrides: Dict[str, Tuple[object, GGUFValueType]]) -> List[str]:
    reader = GGUFReader(in_path)
    tmap = {t.name: t for t in reader.tensors}
    writer = GGUFWriter(tmp_path, arch)
    failed = copy_metadata(reader, writer, overrides)
    for key in (f"{arch}.embedding_length",):
        if key in failed:
            die(f"критическое поле метаданных не скопировано: {key}")

    # регистрация tensor info (форма/тип/байты), данные пишем сами чанками
    for sp in specs:
        t = tmap[sp.name]
        # raw_shape по правилам gguf-py: numpy-порядок; для квантов последняя
        # ось передаётся в БАЙТАХ строки (writer конвертирует сам)
        if t.data.dtype in (np.uint8, np.int8):
            be, bb = quant_info(sp.qtype)
            raw_shape = tuple(reversed(sp.g_new[1:])) + (sp.g_new[0] // be * bb,)
            dt = np.uint8
        else:
            raw_shape = tuple(reversed(sp.g_new))
            dt = {GGMLQuantizationType.F32: np.float32,
                  GGMLQuantizationType.F16: np.float16,
                  GGMLQuantizationType.BF16: np.uint16,
                  GGMLQuantizationType.F64: np.float64}.get(sp.qtype, np.float32)
        writer.add_tensor_info(sp.name, raw_shape, dt, sp.nbytes_new,
                               raw_dtype=sp.qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    fp = writer.fout[0]
    writer.write_padding(fp, fp.tell())
    zbuf = np.zeros(ZBUF_BYTES, dtype=np.uint8)
    for sp in specs:
        t = tmap[sp.name]
        raw = t.data if t.data.dtype == np.uint8 else t.data.view(np.uint8)
        raw = raw.reshape(-1)
        written = 0
        for piece in gen_chunks(raw, sp, zbuf):
            fp.write(piece)
            written += piece.nbytes if isinstance(piece, np.ndarray) else len(piece)
        if written != sp.nbytes_new:
            die(f"тензор {sp.name}: записано {written} байт вместо {sp.nbytes_new}")
        writer.write_padding(fp, sp.nbytes_new)
    writer.flush()
    writer.close()
    return failed


# ---------- проверка результата ----------

def md5_stream(pieces) -> str:
    h = hashlib.md5()
    for p in pieces:
        h.update(memoryview(p) if isinstance(p, np.ndarray) else p)
    return h.hexdigest()


def verify_output(out_path: str, in_path: str, arch: str, specs: List[TSpec],
                  new_n: int) -> Tuple[bool, List[str]]:
    msgs: List[str] = []
    ok = True
    r_in = GGUFReader(in_path)
    r_out = GGUFReader(out_path)
    min_map = {t.name: t for t in r_in.tensors}
    mout = {t.name: t for t in r_out.tensors}
    el = kv(r_out, f"{arch}.embedding_length")
    if el != new_n:
        ok = False
        msgs.append(f"{arch}.embedding_length = {el}, ожидалось {new_n}")
    zbuf = np.zeros(ZBUF_BYTES, dtype=np.uint8)
    for sp in specs:
        ti, to = min_map.get(sp.name), mout.get(sp.name)
        if to is None:
            ok = False
            msgs.append(f"{sp.name}: отсутствует в выходном файле")
            continue
        g_out = tuple(int(x) for x in to.shape)
        if g_out != sp.g_new:
            ok = False
            msgs.append(f"{sp.name}: форма {g_out}, ожидалось {sp.g_new}")
            continue
        raw_in = ti.data if ti.data.dtype == np.uint8 else ti.data.view(np.uint8)
        raw_in = raw_in.reshape(-1)
        raw_out = to.data if to.data.dtype == np.uint8 else to.data.view(np.uint8)
        raw_out = raw_out.reshape(-1)
        if md5_stream(gen_chunks(raw_in, sp, zbuf)) != \
                md5_stream(slice_chunks(raw_out, sp.nbytes_new)):
            ok = False
            msgs.append(f"{sp.name}: байты не совпали с ожидаемой структурой")
    return ok, msgs


# ---------- основной поток ----------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Расширение ширины модели (n_embd) квантованного GGUF "
                    "без деквантования; zero-init widening (Net2Net/LLaMA Pro)")
    ap.add_argument("input", help="исходный GGUF")
    ap.add_argument("-o", "--output", help="выходной GGUF (по умолчанию <input>.embd<N>.gguf)")
    ap.add_argument("--in-place", action="store_true", help="заменить исходный файл результатом")
    ap.add_argument("--add", type=int, help="на сколько увеличить n_embd")
    ap.add_argument("--target", type=int, help="довести n_embd до абсолютного значения")
    ap.add_argument("--align", type=int, help="довести n_embd до кратности этому числу")
    ap.add_argument("--expand", action="append", default=[],
                    help="дополнить таблицу расширения: 'суффикс:оси', "
                         "например --expand 'attn_q_a.weight:0' (можно несколько)")
    ap.add_argument("--allow-unknown", action="store_true",
                    help="не падать на неизвестных тензорах с измерением n_embd "
                         "(они останутся нерасширенными)")
    ap.add_argument("--no-verify", action="store_true", help="пропустить побайтовую проверку")
    ap.add_argument("--dry-run", action="store_true", help="показать план и выйти, ничего не писать")
    args = ap.parse_args()

    if args.add is None and args.target is None and args.align is None:
        die("укажите --add / --target / --align (см. --help)")

    in_path = os.path.abspath(args.input)
    if not os.path.isfile(in_path):
        die(f"файл не найден: {in_path}")
    if args.in_place:
        out_path = in_path
        tmp_path = in_path + ".widthext.tmp"
    else:
        out_path = os.path.abspath(args.output) if args.output else None
        tmp_path = out_path
        if out_path and out_path == in_path:
            die("выход совпадает со входом; используйте --in-place или другой -o")

    old_size = os.path.getsize(in_path)
    log(f"вход : {in_path} ({fmt_size(old_size)})")
    reader = GGUFReader(in_path)
    arch = kv(reader, "general.architecture")
    if not arch:
        die("в файле нет general.architecture")
    old_n = kv(reader, f"{arch}.embedding_length")
    te = next((t for t in reader.tensors if t.name == "token_embd.weight"), None) or \
         next((t for t in reader.tensors if "token_embd" in t.name and "norm" not in t.name), None)
    if te is None:
        die("не найден тензор token_embd.weight")
    te_g = tuple(int(x) for x in te.shape)
    if old_n is None:
        old_n = te_g[0]
        warn(f"{arch}.embedding_length не задан, взято из token_embd: {old_n}")
    old_n = int(old_n)
    if te_g[0] != old_n:
        die(f"token_embd ne[0]={te_g[0]} != embedding_length={old_n} — файл некорректен")

    cur = old_n
    delta = 0
    if args.add is not None:
        if args.add <= 0:
            die("--add должно быть > 0")
        delta = max(delta, args.add)
    if args.target is not None:
        if args.target <= cur:
            die(f"--target {args.target} <= текущей ширины {cur}")
        delta = max(delta, args.target - cur)
    if args.align is not None:
        if args.align < 1:
            die("--align должно быть >= 1")
        tgt = ((cur + args.align - 1) // args.align) * args.align
        delta = max(delta, tgt - cur)
    new_n = cur + delta

    extra: Dict[str, Set[int]] = {}
    for item in args.expand:
        try:
            suf, axs = item.split(":", 1)
            axes = {int(a) for a in axs.split(",") if a.strip() != ""}
            if not axes or min(axes) < 0 or max(axes) > 1:
                raise ValueError
        except ValueError:
            die(f"--expand {item!r}: ожидается формат 'суффикс:0' или 'суффикс:0,1'")
        extra[suf.strip()] = axes

    specs, warns, n0, n1 = build_plan(reader, old_n, delta, extra, args.allow_unknown)
    added = sum(sp.nbytes_new - sp.nbytes_old for sp in specs)
    layers = sorted({tensor_suffix(sp.name) for sp in specs
                     if sp.name.startswith("blk.") and sp.kind != "plain"})
    log(f"n_embd: {old_n} -> {new_n} (+{delta}); суффиксы с расширением: "
        f"{len(layers)} (по ne[0]: {n0}, по ne[1]: {n1})")
    for w in warns:
        warn(w)

    print("=" * 70)
    print(f"  СТАРЫЙ n_embd : {old_n}")
    print(f"  НОВЫЙ  n_embd : {new_n}")
    print(f"  >>> ЗАДАЙ ЭТО ЗНАЧЕНИЕ: embedding_length / n_embd = {new_n}")
    print(f"      (в конфиге дообучения, либо для согласования моделей перед merge)")
    print(f"  добавлено нулевых блоков/строк: {fmt_size(added)} "
          f"(квантизация существующих весов не менялась)")
    print("=" * 70)
    if args.dry_run:
        log("dry-run: выход не записан")
        return

    if out_path is None:
        out_path = os.path.splitext(in_path)[0] + f".embd{new_n}.gguf"
        tmp_path = out_path

    overrides: Dict[str, Tuple[object, GGUFValueType]] = {}
    for name, f in reader.fields.items():
        if name.endswith(".embedding_length"):
            vt = f.types[0] if f.types and f.types[0] in (
                GGUFValueType.UINT32, GGUFValueType.INT32,
                GGUFValueType.UINT64, GGUFValueType.INT64) else GGUFValueType.UINT32
            overrides[name] = (new_n, vt)
    failed = write_output(tmp_path, in_path, arch, specs, new_n, overrides)

    if not args.no_verify:
        ok, vmsgs = verify_output(tmp_path, in_path, arch, specs, new_n)
        if not ok:
            die("проверка выходного файла не прошла:\n  " + "\n  ".join(vmsgs)
                + ("\nисходный файл НЕ заменён" if args.in_place else ""))
        log(f"проверка пройдена: {len(specs)} тензоров, байт-точность подтверждена")

    if args.in_place:
        reader = tmap = te = None
        gc.collect()
        safe_replace(tmp_path, in_path)

    new_size = os.path.getsize(in_path if args.in_place else out_path)
    delta_sz = new_size - old_size
    print("=" * 70)
    print(f"  ГОТОВО: {out_path}")
    print(f"  размер: {fmt_size(old_size)} -> {fmt_size(new_size)} "
          f"({'+' if delta_sz >= 0 else ''}{fmt_size(delta_sz)})")
    print(f"  НОВЫЙ n_embd = {new_n}  <<<<< ЗАДАЙ ЭТО ЗНАЧЕНИЕ")
    print("  новые нейроны нулевые (zero-init widening): функция модели не изменена;")
    print("  чтобы ширина стала полезной — дообучение (LLaMA Pro / Net2Net практика).")
    print("=" * 70)
    if failed:
        warn(f"не скопированы некритичные KV: {failed}")
    log(f"проверка: llama-cli -m {out_path} -p \"тест\" -n 16")


if __name__ == "__main__":
    main()
