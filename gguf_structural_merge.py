#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_structural_merge.py — структурное слияние двух квантованных GGUF (в т.ч. MoE)
БЕЗ деквантования, БЕЗ safetensors, БЕЗ промежуточных файлов/папок.
Выход — один GGUF, пишется потоково, тензор за тензором (RAM ~ размер одного тензора).

Стратегии:
  union  — база целиком + не-слойные уникальные тензоры донора (байт-в-байт).
           Уникальные слои донора пропускаются с подсказкой использовать stack.
  stack  — выбранные слои донора переименовываются (blk.N -> blk.M) и добавляются
           к базе (в конец или через --interleave), block_count обновляется.
           Совместимость слоя = наличие в нём всех обязательных тензоров базы
           с совпадающими формами (гарантирует и равное число экспертов);
           лишние тензоры донора отбрасываются.

Архитектуры могут различаться: метаданные (архитектура, гиперпараметры,
токенизатор, выходная головка) всегда берутся от базовой модели, а совместимость
слоёв определяется по именам/формам тензоров. Флаг --require-same-arch
возвращает старое строгое поведение. Разные токенизаторы (разное число токенов)
проходимы с --force; модели разной ширины (embedding_length) не сливаемы в
принципе — скрипт сообщит об этом отдельной диагностикой.

Требования: pip install gguf numpy
Примеры:
  python gguf_structural_merge.py A.gguf B.gguf -o merged.gguf --strategy stack --dry-run
  python gguf_structural_merge.py A.gguf B.gguf -o merged.gguf --strategy stack --interleave
  python gguf_structural_merge.py A.gguf B.gguf -o merged.gguf --strategy union --base a
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from gguf import GGUFReader, GGUFWriter, GGUFValueType
except ImportError:
    sys.exit("нет пакета gguf: pip install gguf")

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

def log(msg: str) -> None:
    print(f"[merge] {msg}")

def warn(msg: str) -> None:
    print(f"[merge] ПРЕДУПРЕЖДЕНИЕ: {msg}")

def die(msg: str) -> None:
    print(f"[merge] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)


# ---------- чтение ----------

def load(path: str) -> Tuple[GGUFReader, Dict[str, object]]:
    if not os.path.isfile(path):
        die(f"файл не найден: {path}")
    reader = GGUFReader(path)
    tmap = {t.name: t for t in reader.tensors}
    return reader, tmap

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

def suffix_shapes(layers: Dict[int, Dict[str, object]]) -> Dict[str, set]:
    """суффикс тензора -> множество форм по всем слоям базы (база может быть неоднородной)."""
    out: Dict[str, set] = {}
    for lyr in layers.values():
        for suf, t in lyr.items():
            out.setdefault(suf, set()).add(tuple(int(x) for x in t.shape))
    return out


# ---------- запись ----------

def quant_info(tt) -> Optional[Tuple[int, int]]:
    """(элементов в блоке, байт в блоке); для F-типов — (1, размер элемента)."""
    try:
        from gguf import GGMLQuantizationType as Q, GGML_QUANT_SIZES
    except ImportError:
        try:
            from gguf.constants import GGML_QUANT_SIZES
            from gguf import GGMLQuantizationType as Q
        except ImportError:
            return None
    if tt == Q.F32:
        return 1, 4
    if tt in (Q.F16, Q.BF16):
        return 1, 2
    s = GGML_QUANT_SIZES.get(tt)
    if not s:
        return None
    return int(s[0]), int(s[1])

def add_raw(writer: GGUFWriter, name: str, t) -> None:
    """Копия тензора байт-в-байт: исходная квантизация сохраняется полностью.

    ReaderTensor.shape хранится в GGML-порядке (как в файле). gguf-py пишет в
    заголовок ОБРАТНУЮ последовательность ti.shape, а для байтовых данных
    (uint8/int8 — квантованные) трактует последнюю ось raw_shape как БАЙТЫ строки
    и переводит её в элементы, поэтому для квантов последняя ось передаётся
    как bytes(ne0); для F-данных (reader отдаёт float) — просто обратный порядок."""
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

def add_layer(writer: GGUFWriter, layer: Dict[str, object], new_idx: int) -> int:
    n = 0
    for suf, t in layer.items():
        add_raw(writer, f"blk.{new_idx}.{suf}", t)
        n += 1
    return n

def copy_metadata(reader: GGUFReader, writer: GGUFWriter,
                  overrides: Dict[str, Tuple[object, GGUFValueType]]) -> List[str]:
    """Перенос KV-метаданных. Синтетические поля заголовка GGUF.* (version,
    tensor_count, kv_count) и general.architecture (уже добавлен конструктором
    GGUFWriter) не копируются — иначе файл получается битым."""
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
                # сохраняем исходный тип элементов массива: без этого gguf-py
                # выводит int -> INT32 и ломается на UINT64/INT64-массивах > 2^31
                writer.add_key_value(name, val, f.types[0], sub_type=f.types[1])
            else:
                writer.add_key_value(name, val, f.types[0])
        except Exception:
            failed.append(name)
    for name, (val, vtype) in overrides.items():
        writer.add_key_value(name, val, vtype)
    return failed


# ---------- проверки ----------

def tensor_shape(t) -> Tuple[int, ...]:
    return tuple(int(x) for x in t.shape)

def n_tokens(reader: GGUFReader) -> Optional[int]:
    f = reader.get_field("tokenizer.ggml.tokens")
    if f is None:
        return None
    try:
        v = f.contents()
        return len(v) if isinstance(v, (list, tuple)) else None
    except Exception:
        return None

def analyze_vocab(r_base: GGUFReader, t_base, r_donor: GGUFReader, t_donor) -> Tuple[bool, str]:
    """Истинное несовпадение токенизатора — только разное число токенов.
    token_embd вида (n_embd, n_vocab) в GGML-порядке: различие по n_vocab —
    разные словари; различие по n_embd — разная ширина моделей (проверяется отдельно)."""
    a, b = t_base.get("token_embd.weight"), t_donor.get("token_embd.weight")
    if a is not None and b is not None:
        sa, sb = tensor_shape(a), tensor_shape(b)
        if len(sa) >= 2 and len(sb) >= 2 and sa[1] != sb[1]:
            return False, f"число токенов: база {sa[1]} != донор {sb[1]}"
    na, nb = n_tokens(r_base), n_tokens(r_donor)
    if na is not None and nb is not None and na != nb:
        return False, f"tokenizer.ggml.tokens: база {na} != донор {nb}"
    return True, ""

def emb_dims(r_base: GGUFReader, t_base, r_donor: GGUFReader, t_donor) -> Tuple[Optional[int], Optional[int]]:
    """Ширина моделей (embedding_length): из KV или из формы token_embd."""
    out = []
    for r, t in ((r_base, t_base), (r_donor, t_donor)):
        arch = kv(r, "general.architecture")
        v = kv(r, f"{arch}.embedding_length") if arch else None
        if v is None:
            te = t.get("token_embd.weight")
            v = tensor_shape(te)[0] if te is not None and len(te.shape) >= 1 else None
        out.append(int(v) if v is not None else None)
    return out[0], out[1]

def layer_core_and_shapes(layers_a: Dict[int, Dict[str, object]]):
    """Обязательный набор суффиксов (есть в каждом слое базы) и формы всех суффиксов."""
    sufs = [set(lyr) for lyr in layers_a.values()]
    core = set.intersection(*sufs) if sufs else set()
    return core, suffix_shapes(layers_a)

def check_donor_layer(b_layer: Dict[str, object], core: set, shapes: Dict[str, set]):
    """(ok, причины, оставляемый слой, отброшенные суффиксы).

    Обязательные суффиксы базы должны присутствовать в слое донора с совпадающими
    формами. Прочие суффиксы донора сохраняются, только если их форма встречается
    в базе; лишние (неизвестные базе) отбрасываются, чтобы llama.cpp смог загрузить
    модель под архитектурой базы."""
    reasons: List[str] = []
    kept: Dict[str, object] = {}
    dropped: List[str] = []
    for suf in sorted(core):
        t = b_layer.get(suf)
        if t is None:
            reasons.append(f"{suf}: отсутствует в слое донора")
        elif tuple(int(x) for x in t.shape) not in shapes[suf]:
            reasons.append(f"{suf}: форма {tuple(int(x) for x in t.shape)} "
                           f"не встречается в базе {sorted(shapes[suf])}")
    for suf, t in b_layer.items():
        shape = tuple(int(x) for x in t.shape)
        if suf in core:
            kept[suf] = t
        elif suf in shapes and shape in shapes[suf]:
            kept[suf] = t
        else:
            dropped.append(suf)
    return (not reasons), reasons, kept, dropped


# ---------- стратегии ----------

def plan_stack(layers_a, layers_b, args):
    core, shapes = layer_core_and_shapes(layers_a)
    a_ids = sorted(layers_a)
    lo = args.stack_from if args.stack_from is not None else min(layers_b)
    hi = args.stack_to if args.stack_to is not None else max(layers_b)
    b_ids = [i for i in sorted(layers_b) if lo <= i <= hi]

    order: List[Tuple[str, int]] = []
    skipped: Dict[int, List[str]] = {}
    dropped: Dict[int, List[str]] = {}
    kept: Dict[int, Dict[str, object]] = {}
    b_ok = []
    for i in b_ids:
        ok, reasons, layer_kept, layer_dropped = check_donor_layer(layers_b[i], core, shapes)
        if ok:
            b_ok.append(i)
            kept[i] = layer_kept
            if layer_dropped:
                dropped[i] = layer_dropped
        else:
            skipped[i] = reasons

    if args.interleave:
        ai, bi = 0, 0
        while ai < len(a_ids) or bi < len(b_ok):
            if ai < len(a_ids):
                order.append(("a", a_ids[ai])); ai += 1
            if bi < len(b_ok):
                order.append(("b", b_ok[bi])); bi += 1
    else:
        order = [("a", i) for i in a_ids] + [("b", i) for i in b_ok]
    return order, skipped, dropped, kept

def plan_union(layers_a, layers_b, other_a, other_b):
    taken_other = [n for n in other_b if n not in other_a]
    b_layer_ids = sorted(layers_b)
    return taken_other, b_layer_ids


# ---------- основной поток ----------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Структурное байт-точное слияние двух квантованных GGUF (MoE ok), без деквантования")
    ap.add_argument("model_a", help="первый GGUF")
    ap.add_argument("model_b", help="второй GGUF")
    ap.add_argument("-o", "--output", required=True, help="выходной GGUF (один файл)")
    ap.add_argument("--base", choices=["a", "b"], default="a",
                    help="какая модель базовая (метаданные, словарь, выходная головка)")
    ap.add_argument("--strategy", choices=["union", "stack"], default="stack")
    ap.add_argument("--stack-from", type=int, default=None, help="первый слой донора для stack")
    ap.add_argument("--stack-to", type=int, default=None, help="последний слой донора для stack")
    ap.add_argument("--interleave", action="store_true",
                    help="чередовать слои базы и донора вместо добавления в конец")
    ap.add_argument("--force", action="store_true",
                    help="разрешить разные токенизаторы (разное число токенов): "
                         "словарь и output будут от базы, качество может деградировать")
    ap.add_argument("--require-same-arch", action="store_true",
                    help="запретить слияние моделей с разными general.architecture")
    ap.add_argument("--dry-run", action="store_true", help="показать план и выйти, ничего не писать")
    args = ap.parse_args()

    path_base, path_donor = args.model_a, args.model_b
    if args.base == "b":
        path_base, path_donor = path_donor, path_base

    log(f"база  : {path_base}")
    log(f"донор : {path_donor}")

    r_base, t_base = load(path_base)
    r_donor, t_donor = load(path_donor)

    arch_base = kv(r_base, "general.architecture")
    arch_donor = kv(r_donor, "general.architecture")
    diff_arch = arch_base != arch_donor
    if diff_arch:
        if args.require_same_arch:
            die(f"разные архитектуры: {arch_base!r} vs {arch_donor!r} "
                f"(запрещено флагом --require-same-arch)")
        warn(f"разные архитектуры: {arch_base!r} (база) vs {arch_donor!r} (донор) — "
             f"продолжаю: архитектура, гиперпараметры, токенизатор и выходная головка "
             f"берутся от базы, совместимость слоёв определяется по формам тензоров")

    tok_ok, tok_why = analyze_vocab(r_base, t_base, r_donor, t_donor)
    if not tok_ok:
        if not args.force:
            die(f"разные токенизаторы ({tok_why}). Структурно слияние возможно: словарь и "
                f"выходная головка возьмутся от базы, но качество почти наверняка деградирует — "
                f"для продолжения передайте --force.")
        warn(f"разные токенизаторы разрешены вручную ({tok_why}): "
             f"словарь и output будут от базы")

    emb_base, emb_donor = emb_dims(r_base, t_base, r_donor, t_donor)
    if emb_base is not None and emb_donor is not None and emb_base != emb_donor:
        die(f"разная ширина моделей: embedding_length базы {emb_base} vs донора {emb_donor}. "
            f"Все тензоры слоёв зависят от ширины, ни один не совпадёт по форме — байт-точное "
            f"слияние без деквантования невозможно в принципе. С деквантованием слияние весов "
            f"моделей разной ширины тоже невозможно: это разные пространства параметров "
            f"(нейрон i базы не соответствует нейрону i донора).\n"
            f"  осмысленные альтернативы:\n"
            f"    - stack-слияние моделей ОДИННАКОВОЙ ширины (fine-tunes одной базы);\n"
            f"    - расширение меньшей модели до ширины большей через обучение (LLaMA Pro / DUS + annealing);\n"
            f"    - дистилляция или ансамбль на уровне инференса (llama-server с двумя моделями).")

    layers_base, other_base = split_layers(t_base)
    layers_donor, other_donor = split_layers(t_donor)
    log(f"слои: база={len(layers_base)}, донор={len(layers_donor)}; "
        f"вне слоёв: база={len(other_base)}, донор={len(other_donor)}")

    overrides: Dict[str, Tuple[object, GGUFValueType]] = {}
    name_a, name_b = kv(r_base, "general.name") or os.path.basename(path_base), \
                     kv(r_donor, "general.name") or os.path.basename(path_donor)
    overrides["general.name"] = (f"{name_a}+{name_b}", GGUFValueType.STRING)

    stats = {"base": 0, "donor": 0}
    skipped_layers: Dict[int, List[str]] = {}

    if args.strategy == "union":
        taken_other, b_ids = plan_union(layers_base, layers_donor, other_base, other_donor)
        if diff_arch and taken_other:
            warn(f"UNION: разные архитектуры — {len(taken_other)} не-слойных тензоров донора "
                 f"пропущено (могут быть несовместимы с архитектурой базы); используйте --strategy stack")
            taken_other = []
        log(f"UNION: донор добавит {len(taken_other)} не-слойных тензоров; "
            f"{len(b_ids)} уникальных слоёв донора пропущены (нужен --strategy stack)")
        plan_summary = f"итог ~ модель базы ({len(layers_base)} слоёв) + {len(taken_other)} тензоров донора"
    else:
        order, skipped_layers, dropped_map, donor_kept = plan_stack(layers_base, layers_donor, args)
        n_b = sum(1 for s, _ in order if s == "b")
        if n_b == 0:
            base_sufs = set().union(*[set(l) for l in layers_base.values()]) if layers_base else set()
            donor_sufs = set().union(*[set(l) for l in layers_donor.values()]) if layers_donor else set()
            common = base_sufs & donor_sufs
            shapes_base = suffix_shapes(layers_base)
            shapes_donor = suffix_shapes(layers_donor)
            clash, match = [], []
            for suf in sorted(common):
                if shapes_base[suf] & shapes_donor[suf]:
                    match.append(suf)
                else:
                    clash.append(suf)
            if common and not match and not (base_sufs - donor_sufs) and not (donor_sufs - base_sufs):
                examples = "\n".join(f"    {suf}: база {sorted(shapes_base[suf])} vs донор {sorted(shapes_donor[suf])}"
                                     for suf in clash[:6])
                extra = "" if emb_base == emb_donor or emb_base is None else \
                    f"\n  ширина (embedding_length): база {emb_base} vs донор {emb_donor}"
                die("ни один слой донора не совместим: набор тензоров идентичен, но все формы "
                    "различаются — модели одной архитектуры разного размера/ширины. Байт-точное "
                    "слияние без деквантования невозможно, с деквантованием слияние весов моделей "
                    "разных размеров тоже невозможно (разные пространства параметров).\n"
                    f"  примеры несовпадений форм:\n{examples}{extra}")
            die("ни один слой донора не совместим с базой — модели структурно слишком разные, "
                "без деквантования слияние невозможно.\n"
                f"  суффиксы только у базы  : {sorted(base_sufs - donor_sufs) or 'нет'}\n"
                f"  суффиксы только у донора: {sorted(donor_sufs - base_sufs) or 'нет'}\n"
                f"  общих суффиксов         : {len(common)} (из них с совпадающими формами: {len(match)})")
        n_dropped = sum(len(v) for v in dropped_map.values())
        plan_summary = (f"итог {len(order)} слоёв (база {len(layers_base)} + донор {n_b}), "
                        f"несовместимых слоёв донора пропущено: {len(skipped_layers)}"
                        + (f", лишних тензоров донора отброшено: {n_dropped}" if n_dropped else ""))
        overrides[f"{arch_base}.block_count"] = (len(order), GGUFValueType.UINT32)
        for lid, reasons in sorted(skipped_layers.items()):
            warn(f"слой донора blk.{lid} пропущен: {reasons[0]}"
                 + (f" (+{len(reasons)-1} ещё)" if len(reasons) > 1 else ""))

    log(plan_summary)
    if args.dry_run:
        log("dry-run: выход не записан")
        return

    writer = GGUFWriter(args.output, arch_base)
    failed = copy_metadata(r_base, writer, overrides)
    for key in ("tokenizer.ggml.tokens", f"{arch_base}.block_count", f"{arch_base}.embedding_length"):
        if key in failed:
            die(f"критическое поле метаданных не скопировано: {key}")

    if args.strategy == "union":
        for name, t in t_base.items():
            add_raw(writer, name, t); stats["base"] += 1
        for name in taken_other:
            add_raw(writer, name, other_donor[name]); stats["donor"] += 1
    else:
        for name, t in other_base.items():
            add_raw(writer, name, t); stats["base"] += 1
        new_idx = 0
        for src, lid in order:
            layer = layers_base[lid] if src == "a" else donor_kept[lid]
            stats["base" if src == "a" else "donor"] += add_layer(writer, layer, new_idx)
            new_idx += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_gb = os.path.getsize(args.output) / 2**30
    log(f"готово: {args.output} ({size_gb:.2f} ГБ); тензоров: "
        f"из базы {stats['base']}, из донора {stats['donor']}")
    log("проверка: llama-cli -m " + args.output + " -p \"тест\" -n 32")

if __name__ == "__main__":
    main()