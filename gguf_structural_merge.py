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

  --adapt — адаптация слоёв донора под архитектуру базы (для stack). Слои базы
           делятся на типы (recurrent/attn); для донорского слоя типа T обязателен
           набор суффиксов представительного слоя базы того же типа. Каждый
           обязательный суффикс добывается так:
             1) copy  — есть в доноре с совпадающей формой: байт-в-байт;
             2) fuse  — целевой fused-тензор базы собирается плоской конкатенацией
                компонент донора (attn_qkv_gate <- [attn_qkv|attn_gate],
                ssm_beta_alpha <- [ssm_beta|ssm_alpha]; порядок из имени целевого
                суффикса); конкатенация по ne1 для 2D = конкатенация строк,
                квантование не трогается;
             3) synth — синтез недостающих тензоров по семантике qwen4exp.cpp:
                hc-гаммы хранятся как (1 + w), вес записи блока = 2*sigmoid(inject),
                поэтому hc_*_norm = -1 (гамма 0: вход миксера и выход блока ровно 0,
                слой — точный passthrough), прочие нормы = 1 (identity RMSNorm),
                проекции = 0; крупные нули пишутся Q2_K (d=0 — точный ноль).
                Перенесённые веса донора сохраняются для последующего дообучения.
           MTP-слой базы (blk с nextn.*) переносится в конец; послойные KV-массивы
           базы длиной block_count (recurrent_layers, compress_ratios, ...) продлеваются
           под итоговый block_count (донорский слой j получает значение val[j]).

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
  python gguf_structural_merge.py A.gguf B.gguf -o merged.gguf --strategy stack --adapt --dry-run
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType
except ImportError:
    sys.exit("нет пакета gguf: pip install gguf")

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

FUSE_MAP = {
    "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
    "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight"),
}
SYNTH_Q2_K_MIN_BYTES = 1 << 20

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

def norm_shape(t) -> Tuple[int, ...]:
    """Форма без хвостовых единичных осей: (2048, 8192, 1, 1) и (2048, 8192) —
    один и тот же тензор, разные писатели GGUF по-разному паддят ранг."""
    s = tuple(int(x) for x in t.shape)
    while len(s) > 1 and s[-1] == 1:
        s = s[:-1]
    return s

def suffix_shapes(layers: Dict[int, Dict[str, object]]) -> Dict[str, set]:
    """суффикс тензора -> множество нормализованных форм по всем слоям базы (база может быть неоднородной)."""
    out: Dict[str, set] = {}
    for lyr in layers.values():
        for suf, t in lyr.items():
            out.setdefault(suf, set()).add(norm_shape(t))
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

def add_fused(writer: GGUFWriter, name: str, comps, out_shape) -> None:
    """Плоская конкатенация байтов компонент: для 2D это конкатенация строк (по ne1),
    для векторов — элементов (по ne0). Квантованные данные не трогаются."""
    parts = [np.ascontiguousarray(c.data).reshape(-1) for c in comps]
    data = parts[0] if len(parts) == 1 else np.concatenate(parts)
    tt = comps[0].tensor_type
    g = tuple(int(x) for x in out_shape)
    if data.dtype in (np.uint8, np.int8):
        be, bb = quant_info(tt)
        raw_shape = tuple(reversed(g[1:])) + (g[0] // be * bb,)
    else:
        raw_shape = tuple(reversed(g))
    writer.add_tensor(name, data, raw_shape=raw_shape, raw_dtype=tt)

def add_synth(writer: GGUFWriter, name: str, shape, kind: str) -> None:
    """Синтез недостающего тензора базы. Семантика из qwen4exp.cpp:
    hc-гаммы хранятся как (1 + w), а вес записи блока = 2*sigmoid(inject) —
    поэтому для отключения ветки hc_*_norm пишется -1 (гамма=0 -> вход миксера 0 ->
    выход блока ровно 0), а не +1 (гамма=2) и не 0 (гамма=1: блок считает и
    добавляет чужой выход с весом 1). Прочие нормы — единицы (identity RMSNorm),
    остальное — нули. Крупные нули пишутся Q2_K (d=0 даёт точный ноль)."""
    g = tuple(int(x) for x in shape)
    n = 1
    for x in g:
        n *= x
    if kind in ("ones", "negones") or n * 4 <= SYNTH_Q2_K_MIN_BYTES:
        val = {"ones": 1.0, "negones": -1.0}.get(kind, 0.0)
        data = np.full(n, val, np.float32)
        writer.add_tensor(name, data, raw_shape=tuple(reversed(g)),
                          raw_dtype=GGMLQuantizationType.F32)
        return
    be, bb = quant_info(GGMLQuantizationType.Q2_K)
    if g[0] % be == 0:
        rows = n // g[0]
        data = np.zeros(rows * (g[0] // be) * bb, np.uint8)
        raw_shape = tuple(reversed(g[1:])) + (g[0] // be * bb,)
        writer.add_tensor(name, data, raw_shape=raw_shape, raw_dtype=GGMLQuantizationType.Q2_K)
        return
    data = np.zeros(n, np.float32)
    writer.add_tensor(name, data, raw_shape=tuple(reversed(g)),
                      raw_dtype=GGMLQuantizationType.F32)

def write_layer(writer: GGUFWriter, actions: Dict[str, tuple], new_idx: int) -> int:
    for suf, act in actions.items():
        name = f"blk.{new_idx}.{suf}"
        if act[0] == "copy":
            add_raw(writer, name, act[1])
        elif act[0] == "fuse":
            add_fused(writer, name, act[1], act[2])
        else:
            add_synth(writer, name, act[1], act[2])
    return len(actions)

def copy_metadata(reader: GGUFReader, writer: GGUFWriter,
                  overrides: Dict[str, Tuple[object, GGUFValueType, Optional[GGUFValueType]]]) -> List[str]:
    """Перенос KV-метаданных. Синтетические поля заголовка GGUF.* (version,
    tensor_count, kv_count) и general.architecture (уже добавлен конструктором
    GGUFWriter) не копируются — иначе файл получается битым.
    overrides: ключ -> (значение, тип, подтип для массивов или None)."""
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
    for name, (val, vtype, sub_type) in overrides.items():
        if sub_type is not None:
            writer.add_key_value(name, val, vtype, sub_type=sub_type)
        else:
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
        elif norm_shape(t) not in shapes[suf]:
            reasons.append(f"{suf}: форма {tuple(int(x) for x in t.shape)} "
                           f"не встречается в базе {sorted(shapes[suf])}")
    for suf, t in b_layer.items():
        shape = norm_shape(t)
        if suf in core:
            kept[suf] = t
        elif suf in shapes and shape in shapes[suf]:
            kept[suf] = t
        else:
            dropped.append(suf)
    return (not reasons), reasons, kept, dropped


# ---------- адаптация донора под архитектуру базы ----------

def layer_type(layer: Dict[str, object]) -> str:
    """'attn' — полноценный attention-слой (раздельные attn_q/k/v), иначе 'recurrent'."""
    return "attn" if "attn_q.weight" in layer else "recurrent"

def mtp_block(layers: Dict[int, Dict[str, object]]) -> Optional[int]:
    for i, lyr in layers.items():
        if any(s.startswith("nextn.") for s in lyr):
            return i
    return None

def representative_required(layers_a: Dict[int, Dict[str, object]],
                            types_a: Dict[int, str]) -> Dict[str, set]:
    """Обязательный набор суффиксов донора: минимальный по составу слой базы каждого типа."""
    req: Dict[str, set] = {}
    for typ in ("recurrent", "attn"):
        sets = [set(lyr) for i, lyr in layers_a.items() if types_a.get(i) == typ]
        if sets:
            req[typ] = min(sets, key=len)
    return req

def fuse_validate(suf: str, comps: List[Optional[object]],
                  target_shapes: set) -> Tuple[bool, Optional[Tuple[int, ...]], str]:
    """Компоненты слияния: одинаковые ne0 и тип данных; итоговая форма должна
    встречаться среди форм этого суффикса в базе."""
    names = FUSE_MAP[suf]
    missing = [n for n, c in zip(names, comps) if c is None]
    if missing:
        return False, None, f"нет компонент {missing}"
    ne0s = {int(c.shape[0]) for c in comps}
    if len(ne0s) != 1:
        return False, None, f"разные ne0 компонент {sorted(ne0s)}"
    tts = {c.tensor_type for c in comps}
    if len(tts) != 1:
        return False, None, f"разные типы данных компонент {sorted(str(t) for t in tts)}"
    ne0 = ne0s.pop()
    tt = comps[0].tensor_type
    if len(comps[0].shape) == 1:
        if any(len(c.shape) != 1 for c in comps):
            return False, None, "смешение 1D и 2D компонент"
        out = (sum(int(c.shape[0]) for c in comps),)
    else:
        info = quant_info(tt)
        if info and info[0] > 1 and ne0 % info[0]:
            return False, None, f"ne0={ne0} не кратен блоку квантования {info[0]}"
        out = (ne0, sum(int(c.shape[1]) for c in comps))
    if out not in target_shapes:
        return False, None, f"форма слияния {out} не встречается в базе {sorted(target_shapes)}"
    return True, out, ""

def adapt_layer_actions(donor_layer: Dict[str, object], required: set,
                        shapes: Dict[str, set]):
    """(ok, причины, действия, потреблённые компоненты fused).

    Действие: ("copy", t) | ("fuse", comps, out_shape) | ("synth", shape, kind).
    Тензоры донора вне обязательного набора отбрасываются (чужие архитектуре базы)."""
    actions: Dict[str, tuple] = {}
    consumed: set = set()
    reasons: List[str] = []
    for suf in sorted(required):
        t = donor_layer.get(suf)
        if t is not None and norm_shape(t) in shapes.get(suf, set()):
            actions[suf] = ("copy", t)
            continue
        if suf in FUSE_MAP:
            comps = [donor_layer.get(c) for c in FUSE_MAP[suf]]
            ok, out, why = fuse_validate(suf, comps, shapes.get(suf, set()))
            if ok:
                actions[suf] = ("fuse", comps, out)
                consumed.update(FUSE_MAP[suf])
                continue
            reasons.append(f"{suf}: слияние невозможно ({why})")
            continue
        if shapes.get(suf):
            shape = sorted(shapes[suf])[0]
            if suf.startswith("hc_") and "norm" in suf:
                kind = "negones"
            elif "norm" in suf:
                kind = "ones"
            else:
                kind = "zeros"
            actions[suf] = ("synth", shape, kind)
            continue
        reasons.append(f"{suf}: отсутствует в доноре и не синтезируется")
    return (not reasons), reasons, actions, consumed


# ---------- стратегии ----------

def plan_stack(layers_a, layers_b, args):
    core, shapes = layer_core_and_shapes(layers_a)
    types_a = {i: layer_type(lyr) for i, lyr in layers_a.items()}
    required = representative_required(layers_a, types_a)
    a_ids = sorted(layers_a)
    lo = args.stack_from if args.stack_from is not None else min(layers_b)
    hi = args.stack_to if args.stack_to is not None else max(layers_b)
    b_ids = [i for i in sorted(layers_b) if lo <= i <= hi]

    order: List[Tuple[str, int]] = []
    skipped: Dict[int, List[str]] = {}
    dropped: Dict[int, List[str]] = {}
    actions_map: Dict[int, Dict[str, tuple]] = {}
    b_ok = []
    counts = {"copy": 0, "fuse": 0, "synth": 0}
    for i in b_ids:
        if args.adapt:
            typ = layer_type(layers_b[i])
            req = required.get(typ)
            if req is None:
                skipped[i] = [f"в базе нет слоёв типа {typ} — не с чем сравнивать"]
                continue
            ok, reasons, actions, consumed = adapt_layer_actions(layers_b[i], req, shapes)
            if ok:
                b_ok.append(i)
                actions_map[i] = actions
                for act in actions.values():
                    counts[act[0]] += 1
                extras = [s for s in layers_b[i] if s not in actions and s not in consumed]
                if extras:
                    dropped[i] = extras
            else:
                skipped[i] = reasons
        else:
            ok, reasons, layer_kept, layer_dropped = check_donor_layer(layers_b[i], core, shapes)
            if ok:
                b_ok.append(i)
                actions_map[i] = {suf: ("copy", t) for suf, t in layer_kept.items()}
                counts["copy"] += len(layer_kept)
                if layer_dropped:
                    dropped[i] = layer_dropped
            else:
                skipped[i] = reasons

    if args.adapt:
        if args.interleave:
            warn("--adapt несовместим с --interleave: чередование ломает ритм слоёв, "
                 "--interleave игнорируется")
        mtp = mtp_block(layers_a)
        main = [i for i in a_ids if i != mtp]
        order = [("a", i) for i in main] + [("b", i) for i in b_ok]
        if mtp is not None:
            order.append(("a", mtp))
            log(f"ADAPT: MTP-слой базы blk.{mtp} перенесён в конец "
                f"(итоговый blk.{len(order)-1}); nextn остаётся последним блоком")
        seq_a = [types_a[i] for i in main]
        seq_b = [layer_type(layers_b[i]) for i in b_ok]
        if seq_a == seq_b:
            log("ADAPT: ритм слоёв донора совпадает с базой — "
                "послойные KV продлеваются зеркально (донор j -> значение val[j])")
        else:
            warn("ритм слоёв донора отличается от базы; послойные KV продлеваются "
                 "зеркально по индексу донора — проверьте recurrent_layers/compress_ratios")
    elif args.interleave:
        ai, bi = 0, 0
        while ai < len(a_ids) or bi < len(b_ok):
            if ai < len(a_ids):
                order.append(("a", a_ids[ai])); ai += 1
            if bi < len(b_ok):
                order.append(("b", b_ok[bi])); bi += 1
    else:
        order = [("a", i) for i in a_ids] + [("b", i) for i in b_ok]
    return order, skipped, dropped, actions_map, counts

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
    ap.add_argument("--adapt", action="store_true",
                    help="привести слои донора к архитектуре базы (для stack): перенос "
                         "совместимого байт-в-байт, сборка fused-тензоров из компонент донора, "
                         "синтез недостающих (нормы=1, проекции=0), MTP-слой в конец, "
                         "продление послойных KV базы")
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

    overrides: Dict[str, Tuple[object, GGUFValueType, Optional[GGUFValueType]]] = {}
    name_a, name_b = kv(r_base, "general.name") or os.path.basename(path_base), \
                     kv(r_donor, "general.name") or os.path.basename(path_donor)
    overrides["general.name"] = (f"{name_a}+{name_b}", GGUFValueType.STRING, None)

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
        order, skipped_layers, dropped_map, donor_actions, adapt_counts = \
            plan_stack(layers_base, layers_donor, args)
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
                        + (f", лишних тензоров донора отброшено: {n_dropped}" if n_dropped else "")
                        + (f"; адаптация: копий {adapt_counts['copy']}, слияний {adapt_counts['fuse']}, "
                           f"синтез {adapt_counts['synth']}" if args.adapt else ""))
        overrides[f"{arch_base}.block_count"] = (len(order), GGUFValueType.UINT32, None)
        for lid, reasons in sorted(skipped_layers.items()):
            warn(f"слой донора blk.{lid} пропущен: {reasons[0]}"
                 + (f" (+{len(reasons)-1} ещё)" if len(reasons) > 1 else ""))
        if args.adapt and n_b:
            if adapt_counts["fuse"]:
                warn("порядок компонент слияния взят из имени целевого тензора: "
                     "attn_qkv_gate=[qkv|gate], ssm_beta_alpha=[beta|alpha]; "
                     "при деградации генерации проверьте FUSE_MAP")
            if adapt_counts["synth"]:
                warn(f"синтезировано {adapt_counts['synth']} тензоров: hc-нормы=-1 (гамма 0, "
                     f"блок-донор = точный passthrough), прочие нормы=1, проекции=0 — "
                     f"перенесённые веса донора активируются только дообучением")
        if len(order) != len(layers_base):
            bc = kv(r_base, f"{arch_base}.block_count")
            for key, fld in r_base.fields.items():
                if not key.startswith(f"{arch_base}.") \
                        or fld.types[0] != GGUFValueType.ARRAY or len(fld.types) < 2:
                    continue
                try:
                    val = fld.contents()
                except Exception:
                    continue
                if not isinstance(val, (list, tuple)) or len(val) != bc:
                    continue
                ext = []
                oob = False
                for src, lid in order:
                    if src == "a" or lid < len(val):
                        ext.append(val[lid])
                    else:
                        ext.append(val[lid % len(val)])
                        oob = True
                overrides[key] = (ext, fld.types[0], fld.types[1])
                log(f"KV {key} продлён: {len(val)} -> {len(ext)}"
                    + (" (с зацикливанием индексов донора)" if oob else ""))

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
            if src == "a":
                actions = {suf: ("copy", t) for suf, t in layers_base[lid].items()}
            else:
                actions = donor_actions[lid]
            stats["base" if src == "a" else "donor"] += write_layer(writer, actions, new_idx)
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