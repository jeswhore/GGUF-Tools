#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_fastlane.py — таргетное ускорение GGUF без draft и truncate.

Ботлнеки, в которые бьёт скрипт (по анализу активного трафика на токен):
  1. Инородные/мёртвые блоки — синтетические блоки-доноры (hc-нормы — одна
     константа, все hc-проекции нулевые). Переводятся в точный passthrough
     (hc-нормы = -1, гамма 0), опционально удаляются (--drop-dead-blocks):
     их вклад в выход ровно 0, поэтому это dead-code elimination.
  2. Нулевые тензоры (scale-based типов) переписываются в TQ1_0 — де квант
     даёт ровно те же нули.
  3. F32 -> F16 только при бит-точном round-trip.
  4. Генерируется OUT-fast.cmd: запуск с тюнингом (физические ядра, flash
     attention, KV q8_0, GPU-гибрид).

Качество: живые тензоры переносятся байт-в-байт (selftest доказывает
эквивалентность); нейтрализация блоков убирает только инородные добавки.
Число тензоров по умолчанию не меняется (--drop-dead-blocks — явно).

Использование:
  python gguf_fastlane.py input.gguf -o output.gguf
  python gguf_fastlane.py input.gguf -o output.gguf --drop-dead-blocks --selftest
  python gguf_fastlane.py input.gguf --report
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType, GGML_QUANT_SIZES
    from gguf.quants import dequantize, quantize as gguf_quantize
except ImportError:
    sys.exit("нет пакета gguf: pip install gguf")

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

SCALE_BASED = {GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16,
               GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q4_1, GGMLQuantizationType.Q5_0,
               GGMLQuantizationType.Q5_1, GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q2_K,
               GGMLQuantizationType.Q3_K, GGMLQuantizationType.Q4_K, GGMLQuantizationType.Q5_K,
               GGMLQuantizationType.Q6_K, GGMLQuantizationType.TQ1_0, GGMLQuantizationType.TQ2_0,
               GGMLQuantizationType.MXFP4}

HC_ZERO_SUFFIXES = ("hc_attn_up.weight", "hc_ffn_up.weight",
                    "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight")
HC_NORM_SUFFIXES = ("hc_attn_norm.weight", "hc_ffn_norm.weight")

def log(msg: str) -> None:
    print(f"[fastlane] {msg}")

def warn(msg: str) -> None:
    print(f"[fastlane] ПРЕДУПРЕЖДЕНИЕ: {msg}")

def die(msg: str) -> None:
    print(f"[fastlane] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)

def load(path: str):
    if not os.path.isfile(path):
        die(f"файл не найден: {path}")
    reader = GGUFReader(path)
    return reader, {t.name: t for t in reader.tensors}

def kv(reader: GGUFReader, key: str):
    f = reader.get_field(key)
    return f.contents() if f else None

def norm_shape(t) -> Tuple[int, ...]:
    s = tuple(int(x) for x in t.shape)
    while len(s) > 1 and s[-1] == 1:
        s = s[:-1]
    return s

def add_raw(writer: GGUFWriter, name: str, t) -> None:
    g = tuple(int(x) for x in t.shape)
    data = np.ascontiguousarray(t.data)
    if data.dtype in (np.uint8, np.int8):
        be, bb = GGML_QUANT_SIZES[t.tensor_type]
        raw_shape = tuple(reversed(g[1:])) + (g[0] // be * bb,)
    else:
        raw_shape = tuple(reversed(g))
    writer.add_tensor(name, data, raw_shape=raw_shape, raw_dtype=t.tensor_type)

def copy_metadata(reader: GGUFReader, writer: GGUFWriter,
                  overrides: Dict[str, Tuple[object, GGUFValueType, Optional[GGUFValueType]]]) -> List[str]:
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


# ---------- модель ----------

def model_hparams(reader, tmap) -> dict:
    arch = kv(reader, "general.architecture")
    blocks: Dict[int, List[str]] = {}
    for name in tmap:
        m = BLK_RE.match(name)
        if m:
            blocks.setdefault(int(m.group(1)), []).append(name)
    n_all = int(kv(reader, f"{arch}.block_count") or 0)
    nextn_layers = int(kv(reader, f"{arch}.nextn_predict_layers") or 0)
    return {"arch": arch, "blocks": blocks, "n_all": n_all,
            "n_layer": n_all - nextn_layers, "nextn_layers": nextn_layers,
            "used": int(kv(reader, f"{arch}.expert_used_count") or 0),
            "n_exp": int(kv(reader, f"{arch}.expert_count") or 0),
            "kv_heads": int(kv(reader, f"{arch}.attention.head_count_kv") or 0),
            "k_dim": int(kv(reader, f"{arch}.attention.key_length") or 0),
            "v_dim": int(kv(reader, f"{arch}.attention.value_length")
                         or int(kv(reader, f"{arch}.attention.key_length") or 0))}

def dequant_values(t) -> Optional[np.ndarray]:
    tt = t.tensor_type
    raw = np.ascontiguousarray(t.data)
    if tt in (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
        return raw.astype(np.float32).reshape(-1)
    if tt not in SCALE_BASED:
        return None
    return dequantize(raw.reshape(-1), tt)



def dequant_is_zero(t, max_bytes: int = 64 * 2**20) -> bool:
    """Точно нулевые значения: быстрый путь — нулевые байты (scale-based типы);
    иначе де квант (реквант нулей мог пройти через 0/0 и оставить мусорные байты
    при d=0 — значения всё равно ровно 0)."""
    if t.tensor_type not in SCALE_BASED:
        return False
    raw = np.ascontiguousarray(t.data)
    if not raw.any():
        return True
    if raw.nbytes > max_bytes:
        return False
    d = dequant_values(t)
    return d is not None and bool(np.all(d == 0.0))

def n_attn_layers(hp: dict) -> int:
    n = 0
    for i in range(hp["n_layer"]):
        names = hp["blocks"].get(i, [])
        if any(n.endswith(".ssm_out.weight") for n in names):
            continue
        if any(n.startswith(f"blk.{i}.attn_") for n in names):
            n += 1
    return n


# ---------- синтетические (инородные) блоки ----------

def synthetic_blocks(reader, tmap, hp) -> Dict[int, float]:
    """Блоки-доноры адаптированного слияния: все hc-проекции нулевые,
    hc-нормы — одна константа (одинаковая в attn- и ffn-нормах блока).
    Возвращает {индекс блока: константа}. -1 = уже passthrough."""
    out: Dict[int, float] = {}
    if not any(name.split(".", 2)[-1].startswith("hc_") for name in tmap):
        return out
    for i in range(hp["n_layer"]):
        names = hp["blocks"].get(i, [])
        sufs = {n.split(".", 2)[2] for n in names}
        if not set(HC_ZERO_SUFFIXES).issubset(sufs) or not set(HC_NORM_SUFFIXES).issubset(sufs):
            continue
        if not all(dequant_is_zero(tmap[f"blk.{i}.{s}"]) for s in HC_ZERO_SUFFIXES):
            continue
        consts = []
        for s in HC_NORM_SUFFIXES:
            d = dequant_values(tmap[f"blk.{i}.{s}"])
            u = np.unique(d)
            if len(u) != 1:
                consts = []
                break
            consts.append(float(u[0]))
        if len(consts) == 2 and consts[0] == consts[1] and consts[0] in (-1.0, 1.0):
            out[i] = consts[0]
    return out


# ---------- анализ ботлнеков ----------

def analyze(reader, tmap, hp, foreign: set) -> dict:
    groups: Dict[str, float] = {"head": 0.0, "layer": 0.0, "gather": 0.0, "foreign": 0.0,
                                "once": 0.0, "draft": 0.0}
    hot: List[Tuple[float, str]] = []
    for name, t in tmap.items():
        m = BLK_RE.match(name)
        idx = int(m.group(1)) if m else -1
        suf = name.split(".", 2)[2] if m else name
        b = tensor_bytes(t)
        if not m:
            cat = "head" if name == "output.weight" else "once"
        elif idx >= hp["n_layer"]:
            cat = "draft"
        elif idx in foreign:
            cat = "foreign"
            if suf.endswith("_exps.weight") and hp["used"] and hp["n_exp"]:
                b = b * hp["used"] / hp["n_exp"]
        elif suf.endswith("_exps.weight") and hp["used"] and hp["n_exp"]:
            cat = "gather"
            b = b * hp["used"] / hp["n_exp"]
        else:
            cat = "layer"
        groups[cat] += b
        if cat == "layer":
            hot.append((b, name))
    hot.sort(reverse=True)
    n_att = n_attn_layers(hp)
    kv_per_tok = n_att * (hp["kv_heads"] * hp["k_dim"] + hp["kv_heads"] * hp["v_dim"]) * 2
    live = groups["head"] + groups["layer"] + groups["gather"] + kv_per_tok
    speedup = (live + groups["foreign"]) / live if live and groups["foreign"] else 0.0
    return {"groups": groups, "hot": hot, "kv_per_tok": kv_per_tok, "live": live,
            "speedup": speedup,
            "n_att": n_att, "file_gb": sum(tensor_bytes(t) for t in tmap.values()) / 2**30}

def tensor_bytes(t) -> int:
    return int(t.data.nbytes)

def print_report(rep: dict, hp: dict, path: str) -> None:
    g = rep["groups"]
    gb = lambda b: b / 2**30
    log(f"модель: {os.path.basename(path)} | {hp['arch']} | блоков {hp['n_all']} "
        f"(осн. {hp['n_layer']} + nextn {hp['nextn_layers']}) | экспертов {hp['n_exp']}, активно {hp['used']}")
    log("активный трафик на токен генерации:")
    for name, b in (("output-голова (каждый токен)", g["head"]),
                    ("живые слои attn/ssm/hc/shexp/router", g["layer"]),
                    (f"MoE gather ({hp['used']}/{hp['n_exp']})", g["gather"]),
                    (f"KV-кэш f16 ({rep['n_att']} attn-слоёв)", rep["kv_per_tok"]),
                    (f"ИНОРодные блоки (удаляемы): {len(g) and ''}", g["foreign"])):
        log(f"  {name:44s} {gb(b):7.3f} ГБ  {100*b/rep['live']:5.1f} % от живого")
    log(f"  {'ИТОГО живой трафик/токен':44s} {gb(rep['live']):7.3f} ГБ"
        + (f"  (+инородные {gb(g['foreign']):.2f} ГБ/токен — удаление даст ~x{rep['speedup']:.2f})"
           if g["foreign"] else ""))
    log(f"размер файла {rep['file_gb']:.2f} ГБ; draft/MTP {gb(g['draft']):.2f} ГБ, "
        f"одиночные чтения {gb(g['once']):.2f} ГБ")
    log("самые горячие живые тензоры слоёв (ГБ/токен):")
    for b, name in rep["hot"][:6]:
        log(f"  {gb(b):6.3f}  {name}")
    log("эффективная пропускная = ГБ/токен × tok/s; если она << пиковой RAM — "
        "узкое место в compute/потоках, а не в байтах.")

# ---------- преобразования ----------

def slim_zero(writer: GGUFWriter, name: str, t) -> bool:
    tt = t.tensor_type
    if tt == GGMLQuantizationType.TQ1_0 or tt not in SCALE_BASED:
        return False
    raw = np.ascontiguousarray(t.data)
    if raw.dtype not in (np.uint8, np.int8) and raw.dtype != np.float32:
        return False
    if not dequant_is_zero(t):
        return False
    g = norm_shape(t)
    n = int(np.prod(g))
    q = gguf_quantize(np.zeros(n, np.float32), GGMLQuantizationType.TQ1_0)
    be, bb = GGML_QUANT_SIZES[GGMLQuantizationType.TQ1_0]
    if q.dtype in (np.uint8, np.int8):
        raw_shape = tuple(reversed(g[1:])) + (g[0] // be * bb,)
    else:
        raw_shape = tuple(reversed(g))
    writer.add_tensor(name, q, raw_shape=raw_shape, raw_dtype=GGMLQuantizationType.TQ1_0)
    return True

def f32_to_f16_exact(t) -> Optional[np.ndarray]:
    if t.tensor_type != GGMLQuantizationType.F32:
        return None
    data = np.ascontiguousarray(t.data)
    if data.dtype != np.float32:
        return None
    h16 = data.astype(np.float16)
    if not np.array_equal(h16.astype(np.float32), data):
        return None
    return h16


# ---------- основной поток ----------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Lossless-ускорение GGUF: анализ ботлнеков, бит-точные преобразования, оптимальный запуск")
    ap.add_argument("model", help="входной GGUF")
    ap.add_argument("-o", "--output", help="выходной GGUF (по умолчанию <input>-fast.gguf)")
    ap.add_argument("--report", action="store_true", help="только анализ ботлнеков, без записи")
    ap.add_argument("--drop-dead-blocks", action="store_true",
                    help="удалить инородные/мёртвые блоки (вклад ровно 0 — dead-code elimination); "
                         "число тензоров меняется, поэтому по умолчанию выключено")
    ap.add_argument("--selftest", action="store_true",
                    help="де квант-сравнение вход/выход после записи (доказательство эквивалентности)")
    args = ap.parse_args()

    reader, tmap = load(args.model)
    hp = model_hparams(reader, tmap)
    foreign = synthetic_blocks(reader, tmap, hp)
    neutral_now = {i for i, c in foreign.items() if c == -1.0}
    to_fix = {i for i, c in foreign.items() if c != -1.0}
    log(f"инородные блоки: {len(foreign)} (уже passthrough: {len(neutral_now)}, "
        f"требуют нейтрализации: {len(to_fix)})")
    rep = analyze(reader, tmap, hp, set(foreign))
    print_report(rep, hp, args.model)
    if args.report:
        log("report: запись не выполнялась")
        return

    out = args.output or re.sub(r"\.gguf$", "", args.model, flags=re.I) + "-fast.gguf"
    if os.path.abspath(out) == os.path.abspath(args.model):
        die("выход совпадает со входом")

    drop: set = set()
    if args.drop_dead_blocks:
        drop = set(foreign)
        if not drop:
            warn("--drop-dead-blocks: инородных/мёртвых блоков не найдено — удалять нечего")
    elif foreign:
        log(f"для удаления {len(foreign)} инородных блоков (+скорость) передайте --drop-dead-blocks; "
            f"без флага они нейтрализуются в passthrough с сохранением числа тензоров")

    plan: List[Tuple[int, int]] = []
    kept = [i for i in range(hp["n_all"]) if i not in drop]
    for new_i, old_i in enumerate(kept):
        plan.append((old_i, new_i))
    pruned = len(drop) > 0
    old_to_new = dict(plan)

    writer = GGUFWriter(out, hp["arch"])
    overrides: Dict[str, Tuple[object, GGUFValueType, Optional[GGUFValueType]]] = {}
    name = kv(reader, "general.name") or os.path.basename(args.model)
    overrides["general.name"] = (f"{name}·fast", GGUFValueType.STRING, None)
    if pruned:
        overrides[f"{hp['arch']}.block_count"] = (len(kept), GGUFValueType.UINT32, None)
        for key, fld in reader.fields.items():
            if not key.startswith(f"{hp['arch']}.") or fld.types[0] != GGUFValueType.ARRAY or len(fld.types) < 2:
                continue
            try:
                val = fld.contents()
            except Exception:
                continue
            if not isinstance(val, (list, tuple)) or len(val) != hp["n_all"]:
                continue
            overrides[key] = ([val[old] for old, _ in plan], fld.types[0], fld.types[1])
            log(f"KV {key} перестроен под {len(kept)} блоков")
    failed = copy_metadata(reader, writer, overrides)
    for key in ("tokenizer.ggml.tokens", f"{hp['arch']}.block_count", f"{hp['arch']}.embedding_length"):
        if key in failed:
            die(f"критическое поле метаданных не скопировано: {key}")

    n_slim = n_f16 = n_neutral = 0
    neutralized_names: List[str] = []
    for tname, t in tmap.items():
        m = BLK_RE.match(tname)
        if not m:
            add_raw(writer, tname, t)
            continue
        old_i = int(m.group(1))
        if old_i in drop:
            continue
        suf = tname.split(".", 2)[2]
        new_name = tname if not pruned else f"blk.{old_to_new[old_i]}.{suf}"
        if old_i in to_fix and suf in HC_NORM_SUFFIXES:
            g = norm_shape(t)
            writer.add_tensor(new_name, np.full(int(np.prod(g)), -1.0, np.float32),
                              raw_shape=tuple(reversed(g)), raw_dtype=GGMLQuantizationType.F32)
            n_neutral += 1
            neutralized_names.append(new_name)
            continue
        if slim_zero(writer, new_name, t):
            n_slim += 1
            continue
        h = f32_to_f16_exact(t)
        if h is not None:
            g = norm_shape(t)
            writer.add_tensor(new_name, h, raw_shape=tuple(reversed(g)), raw_dtype=GGMLQuantizationType.F16)
            n_f16 += 1
            continue
        add_raw(writer, new_name, t)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    log(f"готово: {out} ({os.path.getsize(out)/2**30:.2f} ГБ); нейтрализовано тензоров: {n_neutral}, "
        f"zero-slim: {n_slim}, F32->F16: {n_f16}, блоков удалено: {len(drop)}")
    if n_neutral:
        log(f"нейтрализация: hc-нормы {len(to_fix)} инородных блоков переведены в -1 (гамма 0) — "
            f"их вклад в выход был инородной добавкой и теперь ровно 0 (устранение деградации, "
            f"живые тензоры не тронуты)")

    cmd_path = re.sub(r"\.gguf$", "", out, flags=re.I) + "-fast.cmd"
    threads = max(1, (os.cpu_count() or 8) // 2)
    with open(cmd_path, "w", encoding="utf-8") as f:
        f.write(f"""@echo off
rem == быстрый запуск {os.path.basename(out)} ==
rem -t = физические ядра (без Hyper-Threading); поправьте под свою машину
set T={threads}
rem == CPU ==
llama-cli -m "{os.path.abspath(out)}" -t %T% -tb %T% -fa on -c 8192 --mlock -b 2048 -ub 512 --cache-type-k q8_0 --cache-type-v q8_0 -p "тест" -n 64
rem == если есть NVIDIA GPU: гибрид (attention на GPU, MoE-эксперты в RAM) ==
rem llama-cli -m "{os.path.abspath(out)}" -ngl 99 --n-cpu-moe 999 -fa on -c 8192 -p "тест" -n 64
rem == замер любых изменений ==
rem llama-bench -m "{os.path.abspath(out)}" -t %T% -fa 0,1
""")
    log(f"команда запуска: {cmd_path}")

    if args.selftest:
        log("selftest: де квант-сравнение вход/выход...")
        r_in, t_in = load(args.model)
        r_out, t_out = load(out)
        same = diff = 0
        for tname, t in t_out.items():
            m = BLK_RE.match(tname)
            if pruned and m:
                old_i = next((o for o, n2 in plan if n2 == int(m.group(1))), None)
                src = t_in.get(f"blk.{old_i}.{tname.split('.', 2)[2]}") if old_i is not None else None
            else:
                src = t_in.get(tname)
            if src is None:
                warn(f"selftest: нет пары для {tname}")
                diff += 1
                continue
            if src is None:
                warn(f"selftest: нет пары для {tname}")
                diff += 1
                continue
            if tname in neutralized_names:
                d = dequant_values(t)
                ok = d is not None and bool(np.all(d == -1.0))
            elif src.tensor_type == t.tensor_type:
                a = np.ascontiguousarray(src.data).reshape(-1)
                b = np.ascontiguousarray(t.data).reshape(-1)
                ok = a.shape == b.shape and bool(np.array_equal(a, b))
            else:
                da = dequant_values(src)
                db = dequant_values(t)
                ok = (da is not None and db is not None and da.shape == db.shape
                      and bool(np.array_equal(da, db)))
            if ok:
                same += 1
            else:
                diff += 1
                warn(f"selftest: РАЗЛИЧИЕ в {tname}")
        log(f"selftest: {same} тензоров эквивалентны, различий {diff} "
            f"(нейтрализованные hc-нормы: {n_neutral} — ожидаемо -1.0)")
        if diff:
            die("selftest провален")
        log("доказано: выход эквивалентен входу по живым тензорам (lossless)")

if __name__ == "__main__":
    main()
