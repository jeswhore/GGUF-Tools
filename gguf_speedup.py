#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_speedup.py — создаёт НОВЫЙ ускоренный GGUF из переданного в CMD,
оригинальный файл не изменяется.

  python gguf_speedup.py <input.gguf> <output.gguf> [--level fast|faster|max] [...]

ЧТО РЕАЛЬНО ДАЁТ ПРАВКА ФАЙЛА
-----------------------------
Инференс на CPU упирается в пропускную способность памяти: скорость ~ обратна
байтам на вес. Единственная байтовая правка GGUF, которая реально повышает
tok/s, — переквантование в меньшую разрядность. Физику не обмануть: x20 от
правки байт не существует (веса = байты, математика на токен не меняется).
Кратное ускорение ПОВЕРХ этого даёт speculative_decoding.py (ngram-режимы
работают с любым GGUF без черновой модели) — скрипты дополняют друг друга.

УРОВНИ (компромисс скорость / качество):
  fast    Q3_K_M   ~x1.25-1.4 tok/s, потери качества небольшие
  faster  Q3_K_S   ~x1.35-1.5,       потери заметные
  max     Q2_K     ~x1.5-1.8,        потери большие
Точное значение можно задать: --quant Q3_K_S (или IQ3_XS, Q2_K, ...).

Механика: llama-quantize (из llama.cpp) с --allow-requantize, исходник только
читается. Для MoE-моделей без {arch}.expert_count в метаданных скрипт
восстанавливает число экспертов по форме тензоров (ffn_*_exps -> последний
размер, *.experts.* -> первый) и добавляет --override-kv {arch}.expert_count.

Примеры:
  python gguf_speedup.py model-Q4_0.gguf model-Q3_K_M.gguf
  python gguf_speedup.py in.gguf out.gguf --level max
  python gguf_speedup.py in.gguf out.gguf --quant IQ3_XS --keep-embed --dry-run
"""

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

WINGET_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
SYSTEM_LLAMA = Path(r"C:\Windows\System32\llama.cpp")

GGUF_MAGIC = 0x46554747

LEVELS = {
    "fast": "Q3_K_M",
    "faster": "Q3_K_S",
    "max": "Q2_K",
}

# Приблизительно бит на вес — только для честного предупреждения о приросте
QUANT_BITS = {
    "F32": 32.0, "F16": 16.0, "BF16": 16.0, "Q8_0": 8.5, "Q8_1": 9.5,
    "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5, "Q5_0": 5.5, "Q5_1": 6.0,
    "Q4_K_M": 4.85, "Q4_K_S": 4.6, "Q4_0": 4.5, "Q4_1": 5.0, "Q4_0_4_8": 4.6,
    "Q3_K_L": 3.9, "Q3_K_M": 3.9, "Q3_K_S": 3.5, "IQ3_XS": 3.3,
    "IQ3_XXS": 3.06, "IQ3_S": 3.44, "IQ3_M": 3.66,
    "Q2_K": 3.35, "Q2_K_S": 3.0, "IQ2_XS": 2.31, "IQ2_XXS": 2.06,
    "IQ2_S": 2.5, "IQ2_M": 2.7, "IQ1_S": 1.56, "IQ1_M": 1.75,
    "IQ4_NL": 4.5, "IQ4_XS": 4.25,
}

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
    13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
    18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ2_S",
    28: "IQ4_XS", 29: "I8", 30: "I16", 31: "I32", 32: "I64", 33: "F64",
    34: "IQ1_M", 35: "BF16",
}

GGUF_VT = {"u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5,
           "f32": 6, "bool": 7, "str": 8, "arr": 9, "u64": 10, "i64": 11, "f64": 12}

GGUF_VT_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Reader:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("неожиданный конец файла")
        return b

    def _u(self, fmt, n):
        return struct.unpack("<" + fmt, self.raw(n))[0]

    def u8(self):
        return self._u("B", 1)

    def u16(self):
        return self._u("H", 2)

    def u32(self):
        return self._u("I", 4)

    def u64(self):
        return self._u("Q", 8)

    def f32(self):
        return self._u("f", 4)

    def f64(self):
        return self._u("d", 8)

    def string(self):
        n = self.u64()
        return self.raw(n).decode("utf-8", "replace")


def read_value(r, vt):
    """Читает значение метаданных; массивы возвращаются как (тип, длина)."""
    if vt == GGUF_VT["u8"]:
        return r.u8()
    if vt == GGUF_VT["i8"]:
        return struct.unpack("<b", r.raw(1))[0]
    if vt == GGUF_VT["u16"]:
        return r.u16()
    if vt == GGUF_VT["i16"]:
        return struct.unpack("<h", r.raw(2))[0]
    if vt == GGUF_VT["u32"]:
        return r.u32()
    if vt == GGUF_VT["i32"]:
        return struct.unpack("<i", r.raw(4))[0]
    if vt == GGUF_VT["f32"]:
        return r.f32()
    if vt == GGUF_VT["bool"]:
        return bool(r.u8())
    if vt == GGUF_VT["str"]:
        return r.string()
    if vt == GGUF_VT["arr"]:
        et = r.u32()
        n = r.u64()
        if et in GGUF_VT_SIZE:
            r.f.seek(n * GGUF_VT_SIZE[et], 1)
        elif et == GGUF_VT["str"]:
            step = r.f.seek(0, 1)
            for _ in range(n):
                ln = r.u64()
                r.f.seek(ln, 1)
        else:
            raise ValueError("неподдерживаемый тип элемента массива: %d" % et)
        return ("arr", et, n)
    if vt == GGUF_VT["u64"]:
        return r.u64()
    if vt == GGUF_VT["i64"]:
        return struct.unpack("<q", r.raw(8))[0]
    if vt == GGUF_VT["f64"]:
        return r.f64()
    raise ValueError("неизвестный тип метаданных: %d" % vt)


def read_gguf(path):
    """Читает заголовок GGUF: метаданные + описания тензоров (без данных весов)."""
    meta = {}
    tensors = []
    with open(path, "rb", buffering=1 << 22) as f:
        r = Reader(f)
        if r.u32() != GGUF_MAGIC:
            raise ValueError("это не GGUF-файл (нет магии GGUF)")
        version = r.u32()
        if version < 2:
            raise ValueError("GGUF v%d не поддерживается (нужна v2/v3)" % version)
        n_tensors = r.u64()
        n_kv = r.u64()
        for _ in range(n_kv):
            key = r.string()
            vt = r.u32()
            val = read_value(r, vt)
            if not isinstance(val, tuple):
                meta[key] = val
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ttype = r.u32()
            r.u64()
            tensors.append((name, dims, ttype))
    return meta, tensors, version


def gguf_info(path):
    """Сводка: архитектура, доминирующий квант, число экспертов (для MoE)."""
    meta, tensors, version = read_gguf(path)
    arch = str(meta.get("general.architecture", "?"))
    hist = {}
    for _, _, t in tensors:
        hist[t] = hist.get(t, 0) + 1
    dom_id = max(hist, key=hist.get)
    dom = GGML_TYPE_NAMES.get(dom_id, "ggml#%d" % dom_id)

    n_experts = meta.get(arch + ".expert_count")
    n_used = meta.get(arch + ".expert_used_count")
    if n_experts is None:
        # восстановление по формам тензоров
        for name, dims, _ in tensors:
            if name.endswith(".exps") and len(dims) >= 2:
                n_experts = max(n_experts or 0, dims[-1])
            elif ".experts." in name and dims:
                n_experts = max(n_experts or 0, dims[0])
    return {
        "arch": arch,
        "version": version,
        "n_tensors": len(tensors),
        "dominant_type": dom,
        "dominant_type_id": dom_id,
        "dominant_bits": QUANT_BITS.get(dom),
        "expert_count": n_experts,
        "expert_used": n_used,
        "quantization_version": meta.get("general.quantization_version"),
        "hist": hist,
    }


def find_quantize_tool(extra_dir=None):
    name = "llama-quantize.exe" if os.name == "nt" else "llama-quantize"
    cands = []
    if extra_dir:
        cands.append(Path(extra_dir) / name)
    w = shutil.which(name)
    if w:
        cands.append(Path(w))
    if WINGET_DIR.is_dir():
        for pkg in sorted(WINGET_DIR.glob("ggml.llamacpp*")):
            cands.append(pkg / name)
    cands.append(SYSTEM_LLAMA / "build" / "bin" / "Release" / name)
    cands.append(SYSTEM_LLAMA / "build" / "bin" / name)
    for c in cands:
        try:
            if c and c.is_file():
                return str(c)
        except OSError:
            pass
    return None


def human_gb(n_bytes):
    return "%.2f ГБ" % (n_bytes / (1000 ** 3))


def main():
    ap = argparse.ArgumentParser(
        description="Создаёт ускоренную копию GGUF (реквант в меньшую разрядность), "
                    "оригинал не изменяется",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("ЧТО РЕАЛЬНО")[0])
    ap.add_argument("input", help="исходный GGUF (не изменяется)")
    ap.add_argument("output", help="НОВОЕ имя ускоренного GGUF")
    ap.add_argument("--level", default="fast", choices=sorted(LEVELS),
                    help="уровень ускорения (по умолчанию fast=Q3_K_M)")
    ap.add_argument("--quant", default=None,
                    help="точное имя кванта вместо --level, напр. Q3_K_S, IQ3_XS, Q2_K")
    ap.add_argument("--threads", "-t", type=int, default=os.cpu_count() or 4,
                    help="потоки llama-quantize")
    ap.add_argument("--keep-embed", action="store_true",
                    help="не переквантовывать token_embd (сохраняет качество)")
    ap.add_argument("--leave-output-tensor", action="store_true",
                    help="не переквантовывать output.weight (сохраняет качество)")
    ap.add_argument("--force", action="store_true",
                    help="перезаписать существующий output")
    ap.add_argument("--dry-run", action="store_true",
                    help="только показать план, ничего не писать")
    ap.add_argument("--quantize-tool", default=None,
                    help="путь к llama-quantize (иначе автопоиск)")
    args = ap.parse_args()

    inp = Path(args.input)
    outp = Path(args.output)
    if not inp.is_file():
        print("[!] Входной файл не найден: %s" % inp)
        sys.exit(2)
    if inp.resolve() == outp.resolve():
        print("[!] Выход не может совпадать со входом — оригинал не трогаем.")
        sys.exit(2)
    if outp.exists() and not args.force:
        print("[!] Выход уже существует: %s (используйте --force для перезаписи)" % outp)
        sys.exit(2)
    if outp.parent and not outp.parent.is_dir():
        print("[!] Каталог выхода не существует: %s" % outp.parent)
        sys.exit(2)

    print("[i] Чтение заголовка %s ..." % inp.name)
    try:
        info = gguf_info(inp)
    except (ValueError, EOFError, struct.error) as e:
        print("[!] %s" % e)
        sys.exit(2)

    in_size = inp.stat().st_size
    src_bits = info["dominant_bits"]
    print("[i] Вход : %s (%s) | arch=%s | GGUF v%d | тензоров %d"
          % (inp, human_gb(in_size), info["arch"], info["version"], info["n_tensors"]))
    print("[i] Квант источника: %s%s | quantization_version=%s"
          % (info["dominant_type"],
             " (%.2f бит/вес)" % src_bits if src_bits else "",
             info["quantization_version"]))
    if info["expert_count"]:
        print("[i] MoE: experts=%s used=%s"
              % (info["expert_count"], info["expert_used"]))

    target = (args.quant or LEVELS[args.level]).upper()
    tgt_bits = QUANT_BITS.get(target)
    if tgt_bits is None:
        print("[!] Неизвестное имя кванта: %s" % target)
        sys.exit(2)
    if src_bits and tgt_bits >= src_bits:
        print("[!] ВНИМАНИЕ: %s (%.2f бит) не легче источника %s (%.2f бит) — "
              "tok/s не вырастет. Возьмите уровень ниже."
              % (target, tgt_bits, info["dominant_type"], src_bits))

    qz = find_quantize_tool(args.quantize_tool)
    if not qz:
        print("[!] llama-quantize не найден (PATH / winget / --quantize-tool)")
        sys.exit(2)

    # ВАЖНО: у llama-quantize все опции идут ПЕРЕД позиционными аргументами
    cmd = [qz, "--allow-requantize", "--threads", str(args.threads)]
    if args.keep_embed:
        cmd.append("--keep-embed")
    if args.leave_output_tensor:
        cmd.append("--leave-output-tensor")
    if info["expert_count"] and info["arch"] != "?" \
            and info["expert_used"] is not None:
        kv = "%s.expert_count=u32:%d" % (info["arch"], info["expert_count"])
        cmd += ["--override-kv", kv]
        print("[i] Добавляю --override-kv %s (в метаданных не было expert_count)" % kv)
    cmd += [str(inp), str(outp), target]

    print("[i] Квант цели    : %s (%.2f бит/вес), уровень '%s'"
          % (target, tgt_bits, args.level if not args.quant else "--quant"))
    print("[i] Ожидаемый размер выхода: ~%s"
          % human_gb(in_size * tgt_bits / src_bits if src_bits else in_size * tgt_bits / 4.5))
    print("[i] Ожидаемый прирост tok/s на CPU: теор. x%.2f, реалистично x%.2f-%.2f"
          % (src_bits / tgt_bits if src_bits else 1.0,
             (src_bits / tgt_bits) * 0.7 if src_bits else 1.0,
             (src_bits / tgt_bits) * 0.9 if src_bits else 1.0))
    print("[i] Команда:\n    %s" % subprocess.list2cmdline(cmd))

    if args.dry_run:
        print("[i] --dry-run: ничего не записано.")
        return

    t0 = time.time()
    print("[*] Реквантование (исходник только читается, %s может занять десятки минут)..."
          % human_gb(in_size))
    try:
        rc = subprocess.call(cmd)
    except KeyboardInterrupt:
        print("\n[!] Прервано; частичный выход удаляется: %s" % outp)
        try:
            outp.unlink()
        except OSError:
            pass
        sys.exit(130)
    if rc != 0:
        print("[!] llama-quantize завершился с кодом %d; частичный выход удаляется." % rc)
        try:
            outp.unlink()
        except OSError:
            pass
        sys.exit(rc)

    if not outp.is_file():
        print("[!] Файл выхода не создан.")
        sys.exit(3)

    out_size = outp.stat().st_size
    ratio = in_size / out_size if out_size else 0.0
    print("")
    print("[+] Готово за %.0f сек: %s (%s -> %s, -%d%%)"
          % (time.time() - t0, outp, human_gb(in_size), human_gb(out_size),
             round(100 * (1 - out_size / in_size)) if in_size else 0))
    try:
        oinfo = gguf_info(outp)
        print("[+] Выход: arch=%s | доминирующий квант %s | тензоров %d"
              % (oinfo["arch"], oinfo["dominant_type"], oinfo["n_tensors"]))
    except (ValueError, EOFError, struct.error) as e:
        print("[!] Выход прочитан, но заголовок не разобран: %s" % e)
    if ratio:
        print("[~] Реальный предел по байтам: x%.2f (мемория-bound CPU); "
              "реалистичный прирост tok/s ниже теоретического." % ratio)
    print("[i] Оригинал не изменён: %s" % inp)
    print("[i] Дальше кратное ускорение поверх: "
          "python speculative_decoding.py bench -m %s" % outp)


if __name__ == "__main__":
    main()
