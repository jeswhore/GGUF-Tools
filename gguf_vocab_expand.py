#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_vocab_expand.py — расширение словаря (n_vocab) квантованной GGUF-модели.

БЕЗ деквантования модели, БЕЗ переквантования весов, БЕЗ safetensors и
промежуточных файлов. Все существующие тензоры копируются байт-в-байт с
исходной квантизацией, поэтому размер файла растёт только на добавленные
строки эмбеддингов (а если в модели уже есть свободные строки — не растёт
почти вовсе).

Что делает (стандартная практика расширения словаря, ср. в HF:
tokenizer.add_tokens + model.resize_token_embeddings):
  1. добавляет токены в tokenizer.ggml.tokens / scores / token_type;
  2. расширяет token_embd.weight и output.weight (если есть) новыми строками:
       --init copy (по умолчанию) — байт-точная копия строки-донора (<unk> и
           т.п.): полностью без деквантования, квантизация новой строки =
           исходной;
       --init mean — среднее существующих строк (аналог mean_resizing=True из
           transformers); для типов без квантайзера в gguf-py (IQ1_M и т.п.)
           автоматический откат на copy;
  3. обновляет *.vocab_size в метаданных (если такие ключи есть).

Запись потоковая (тензор за тензором из mmap), RAM ~ размер одного тензора.
Токенизатор, merges и все прочие метаданные сохраняются как были.

Требования: pip install gguf numpy
Примеры:
  python gguf_vocab_expand.py model.gguf --add 256
  python gguf_vocab_expand.py model.gguf --align 256
  python gguf_vocab_expand.py model.gguf --tokens-from donor.gguf
  python gguf_vocab_expand.py model.gguf --target 152192 --init mean
  python gguf_vocab_expand.py model.gguf --add 64 --dry-run
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType, GGML_QUANT_SIZES, TokenType
except ImportError:
    sys.exit("нет пакета gguf: pip install gguf")

try:
    from gguf import dequantize as _gguf_dequantize, quantize as _gguf_quantize
except ImportError:
    try:
        from gguf.quants import dequantize as _gguf_dequantize, quantize as _gguf_quantize
    except ImportError:
        _gguf_dequantize = None
        _gguf_quantize = None

TOKENS_KEY = "tokenizer.ggml.tokens"
SCORES_KEY = "tokenizer.ggml.scores"
TYPES_KEY = "tokenizer.ggml.token_type"
VOCAB_SIZE_SUFFIX = ".vocab_size"

# порядок предпочтения строки-донора для --init copy
DONOR_CANDIDATES = ["<unk>", "[UNK]", "<|unk|>", "<UNK>", "<unk_>",
                    "<pad>", "[PAD]", "<|pad|>", "<|finetune_right_pad_id|>",
                    "◁pad▷", "<|endoftext|>", "<|im_end|>"]


def log(msg: str) -> None:
    print(f"[vocabext] {msg}")


def warn(msg: str) -> None:
    print(f"[vocabext] ПРЕДУПРЕЖДЕНИЕ: {msg}")


def die(msg: str) -> None:
    print(f"[vocabext] ОШИБКА: {msg}", file=sys.stderr)
    sys.exit(1)


def fmt_size(n: float) -> str:
    for unit in ("Б", "КиБ", "МиБ", "ГиБ", "ТиБ"):
        if abs(n) < 1024 or unit == "ТиБ":
            return f"{n:.2f} {unit}" if unit != "Б" else f"{int(n)} {unit}"
        n /= 1024
    return f"{n:.2f} ТиБ"


# ---------- чтение ----------

def load(path: str) -> GGUFReader:
    if not os.path.isfile(path):
        die(f"файл не найден: {path}")
    return GGUFReader(path)


def kv(reader: GGUFReader, key: str):
    f = reader.get_field(key)
    return f.contents() if f else None


def read_tokenizer(reader: GGUFReader) -> Tuple[List[str], List[float], List[int]]:
    ft, fs, fy = reader.get_field(TOKENS_KEY), reader.get_field(SCORES_KEY), reader.get_field(TYPES_KEY)
    if ft is None:
        die(f"в модели нет {TOKENS_KEY} — это не GGUF с токенизатором")
    if fs is None or fy is None:
        die(f"в модели нет {SCORES_KEY} или {TYPES_KEY}")
    tokens = list(ft.contents())
    scores = [float(x) for x in fs.contents()]
    types = [int(x) for x in fy.contents()]
    if not (len(tokens) == len(scores) == len(types)):
        die(f"несогласованный токенизатор: tokens={len(tokens)}, scores={len(scores)}, types={len(types)}")
    return tokens, scores, types


def quant_info(tt) -> Optional[Tuple[int, int]]:
    """(элементов в блоке, байт в блоке); для F-типов — (1, размер элемента)."""
    if tt == GGMLQuantizationType.F32:
        return 1, 4
    if tt in (GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
        return 1, 2
    if tt == GGMLQuantizationType.F64:
        return 1, 8
    s = GGML_QUANT_SIZES.get(tt)
    if not s:
        return None
    return int(s[0]), int(s[1])


def find_tensor(tmap: Dict[str, object], *names: str):
    """Точное совпадение имён, а затем — подстрока, но никогда не тензоры 'norm'."""
    for n in names:
        if n in tmap:
            return tmap[n]
    for name, t in tmap.items():
        if "norm" in name.lower():
            continue
        if any(n in name for n in names):
            return t
    return None


# ---------- новая строка (инициализация) ----------

def mean_row_f32(raw2d: np.ndarray, qtype, ne0: int, chunk: int = 2048) -> np.ndarray:
    """Среднее существующих строк в float32 (аналог mean_resizing=True)."""
    acc = np.zeros(ne0, dtype=np.float64)
    n = raw2d.shape[0]
    if raw2d.dtype in (np.uint8, np.int8):
        if _gguf_dequantize is None:
            raise NotImplementedError
        for i in range(0, n, chunk):
            blk = _gguf_dequantize(np.ascontiguousarray(raw2d[i:i + chunk]), qtype)
            acc += blk.astype(np.float64).sum(axis=0)
    elif raw2d.dtype == np.float16:
        for i in range(0, n, chunk):
            acc += raw2d[i:i + chunk].astype(np.float32).astype(np.float64).sum(axis=0)
    elif raw2d.dtype == np.float32:
        for i in range(0, n, chunk):
            acc += raw2d[i:i + chunk].astype(np.float64).sum(axis=0)
    else:
        raise NotImplementedError(f"mean-инициализация не поддержана для dtype {raw2d.dtype}")
    return (acc / n).astype(np.float32)


def build_new_rows(raw2d: np.ndarray, qtype, ne0: int, k: int, donor_idx: int,
                   init: str, name: str) -> np.ndarray:
    """k новых строк (в единицах raw2d: байты для квантов, элементы для F)."""
    if init == "mean":
        try:
            if raw2d.dtype not in (np.uint8, np.int8, np.float16, np.float32):
                raise NotImplementedError(f"dtype {raw2d.dtype}")
            m = mean_row_f32(raw2d, qtype, ne0)
            if _gguf_quantize is None:
                raise NotImplementedError
            q = _gguf_quantize(np.ascontiguousarray(m.reshape(1, ne0)), qtype)
            new = np.repeat(q.reshape(1, -1), k, axis=0).astype(raw2d.dtype, copy=False)
            log(f"{name}: {k} новых строк = квантованное среднее {raw2d.shape[0]} строк (mean-resizing)")
            return new
        except NotImplementedError as e:
            warn(f"{name}: mean-инициализация недоступна ({e}); откат на копию строки-донора")
    return np.repeat(raw2d[donor_idx:donor_idx + 1], k, axis=0)


# ---------- запись ----------

def add_raw(writer: GGUFWriter, name: str, t) -> None:
    """Копия тензора байт-в-байт (ленивый mmap view, RAM не растёт)."""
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


def add_raw_expanded(writer: GGUFWriter, name: str, t, k_app: int, donor_idx: int, init: str) -> Tuple[int, int]:
    """Копия тензора с k_app добавленными строками по n_vocab (dim 1, GGML-порядок).

    Возвращает (строк было, байт добавлено)."""
    g = tuple(int(x) for x in t.shape)
    ne0, rows = g[0], g[1]
    data = t.data
    byte_rows = data.dtype in (np.uint8, np.int8)
    itemsize = int(data.dtype.itemsize)
    if byte_rows:
        info = quant_info(t.tensor_type)
        if info is None:
            die(f"неизвестный квантованный тип {t.tensor_type} (тензор {name})")
        be, bb = info
        row_u = ne0 // be * bb  # байт на строку
    else:
        row_u = ne0  # элементов на строку
    expected = rows * row_u * itemsize
    if int(t.n_bytes) != expected:
        die(f"тензор {name}: n_bytes={t.n_bytes} != ожидаемое {expected} — "
            f"строки не выравниваются, расширение невозможно")
    raw2d = data.reshape(rows, row_u)
    if k_app <= 0:
        add_raw(writer, name, t)
        return rows, 0

    new = build_new_rows(raw2d, t.tensor_type, ne0, k_app, donor_idx, init, name)
    out2d = np.concatenate([raw2d, new], axis=0)
    g2 = (ne0, rows + k_app) + g[2:]
    if byte_rows:
        raw_shape = tuple(reversed(g2[1:])) + (g2[0] // be * bb,)
        payload = out2d.reshape(-1)
    else:
        raw_shape = tuple(reversed(g2))
        payload = out2d
    writer.add_tensor(name, payload, raw_shape=raw_shape, raw_dtype=t.tensor_type)
    return rows, k_app * row_u * data.dtype.itemsize


def copy_metadata(reader: GGUFReader, writer: GGUFWriter,
                  overrides: Dict[str, Tuple[object, GGUFValueType]]) -> List[str]:
    """Перенос KV-метаданных, кроме: служебных GGUF.*, general.architecture
    (уже у конструктора writer), расширяемых полей токенизатора и *.vocab_size
    (перезаписываются). Сохраняет выравнивание данных исходного файла."""
    failed: List[str] = []
    al = reader.get_field("general.alignment")
    if al is not None:
        try:
            writer.set_alignment(int(al.contents()))
        except Exception:
            pass
    skip_prefix_skipped: List[str] = []
    for name, f in reader.fields.items():
        if name in overrides or name.startswith("GGUF.") or name == "general.architecture":
            continue
        if name in (TOKENS_KEY, SCORES_KEY, TYPES_KEY) or name.endswith(VOCAB_SIZE_SUFFIX):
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
                # сохраняем исходный тип элементов массива (иначе gguf-py ломается
                # на UINT64/INT64-массивах > 2^31)
                writer.add_key_value(name, val, f.types[0], sub_type=f.types[1])
            else:
                writer.add_key_value(name, val, f.types[0])
        except Exception:
            failed.append(name)
            skip_prefix_skipped.append(name)
    for name, (val, vtype) in overrides.items():
        writer.add_key_value(name, val, vtype)
    return failed


# ---------- план расширения ----------

def tt_from_name(name: str) -> int:
    return int(TokenType[name.upper()])


def collect_additions(args, tokens: List[str]) -> List[Tuple[str, float, int]]:
    """Список добавляемых токенов (токен, score, token_type)."""
    existing = set(tokens)
    adds: List[Tuple[str, float, int]] = []
    seen = set(existing)

    if args.tokens_from:
        rd = load(args.tokens_from)
        dt, ds, dy = read_tokenizer(rd)
        imported = 0
        for tok, sc, ty in zip(dt, ds, dy):
            if tok in seen:
                continue
            adds.append((tok, sc, ty))
            seen.add(tok)
            imported += 1
        log(f"--tokens-from {args.tokens_from}: импортировано {imported} токенов, "
            f"отсутствующих в базе ({len(dt)} всего у донора)")

    if args.tokens_file:
        with open(args.tokens_file, "r", encoding="utf-8") as fh:
            added = 0
            for line in fh:
                tok = line.rstrip("\r\n")
                if not tok or tok in seen:
                    continue
                adds.append((tok, 0.0, tt_from_name(args.token_type)))
                seen.add(tok)
                added += 1
        log(f"--tokens-file {args.tokens_file}: добавлено {added} токенов (тип {args.token_type})")

    cur = len(tokens) + len(adds)
    filler = 0
    if args.add is not None:
        filler = max(0, args.add)
    if args.target is not None:
        if args.target < cur:
            die(f"--target {args.target} меньше текущего размера словаря {cur}")
        filler = max(filler, args.target - cur)
    if args.align is not None:
        if args.align < 1:
            die("--align должно быть >= 1")
        tgt = ((cur + args.align - 1) // args.align) * args.align
        filler = max(filler, tgt - cur)
    if filler > 0:
        i = 0
        made = 0
        while made < filler:
            name = f"<|extra_{i}|>"
            i += 1
            if name in seen:
                continue
            adds.append((name, 0.0, tt_from_name(args.token_type)))
            seen.add(name)
            made += 1
        log(f"сгенерировано {filler} токенов-заполнителей (<|extra_N|>, тип {args.token_type})")

    return adds


def resolve_donor(tokens: List[str], rows: int, spec: Optional[str]) -> Tuple[int, str]:
    if spec is not None:
        if spec.lstrip("-").isdigit():
            idx = int(spec)
            if not (0 <= idx < rows):
                die(f"--donor-token {idx} вне диапазона строк тензора [0, {rows})")
            return idx, (tokens[idx] if idx < len(tokens) else f"#{idx}")
        if spec in tokens:
            return tokens.index(spec), spec
        die(f"--donor-token: токен {spec!r} не найден в {TOKENS_KEY}")
    for cand in DONOR_CANDIDATES:
        if cand in tokens:
            idx = tokens.index(cand)
            if idx < rows:
                return idx, cand
    return 0, (tokens[0] if tokens else "#0")


# ---------- основной поток ----------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Расширение словаря (n_vocab) квантованной GGUF без деквантования, "
                    "с сохранением квантизации и (почти) размера файла")
    ap.add_argument("input", help="исходный GGUF")
    ap.add_argument("-o", "--output", help="выходной GGUF (по умолчанию <input>.vocabext.gguf)")
    ap.add_argument("--in-place", action="store_true", help="заменить исходный файл результатом")
    ap.add_argument("--add", type=int, help="добавить столько новых токенов (помимо импортированных)")
    ap.add_argument("--target", type=int, help="довести словарь до абсолютного значения")
    ap.add_argument("--align", type=int, help="довести словарь до кратности этому числу")
    ap.add_argument("--tokens-from", help="импортировать недостающие токены из другого GGUF "
                                          "(score/token_type берутся у донора)")
    ap.add_argument("--tokens-file", help="добавить токены из текстового файла (по одному на строку)")
    ap.add_argument("--donor-token", help="токен (имя или id), строкой которого инициализировать новые "
                                          "строки при --init copy (по умолчанию <unk>, затем <pad>, ...)")
    ap.add_argument("--init", choices=["copy", "mean"], default="copy",
                    help="инициализация новых строк: copy=байт-копия донора (без деквантования), "
                         "mean=среднее строк (аналог mean_resizing, требует квантайзер gguf-py)")
    ap.add_argument("--token-type", default="user_defined",
                    choices=[t.name.lower() for t in TokenType],
                    help="тип добавляемых (сгенерированных/файловых) токенов")
    ap.add_argument("--dry-run", action="store_true", help="показать план и выйти, ничего не писать")
    args = ap.parse_args()

    if args.add is None and args.target is None and args.align is None \
            and not args.tokens_from and not args.tokens_file:
        die("укажите источник новых токенов: --add / --target / --align / "
            "--tokens-from / --tokens-file (см. --help)")

    in_path = os.path.abspath(args.input)
    if not os.path.isfile(in_path):
        die(f"файл не найден: {in_path}")
    if args.in_place:
        out_path = in_path
        tmp_path = in_path + ".vocabext.tmp"
    else:
        out_path = os.path.abspath(args.output) if args.output else \
            os.path.splitext(in_path)[0] + ".vocabext.gguf"
        tmp_path = out_path
        if out_path == in_path:
            die("выход совпадает со входом; используйте --in-place или другой -o")

    old_size = os.path.getsize(in_path)
    log(f"вход : {in_path} ({fmt_size(old_size)})")
    reader = load(in_path)
    arch = kv(reader, "general.architecture") or "unknown"
    tokens, scores, types = read_tokenizer(reader)
    old_n = len(tokens)

    tmap = {t.name: t for t in reader.tensors}
    te = find_tensor(tmap, "token_embd.weight", "token_embd")
    if te is None:
        die("не найден тензор token_embd.weight")
    te_g = tuple(int(x) for x in te.shape)
    if len(te_g) < 2:
        die(f"неожиданная форма token_embd.weight: {te_g}")
    te_rows = te_g[1]
    out_w = find_tensor(tmap, "output.weight", "output")
    out_rows = tuple(int(x) for x in out_w.shape)[1] if out_w is not None else None

    if te_rows < old_n:
        die(f"строк token_embd ({te_rows}) меньше токенов ({old_n}) — файл уже некорректен")
    if out_w is not None and out_rows is not None and out_rows < old_n:
        die(f"строк output.weight ({out_rows}) меньше токенов ({old_n})")

    adds = collect_additions(args, tokens)
    if not adds:
        die("новых токенов не запрошено (всё уже есть) — нечего делать")
    new_n = old_n + len(adds)

    # сколько строк придётся физически добавить (сверх имеющихся свободных)
    k_te = max(0, new_n - te_rows)
    k_out = max(0, new_n - out_rows) if out_rows is not None else 0
    donor_idx, donor_name = resolve_donor(tokens, te_rows, args.donor_token)

    log(f"архитектура: {arch}; строк token_embd: {te_rows}, output: {out_rows if out_rows is not None else 'нет (tied)'}")
    log(f"свободных строк: token_embd {te_rows - old_n}, output {out_rows - old_n if out_rows is not None else '-'}")
    log(f"строка-донор (copy): id {donor_idx} {donor_name!r}")

    print("=" * 70)
    print(f"  СТАРЫЙ n_vocab : {old_n}")
    print(f"  НОВЫЙ  n_vocab : {new_n}")
    print(f"  >>> ЗАДАЙ ЭТО ЗНАЧЕНИЕ: vocab_size / n_vocab = {new_n}")
    print(f"      (в конфиге дообучения, либо для согласования моделей перед merge)")
    print(f"  добавляем токенов: {len(adds)} (id {old_n}..{new_n - 1})")
    print(f"  физически добавим строк: token_embd +{k_te}, output +{k_out}"
          if out_rows is not None else f"  физически добавим строк: token_embd +{k_te}")
    print("=" * 70)

    if args.dry_run:
        log("dry-run: выход не записан")
        return

    writer = GGUFWriter(tmp_path, arch)
    vocab_overrides: Dict[str, Tuple[object, GGUFValueType]] = {}
    for name, f in reader.fields.items():
        if name.endswith(VOCAB_SIZE_SUFFIX):
            vt = f.types[0] if f.types and f.types[0] in (
                GGUFValueType.UINT32, GGUFValueType.INT32,
                GGUFValueType.UINT64, GGUFValueType.INT64) else GGUFValueType.UINT32
            vocab_overrides[name] = (new_n, vt)
    failed = copy_metadata(reader, writer, vocab_overrides)
    for key in (TOKENS_KEY,):
        if key in failed:
            die(f"критическое поле метаданных не скопировано: {key}")

    writer.add_token_list(tokens + [a[0] for a in adds])
    writer.add_token_scores(scores + [a[1] for a in adds])
    writer.add_token_types(types + [a[2] for a in adds])

    added_bytes = 0
    for t in reader.tensors:
        if t.name == te.name:
            _, b = add_raw_expanded(writer, t.name, t, k_te, donor_idx, args.init)
            added_bytes += b
        elif out_w is not None and t.name == out_w.name:
            _, b = add_raw_expanded(writer, t.name, t, k_out, donor_idx, args.init)
            added_bytes += b
        else:
            add_raw(writer, t.name, t)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # ---------- проверка результата ----------
    r2 = load(tmp_path)
    t2, s2, y2 = read_tokenizer(r2)
    te2 = find_tensor({x.name: x for x in r2.tensors}, "token_embd.weight", "token_embd")
    te2_g = tuple(int(x) for x in te2.shape)
    ok = (len(t2) == new_n == len(s2) == len(y2))
    ok = ok and te2_g[1] >= new_n
    if out_w is not None:
        o2 = find_tensor({x.name: x for x in r2.tensors}, "output.weight", "output")
        ok = ok and tuple(int(x) for x in o2.shape)[1] >= new_n
    if not ok:
        die("проверка выходного файла не прошла — файл НЕ заменяется"
            if args.in_place else "проверка выходного файла не прошла")
    # контроль байт-точности новых строк при copy-инициализации
    if args.init == "copy" and k_te > 0 and te2.data.dtype in (np.uint8, np.int8):
        info = quant_info(te.tensor_type)
        be, bb = info
        row_u = te_g[0] // be * bb
        a = te.data.reshape(te_g[1], row_u)[donor_idx]
        b = te2.data.reshape(te2_g[1], row_u)[old_n]
        if not np.array_equal(np.asarray(a), np.asarray(b)):
            warn("первая добавленная строка token_embd не совпала со строкой-донором")

    # освобождаем mmap-отображения перед заменой файла (Windows)
    r2 = te2 = a = b = reader = te = out_w = None
    gc.collect()
    if args.in_place:
        last = None
        for _ in range(20):
            try:
                os.replace(tmp_path, in_path)
                break
            except PermissionError as e:
                last = e
                gc.collect()
                time.sleep(0.5)
        else:
            die(f"не удалось заменить файл (занят другим процессом): {last}")

    old_sz = old_size
    new_sz = os.path.getsize(in_path if args.in_place else out_path)
    delta = new_sz - old_sz
    print("=" * 70)
    print(f"  ГОТОВО: {out_path}")
    print(f"  размер: {fmt_size(old_sz)} -> {fmt_size(new_sz)} ({'+' if delta >= 0 else ''}{fmt_size(abs(delta))})")
    print(f"  НОВЫЙ n_vocab = {new_n}  <<<<< ЗАДАЙ ЭТО ЗНАЧЕНИЕ")
    print(f"  добавлено токенов: {len(adds)}; новые id: {old_n}..{new_n - 1}")
    if k_te == 0 and (out_rows is None or k_out == 0):
        print("  использованы свободные строки тензоров — данные весов не менялись")
    print(f"  инициализация: {args.init}"
          + (f" (копия строки id {donor_idx} {donor_name!r})" if args.init == "copy" else ""))
    print("  примечание: чтобы модель реально выучила новые токены, дообучите "
          "embeddings/output на данных с ними (стандартный шаг расширения словаря).")
    print("=" * 70)
    if failed:
        warn(f"не скопированы некритичные KV: {failed}")
    log(f"проверка: llama-cli -m {out_path} -p \"тест\" -n 16")


if __name__ == "__main__":
    main()
