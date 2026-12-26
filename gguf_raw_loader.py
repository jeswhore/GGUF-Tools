#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_raw_loader.py — загрузка raw-архива GGUF (safetensors + uint8-блоки) в transformers.

Папка создаётся скриптом gguf_to_safetensors.py --quant raw: веса лежат как сырые GGML-блоки
(uint8-тензоры safetensors, GGUF-имена), а файлы hf_name_mapping.json и gguf_raw_weights.json
описывают, как из них собрать HF-тензоры (дековантизация, склейки, переименования, dtype).
Этот загрузчик при from_pretrained дековантизирует блоки в плавающие параметры (по умолчанию
bf16) и собирает стандартную модель transformers — папку можно загружать так:

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("out_raw", trust_remote_code=True)
    # или напрямую:
    from gguf_raw_loader import load_gguf_raw_folder
    model = load_gguf_raw_folder("out_raw", dtype=torch.bfloat16, device_map="auto")

CLI:
    python gguf_raw_loader.py out_raw --dry-run     # проверка имён/форм без выделения памяти
    python gguf_raw_loader.py out_raw --dtype bf16 --device-map auto

Требования: transformers, torch, safetensors, numpy, gguf (дековантизация), accelerate
(для device_map="auto").

ВАЖНО про память: дековантизация происходит при загрузке — нужно RAM+VRAM ≈ размер модели
в BF16 (Qwen3.5-397B-A17B: ~800 ГБ). Диск при этом остаётся ~99 ГБ (размер GGUF).
Для запуска 403B-модели на одной рабочей станции этого недостаточно — нужен сервер с
многоGPU-оффлоадом (device_map="auto" + max_memory) либо запуск GGUF напрямую через
llama.cpp/vLLM (там квантованные веса считаются без деквантизации в bf16).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

try:
    from gguf import quants as gguf_quants
    from gguf.constants import GGMLQuantizationType
except ImportError:
    sys.exit("Требуется пакет gguf:  pip install gguf")

TORCH_DTYPES = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f64": torch.float64,
}
NP_FLOAT_DTYPES = {"f32": np.float32, "f16": np.float16, "f64": np.float64}
NP_INT_DTYPES = {"i8": np.int8, "i16": np.int16, "i32": np.int32, "i64": np.int64}

IGNORED_KWARGS = {
    "trust_remote_code", "token", "revision", "cache_dir", "local_files_only",
    "force_download", "resume_download", "proxies", "state_dict", "low_cpu_mem_usage",
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def human(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} TB"


def dequant_raw(info: dict, raw: np.ndarray) -> np.ndarray:
    """uint8-байты из safetensors -> float32 (логическая форма), по sidecar-описанию."""
    logical = tuple(info["logical_shape"])
    storage = info.get("storage")
    if storage == "float":
        arr = np.frombuffer(raw, dtype=NP_FLOAT_DTYPES[info["native_dtype"]])
        if not arr.flags.writeable:
            arr = arr.copy()
    elif storage == "int":
        arr = np.frombuffer(raw, dtype=NP_INT_DTYPES[info["native_dtype"]]).astype(np.float32)
    else:
        qt = GGMLQuantizationType(int(info["qtype_id"]))
        arr = np.asarray(gguf_quants.dequantize(np.ascontiguousarray(raw), qt))
    return arr.reshape(logical)


def apply_transform(t: torch.Tensor, transform):
    if not transform:
        return t
    if isinstance(transform, str):
        if transform == "conv1d":
            return t.reshape(t.shape[0], 1, t.shape[1]) if t.ndim == 2 else t
        if transform == "prepend_one":
            return t.reshape(1, -1) if t.ndim == 1 else t
        return t
    if isinstance(transform, list):
        kind = transform[0]
        if kind == "reshape":
            return t.reshape(tuple(transform[1]))
        if kind == "split":
            return t.select(int(transform[1]), int(transform[2]))
    return t


def load_gguf_raw_folder(folder, model_class=None, dtype=torch.bfloat16,
                         device_map=None, max_memory=None, **kwargs):
    """Собирает transformers-модель из raw-архива GGUF (дековантизация при загрузке)."""
    for key in list(kwargs):
        if key in IGNORED_KWARGS:
            kwargs.pop(key)
    if kwargs:
        log(f"gguf_raw_loader: проигнорированы kwargs: {sorted(kwargs)}")
    if isinstance(dtype, str):
        dtype = TORCH_DTYPES[dtype]
    elif dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
        raise ValueError(f"неизвестный dtype: {dtype}")

    folder = Path(folder)
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(folder), local_files_only=True)

    mapping = json.loads((folder / "hf_name_mapping.json").read_text(encoding="utf-8"))
    sidecar = json.loads((folder / "gguf_raw_weights.json").read_text(encoding="utf-8"))
    index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]

    if model_class is None:
        from transformers import AutoModelForCausalLM
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
    else:
        with torch.device("meta"):
            model = model_class(config)

    device_plan = {}
    if device_map == "auto":
        from accelerate import infer_auto_device_map
        device_plan = infer_auto_device_map(
            model, max_memory=max_memory,
            no_split_module_classes=getattr(model, "_no_split_modules", None))
        for name, dev in device_plan.items():
            if dev == "disk":
                raise RuntimeError(f"accelerate предложил disk-offload для {name} — не поддерживается")
    default_device = torch.device("cpu") if device_map in (None, "auto") else torch.device(device_map)

    def device_for(name: str):
        dev = device_plan.get(name, device_plan.get(name + ".weight"))
        if dev is None:
            return default_device
        if isinstance(dev, int):
            return torch.device(f"cuda:{dev}")
        return torch.device(dev)

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    requires_grad = {name: p.requires_grad for name, p in params.items()}
    param_shapes = {name: tuple(p.shape) for name, p in params.items()}
    param_shapes.update({name: tuple(b.shape) for name, b in buffers.items()})
    filled: set[str] = set()
    handles: dict[str, object] = {}

    def set_tensor(name: str, tt: torch.Tensor):
        """Прямая подмена параметра/буфера (parameter.data = ... не работает с meta-моделями)."""
        if "." in name:
            mod_name, attr = name.rsplit(".", 1)
            module = model.get_submodule(mod_name)
        else:
            module, attr = model, name
        if attr in getattr(module, "_parameters", {}):
            module._parameters[attr] = torch.nn.Parameter(tt, requires_grad=requires_grad.get(name, False))
        elif attr in getattr(module, "_buffers", {}):
            module._buffers[attr] = tt
        else:
            raise KeyError(f"параметр/буфер не найден в модуле: {name}")

    def get_raw(gguf_name: str) -> np.ndarray:
        shard = weight_map[gguf_name]
        f = handles.get(shard)
        if f is None:
            f = safe_open(str(folder / shard), framework="pt")
            handles[shard] = f
        return f.get_tensor(gguf_name).numpy()

    try:
        for hf_name, spec in mapping["tensors"].items():
            if hf_name not in param_shapes:
                log(f"  пропуск (нет в модели): {hf_name}")
                continue
            parts = []
            for src in spec["sources"]:
                info = sidecar["tensors"][src]
                arr = dequant_raw(info, get_raw(src))
                parts.append(torch.from_numpy(arr))
            if spec.get("concat_axis") is not None:
                tt = torch.cat(parts, dim=int(spec["concat_axis"]))
            else:
                tt = parts[0]
            tt = apply_transform(tt, spec.get("transform"))
            # единый рантайм-dtype (как при загрузке реального чекпойнта с dtype=bf16):
            # mixed f32/bf16 ломает forward (RMSNorm тянет hidden в f32 -> F.linear падает)
            tt = tt.to(dtype=dtype, device=device_for(hf_name))
            if tuple(tt.shape) != param_shapes[hf_name]:
                raise RuntimeError(f"{hf_name}: форма {tuple(tt.shape)} != параметр модели {param_shapes[hf_name]}")
            set_tensor(hf_name, tt)
            filled.add(hf_name)
    finally:
        for f in handles.values():
            try:
                f.close()
            except Exception:
                pass

    # неперсистентные буферы (rotary inv_freq и т.п.) при meta-инициализации остались на meta —
    # пересчитываем их через механизмы самого модуля
    fixed_bufs, remaining_bufs = [], []
    for mod_name, module in model.named_modules():
        for attr, buf in list(module._buffers.items()):
            if not (isinstance(buf, torch.Tensor) and buf.device.type == "meta"):
                continue
            if attr in ("inv_freq", "original_inv_freq") and hasattr(module, "config"):
                rope_type = "default"
                rp = getattr(module.config, "rope_parameters", None)
                if isinstance(rp, dict):
                    rope_type = rp.get("rope_type", "default")
                if rope_type == "default" and hasattr(module, "compute_default_rope_parameters"):
                    inv_freq, _ = module.compute_default_rope_parameters(module.config)
                else:
                    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
                    inv_freq, _ = ROPE_INIT_FUNCTIONS[rope_type](module.config)
                module._buffers[attr] = inv_freq.clone() if attr == "original_inv_freq" else inv_freq
                fixed_bufs.append(f"{mod_name}.{attr}")
            else:
                remaining_bufs.append(f"{mod_name}.{attr}")
    if fixed_bufs:
        log(f"восстановлены буферы: {fixed_bufs}")
    if remaining_bufs:
        raise RuntimeError(f"meta-буферы не восстановлены (нужна поддержка в gguf_raw_loader): "
                           f"{remaining_bufs[:10]}")

    if getattr(model.config, "tie_word_embeddings", False):
        try:
            model.tie_weights()
        except Exception:
            pass

    unfilled_params = sorted(set(params) - filled)
    unfilled_buffers = sorted((set(buffers) - filled) - set(fixed_bufs))
    if unfilled_buffers:
        log(f"предупреждение: не заполнено буферов: {len(unfilled_buffers)} "
            f"({unfilled_buffers[:5]}{'...' if len(unfilled_buffers) > 5 else ''})")
    if unfilled_params:
        raise RuntimeError(
            f"модель не заполнена: {len(unfilled_params)} параметров не покрыты mapping "
            f"(первые: {unfilled_params[:8]}). Частая причина: GGUF без vision/mtp-тензоров, "
            "а config.json — мультимодальный (используйте --layout text-only при конвертации)."
        )

    gen_p = folder / "generation_config.json"
    if gen_p.exists():
        from transformers import GenerationConfig
        try:
            model.generation_config = GenerationConfig.from_pretrained(str(folder), local_files_only=True)
        except Exception:
            pass
    model.eval()
    return model


def dry_run(folder: Path) -> bool:
    """Проверка mapping/sidecar против meta-модели: имена и формы, без выделения памяти."""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(str(folder), local_files_only=True)
    mapping = json.loads((folder / "hf_name_mapping.json").read_text(encoding="utf-8"))
    sidecar = json.loads((folder / "gguf_raw_weights.json").read_text(encoding="utf-8"))

    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    shapes.update({name: tuple(b.shape) for name, b in model.named_buffers()})

    ok = True
    bad = 0
    for hf_name, spec in mapping["tensors"].items():
        if hf_name not in shapes:
            log(f"  [FAIL] нет в модели: {hf_name}")
            bad += 1
            ok = False
            continue
        if tuple(spec["shape"]) != shapes[hf_name]:
            log(f"  [FAIL] {hf_name}: mapping {tuple(spec['shape'])} != модель {shapes[hf_name]}")
            bad += 1
            ok = False
        for src in spec["sources"]:
            if src not in sidecar["tensors"]:
                log(f"  [FAIL] {hf_name}: источник {src} отсутствует в sidecar")
                bad += 1
                ok = False
    covered = set(mapping["tensors"])
    uncovered = sorted(set(shapes) - covered)
    log(f"dry-run: mapping {len(mapping['tensors'])} выходов, модель {len(shapes)} параметров, "
        f"расхождений: {bad}")
    if uncovered:
        log(f"  не покрыты mapping (отсутствуют в этой папке): {len(uncovered)} "
            f"({uncovered[:6]}{'...' if len(uncovered) > 6 else ''})")
    log("dry-run: OK" if ok else "dry-run: ЕСТЬ РАСХОЖДЕНИЯ")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Загрузка raw-архива GGUF в transformers")
    ap.add_argument("folder", help="папка raw-архива (с hf_name_mapping.json)")
    ap.add_argument("--dtype", default="bf16", choices=["f32", "f16", "bf16", "f64"])
    ap.add_argument("--device-map", default=None,
                    help="None/cpu (по умолчанию) | auto (accelerate, нужен max_memory) | cuda:0 | ...")
    ap.add_argument("--max-memory", default=None,
                    help='для device_map=auto, напр. "0:20GiB,1:20GiB,cpu:40GiB"')
    ap.add_argument("--dry-run", action="store_true",
                    help="проверить имена/формы против meta-модели и выйти")
    ap.add_argument("--smoke", action="store_true",
                    help="после загрузки прогнать forward на случайных input_ids")
    args = ap.parse_args()

    folder = Path(args.folder)
    if args.dry_run:
        sys.exit(0 if dry_run(folder) else 1)

    mm = None
    if args.max_memory:
        mm = {}
        for part in args.max_memory.split(","):
            k, v = part.split(":")
            mm[int(k) if k.isdigit() else k] = v
    model = load_gguf_raw_folder(folder, dtype=args.dtype,
                                 device_map=args.device_map, max_memory=mm)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"модель загружена: {n_params / 1e9:.1f}B параметров, dtype={next(model.parameters()).dtype}")
    if args.smoke:
        ids = torch.randint(0, model.config.vocab_size, (1, 8))
        with torch.no_grad():
            out = model(ids)
        log(f"smoke forward: logits {tuple(out.logits.shape)} — OK")


if __name__ == "__main__":
    main()