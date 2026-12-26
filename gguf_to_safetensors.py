#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_to_safetensors.py — распаковка однофайловой GGUF-модели в папку safetensors-весов (HF-формат).

Что делает:
  * Читает GGUF (gguf.GGUFReader, mmap — весь файл в RAM не грузится), дековантизирует тензоры
    (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/IQ*_* и др. через gguf.quants.dequantize) и пишет их в шарты
    safetensors + model.safetensors.index.json (потоково; пик RAM ~ один наибольший тензор).
  * Переименовывает тензоры из GGUF-имён в HF-имена:
      - qwen35moe (Qwen3.5/Qwen3.5-MoE): маппинг сверен с оригинальным чекпойнтом
        Qwen/Qwen3.5-397B-A17B (имена и формы — по safetensors-заголовкам шардов HF);
        сборка склеенных MoE-экспертов ffn_gate_exps+ffn_up_exps -> mlp.experts.gate_up_proj;
      - qwen2moe/qwen3moe: разбор склеенных ffn_*_exps на попэкспертные имена + generic-алiasи;
      - прочие архитектуры: обратная generic-карта имён из таблицы gguf.tensor_mapping
        (несопоставленные имена остаются GGUF-именами с предупреждением).
  * Генерирует config.json (из метаданных GGUF), файлы токенизатора (из tokenizer.ggml.*),
    generation_config.json, а также полный дамп gguf_metadata.json и conversion_report.json.
  * --ref-repo <owner/repo> (или --config-json/--tokenizer-from из локальной папки): берёт
    config/токенизатор/generation_config/индекс из оригинального HF-чекпойнта (надёжнее всего)
    и печатает отчёт полноты — какие тензоры HF-чекпойнта отсутствуют в GGUF (vision/mtp и т.п.).

Особенности Qwen3.5 (qwen35moe): GGUF содержит только текстовую часть (без model.visual.* и
mtp.*). Без --ref-repo папка по умолчанию делается самодостаточной LLM-моделью
(architectures=Qwen3_5MoeForCausalLM, имена model.layers.*) — её можно загрузить transformers.
С --ref-repo (или --layout reference) имена как в оригинальном чекпойнте
(model.language_model.layers.*); для полной мультимодальной загрузки нужны vision-веса.

Режим --quant raw — HF-чекпойнт с сырыми квантованными блоками (размер ≈ размеру GGUF):
  Квантованные тензоры кладутся В СЫРОМ ВИДЕ (байты GGML-блоков как uint8-тензоры), но под
  HF-именами (как в чекпойнте для convert_hf_to_gguf), с полным набором файлов HF-чекпойнта:
  config.json, токенизатор, generation_config.json, model.safetensors.index.json + sidecar
  gguf_raw_weights.json (v2, ключи — HF-имена; qtype, логическая форма, сегменты, n_bytes).
  Нативные F32/F16/F64-тензоры пишутся как обычные float-тензоры. Размер папки ≈ исходному GGUF.
  Папка читается convert_hf_to_gguf.py: конвертер (gguf-py conversion, патч в base.py)
  дековантизирует GGML-блоки по sidecar на лету при чтении шартов — без промежуточных
  деквантизированных файлов.
  --legacy-raw — прежний формат: GGUF-имена, sidecar v1, hf_name_mapping.json и
  trust_remote_code-shim для transformers (modeling_gguf_raw.py + gguf_raw_loader.py).

Требования:
    pip install gguf safetensors torch numpy    (tokenizers ставится вместе с transformers)

Примеры:
    # анализ без записи: таблица маппинга, размеры, проверка диска
    python gguf_to_safetensors.py -i model.gguf -o out_dir --dry-run

    # полная конвертация (дековантилизация в BF16), шарты ~5 ГБ
    python gguf_to_safetensors.py -i model.gguf -o out_dir

    # точный архив с сохранением квантизации и размера (~размер GGUF)
    python gguf_to_safetensors.py -i model.gguf -o out_raw --quant raw

    # config/токенизатор из оригинального чекпойнта + отчёт полноты
    python gguf_to_safetensors.py -i model.gguf -o out_dir --ref-repo Qwen/Qwen3.5-397B-A17B

    # только часть тензоров (проверка), FP32, без маппинга имён
    python gguf_to_safetensors.py -i model.gguf -o out_dir --tensors "blk.0.ssm_*" "*.attn_norm.*" --dtype f32 --keep-gguf-names
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import shutil
import sys
import time
import urllib.request
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as st_save_file

try:
    from gguf import GGUFReader
    from gguf import quants as gguf_quants
    from gguf.constants import GGMLQuantizationType
    from gguf.gguf_reader import GGML_QUANT_SIZES
    from gguf.tensor_mapping import MODEL_ARCH, get_tensor_name_map
    try:
        from gguf.constants import TokenType
        SPECIAL_TYPES_NEW = {int(TokenType.CONTROL), int(TokenType.USER_DEFINED)}
    except ImportError:
        SPECIAL_TYPES_NEW = {3, 4}
except ImportError:
    sys.exit("Требуется пакет gguf:  pip install gguf")

try:
    import transformers
    TRANSFORMERS_VERSION = transformers.__version__
except ImportError:
    TRANSFORMERS_VERSION = "0.0.0"

# ---------------------------------------------------------------------------
# константы
# ---------------------------------------------------------------------------

TORCH_DTYPES = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "f64": torch.float64,
}
DTYPE_ALIASES = {"float32": "f32", "float16": "f16", "half": "f16", "fp16": "f16",
                 "fp32": "f32", "float64": "f64", "bfloat16": "bf16"}

# тензоры этих типов лежат в GGUF уже в готовом виде (без квантования)
NATIVE_QTYPES = {
    GGMLQuantizationType.F32: "f32",
    GGMLQuantizationType.F16: "f16",
    GGMLQuantizationType.F64: "f64",
    GGMLQuantizationType.I8: None,
    GGMLQuantizationType.I16: None,
    GGMLQuantizationType.I32: None,
    GGMLQuantizationType.I64: None,
}

# претокенизатор Qwen2/Qwen3/Qwen3.5 (из transformers tokenization_qwen3_5.py)
QWEN_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# классический GPT-2 BPE regex — запасной вариант для прочих gpt2/bpe-токенизаторов
GPT2_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

# token_type (новая конвенция gguf.TokenType): 1=NORMAL, 2=UNKNOWN, 3=CONTROL,
# 4=USER_DEFINED, 5=UNUSED, 6=BYTE; спец-токены (added_tokens HF) = CONTROL + USER_DEFINED.
# Старая конвенция (0=NORMAL, 1=CONTROL, 2=USER_DEF) определяется по доле NORMAL.
SPECIAL_TYPES_OLD = {1, 2}

REF_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
]

# ---------------------------------------------------------------------------
# правила имён для qwen35moe (сверено с Qwen/Qwen3.5-397B-A17B)
# ---------------------------------------------------------------------------
# {LM}  — префикс: "model.language_model." (reference) или "model." (text-only)
# {L}   — "model[.language_model].layers.{b}."
# transform: None | "conv1d" ([C,K] -> [C,1,K]) | "prepend_one" ([H] -> [1,H])
# dtype_override: принудительный dtype выхода (как в оригинальном чекпойнте)

QWEN35_RENAMES = [
    (r"^token_embd\.weight$", "{LM}embed_tokens.weight", None, None),
    (r"^output\.weight$", "lm_head.weight", None, None),
    (r"^output_norm\.weight$", "{LM}norm.weight", None, None),
    (r"^blk\.(\d+)\.attn_norm\.weight$", "{L}input_layernorm.weight", None, None),
    (r"^blk\.(\d+)\.post_attention_norm\.weight$", "{L}post_attention_layernorm.weight", None, None),
    # linear-attention (gated delta net) слои:
    (r"^blk\.(\d+)\.attn_qkv\.weight$", "{L}linear_attn.in_proj_qkv.weight", None, None),
    (r"^blk\.(\d+)\.attn_gate\.weight$", "{L}linear_attn.in_proj_z.weight", None, None),
    (r"^blk\.(\d+)\.ssm_alpha\.weight$", "{L}linear_attn.in_proj_a.weight", None, None),
    (r"^blk\.(\d+)\.ssm_beta\.weight$", "{L}linear_attn.in_proj_b.weight", None, None),
    (r"^blk\.(\d+)\.ssm_a$", "{L}linear_attn.A_log", None, "f32"),
    (r"^blk\.(\d+)\.ssm_dt\.bias$", "{L}linear_attn.dt_bias", None, None),
    (r"^blk\.(\d+)\.ssm_conv1d\.weight$", "{L}linear_attn.conv1d.weight", "conv1d", None),
    (r"^blk\.(\d+)\.ssm_norm\.weight$", "{L}linear_attn.norm.weight", None, "f32"),
    (r"^blk\.(\d+)\.ssm_out\.weight$", "{L}linear_attn.out_proj.weight", None, None),
    # full-attention слои (attn_q уже содержит q|gate — 2*num_heads*head_dim строк):
    (r"^blk\.(\d+)\.attn_q\.weight$", "{L}self_attn.q_proj.weight", None, None),
    (r"^blk\.(\d+)\.attn_q_norm\.weight$", "{L}self_attn.q_norm.weight", None, None),
    (r"^blk\.(\d+)\.attn_k\.weight$", "{L}self_attn.k_proj.weight", None, None),
    (r"^blk\.(\d+)\.attn_k_norm\.weight$", "{L}self_attn.k_norm.weight", None, None),
    (r"^blk\.(\d+)\.attn_v\.weight$", "{L}self_attn.v_proj.weight", None, None),
    (r"^blk\.(\d+)\.attn_output\.weight$", "{L}self_attn.o_proj.weight", None, None),
    # MoE:
    (r"^blk\.(\d+)\.ffn_gate_inp\.weight$", "{L}mlp.gate.weight", None, None),
    (r"^blk\.(\d+)\.ffn_gate_inp_shexp\.weight$", "{L}mlp.shared_expert_gate.weight", "prepend_one", None),
    (r"^blk\.(\d+)\.ffn_gate_shexp\.weight$", "{L}mlp.shared_expert.gate_proj.weight", None, None),
    (r"^blk\.(\d+)\.ffn_up_shexp\.weight$", "{L}mlp.shared_expert.up_proj.weight", None, None),
    (r"^blk\.(\d+)\.ffn_down_shexp\.weight$", "{L}mlp.shared_expert.down_proj.weight", None, None),
    (r"^blk\.(\d+)\.ffn_down_exps\.weight$", "{L}mlp.experts.down_proj", None, None),
]

# склейка: (id группы, [regex источников по порядку], шаблон выхода, ось concat)
QWEN35_FUSIONS = [
    ("gate_up",
     [r"^blk\.(\d+)\.ffn_gate_exps\.weight$", r"^blk\.(\d+)\.ffn_up_exps\.weight$"],
     "{L}mlp.experts.gate_up_proj", 1),
]

# архитектуры, у которых HF-чекпойнт хранит экспертов попэкспертно
MOE_SPLIT_ARCHS = {"qwen2moe", "qwen3moe"}
MOE_SPLIT_RENAMES = [
    (r"^blk\.(\d+)\.ffn_gate_exps\.weight$", "mlp.experts.{e}.gate_proj.weight", 0),
    (r"^blk\.(\d+)\.ffn_up_exps\.weight$", "mlp.experts.{e}.up_proj.weight", 0),
    (r"^blk\.(\d+)\.ffn_down_exps\.weight$", "mlp.experts.{e}.down_proj.weight", 0),
]

# Gemma (MoE, напр. gemma4): HF-имена MoE-скейлов, которые ожидает convert_hf_to_gguf
# (conversion/gemma.py: "*router.scale" -> ffn_gate_inp.scale, "*per_expert_scale" -> ffn_down_exps.scale)
GEMMA_SCALE_RENAMES = [
    (r"^blk\.(\d+)\.ffn_gate_inp\.scale$", "model.layers.{b}.router.scale"),
    (r"^blk\.(\d+)\.ffn_down_exps\.scale$", "model.layers.{b}.router.per_expert_scale"),
]

# тензоры, которые convert_hf_to_gguf (gemma*) генерирует сам из rope-параметров
# — их нельзя включать в чекпойнт (дубль имени в GGUF)
GEMMA_GENERATED_TENSORS = {"rope_freqs.weight"}

# generic-таблица: GGUF-архитектура -> (model_type, architectures[0])
GENERIC_ARCH_TABLE = {
    "llama": ("llama", "LlamaForCausalLM"),
    "qwen2": ("qwen2", "Qwen2ForCausalLM"),
    "qwen3": ("qwen3", "Qwen3ForCausalLM"),
    "qwen2moe": ("qwen2_moe", "Qwen2MoeForCausalLM"),
    "qwen3moe": ("qwen3_moe", "Qwen3MoeForCausalLM"),
    "mistral": ("mistral", "MistralForCausalLM"),
    "gemma": ("gemma", "GemmaForCausalLM"),
    "gemma2": ("gemma2", "Gemma2ForCausalLM"),
    "gemma3": ("gemma3_text", "Gemma3ForCausalLM"),
    "gemma4": ("gemma4", "Gemma4ForCausalLM"),
    "gemma3n": ("gemma3n_text", "Gemma3nForCausalLM"),
    "phi3": ("phi3", "Phi3ForCausalLM"),
    "stablelm2": ("stablelm", "StableLmForCausalLM"),
    "deepseek2": ("deepseek_v2", "DeepseekV2ForCausalLM"),
    "openelm": ("openelm", "OpenELMForCausalLM"),
    "command-bs": ("cohere", "CohereForCausalLM"),
}

TOK_CLASS_BY_PRE = {
    "qwen2": "Qwen2Tokenizer",
    "qwen3": "Qwen2Tokenizer",
    "qwen35": "Qwen3_5Tokenizer",
}

# для --quant raw: GGUF-архитектура -> (module, базовый класс transformers, имя shim-класса).
# Позволяет папке загружаться через AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True):
# загрузчик дековантизирует GGML-блоки при загрузке (нужно RAM+VRAM ≈ размер модели в BF16).
RAW_SHIM_TABLE = {
    "qwen35moe": ("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
                  "Qwen3_5MoeForCausalLM", "Qwen3_5MoeGGUFForCausalLM"),
    "qwen3moe": ("transformers.models.qwen3_moe.modeling_qwen3_moe",
                 "Qwen3MoeForCausalLM", "Qwen3MoeGGUFForCausalLM"),
    "qwen2moe": ("transformers.models.qwen2_moe.modeling_qwen2_moe",
                 "Qwen2MoeForCausalLM", "Qwen2MoeGGUFForCausalLM"),
    "llama": ("transformers.models.llama.modeling_llama", "LlamaForCausalLM", "LlamaGGUFForCausalLM"),
    "qwen2": ("transformers.models.qwen2.modeling_qwen2", "Qwen2ForCausalLM", "Qwen2GGUFForCausalLM"),
    "qwen3": ("transformers.models.qwen3.modeling_qwen3", "Qwen3ForCausalLM", "Qwen3GGUFForCausalLM"),
}


def log(msg: str = "") -> None:
    print(msg, flush=True)


def human(n: float) -> str:
    """Человекочитаемый размер (десятичные единицы, как на HuggingFace)."""
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} TB"


# ---------------------------------------------------------------------------
# чтение GGUF
# ---------------------------------------------------------------------------

def open_reader(path: Path) -> GGUFReader:
    reader = GGUFReader(str(path))
    split_count = reader.get_field("split.count")
    if split_count is not None:
        try:
            val = int(np.asarray(split_count.contents()[0]).item())
        except Exception:
            val = 0
        if val > 0:
            sys.exit(
                f"Ошибка: входной файл похож на часть split-GGUF (split.count={val}). "
                "Сначала объедините части: llama-gguf-split --merge <часть-00001.gguf> merged.gguf"
            )
    return reader


def field_json(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [field_json(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [field_json(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): field_json(v) for k, v in value.items()}
    return value


def read_metadata(reader: GGUFReader) -> dict:
    meta = {}
    for name, field in reader.fields.items():
        if name.startswith("GGUF."):
            continue
        try:
            meta[name] = field_json(field.contents())
        except Exception as exc:
            meta[name] = f"<unreadable: {exc}>"
    return meta


def kv_get(meta: dict, key: str, default=None):
    return meta.get(key, default)


def scalar(value, caster=float, default=None):
    if value is None:
        return default
    try:
        return caster(np.asarray(value).item() if isinstance(value, np.ndarray) else value)
    except Exception:
        return default


def tensor_np_shape(t) -> tuple:
    dims = [int(d) for d in t.shape]
    shp = tuple(reversed(dims))
    while len(shp) > 1 and shp[0] == 1:
        shp = shp[1:]
    return shp


def read_tensor_np(t):
    """Читает тензор из GGUF, возвращает np.ndarray (форма — numpy-раскладка без
    выравнивающих единиц GGUF). Квантованные типы дековантизируются в float32."""
    shp = tensor_np_shape(t)
    qt = t.tensor_type
    if qt in NATIVE_QTYPES:
        arr = np.asarray(t.data).reshape(shp)
        if not arr.flags.writeable:  # view из memmap — копия, чтобы torch не ругался
            arr = arr.copy()
        return arr
    flat = gguf_quants.dequantize(t.data, qt)
    return np.asarray(flat).reshape(shp)


def _strip_leading_ones(shape: tuple) -> tuple:
    while len(shape) > 1 and shape[0] == 1:
        shape = shape[1:]
    return shape


def read_tensor_raw(t):
    """Режим --quant raw: сырые байты тензора как writable uint8-копия.

    Квантованные типы — байты GGML-блоков (как лежат в файле); нативные float/int —
    те же байты, представленные как uint8 (logical-форма и dtype пишутся в sidecar).
    Выравнивающие единицы GGUF отбрасываются (как в tensor_np_shape).
    """
    arr = np.array(t.data)  # копия (memmap view -> writable)
    if t.tensor_type in NATIVE_QTYPES:
        arr = np.ascontiguousarray(arr).view(np.uint8)
    while arr.ndim > 1 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def raw_byte_shape(t) -> tuple:
    """Форма uint8-представления тензора (как её вернёт read_tensor_raw)."""
    if t.tensor_type in NATIVE_QTYPES:
        shp = tensor_np_shape(t)
        itemsize = np.dtype(_NATIVE_NUMPY_DTYPE[t.tensor_type]).itemsize
        return shp[:-1] + (shp[-1] * itemsize,)
    return _strip_leading_ones(tuple(int(x) for x in t.data.shape))


_NATIVE_NUMPY_DTYPE = {
    GGMLQuantizationType.F32: np.float32,
    GGMLQuantizationType.F16: np.float16,
    GGMLQuantizationType.F64: np.float64,
    GGMLQuantizationType.I8: np.int8,
    GGMLQuantizationType.I16: np.int16,
    GGMLQuantizationType.I32: np.int32,
    GGMLQuantizationType.I64: np.int64,
}


# ---------------------------------------------------------------------------
# generic-обратная карта имён (gguf.tensor_mapping)
# ---------------------------------------------------------------------------

# приоритет «стандартных» HF-листьев при выборе generic-алиаса (по MODEL_TENSOR)
HF_LEAF_PRIORITY = {
    "TOKEN_EMBD": ("embed_tokens", "tok_embeddings", "wte", "word_embeddings", "embedding"),
    "OUTPUT": ("lm_head", "embed_out", "output_layer"),
    "OUTPUT_NORM": ("norm", "final_layer_norm", "ln_f", "ln_out", "norm_f"),
    "ATTN_NORM": ("input_layernorm",),
    "ATTN_POST_NORM": ("post_attention_layernorm",),
    "ATTN_Q": ("q_proj",),
    "ATTN_K": ("k_proj",),
    "ATTN_V": ("v_proj",),
    "ATTN_OUT": ("o_proj",),
    "FFN_GATE": ("gate_proj",),
    "FFN_UP": ("up_proj",),
    "FFN_DOWN": ("down_proj",),
    "FFN_GATE_INP": ("gate",),
    "SSM_OUT": ("out_proj",),
}
# сегменты, исключающие экзотические/устаревшие алиасы при выборе
BAD_ALIAS_SEGMENTS = (
    ".layers.layers.", ".model.model.", "transformer.", "gpt_neox.", "backbone.",
    "encoder.", "decoder.", "rwkv.", "embeddings.", "embedding.", "head.",
    "in_out_embed", "ff_out", "gpt_",
)


def build_alias_reverse(arch_str: str, n_blocks: int):
    try:
        arch = MODEL_ARCH[arch_str.upper()]
    except KeyError:
        return None
    try:
        tmap = get_tensor_name_map(arch, n_blocks)
    except Exception:
        return None
    rev: dict[str, list[tuple[str, str]]] = {}
    for key, (tensor, gguf_name) in tmap.mapping.items():
        if key == gguf_name:
            continue
        rev.setdefault(gguf_name, []).append((key, tensor.name))
    return rev


def alias_lookup(rev: dict, gguf_name: str):
    """GGUF-имя -> HF-имя-кандидат (с учётом суффиксов .weight/.bias/.scale)."""
    bases = [gguf_name]
    for suf in (".weight", ".bias", ".scale"):
        if gguf_name.endswith(suf):
            bases.append(gguf_name[: -len(suf)])
            break
    for base in bases:
        entries = rev.get(base)
        if not entries:
            continue
        suffix = gguf_name[len(base):]
        prio = HF_LEAF_PRIORITY.get(entries[0][1], ())

        def score(item):
            alias, _tt = item
            leaf = alias.rsplit(".", 1)[-1]
            bad = any(s in alias for s in BAD_ALIAS_SEGMENTS)
            leaf_rank = prio.index(leaf) if leaf in prio else len(prio)
            no_prefix = not (alias.startswith("model.") or alias == "lm_head")
            return (bad, leaf_rank, no_prefix, alias.count("."), len(alias))

        return min(entries, key=score)[0] + suffix
    return None


# ---------------------------------------------------------------------------
# план конвертации
# ---------------------------------------------------------------------------

class PlanEntry:
    __slots__ = ("gguf_names", "hf_name", "transform", "dtype", "shape",
                 "n_bytes", "qtypes", "note")

    def __init__(self, gguf_names, hf_name, transform, dtype, shape,
                 qtypes, n_bytes, note=None):
        self.gguf_names = gguf_names
        self.hf_name = hf_name
        self.transform = transform
        self.dtype = dtype
        self.shape = shape
        self.qtypes = qtypes
        self.n_bytes = n_bytes
        self.note = note


def resolve_dtype(dtype_mode: str, native: str | None, override: str | None) -> str:
    if override:
        return override
    if dtype_mode != "auto":
        return dtype_mode
    return native if native else "bf16"


def shape_after_transform(shp: tuple, transform) -> tuple:
    kind = transform[0] if isinstance(transform, tuple) else transform
    if kind == "conv1d" and len(shp) == 2:
        return (shp[0], 1, shp[1])
    if kind == "prepend_one" and len(shp) == 1:
        return (1, shp[0])
    if kind == "reshape" and isinstance(transform, tuple):
        return tuple(transform[1])
    return shp


def build_plan(reader: GGUFReader, meta: dict, args, warnings: list,
               verbose_log: bool = True) -> tuple[list, str]:
    arch_str = str(kv_get(meta, "general.architecture", "")).lower()
    n_blocks = 0
    for key in meta:
        if key.endswith(".block_count"):
            n_blocks = scalar(meta[key], int, 0)
            break

    layout = args.layout
    if layout == "auto":
        layout = "reference" if (args.ref_repo or args.config_json) else "text-only"
    if (layout == "reference" and arch_str == "qwen35moe"
            and not (args.ref_repo or args.config_json)):
        warnings.append(
            "layout=reference без --ref-repo/--config-json: vision_config будет пуст, "
            "полная мультимодальная загрузка невозможна (в GGUF нет vision-тензоров). "
            "Для самодостаточной LLM-папки используйте --layout text-only."
        )

    # префикс "model.language_model." — только для мультимодальных обёрток qwen35moe
    # (у прочих архитектур HF-имена всегда начинаются с "model.")
    if arch_str == "qwen35moe" and layout == "reference":
        lm_prefix = "model.language_model."
    else:
        lm_prefix = "model."
    name_to_idx = {t.name: i for i, t in enumerate(reader.tensors)}
    tensors = reader.tensors

    # --- режим --legacy-raw: точный архив GGML-блоков, имена и формы без преобразований ---
    if getattr(args, "quant", "dequant") == "raw" and getattr(args, "legacy_raw", False):
        entries_raw: list[PlanEntry] = []
        skipped_filtered = 0
        for t in tensors:
            if args.tensors and not any(fnmatch.fnmatch(t.name, p) for p in args.tensors):
                skipped_filtered += 1
                continue
            byte_shape = raw_byte_shape(t)
            n_bytes = int(t.n_bytes)
            entries_raw.append(PlanEntry([t.name], t.name, None, torch.uint8, byte_shape,
                                         [t.tensor_type.name], n_bytes, note="raw"))
        if skipped_filtered and verbose_log:
            log(f"фильтр --tensors: пропущено тензоров: {skipped_filtered}")
        return entries_raw, "gguf-raw"

    user_map = {}
    if args.name_map:
        user_map = json.loads(Path(args.name_map).read_text(encoding="utf-8"))

    rev_alias = None
    if arch_str != "qwen35moe" and not args.keep_gguf_names:
        rev_alias = build_alias_reverse(arch_str, n_blocks)

    def match_rule(name: str):
        if args.keep_gguf_names:
            return name, None, None
        if arch_str == "qwen35moe":
            for pat, tmpl, transform, dov in QWEN35_RENAMES:
                m = re.match(pat, name)
                if m:
                    hf = tmpl.replace("{LM}", lm_prefix)
                    if "{L}" in tmpl:
                        hf = hf.replace("{L}", f"{lm_prefix}layers.{m.group(1)}.")
                    return hf, transform, dov
            return None, None, None
        if arch_str in MOE_SPLIT_ARCHS:
            for pat, tmpl, _axis in MOE_SPLIT_RENAMES:
                m = re.match(pat, name)
                if m:
                    # имя с плейсхолдером {e}; разбирается на попэкспертные записи ниже
                    return (f"{lm_prefix}layers.{m.group(1)}." + tmpl), None, None
        if arch_str.startswith("gemma"):
            for pat, tmpl in GEMMA_SCALE_RENAMES:
                m = re.match(pat, name)
                if m:
                    return tmpl.format(b=m.group(1)), None, None
        if rev_alias:
            hf = alias_lookup(rev_alias, name)
            if hf:
                return hf, None, None
        return None, None, None

    def apply_user_overrides(gguf_name: str, hf_name: str, transform, dtype_override):
        for pat, spec in user_map.items():
            if fnmatch.fnmatch(gguf_name, pat) or gguf_name == pat:
                if isinstance(spec, str):
                    spec = {"name": spec}
                if spec.get("name"):
                    hf_name = spec["name"]
                if spec.get("dtype"):
                    dtype_override = DTYPE_ALIASES.get(spec["dtype"], spec["dtype"])
                if spec.get("reshape"):
                    transform = ("reshape", tuple(spec["reshape"]))
                break
        return hf_name, transform, dtype_override

    def tensor_filtered(name: str) -> bool:
        return bool(args.tensors) and not any(fnmatch.fnmatch(name, p) for p in args.tensors)

    # --- склеенные группы (qwen35moe): по одной на блок, валидация до регистрации ---
    valid_fusions: list[tuple[str, list[str], str, int]] = []
    fusion_sources: dict[str, tuple] = {}
    if arch_str == "qwen35moe" and not args.keep_gguf_names:
        for group_id, pats, tmpl, axis in QWEN35_FUSIONS:
            per_pattern: list[dict[str, str]] = []
            for pat in pats:
                hits: dict[str, str] = {}
                for t in tensors:
                    mm = re.match(pat, t.name)
                    if mm:
                        hits[mm.group(1)] = t.name
                per_pattern.append(hits)
            blocks = set(per_pattern[0])
            for h in per_pattern[1:]:
                blocks &= set(h)
            all_blocks = set().union(*[set(h) for h in per_pattern])
            missing = sorted(all_blocks - blocks, key=int)
            if missing:
                warnings.append(f"fusion {group_id}: неполная группа источников для блоков "
                                f"{missing[:5]}{'...' if len(missing) > 5 else ''} — "
                                "эти тензоры останутся с GGUF-именами")
            for b in sorted(blocks, key=int):
                src_names = [h[b] for h in per_pattern]
                hf = tmpl.replace("{LM}", lm_prefix).replace("{L}", f"{lm_prefix}layers.{b}.")
                valid_fusions.append((group_id, src_names, hf, axis))
                for s in src_names:
                    fusion_sources[s] = (group_id, hf, axis)

    # --- обычный проход по тензорам ---
    entries: list[PlanEntry] = []
    seen_hf: dict[str, str] = {}
    skipped_filtered = 0

    def unique_hf(hf_name: str, src: str) -> str:
        if hf_name in seen_hf:
            warnings.append(f"дубль HF-имени {hf_name} ({src} и {seen_hf[hf_name]}) — "
                            f"переименовано в {hf_name}__dup")
            hf_name = hf_name + "__dup"
        seen_hf[hf_name] = src
        return hf_name

    skipped_generated = 0

    for t in tensors:
        name = t.name
        if tensor_filtered(name):
            skipped_filtered += 1
            continue
        if arch_str.startswith("gemma") and name in GEMMA_GENERATED_TENSORS:
            skipped_generated += 1
            continue  # конвертер генерирует сам (иначе дубль имени в GGUF)
        if name in fusion_sources:
            continue  # добавляется одной записью группы ниже

        hf_name, transform, dtype_override = match_rule(name)
        if hf_name is None:
            if not args.keep_gguf_names:
                warnings.append(f"имя не сопоставлено, оставлено как есть: {name}")
            hf_name = name
        hf_name, transform, dtype_override = apply_user_overrides(name, hf_name, transform, dtype_override)
        hf_name = unique_hf(hf_name, name)

        shp = tensor_np_shape(t)
        out_shp = shape_after_transform(shp, transform)
        native = NATIVE_QTYPES.get(t.tensor_type) if t.tensor_type in NATIVE_QTYPES else None
        dt = TORCH_DTYPES[resolve_dtype(args.dtype, native, dtype_override)]
        n_bytes = int(np.prod(out_shp)) * dt.itemsize
        entries.append(PlanEntry([name], hf_name, transform, dt, out_shp,
                                 [t.tensor_type.name], n_bytes))

    if skipped_filtered and verbose_log:
        log(f"фильтр --tensors: пропущено тензоров: {skipped_filtered}")
    if skipped_generated:
        warnings.append(f"пропущены конвертер-генерируемые тензоры ({skipped_generated} шт.): "
                        f"{sorted(GEMMA_GENERATED_TENSORS)} — convert_hf_to_gguf создаст их сам")

    # --- записи склейки ---
    skipped_fusion_groups = 0
    for group_id, src_names, hf, axis in valid_fusions:
        kept = [s for s in src_names if not tensor_filtered(s)]
        if len(kept) != len(src_names):
            skipped_fusion_groups += 1
            continue
        hf = unique_hf(hf, "+".join(src_names))
        parts, qtypes = [], []
        for s in src_names:
            t = tensors[name_to_idx[s]]
            parts.append(tensor_np_shape(t))
            qtypes.append(t.tensor_type.name)
        base = list(parts[0])
        base[axis] = sum(p[axis] for p in parts)
        out_shp = tuple(base)
        dt = TORCH_DTYPES[resolve_dtype(args.dtype, None, None)]
        n_bytes = int(np.prod(out_shp)) * dt.itemsize
        entries.append(PlanEntry(list(src_names), hf, ("concat", axis), dt, out_shp,
                                 qtypes, n_bytes, note=f"fusion:{group_id}"))
    if skipped_fusion_groups:
        warnings.append(f"fusion: группы, пропущенные из-за фильтра --tensors: {skipped_fusion_groups}")

    # --- попэкспертный разбор (qwen2moe/qwen3moe) ---
    if arch_str in MOE_SPLIT_ARCHS and not args.keep_gguf_names:
        n_experts = None
        for key in meta:
            if key.endswith(".expert_count"):
                n_experts = scalar(meta[key], int, None)
                if n_experts:
                    break
        split_entries = []
        leftover = []
        for ent in entries:
            src = ent.gguf_names[0]
            rule = next(((pat, tmpl, axis) for pat, tmpl, axis in MOE_SPLIT_RENAMES
                         if re.match(pat, src)), None)
            if rule is None:
                leftover.append(ent)
                continue
            if not n_experts:
                warnings.append(f"{src}: expert_count не найден в метаданных — тензор оставлен "
                                "слитым именем GGUF")
                ent.hf_name = src
                seen_hf[src] = src
                leftover.append(ent)
                continue
            pat, tmpl, axis = rule
            b = re.match(pat, src).group(1)
            # форма срезанного тензора: убираем ось экспертов
            shp_e = tuple(d for i, d in enumerate(ent.shape) if i != axis)
            n_bytes_e = int(np.prod(shp_e)) * ent.dtype.itemsize
            for e in range(n_experts):
                hf = unique_hf(f"{lm_prefix}layers.{b}." + tmpl.replace("{L}", "").format(e=e), src)
                split_entries.append(PlanEntry([src], hf, ("split", axis, e), ent.dtype,
                                               shp_e, ent.qtypes, n_bytes_e))
        entries = leftover + split_entries

    return entries, layout


# ---------------------------------------------------------------------------
# режим raw (HF-чекпойнт): семантический план -> план сырых GGML-блоков
# ---------------------------------------------------------------------------

NATIVE_FLOAT_QTYPES = {GGMLQuantizationType.F32, GGMLQuantizationType.F16,
                       GGMLQuantizationType.F64}


def raw_plan_from_semantic(reader: GGUFReader, semantic_entries: list,
                           warnings: list) -> list:
    """Семантический план (HF-имена/трансформы) -> план сырых блоков.

    * нативные F32/F16/F64 — обычные float-тензоры с HF-именами (без sidecar);
    * квантованные и целочисленные — uint8-байты GGML-блоков:
        - простой тензор: плоский uint8 (n_bytes), логическая форма в sidecar;
        - попэкспертный разбор ("split", 0, e): непрерывный срез байтов источника;
        - склейка ("concat", axis): конкатенация сырых байтов источников,
          sidecar хранит сегменты (qtype + логическая форма каждого).
    """
    tensors = reader.tensors
    name_to_idx = {t.name: i for i, t in enumerate(tensors)}
    entries: list[PlanEntry] = []
    for e in semantic_entries:
        srcs = e.gguf_names
        ts = [tensors[name_to_idx[s]] for s in srcs]

        # нативные float-тензоры: пишем как настоящие float-тензоры (split/reshape применимы)
        if len(ts) == 1 and ts[0].tensor_type in NATIVE_FLOAT_QTYPES:
            entries.append(PlanEntry(srcs, e.hf_name, e.transform, e.dtype, e.shape,
                                     [ts[0].tensor_type.name], e.n_bytes, note="raw:native"))
            continue

        if len(ts) > 1:  # склейка (fusion): сырые байты источников подряд
            sizes = [int(t.n_bytes) for t in ts]
            total = sum(sizes)
            concat_axis = e.transform[1] if isinstance(e.transform, tuple) else None
            entries.append(PlanEntry(srcs, e.hf_name, ("rawconcat", sizes, concat_axis),
                                     torch.uint8, (total,),
                                     [t.tensor_type.name for t in ts], total, note="raw:u8"))
            continue

        t = ts[0]
        qt = t.tensor_type
        kind = e.transform[0] if isinstance(e.transform, tuple) else e.transform
        if kind == "split":
            _k, axis, idx = e.transform
            if axis != 0:
                sys.exit(f"raw: split по оси {axis} != 0 не поддерживается ({e.hf_name})")
            lshp = tensor_np_shape(t)
            bs, tsz = GGML_QUANT_SIZES[qt]
            chunk_el = int(np.prod(lshp[1:])) if len(lshp) > 1 else 1
            if chunk_el % bs:
                sys.exit(f"raw: {e.hf_name}: срез эксперта ({chunk_el} эл.) не кратен "
                         f"block_size {bs} — сырой срез невозможен")
            seg_bytes = chunk_el // bs * tsz
            entries.append(PlanEntry(srcs, e.hf_name, ("rawslice", idx * seg_bytes, seg_bytes),
                                     torch.uint8, (seg_bytes,), [qt.name], seg_bytes,
                                     note="raw:u8"))
            continue

        # простой тензор: полный сырой блок, форма в sidecar = итоговая логическая
        entries.append(PlanEntry(srcs, e.hf_name, e.transform, torch.uint8,
                                 (int(t.n_bytes),), [qt.name], int(t.n_bytes), note="raw:u8"))
    return entries


def write_raw_sidecar_hf(reader: GGUFReader, entries: list, out_dir: Path,
                         in_path: Path, arch_str: str, meta: dict) -> Path:
    """Sidecar v2 для raw-HF-режима: сегменты по HF-именам для дековантизации при чтении."""
    tensors = reader.tensors
    name_to_t = {t.name: t for t in tensors}
    tensors_info: dict[str, dict] = {}
    qtypes_used: dict[str, list] = {}
    total = 0
    for e in entries:
        if e.note != "raw:u8":
            continue
        segments = []
        concat_axis = None
        if isinstance(e.transform, tuple) and e.transform[0] == "rawconcat":
            _k, sizes, concat_axis = e.transform
            for s, nb in zip(e.gguf_names, sizes):
                t = name_to_t[s]
                segments.append(_sidecar_segment(t.tensor_type, tensor_np_shape(t), nb))
        else:
            t = name_to_t[e.gguf_names[0]]
            qt = t.tensor_type
            if isinstance(e.transform, tuple) and e.transform[0] == "rawslice":
                lshp = tensor_np_shape(t)
                _k, off, nb = e.transform
                lshape = tuple(d for i, d in enumerate(lshp) if i != 0)
            else:
                lshape = e.shape
                nb = int(t.n_bytes)
            segments.append(_sidecar_segment(qt, lshape, nb))
        tensors_info[e.hf_name] = {
            "segments": segments,
            "concat_axis": concat_axis,
            "target_shape": list(e.shape),
            "target_dtype": "f32",
            "n_bytes": int(e.n_bytes),
        }
        total += int(e.n_bytes)
        for seg in segments:
            bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType[seg["qtype"]]]
            qtypes_used.setdefault(seg["qtype"], [int(bs), int(ts)])
    sidecar = {
        "format": "gguf-raw-hf-v2",
        "description": (
            "Веса хранятся как сырые GGML-блоки (uint8-тензоры safetensors) под HF-именами. "
            "convert_hf_to_gguf (с патчем base.py) дековантизирует сегменты по этому sidecar "
            "при чтении; convert_gguf_to_safetensors-подобные инструменты могут собирать GGUF "
            "байт-в-байт (qtype + n_bytes сегментов)."
        ),
        "source_gguf": {
            "path": str(in_path),
            "size_bytes": in_path.stat().st_size,
            "architecture": arch_str,
            "general_file_type": meta.get("general.file_type"),
            "general_name": meta.get("general.name"),
        },
        "tensor_count": len(tensors_info),
        "total_weight_bytes": total,
        "ggml_block_sizes": qtypes_used,
        "tensors": tensors_info,
    }
    path = out_dir / "gguf_raw_weights.json"
    path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def _sidecar_segment(qt, logical_shape: tuple, n_bytes: int) -> dict:
    native = NATIVE_QTYPES.get(qt)
    if qt in NATIVE_QTYPES:
        storage = "float" if native else "int"
        native_dtype = native or qt.name.lower()
    else:
        storage = "ggml_quant"
        native_dtype = None
    return {
        "qtype": qt.name,
        "qtype_id": int(qt),
        "storage": storage,
        "native_dtype": native_dtype,
        "logical_shape": list(logical_shape),
        "n_bytes": int(n_bytes),
    }


# ---------------------------------------------------------------------------
# применение трансформов к torch-тензорам
# ---------------------------------------------------------------------------

def to_torch(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.dtype != dtype:
        t = t.to(dtype)
    return t


def apply_transform(t: torch.Tensor, transform) -> torch.Tensor:
    if transform is None:
        return t
    kind = transform[0] if isinstance(transform, tuple) else transform
    if kind == "conv1d":
        return t.reshape(t.shape[0], 1, t.shape[1]) if t.ndim == 2 else t
    if kind == "prepend_one":
        return t.reshape(1, -1) if t.ndim == 1 else t
    if kind == "reshape":
        return t.reshape(transform[1])
    if kind == "split":
        _kind, axis, idx = transform
        return t.select(axis, idx)
    raise ValueError(f"unknown transform: {transform}")


# ---------------------------------------------------------------------------
# config.json
# ---------------------------------------------------------------------------

def build_qwen35_config(reader: GGUFReader, meta: dict, layout: str,
                        tokens: list, warnings: list) -> dict:
    g = lambda k, d=None: kv_get(meta, f"qwen35moe.{k}", d)
    hidden = scalar(g("embedding_length"), int, 0)
    n_layers = scalar(g("block_count"), int, 0)
    n_heads = scalar(g("attention.head_count"), int, 0)
    n_kv = scalar(g("attention.head_count_kv"), int, n_heads) or n_heads
    head_dim = scalar(g("attention.key_length"), int, 0) or (hidden // n_heads if n_heads else 0)
    ctx_len = scalar(g("context_length"), int, 0)
    vocab = len(tokens) if tokens else 0
    if not vocab:
        te = next((t for t in reader.tensors if t.name == "token_embd.weight"), None)
        if te is not None:
            shp = tensor_np_shape(te)
            vocab = shp[0] if shp else 0

    interval = scalar(g("full_attention_interval"), int, 0)
    layer_types = []
    if interval > 0 and n_layers:
        layer_types = ["full_attention" if (i % interval) == interval - 1 else "linear_attention"
                       for i in range(n_layers)]
    else:
        warnings.append("full_attention_interval не найден — layer_types не сгенерированы")

    ssm_inner = scalar(g("ssm.inner_size"), int, 0)
    ssm_state = scalar(g("ssm.state_size"), int, 0)
    ssm_groups = scalar(g("ssm.group_count"), int, 0)
    linear_num_value_heads = ssm_inner // ssm_state if ssm_inner and ssm_state else 0

    linear_key_head_dim = None
    attn_output_gate = False
    qkv_t = next((t for t in reader.tensors
                  if re.match(r"^blk\.\d+\.attn_qkv\.weight$", t.name)), None)
    q_t = next((t for t in reader.tensors if re.match(r"^blk\.\d+\.attn_q\.weight$", t.name)), None)
    if qkv_t is not None and ssm_inner and ssm_groups:
        qkv_dim = tensor_np_shape(qkv_t)[0]
        linear_key_head_dim = (qkv_dim - ssm_inner) // 2 // ssm_groups
    if q_t is not None and n_heads and head_dim:
        attn_output_gate = tensor_np_shape(q_t)[0] == 2 * n_heads * head_dim

    sections = g("rope.dimension_sections")
    if sections:
        # mrope_section: ровно 3 сетки (t/h/w); в GGUF хранится с дополнением до 4 значений
        sections = [int(x) for x in sections]
        sections = sections[:3] if len(sections) >= 3 else sections + [0] * (3 - len(sections))
    rope_dim = scalar(g("rope.dimension_count"), int, 0)
    partial_rotary = (rope_dim / head_dim) if rope_dim and head_dim else None

    text = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": attn_output_gate,
        "dtype": "bfloat16",
        "eos_token_id": scalar(kv_get(meta, "tokenizer.ggml.eos_token_id"), int),
        "full_attention_interval": interval or None,
        "head_dim": head_dim or None,
        "hidden_act": "silu",
        "hidden_size": hidden or None,
        "initializer_range": 0.02,
        "layer_types": layer_types or None,
        "linear_conv_kernel_dim": scalar(g("ssm.conv_kernel"), int, 0) or None,
        "linear_key_head_dim": linear_key_head_dim,
        "linear_num_key_heads": ssm_groups or None,
        "linear_num_value_heads": linear_num_value_heads or None,
        "linear_value_head_dim": ssm_state or None,
        "max_position_embeddings": ctx_len or None,
        "mlp_only_layers": [],
        "model_type": "qwen3_5_moe_text",
        "moe_intermediate_size": scalar(g("expert_feed_forward_length"), int, 0) or None,
        "num_attention_heads": n_heads or None,
        "num_experts": scalar(g("expert_count"), int, 0) or None,
        "num_experts_per_tok": scalar(g("expert_used_count"), int, 0) or None,
        "num_hidden_layers": n_layers or None,
        "num_key_value_heads": n_kv or None,
        "rms_norm_eps": float(g("attention.layer_norm_rms_epsilon", 1e-6) or 1e-6),
        "router_aux_loss_coef": 0.001,
        "shared_expert_intermediate_size": scalar(g("expert_shared_feed_forward_length"), int, 0) or None,
        "use_cache": True,
        "vocab_size": vocab or None,
        "mamba_ssm_dtype": "float32",
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": sections,
            "rope_type": "default",
            "rope_theta": float(g("rope.freq_base", 10000000.0) or 10000000.0),
            "partial_rotary_factor": partial_rotary,
        },
    }
    text = {k: v for k, v in text.items() if v is not None}

    if layout == "text-only":
        return {"architectures": ["Qwen3_5MoeForCausalLM"], **text}

    cfg = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": text,
        "tie_word_embeddings": False,
        "transformers_version": TRANSFORMERS_VERSION,
    }
    warnings.append(
        "layout=reference без --ref-repo/--config-json: vision_config не сгенерирован "
        "(в GGUF нет vision-тензоров) — мультимодальная загрузка невозможна; "
        "для LLM-папки используйте --layout text-only."
    )
    if tokens:
        for key, content in (("image_token_id", "<|image_pad|>"), ("video_token_id", "<|video_pad|>"),
                             ("vision_start_token_id", "<|vision_start|>"),
                             ("vision_end_token_id", "<|vision_end|>")):
            try:
                cfg[key] = tokens.index(content)
            except ValueError:
                pass
    return cfg


def build_generic_config(meta: dict, arch_str: str, reader: GGUFReader,
                         tokens: list, warnings: list) -> dict:
    model_type, arch_cls = GENERIC_ARCH_TABLE.get(
        arch_str, (arch_str, f"{arch_str.title().replace('_', '')}ForCausalLM"))
    if arch_str not in GENERIC_ARCH_TABLE:
        warnings.append(f"архитектура '{arch_str}' нет в generic-таблице — проверьте config.json вручную")

    g = lambda k, d=None: kv_get(meta, f"{arch_str}.{k}", d)
    hidden = scalar(g("embedding_length"), int, 0)
    n_layers = scalar(g("block_count"), int, 0)
    n_heads = scalar(g("attention.head_count"), int, 0)
    n_kv = scalar(g("attention.head_count_kv"), int, n_heads) or n_heads
    ffn = scalar(g("feed_forward_length"), int, 0)
    ctx_len = scalar(g("context_length"), int, 0)
    vocab = len(tokens) if tokens else 0
    if not vocab:
        te = next((t for t in reader.tensors if t.name == "token_embd.weight"), None)
        if te is not None:
            shp = tensor_np_shape(te)
            vocab = shp[0] if shp else 0
    has_output = any(t.name == "output.weight" for t in reader.tensors)

    cfg = {
        "architectures": [arch_cls],
        "model_type": model_type,
        "hidden_size": hidden or None,
        "intermediate_size": ffn or None,
        "num_attention_heads": n_heads or None,
        "num_hidden_layers": n_layers or None,
        "num_key_value_heads": n_kv or None,
        "vocab_size": vocab or None,
        "max_position_embeddings": ctx_len or None,
        "rms_norm_eps": float(g("attention.layer_norm_rms_epsilon", 1e-5) or 1e-5),
        "rope_theta": float(g("rope.freq_base", 10000.0) or 10000.0),
        "tie_word_embeddings": not has_output,
        "torch_dtype": "bfloat16",
        "transformers_version": TRANSFORMERS_VERSION,
    }
    expert_count = g("expert_count")
    if expert_count is None:
        # некоторые GGUF (например gemma4 MoE от сторонних конвертеров) не содержат
        # {arch}.expert_count — восстанавливаем из формы MoE-тензоров
        for t in reader.tensors:
            shp = tensor_np_shape(t)
            if not shp:
                continue
            n = None
            if re.search(r"ffn_(gate|up|down)_exps", t.name):
                # GGUF-стек: последний dims = n_experts
                n = shp[-1]
            elif ".mlp.experts." in t.name or t.name.startswith("mlp.experts."):
                # HF-стек: первый dims = n_experts
                n = shp[0]
            if n and n > 1:
                expert_count = int(n)
                warnings.append(
                    f"{arch_str}.expert_count отсутствует в GGUF — определён из формы "
                    f"{t.name}: {expert_count}")
                break
    if expert_count is not None:
        cfg["num_experts"] = int(expert_count)
        if arch_str.startswith("gemma"):
            # HF-конфиги Gemma-MoE используют имя num_local_experts
            cfg["num_local_experts"] = int(expert_count)
        ept = g("expert_used_count")
        if ept is not None:
            cfg["num_experts_per_tok"] = int(ept)
        e_ffn = g("expert_feed_forward_length")
        if e_ffn is not None:
            cfg["moe_intermediate_size"] = int(e_ffn)
        se_ffn = g("expert_shared_feed_forward_length")
        if se_ffn is not None:
            cfg["shared_expert_intermediate_size"] = int(se_ffn)
        if arch_str == "qwen3moe":
            cfg["norm_topk_prob"] = True
            cfg["decoder_sparse_step"] = scalar(g("expert_interval"), int, 1)
    return {k: v for k, v in cfg.items() if v is not None}


def build_generation_config(meta: dict) -> dict | None:
    gen = {}
    temp = scalar(kv_get(meta, "general.sampling.temp"))
    top_k = scalar(kv_get(meta, "general.sampling.top_k"), int)
    top_p = scalar(kv_get(meta, "general.sampling.top_p"))
    eos = scalar(kv_get(meta, "tokenizer.ggml.eos_token_id"), int)
    pad = scalar(kv_get(meta, "tokenizer.ggml.padding_token_id"), int)
    bos = scalar(kv_get(meta, "tokenizer.ggml.bos_token_id"), int)
    if temp is not None:
        gen["temperature"] = temp
    if top_k is not None:
        gen["top_k"] = top_k
    if top_p is not None:
        gen["top_p"] = top_p
    if eos is not None:
        gen["eos_token_id"] = eos
    if pad is not None:
        gen["pad_token_id"] = pad
    if bos is not None:
        gen["bos_token_id"] = bos
    if not gen:
        return None
    gen["do_sample"] = True
    gen["transformers_version"] = TRANSFORMERS_VERSION
    return gen


# ---------------------------------------------------------------------------
# токенизатор
# ---------------------------------------------------------------------------

TOK_CLASS_SP_BY_ARCH = {
    "gemma": "GemmaTokenizerFast", "gemma2": "GemmaTokenizerFast",
    "gemma3": "GemmaTokenizerFast", "gemma3n": "GemmaTokenizerFast",
    "gemma4": "GemmaTokenizerFast",
    "llama": "LlamaTokenizerFast", "mistral": "LlamaTokenizerFast",
    "phi3": "Phi3TokenizerFast",
}


def build_sp_like_tokenizer(reader: GGUFReader, meta: dict, arch_str: str,
                            out_dir: Path, tokens: list, kind: str,
                            warnings: list) -> bool:
    """Fast-токенизатор для sentencepiece-подобных GGUF (llama/gemma/...).

    Точный SentencePiece из GGUF не восстановить (merges/правила SP не хранятся),
    поэтому собираем loadable tokenizer.json с ТОЧНЫМ словарём (id -> токен) и
    спец-токенами. Формат — BPE с byte_fallback и Sequence-декодером: именно его
    требует gguf.LlamaHfVocab в convert_hf_to_gguf.py (Gemma3/Gemma4 и др.),
    поэтому папка конвертируется обратно в GGUF без патчей llama.cpp.
    Merges синтезируются из словаря (каждый составной токен раскладывается на
    два словарных куска), сегментация приблизительная (для точной — --ref-repo).
    """
    types_f = reader.get_field("tokenizer.ggml.token_type")
    types = [int(x) for x in types_f.contents()] if types_f is not None else [1] * len(tokens)

    if Counter(types).get(1, 0) * 2 >= len(types):
        special_types = SPECIAL_TYPES_NEW
    else:
        special_types = SPECIAL_TYPES_OLD
    special_ids = sorted({i for i, ty in enumerate(types)
                          if ty in special_types and i < len(tokens)})

    def tok_id(key):
        v = scalar(kv_get(meta, f"tokenizer.ggml.{key}"), int)
        return v if v is not None and 0 <= v < len(tokens) else None

    bos, eos, pad, unk = (tok_id(k) for k in
                          ("bos_token_id", "eos_token_id", "padding_token_id", "unk_token_id"))
    vocab = {tok: i for i, tok in enumerate(tokens)}

    # Синтез merges: составной токен достижим в BPE, если раскладывается на два
    # уже достижимых словарных куска (базис — однобайтовые <0xXX> и однобуквенные).
    byte_re = re.compile(r"<0x[0-9A-Fa-f]{2}>$")
    reachable = {t for t in tokens if len(t) == 1 or byte_re.fullmatch(t)}
    merges = []
    for tok in sorted(vocab, key=len):
        if tok in reachable:
            continue
        for i in range(1, len(tok)):
            if tok[:i] in reachable and tok[i:] in reachable:
                merges.append([tok[:i], tok[i:]])
                reachable.add(tok)
                break
    if len(reachable) < len(vocab):
        warnings.append(
            f"{len(vocab) - len(reachable)} токенов словаря не раскладываются на два "
            f"словарных куска — BPE-merges для них не синтезированы (сегментация "
            f"приблизительная; для точной используйте --ref-repo)")

    unk_tok = tokens[unk] if unk is not None else None
    added_ids = sorted(set(special_ids) | ({unk} if unk is not None else set()))
    js = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": i, "content": tokens[i], "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True}
            for i in added_ids
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁",
                          "prepend_scheme": "always", "split": True},
        "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
        ]},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": unk_tok,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    (out_dir / "tokenizer.json").write_text(
        json.dumps(js, ensure_ascii=False), encoding="utf-8")
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    warnings.append(
        "BPE-совместимый tokenizer.json (byte_fallback, синтезированные merges): "
        "ids и спец-токены точны; scores из tokenizer.ggml.scores в обратной GGUF-конвертации "
        "не сохраняются (LlamaHfVocab пишет -1000, как и стандартная HF->GGUF конвертация)")

    special_map = {}
    for name, val in (("bos_token", bos), ("eos_token", eos),
                      ("pad_token", pad), ("unk_token", unk)):
        if val is not None:
            special_map[name] = val
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(special_map, ensure_ascii=False, indent=2), encoding="utf-8")

    added_decoder = {str(i): {"content": tokens[i], "lstrip": False, "normalized": False,
                              "rstrip": False, "single_word": False, "special": True}
                     for i in added_ids}
    tok_config = {
        "added_tokens_decoder": added_decoder,
        "clean_up_tokenization_spaces": False,
        "model_max_length": scalar(kv_get(meta, f"{arch_str}.context_length"), int) or 1000000,
        "tokenizer_class": TOK_CLASS_SP_BY_ARCH.get(arch_str, "PreTrainedTokenizerFast"),
    }
    for name, val in (("bos_token", bos), ("eos_token", eos),
                      ("pad_token", pad), ("unk_token", unk)):
        if val is not None:
            tok_config[name] = tokens[val]
    if arch_str.startswith(("gemma", "llama", "mistral")):
        tok_config["add_bos_token"] = True
        tok_config["add_eos_token"] = False
    chat_template = kv_get(meta, "tokenizer.chat_template")
    if chat_template:
        tok_config["chat_template"] = str(chat_template)
        (out_dir / "chat_template.jinja").write_text(str(chat_template), encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_config, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"токенизатор собран из GGUF ({kind}): vocab={len(vocab)}, "
        f"special={len(added_ids)}, model={tok_config['tokenizer_class']} "
        f"(приближённый sentencepiece; для точного — --ref-repo)")
    return True


def reconstruct_tokenizer(reader: GGUFReader, meta: dict, arch_str: str,
                          out_dir: Path, warnings: list) -> bool:
    tokens_f = reader.get_field("tokenizer.ggml.tokens")
    if tokens_f is None:
        warnings.append("tokenizer.ggml.tokens отсутствует в GGUF — файлы токенизатора не созданы "
                        "(используйте --ref-repo/--tokenizer-from)")
        return False
    tokens = [str(x) for x in tokens_f.contents()]
    kind = str(kv_get(meta, "tokenizer.ggml.model", "")).lower()
    if kind not in ("gpt2", "bpe"):
        # sentencepiece-подобные (llama/gemma/...): точный SP не восстановить —
        # собираем loadable fast-токенизатор с точным словарём и спец-токенами
        return build_sp_like_tokenizer(reader, meta, arch_str, out_dir, tokens, kind, warnings)

    types_f = reader.get_field("tokenizer.ggml.token_type")
    merges_f = reader.get_field("tokenizer.ggml.merges")
    merges = [str(x) for x in merges_f.contents()] if merges_f is not None else []
    types = [int(x) for x in types_f.contents()] if types_f is not None else [1] * len(tokens)

    # определение конвенции token_type: в новой NORMAL=1 (большинство токенов),
    # в старой NORMAL=0
    if Counter(types).get(1, 0) * 2 >= len(types):
        special_types = SPECIAL_TYPES_NEW
    else:
        special_types = SPECIAL_TYPES_OLD

    vocab = {tok: i for i, tok in enumerate(tokens)}
    special_ids = [i for i, ty in enumerate(types)
                   if ty in special_types and i < len(tokens)]

    def tok_at(fid):
        fid = scalar(fid, int)
        if fid is None:
            return None
        return tokens[fid] if 0 <= fid < len(tokens) else None

    bos = tok_at(kv_get(meta, "tokenizer.ggml.bos_token_id"))
    eos = tok_at(kv_get(meta, "tokenizer.ggml.eos_token_id"))
    pad = tok_at(kv_get(meta, "tokenizer.ggml.padding_token_id"))
    unk = tok_at(kv_get(meta, "tokenizer.ggml.unk_token_id"))
    chat_template = kv_get(meta, "tokenizer.chat_template")
    pre = str(kv_get(meta, "tokenizer.ggml.pre", "")).lower()
    add_prefix_space = bool(kv_get(meta, "tokenizer.ggml.add_space_prefix", False))

    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out_dir / "merges.txt").write_text("\n".join(merges) + ("\n" if merges else ""), encoding="utf-8")

    special_map = {}
    for name, val in (("bos_token", bos), ("eos_token", eos),
                      ("pad_token", pad), ("unk_token", unk)):
        if val is not None:
            special_map[name] = val
    (out_dir / "special_tokens_map.json").write_text(
        json.dumps(special_map, ensure_ascii=False, indent=2), encoding="utf-8")

    tok_class = TOK_CLASS_BY_PRE.get(pre)
    if tok_class is None and pre.startswith("qwen"):
        tok_class = "Qwen2Tokenizer"
    if tok_class is None:
        warnings.append(f"tokenizer_class неизвестен для pre={pre!r} — "
                        "подставьте класс вручную в tokenizer_config.json")

    added_decoder = {}
    for i in special_ids:
        added_decoder[str(i)] = {
            "content": tokens[i], "lstrip": False, "normalized": False,
            "rstrip": False, "single_word": False, "special": True,
        }
    tok_config = {
        "add_prefix_space": add_prefix_space,
        "added_tokens_decoder": added_decoder,
        "bos_token": bos,
        "clean_up_tokenization_spaces": False,
        "eos_token": eos,
        "model_max_length": scalar(kv_get(meta, f"{arch_str}.context_length"), int) or None,
        "pad_token": pad,
        "unk_token": unk,
    }
    if chat_template:
        tok_config["chat_template"] = str(chat_template)
        (out_dir / "chat_template.jinja").write_text(str(chat_template), encoding="utf-8")
    if tok_class:
        tok_config["tokenizer_class"] = tok_class
    tok_config = {k: v for k, v in tok_config.items() if v is not None}
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_config, ensure_ascii=False, indent=2), encoding="utf-8")

    # tokenizer.json (fast): BPE + NFC + Qwen/GPT2-претокенизатор + ByteLevel-декодер
    try:
        from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
        from tokenizers import models as tok_models
    except ImportError:
        warnings.append("пакет tokenizers не установлен — tokenizer.json не создан "
                        "(vocab.json/merges.txt записаны)")
        return True

    regex = QWEN_PRETOKENIZE_REGEX if pre.startswith("qwen") else GPT2_PRETOKENIZE_REGEX
    # tokenizers ожидает merges как список пар (left, right), а не строк "left right"
    merges_lib = []
    for m in merges:
        parts = m.split(" ", 1)
        if len(parts) == 2:
            merges_lib.append((parts[0], parts[1]))
    if len(merges_lib) != len(merges):
        warnings.append(f"merges: пропущено некорректных записей: {len(merges) - len(merges_lib)}")
    bpe = tok_models.BPE(vocab=vocab, merges=merges_lib, unk_token=None,
                         continuing_subword_prefix="", end_of_word_suffix="",
                         fuse_unk=False, byte_fallback=False)
    fast = Tokenizer(bpe)
    fast.normalizer = normalizers.NFC()
    fast.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=add_prefix_space, use_regex=False),
    ])
    fast.decoder = decoders.ByteLevel()
    js = json.loads(fast.to_str())
    js["added_tokens"] = [
        {"id": i, "content": tokens[i], "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for i in special_ids
    ]
    (out_dir / "tokenizer.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    log(f"токенизатор восстановлен из GGUF: vocab={len(vocab)}, merges={len(merges)}, "
        f"special={len(special_ids)} (претокенизатор: {'qwen' if pre.startswith('qwen') else 'gpt2'})")
    return True


def copy_ref_tokenizer(ref_dir: Path, out_dir: Path, warnings: list) -> bool:
    names = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
             "special_tokens_map.json", "chat_template.jinja", "tokenizer.model"]
    copied = []
    for name in names:
        src = ref_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    if not copied:
        warnings.append(f"в {ref_dir} не найдено файлов токенизатора")
        return False
    log(f"токенизатор скопирован из оригинального чекпойнта: {', '.join(copied)}")
    return True


# ---------------------------------------------------------------------------
# --ref-repo: скачивание вспомогательных файлов
# ---------------------------------------------------------------------------

def resolve_ref(ref: str, cache_dir: Path) -> Path:
    p = Path(ref)
    if p.is_dir():
        return p
    cache_dir.mkdir(parents=True, exist_ok=True)
    repo = ref
    if "huggingface.co" in repo:
        parts = repo.split("huggingface.co/")[-1].split("/")
        repo = "/".join(parts[:2])
    base = f"https://huggingface.co/{repo}/resolve/main/"
    log(f"скачивание вспомогательных файлов из HF: {repo}")
    for name in REF_FILES:
        dest = cache_dir / name
        if dest.exists():
            continue
        try:
            req = urllib.request.Request(base + name, headers={"User-Agent": "gguf-to-safetensors"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            dest.write_bytes(data)
            log(f"  {name}: {human(len(data))}")
        except Exception as exc:
            log(f"  {name}: пропущено ({exc})")
    return cache_dir


# ---------------------------------------------------------------------------
# конвертация
# ---------------------------------------------------------------------------

def convert(reader: GGUFReader, entries: list, out_dir: Path, args, warnings: list) -> dict:
    name_to_idx = {t.name: i for i, t in enumerate(reader.tensors)}
    tensors = reader.tensors
    shard_budget = int(args.shard_size_gb * (1024 ** 3))

    shard_files: list[str] = []
    weight_map: dict[str, str] = {}
    shard_tensors: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    total_bytes = 0
    done = 0
    t0 = time.time()

    def flush_shard():
        nonlocal shard_tensors, shard_bytes
        if not shard_tensors:
            return
        name = f"model-{len(shard_files) + 1:05d}-of-PLACEHOLDER.safetensors"
        st_save_file(shard_tensors, str(out_dir / name), metadata={"format": "pt"})
        shard_files.append(name)
        for k in shard_tensors:
            weight_map[k] = name
        log(f"  записан шарт {name}: {len(shard_tensors)} тензоров, {human(shard_bytes)}")
        shard_tensors = {}
        shard_bytes = 0

    def emit(hf_name: str, tt: torch.Tensor, note: str | None):
        nonlocal shard_bytes, total_bytes, done
        tt = tt.contiguous()
        if shard_tensors and shard_bytes + tt.numel() * tt.element_size() > shard_budget:
            flush_shard()
        shard_tensors[hf_name] = tt
        shard_bytes += tt.numel() * tt.element_size()
        total_bytes += tt.numel() * tt.element_size()
        done += 1
        if done == len(entries) or done % log_every == 0:
            log(f"[{done}/{len(entries)}] {hf_name}  {tt.dtype}  {tuple(tt.shape)}  "
                f"{human(tt.numel() * tt.element_size())}"
                + (f"  [{note}]" if note else "")
                + f"  (всего {human(total_bytes)}, {time.time() - t0:.0f}s)")

    n = len(entries)
    log_every = 1 if n <= 200 else max(1, n // 200)

    # группы одноисточниковых записей (напр. 512 срезов попэкспертного разбора):
    # источник читается/дековантизируется один раз
    single_groups: dict[str, list[PlanEntry]] = OrderedDict()
    for ent in entries:
        if len(ent.gguf_names) == 1:
            single_groups.setdefault(ent.gguf_names[0], []).append(ent)
    processed_sources: set[str] = set()

    for ent in entries:
        if args.quant == "raw" and not getattr(args, "legacy_raw", False):
            # raw-HF: сырые GGML-блоки / нативные float-тензоры, без дековантизации
            if ent.note == "raw:native":
                t = tensors[name_to_idx[ent.gguf_names[0]]]
                tt = apply_transform(to_torch(read_tensor_np(t), ent.dtype), ent.transform)
            else:
                if isinstance(ent.transform, tuple) and ent.transform[0] == "rawconcat":
                    arrs = [np.asarray(read_tensor_raw(tensors[name_to_idx[g]])).ravel()
                            for g in ent.gguf_names]
                    tt = to_torch(np.concatenate(arrs), torch.uint8)
                else:
                    arr = np.asarray(read_tensor_raw(tensors[name_to_idx[ent.gguf_names[0]]])).ravel()
                    if isinstance(ent.transform, tuple) and ent.transform[0] == "rawslice":
                        _k, off, nb = ent.transform
                        arr = arr[off:off + nb]
                    tt = to_torch(arr, torch.uint8)
            if tuple(tt.shape) != tuple(ent.shape):
                warnings.append(f"{ent.hf_name}: форма {tuple(tt.shape)} != плановой {tuple(ent.shape)}")
            emit(ent.hf_name, tt, ent.note)
            continue

        if len(ent.gguf_names) > 1:  # склейка
            parts = []
            for gname in ent.gguf_names:
                t = tensors[name_to_idx[gname]]
                parts.append(to_torch(read_tensor_np(t), ent.dtype))
            tt = torch.cat(parts, dim=ent.transform[1])
            if tuple(tt.shape) != tuple(ent.shape):
                warnings.append(f"{ent.hf_name}: форма {tuple(tt.shape)} != плановой {tuple(ent.shape)}")
            emit(ent.hf_name, tt, ent.note)
            continue

        src = ent.gguf_names[0]
        if src in processed_sources:
            continue
        processed_sources.add(src)
        group = single_groups[src]
        t = tensors[name_to_idx[src]]
        if args.quant == "raw":
            base = to_torch(read_tensor_raw(t), torch.uint8)
        else:
            base = to_torch(read_tensor_np(t), group[0].dtype)
        for e2 in group:
            tt = apply_transform(base, e2.transform)
            if e2.shape is not None and tuple(tt.shape) != tuple(e2.shape):
                warnings.append(f"{e2.hf_name}: форма {tuple(tt.shape)} != плановой {tuple(e2.shape)}")
            emit(e2.hf_name, tt, e2.note)

    flush_shard()

    # финальные имена шартров
    total_shards = len(shard_files)
    for i, old in enumerate(shard_files):
        new = f"model-{i + 1:05d}-of-{total_shards:05d}.safetensors"
        if old != new:
            (out_dir / old).rename(out_dir / new)
            for k, v in weight_map.items():
                if v == old:
                    weight_map[k] = new

    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "n_tensors": done,
        "n_shards": total_shards,
        "total_bytes": total_bytes,
        "elapsed_s": time.time() - t0,
        "shard_files": shard_files,
    }


ST_DTYPE_NAMES = {torch.float32: "F32", torch.float16: "F16",
                  torch.bfloat16: "BF16", torch.float64: "F64",
                  torch.uint8: "U8"}


def write_raw_sidecar(reader: GGUFReader, entries: list, out_dir: Path,
                      in_path: Path, arch_str: str, meta: dict) -> Path:
    """Sidecar для --quant raw: карта тензоров для побайтового восстановления GGUF."""
    name_to_t = {t.name: t for t in reader.tensors}
    tensors_info: dict[str, dict] = {}
    qtypes_used: dict[str, list] = {}
    total = 0
    for e in entries:
        t = name_to_t[e.gguf_names[0]]
        qt = t.tensor_type
        bs, ts = GGML_QUANT_SIZES[qt]
        qtypes_used[qt.name] = [int(bs), int(ts)]
        native = NATIVE_QTYPES.get(qt)
        if qt in NATIVE_QTYPES:
            storage = "float" if native else "int"
            native_dtype = native or qt.name.lower()  # "f32"/"f16"/"f64" или "i8"/"i16"/...
        else:
            storage = "ggml_quant"
            native_dtype = None
        tensors_info[e.hf_name] = {
            "qtype": qt.name,
            "qtype_id": int(qt),
            "storage": storage,
            "native_dtype": native_dtype,
            "logical_shape": list(tensor_np_shape(t)),
            "byte_shape": list(e.shape),
            "block_size": int(bs),
            "type_size": int(ts),
            "n_bytes": int(t.n_bytes),
        }
        total += int(t.n_bytes)
    sidecar = {
        "format": "gguf-raw-blocks-v1",
        "description": (
            "Веса хранятся как сырые GGML-блоки (uint8-тензоры safetensors) с GGUF-именами. "
            "Это lossless-архив исходного GGUF, а не чекпойнт для transformers/vLLM. "
            "Для восстановления GGUF: полевой порядок блоков — GGML_QUANT_SIZES[qtype], "
            "логические формы — logical_shape, метаданные модели — gguf_metadata.json."
        ),
        "source_gguf": {
            "path": str(in_path),
            "size_bytes": in_path.stat().st_size,
            "architecture": arch_str,
            "general_file_type": meta.get("general.file_type"),
            "general_name": meta.get("general.name"),
        },
        "tensor_count": len(entries),
        "total_weight_bytes": total,
        "ggml_block_sizes": qtypes_used,
        "tensors": tensors_info,
    }
    path = out_dir / "gguf_raw_weights.json"
    path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


DTYPE_SHORT = {torch.float32: "f32", torch.float16: "f16",
               torch.bfloat16: "bf16", torch.float64: "f64"}


def write_raw_mapping(semantic_entries: list, out_dir: Path, arch_str: str, layout: str) -> Path:
    """hf_name_mapping.json: как из GGUF-сырых блоков собрать HF-тензоры (для gguf_raw_loader)."""
    tensors = {}
    for e in semantic_entries:
        transform = None
        concat_axis = None
        if isinstance(e.transform, tuple):
            kind = e.transform[0]
            if kind == "concat":
                concat_axis = int(e.transform[1])
            elif kind == "split":
                transform = ["split", int(e.transform[1]), int(e.transform[2])]
            elif kind == "reshape":
                transform = ["reshape", list(e.transform[1])]
        else:
            transform = e.transform  # None | "conv1d" | "prepend_one"
        tensors[e.hf_name] = {
            "sources": list(e.gguf_names),
            "transform": transform,
            "concat_axis": concat_axis,
            "dtype": DTYPE_SHORT.get(e.dtype, "bf16"),
            "shape": list(e.shape),
        }
    doc = {"format": "gguf-raw-mapping-v1", "architecture": arch_str, "layout": layout,
           "tensor_count": len(tensors), "tensors": tensors}
    path = out_dir / "hf_name_mapping.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def write_raw_shim(out_dir: Path, arch_str: str, config: dict, warnings: list) -> bool:
    """modeling_gguf_raw.py (самодостаточный: код загрузчика встроен) + auto_map в config —
    загрузка через AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True).

    Самодостаточность обязательна: check_imports в transformers трактует импорт соседнего
    модуля (gguf_raw_loader) как отсутствующий pip-пакет.
    """
    entry = RAW_SHIM_TABLE.get(arch_str)
    loader_src = Path(__file__).resolve().parent / "gguf_raw_loader.py"
    if not entry:
        warnings.append(f"--quant raw: архитектура '{arch_str}' отсутствует в RAW_SHIM_TABLE — "
                        "автоматическая загрузка transformers невозможна; загрузчик gguf_raw_loader.py "
                        "можно использовать вручную (model_class=...)")
        if loader_src.exists():
            shutil.copy2(loader_src, out_dir / "gguf_raw_loader.py")
        return False
    if not loader_src.exists():
        warnings.append("gguf_raw_loader.py не найден рядом со скриптом — shim для transformers не создан")
        return False
    module, base_cls, shim_cls = entry
    loader_code = loader_src.read_text(encoding="utf-8")
    # из файла загрузчика убираем shebang, __future__-импорт и CLI-хвост (в динамическом
    # модуле они не нужны / запрещены не на первом месте)
    loader_code = re.sub(r"^#![^\n]*\n", "", loader_code)
    loader_code = loader_code.replace("from __future__ import annotations\n", "", 1)
    loader_code = loader_code.replace('if __name__ == "__main__":\n    main()\n', "")
    modeling_src = (
        "# Автоматически создано gguf_to_safetensors.py (--quant raw). Точка входа trust_remote_code.\n"
        "# Загружает raw-архив GGUF: дековантизирует GGML-блоки в плавающие параметры при загрузке\n"
        "# (нужно RAM+VRAM ≈ размер модели в BF16). Код загрузчика встроен (самодостаточность\n"
        "# для check_imports в transformers); отдельная копия — gguf_raw_loader.py (CLI/dry-run).\n"
        f"from {module} import {base_cls}\n\n\n"
        + loader_code
        + "\n\n"
        + f"class {shim_cls}({base_cls}):\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):\n"
        "        return load_gguf_raw_folder(pretrained_model_name_or_path, model_class=cls, **kwargs)\n"
    )
    (out_dir / "modeling_gguf_raw.py").write_text(modeling_src, encoding="utf-8")
    shutil.copy2(loader_src, out_dir / "gguf_raw_loader.py")
    config["auto_map"] = {"AutoModelForCausalLM": f"modeling_gguf_raw.{shim_cls}"}
    return True


def verify_output(out_dir: Path, entries: list, warnings: list) -> bool:
    ok = True
    by_name = {e.hf_name: e for e in entries}
    seen = set()
    for shard in sorted(out_dir.glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                if name not in by_name:
                    warnings.append(f"verify: лишний тензор в {shard.name}: {name}")
                    ok = False
                    continue
                ent = by_name[name]
                sl = f.get_slice(name)
                seen.add(name)
                if tuple(sl.get_shape()) != tuple(ent.shape):
                    warnings.append(f"verify: {name}: форма {tuple(sl.get_shape())} != план {tuple(ent.shape)}")
                    ok = False
                want = ST_DTYPE_NAMES.get(ent.dtype)
                if want and sl.get_dtype() != want:
                    warnings.append(f"verify: {name}: dtype {sl.get_dtype()} != план {want}")
                    ok = False
    missing = set(by_name) - seen
    if missing:
        warnings.append(f"verify: отсутствуют в шарах: {sorted(missing)[:10]} (всего {len(missing)})")
        ok = False
    return ok


# ---------------------------------------------------------------------------
# dry-run
# ---------------------------------------------------------------------------

def print_plan_table(entries: list) -> None:
    log("")
    log("план конвертации (GGUF -> HF):")
    groups: dict[str, list] = {}
    for e in entries:
        key = re.sub(r"\.\d+\.", ".{i}.", e.hf_name)
        groups.setdefault(key, []).append(e)
    for key in sorted(groups):
        es = groups[key]
        e0 = es[0]
        shapes = {tuple(x.shape) for x in es}
        shape_s = str(es[0].shape) if len(shapes) == 1 else str(sorted(shapes)[:2]) + "..."
        src = e0.gguf_names[0] if len(e0.gguf_names) == 1 else "+".join(e0.gguf_names)
        src_key = re.sub(r"\.\d+\.", ".{i}.", src)
        log(f"  {key}")
        log(f"      <- {src_key}  x{len(es)}  {e0.dtype}  {shape_s}"
            + (f"  [{e0.note}]" if e0.note else ""))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="Распаковка однофайловой GGUF-модели в папку safetensors (HF-формат)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="примеры см. в docstring файла",
    )
    ap.add_argument("-i", "--input", required=True, help="входной .gguf файл (один, не split)")
    ap.add_argument("-o", "--output-dir", required=True, help="папка назначения (будет создана)")
    ap.add_argument("--dtype", default="auto",
                    choices=["auto", "f32", "f16", "bf16", "f64"],
                    help="dtype весов: auto — нативный для F32/F16/BF16, bf16 для дековантизованных (по умолчанию)")
    ap.add_argument("--quant", default="dequant", choices=["dequant", "raw"],
                    help="dequant — дековантизация в float (загрузочно для transformers, размер x~8); "
                         "raw — HF-чекпойнт с сырыми GGML-блоками (uint8, HF-имена) + sidecar "
                         "gguf_raw_weights.json, размер ≈ размеру GGUF; читается convert_hf_to_gguf "
                         "(с патчем base.py) и частично transformers")
    ap.add_argument("--legacy-raw", action="store_true",
                    help="--quant raw в прежнем формате: GGUF-имена, sidecar v1, hf_name_mapping.json "
                         "и trust_remote_code-shim (modeling_gguf_raw.py)")
    ap.add_argument("--shard-size-gb", type=float, default=5.0,
                    help="размер шарты safetensors, ГБ (по умолчанию 5)")
    ap.add_argument("--layout", default="auto", choices=["auto", "reference", "text-only"],
                    help="раскладка имён qwen35moe: reference=model.language_model.* (как в HF-репо), "
                         "text-only=model.* (самодостаточная LLM-папка); "
                         "auto: reference при --ref-repo/--config-json, иначе text-only")
    ap.add_argument("--ref-repo", default=None,
                    help="оригинальный HF-репозиторий (owner/name или URL) либо локальная папка: "
                         "config/токенизатор/generation_config/индекс оттуда + отчёт полноты")
    ap.add_argument("--config-json", default=None,
                    help="локальный config.json для использования вместо генерации")
    ap.add_argument("--tokenizer-from", default=None,
                    help="локальная папка с файлами токенизатора (копировать как есть)")
    ap.add_argument("--keep-gguf-names", action="store_true",
                    help="не переименовывать тензоры (оставить GGUF-имена)")
    ap.add_argument("--name-map", default=None,
                    help='JSON с переопределениями: {"gguf_имя_или_шаблон": {"name": ..., "dtype": ..., "reshape": [...]}}')
    ap.add_argument("--tensors", nargs="*", default=None,
                    help="fnmatch-фильтры по GGUF-именам (конвертировать только совпавшие), "
                         'напр.: --tensors "blk.0.ssm_*" "*.attn_norm.*"')
    ap.add_argument("--dry-run", action="store_true",
                    help="только анализ: план, размеры, проверка диска (ничего не пишет)")
    ap.add_argument("--verify", action="store_true",
                    help="после записи проверить шарты (имена/формы/dtype)")
    ap.add_argument("--force", action="store_true",
                    help="продолжать даже при нехватке места на диске")
    args = ap.parse_args()

    args.dtype = DTYPE_ALIASES.get(args.dtype, args.dtype)

    in_path = Path(args.input).resolve()
    if not in_path.exists():
        sys.exit(f"Ошибка: файл не найден: {in_path}")
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    warnings: list = []
    log(f"вход:    {in_path}  ({human(in_path.stat().st_size)})")
    log(f"выход:   {out_dir}")

    t0 = time.time()
    reader = open_reader(in_path)
    meta = read_metadata(reader)
    arch_str = str(kv_get(meta, "general.architecture", "?")).lower()
    log(f"архитектура: {arch_str}   тензоров: {len(reader.tensors)}   полей метаданных: {len(meta)}")
    if "general.name" in meta:
        log("имя модели: " + str(meta["general.name"]))

    qt_hist = Counter(t.tensor_type.name for t in reader.tensors)
    log("типы тензоров: " + ", ".join(f"{k} x{v}" for k, v in qt_hist.most_common()))

    ref_dir = None
    ref_config = None
    if args.ref_repo:
        ref_dir = resolve_ref(args.ref_repo, out_dir / "_ref_cache")
        cfg_p = ref_dir / "config.json"
        if cfg_p.exists():
            ref_config = json.loads(cfg_p.read_text(encoding="utf-8"))
    if args.config_json:
        ref_config = json.loads(Path(args.config_json).read_text(encoding="utf-8"))

    layout = args.layout
    if layout == "auto":
        layout = "reference" if (ref_dir or ref_config) else "text-only"
    if args.quant == "raw" and args.legacy_raw:
        log("режим raw (legacy): веса — сырые GGML-блоки (uint8), GGUF-имена, sidecar v1")
        log("папка = lossless-архив GGUF (размер ≈ GGUF) + shim для transformers "
            "(trust_remote_code, дековантизация при загрузке в bf16)")
        layout = "gguf-raw"
    elif args.quant == "raw":
        log("режим raw-hf: сырые GGML-блоки (uint8) под HF-именами, sidecar gguf_raw_weights.json v2")
        log("папка = HF-чекпойнт размером ≈ GGUF; читается convert_hf_to_gguf (патч base.py "
            "дековантизирует блоки по sidecar при чтении)")
    else:
        log(f"раскладка имён: {layout}")

    tokens = []
    tokens_f = reader.get_field("tokenizer.ggml.tokens")
    if tokens_f is not None:
        try:
            tokens = [str(x) for x in tokens_f.contents()]
        except Exception:
            tokens = []

    if args.quant == "raw" and not args.legacy_raw:
        # семантический план (HF-имена/трансформы) -> план сырых GGML-блоков
        plan_args = argparse.Namespace(**vars(args))
        plan_args.quant = "dequant"
        semantic_entries, layout = build_plan(reader, meta, plan_args, warnings)
        entries = raw_plan_from_semantic(reader, semantic_entries, warnings)
    else:
        entries, layout = build_plan(reader, meta, args, warnings)
    if not entries:
        sys.exit("Ошибка: план пуст (все тензоры отфильтрованы?)")

    est_bytes = sum(e.n_bytes for e in entries)
    max_entry = max(entries, key=lambda e: e.n_bytes)
    log(f"оценка выхода: {human(est_bytes)} ({len(entries)} тензоров), "
        f"крупнейший: {max_entry.hf_name} {human(max_entry.n_bytes)}")

    if args.quant != "raw":
        unsupported = set()
        for t in reader.tensors:
            if t.tensor_type not in NATIVE_QTYPES:
                if getattr(gguf_quants, "_type_traits", {}).get(t.tensor_type) is None:
                    unsupported.add(t.tensor_type.name)
        if unsupported:
            warnings.append(f"типы без поддержки дековантилизации в gguf.quants (будут пропущены с ошибкой): "
                            f"{sorted(unsupported)}")

    free = shutil.disk_usage(str(out_dir)).free
    log(f"свободно на диске: {human(free)}")
    if est_bytes > free:
        msg = (f"Не хватает места: нужно ~{human(est_bytes)}, свободно {human(free)}. "
               "Освободите диск или ограничьте набор тензоров (--tensors).")
        if args.dry_run or args.force:
            warnings.append(msg + (" (продолжаем в принудительном режиме)" if args.force else ""))
        else:
            sys.exit(msg + " Продолжить принудительно: --force")

    print_plan_table(entries)

    if args.dry_run:
        log("")
        log("=== DRY-RUN: запись не выполнялась ===")
        if warnings:
            log("предупреждения:")
            for w in warnings:
                log("  - " + w)
        return

    # --- фаза записи ---
    (out_dir / "gguf_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    sem_layout = None
    if args.quant == "raw" and args.legacy_raw:
        # семантический план (HF-имена/трансформы) — для hf_name_mapping.json и загрузчика transformers
        plan_args = argparse.Namespace(**vars(args))
        plan_args.quant = "dequant"
        semantic_entries, sem_layout = build_plan(reader, meta, plan_args, warnings, verbose_log=False)
        map_path = write_raw_mapping(semantic_entries, out_dir, arch_str, sem_layout)
        log(f"карта HF-имён записана: {map_path.name} ({len(semantic_entries)} тензоров)")

    # legacy-raw: config.json справочный (веса не HF-совместимы без загрузчика), text-only
    cfg_layout = "text-only" if (args.quant == "raw" and args.legacy_raw) else layout
    if ref_config:
        config = ref_config
        log("config.json: используется конфиг оригинального чекпойнта")
    elif arch_str == "qwen35moe":
        config = build_qwen35_config(reader, meta, cfg_layout, tokens, warnings)
    else:
        config = build_generic_config(meta, arch_str, reader, tokens, warnings)

    shim_ok = False
    if args.quant == "raw" and args.legacy_raw and not ref_config and sem_layout == "text-only":
        shim_ok = write_raw_shim(out_dir, arch_str, config, warnings)
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    log("config.json записан")
    if shim_ok:
        log("shim для transformers: AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True)")
        log("внимание: дековантилизация при загрузке — нужно RAM+VRAM ≈ размер модели в BF16")

    if ref_dir and (ref_dir / "generation_config.json").exists():
        shutil.copy2(ref_dir / "generation_config.json", out_dir / "generation_config.json")
    else:
        gen_cfg = build_generation_config(meta)
        if gen_cfg:
            (out_dir / "generation_config.json").write_text(
                json.dumps(gen_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.tokenizer_from:
        copy_ref_tokenizer(Path(args.tokenizer_from).resolve(), out_dir, warnings)
    elif ref_dir:
        if not copy_ref_tokenizer(ref_dir, out_dir, warnings):
            reconstruct_tokenizer(reader, meta, arch_str, out_dir, warnings)
    else:
        reconstruct_tokenizer(reader, meta, arch_str, out_dir, warnings)

    if args.quant == "raw":
        if args.legacy_raw:
            sidecar_path = write_raw_sidecar(reader, entries, out_dir, in_path, arch_str, meta)
        else:
            sidecar_path = write_raw_sidecar_hf(reader, entries, out_dir, in_path, arch_str, meta)
        log(f"sidecar весов записан: {sidecar_path.name} ({len(entries)} тензоров)")

    missing_vs_ref = None
    ref_ok = ref_dir and not (args.quant == "raw" and args.legacy_raw)
    ref_index_p = (ref_dir / "model.safetensors.index.json") if ref_ok else None
    if ref_index_p and ref_index_p.exists():
        ref_index = json.loads(ref_index_p.read_text(encoding="utf-8"))
        produced = {e.hf_name for e in entries}
        ref_names = set(ref_index.get("weight_map", {}))
        missing_vs_ref = sorted(ref_names - produced)
        extra = sorted(produced - ref_names)
        log(f"отчёт полноты: в HF-индексе {len(ref_names)} тензоров, будет произведено {len(produced)}")
        if missing_vs_ref:
            log("  отсутствуют в GGUF: " + ", ".join(missing_vs_ref[:6])
                + (f" ... (всего {len(missing_vs_ref)})" if len(missing_vs_ref) > 6 else ""))
        if extra:
            log("  нет в HF-индексе: " + ", ".join(extra[:6])
                + (f" ... (всего {len(extra)})" if len(extra) > 6 else ""))

    log("")
    log("конвертация:")
    result = convert(reader, entries, out_dir, args, warnings)
    log(f"готово: {result['n_tensors']} тензоров, {result['n_shards']} шартров, "
        f"{human(result['total_bytes'])} за {result['elapsed_s']:.0f}s "
        f"({human(result['total_bytes'] / max(result['elapsed_s'], 1e-9))}/с)")

    if args.verify:
        log("проверка записанных шартров:")
        ok = verify_output(out_dir, entries, warnings)
        log("verify: OK" if ok else "verify: ЕСТЬ РАСХОЖДЕНИЯ (см. предупреждения)")

    report = {
        "input": str(in_path),
        "output_dir": str(out_dir),
        "architecture": arch_str,
        "layout": layout,
        "quant": args.quant,
        "raw_format": ("legacy" if args.legacy_raw else "hf") if args.quant == "raw" else None,
        "dtype_mode": args.dtype,
        "tensors": [
            {"gguf": e.gguf_names, "hf": e.hf_name, "qtypes": e.qtypes,
             "shape": list(e.shape), "dtype": str(e.dtype).replace("torch.", ""),
             "bytes": e.n_bytes, "note": e.note}
            for e in entries
        ],
        "summary": result,
        "warnings": warnings,
        "missing_vs_ref_index": missing_vs_ref,
        "elapsed_s": time.time() - t0,
    }
    (out_dir / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    if warnings:
        log("")
        log("предупреждения:")
        for w in warnings:
            log("  - " + w)
    log(f"отчёт: {out_dir / 'conversion_report.json'}")


if __name__ == "__main__":
    main()