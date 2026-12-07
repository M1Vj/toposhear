"""Pre-registered constants, pinned model revisions, and feature schemas for TOPOSHEAR."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

GLOBAL_SEED: int = 20261206
STUDY4_SEED: int = 20260703

CONTENT_POS: tuple[str, ...] = ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM")
FUNCTION_POS: tuple[str, ...] = ("DET", "ADP", "AUX", "CCONJ", "SCONJ", "PRON", "PART")

OBSERVER_PER_POS: int = 16
SUBWORD_BUDGET: int = 10
MIN_ELIGIBLE_PER_POS: int = 28
DISJOINT_SENSITIVITY_FLOOR: int = 31
NULL_B_FULL_BUDGET_FLOOR: int = 38
MAX_INTERVENTION_FERTILITY: int = 4
NULL_A_REPEATS: int = 6

ROBERTA_CLIP_MAX_SUBWORDS: int = 480
DEBERTA_CLIP_MAX_SUBWORDS: int = 508

TAU0_NTS: float = 0.02
TAU0_SRTD: float = 0.05
TAU0_LANDSCAPE: float = 0.05

CANONICAL_DEPTH_KEYS: tuple[str, ...] = ("l35", "l70", "l90")
CORE_OPERATORS: tuple[str, ...] = ("nts", "srtd", "lam0")
WALSH_COMPONENTS: tuple[str, ...] = ("w1", "w2", "w3", "w4")
CLOUD_KEYS: tuple[str, ...] = ("UC", "UF", "U")
NULL_B_CLOUD_KEYS: tuple[str, ...] = ("UC", "UF")

TAU0_BY_OPERATOR: MappingProxyType[str, float] = MappingProxyType(
    {
        "nts": TAU0_NTS,
        "srtd": TAU0_SRTD,
        "lam0": TAU0_LANDSCAPE,
        "lam1": TAU0_LANDSCAPE,
    }
)

# Exact 3-layer depth tuples corresponding to (l35, l70, l90) per backbone.
ENCODER_LAYER_TUPLES: MappingProxyType[str, tuple[int, int, int]] = MappingProxyType(
    {
        "modernbert-large": (10, 20, 26),
        "modernbert-base": (8, 15, 20),
        "roberta-large": (8, 17, 22),
        "deberta-v3-large": (8, 17, 22),
        "roberta-base": (4, 8, 11),
    }
)

# Pinned Hugging Face model repositories and live-verified commit SHAs (§6.2-§6.3).
MODEL_REPOS: MappingProxyType[str, MappingProxyType[str, Any]] = MappingProxyType(
    {
        "modernbert-large": MappingProxyType(
            {
                "repo_id": "answerdotai/ModernBERT-large",
                "revision": "45bb4654a4d5",
                "license": "Apache-2.0",
                "role": "primary_mlm_encoder",
                "use_safetensors": True,
                "reference_compile": False,
                "layers": (10, 20, 26),
                "ignore_patterns": ("*.bin", "*.onnx", "onnx/*"),
            }
        ),
        "modernbert-base": MappingProxyType(
            {
                "repo_id": "answerdotai/ModernBERT-base",
                "revision": "8949b909ec90",
                "license": "Apache-2.0",
                "role": "scale_control_mlm_encoder",
                "use_safetensors": True,
                "reference_compile": False,
                "layers": (8, 15, 20),
                "ignore_patterns": ("*.bin", "*.onnx", "onnx/*"),
            }
        ),
        "roberta-large": MappingProxyType(
            {
                "repo_id": "FacebookAI/roberta-large",
                "revision": "722cf37b1afa",
                "license": "MIT",
                "role": "continuity_mlm_encoder",
                "use_safetensors": True,
                "layers": (8, 17, 22),
                "ignore_patterns": ("tf_model.h5", "model.onnx", "flax_model.msgpack"),
            }
        ),
        "roberta-base": MappingProxyType(
            {
                "repo_id": "FacebookAI/roberta-base",
                "revision": "e2da8e2f811d",
                "license": "MIT",
                "role": "ablation_and_phd_encoder",
                "use_safetensors": True,
                "layers": (4, 8, 11),
                "ignore_patterns": ("tf_model.h5", "model.onnx", "flax_model.msgpack"),
            }
        ),
        "deberta-v3-large": MappingProxyType(
            {
                "repo_id": "microsoft/deberta-v3-large",
                "revision": "64a8c8eab3e3",
                "license": "MIT",
                "role": "cross_objective_rtd_encoder",
                "use_safetensors": False,
                "attn_implementation": "eager",
                "allow_fp16": False,
                "layers": (8, 17, 22),
                "ignore_patterns": ("*.h5", "pytorch_model.generator.bin"),
            }
        ),
        "qwen3-8b": MappingProxyType(
            {
                "repo_id": "Qwen/Qwen3-8B",
                "revision": "b968826d9c46",
                "license": "Apache-2.0",
                "role": "generator_ease_1",
                "use_safetensors": True,
                "enable_thinking": False,
            }
        ),
        "olmo-3-7b-instruct": MappingProxyType(
            {
                "repo_id": "allenai/OLMo-3-7B-Instruct",
                "revision": "6e5971d9eba4",
                "license": "Apache-2.0",
                "role": "generator_ease_2",
                "use_safetensors": True,
            }
        ),
        "mistral-7b-instruct-v0.3": MappingProxyType(
            {
                "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
                "revision": "c170c708c41d",
                "license": "Apache-2.0",
                "role": "generator_paraphraser_3",
                "use_safetensors": True,
                "ignore_patterns": ("consolidated.safetensors",),
            }
        ),
        "granite-3.3-8b-instruct": MappingProxyType(
            {
                "repo_id": "ibm-granite/granite-3.3-8b-instruct",
                "revision": "51dd4bc2ade4",
                "license": "Apache-2.0",
                "role": "generator_4",
                "use_safetensors": True,
                "thinking": False,
            }
        ),
        "smollm3-3b": MappingProxyType(
            {
                "repo_id": "HuggingFaceTB/SmolLM3-3B",
                "revision": "a07cc9a04f16",
                "license": "Apache-2.0",
                "role": "generator_cross_paraphraser_5",
                "use_safetensors": True,
                "enable_thinking": False,
            }
        ),
        "qwen2.5-1.5b": MappingProxyType(
            {
                "repo_id": "Qwen/Qwen2.5-1.5B",
                "revision": "8faed761d45a",
                "license": "Apache-2.0",
                "role": "surprisal_and_zero_shot_base",
                "use_safetensors": True,
            }
        ),
        "qwen2.5-1.5b-instruct": MappingProxyType(
            {
                "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "revision": "989aa7980e4c",
                "license": "Apache-2.0",
                "role": "zero_shot_instruct_pair",
                "use_safetensors": True,
            }
        ),
        "falcon-7b": MappingProxyType(
            {
                "repo_id": "tiiuae/falcon-7b",
                "revision": "ec89142b67d7",
                "license": "Apache-2.0",
                "role": "anchor_7b_base",
                "use_safetensors": True,
                "trust_remote_code": False,
                "ignore_patterns": ("*.bin", "coreml/*"),
            }
        ),
        "falcon-7b-instruct": MappingProxyType(
            {
                "repo_id": "tiiuae/falcon-7b-instruct",
                "revision": "8782b5c5d8c9",
                "license": "Apache-2.0",
                "role": "anchor_7b_instruct",
                "use_safetensors": True,
                "trust_remote_code": False,
                "ignore_patterns": ("*.bin", "coreml/*"),
            }
        ),
        "bge-base-en-v1.5": MappingProxyType(
            {
                "repo_id": "BAAI/bge-base-en-v1.5",
                "revision": "a5beb1e3e68b",
                "license": "MIT",
                "role": "semantic_similarity_verifier",
                "use_safetensors": True,
            }
        ),
        "desklib-v1.01": MappingProxyType(
            {
                "repo_id": "desklib/ai-text-detector-v1.01",
                "revision": "5fdea974cd42",
                "license": "MIT",
                "role": "frozen_ood_detector_reference",
                "use_safetensors": True,
            }
        ),
    }
)

DATASET_REPOS: MappingProxyType[str, MappingProxyType[str, Any]] = MappingProxyType(
    {
        "raid": MappingProxyType(
            {"repo_id": "liamdugan/raid", "revision": "865cac741884", "license": "MIT"}
        ),
        "detectrl-x": MappingProxyType(
            {"repo_id": "WUJUNCHAO/DetectRL-X", "revision": "cab73b0b0178", "license": "MIT"}
        ),
        "persuade-2": MappingProxyType(
            {
                "repo_id": "nlpatunt/D_persuade_2",
                "revision": "e46574c188a8",
                "license": "CC-BY-NC-SA-4.0",
            }
        ),
        "mage": MappingProxyType(
            {"repo_id": "yaful/MAGE", "revision": "342663f0a2b7", "license": "Apache-2.0"}
        ),
    }
)

# Exact pinned collinearity-free feature schemas (§4.5).
CORE_36_COLUMNS: tuple[str, ...] = tuple(
    f"{w}_{depth}_{op}"
    for depth in CANONICAL_DEPTH_KEYS
    for op in CORE_OPERATORS
    for w in WALSH_COMPONENTS
)

OPTIONAL_ETA0_9_COLUMNS: tuple[str, ...] = tuple(
    f"delta_eta0_{depth}_{cloud}"
    for depth in CANONICAL_DEPTH_KEYS
    for cloud in CLOUD_KEYS
)

OPTIONAL_H1_3_COLUMNS: tuple[str, ...] = tuple(
    f"delta_rho_lam1_{depth}_U" for depth in CANONICAL_DEPTH_KEYS
)

SCHEMA_45_COLUMNS: tuple[str, ...] = CORE_36_COLUMNS + OPTIONAL_ETA0_9_COLUMNS
SCHEMA_48_COLUMNS: tuple[str, ...] = (
    CORE_36_COLUMNS + OPTIONAL_ETA0_9_COLUMNS + OPTIONAL_H1_3_COLUMNS
)

NULL_B_18_COLUMNS: tuple[str, ...] = tuple(
    f"nullb_{depth}_{op}_{cloud}"
    for depth in CANONICAL_DEPTH_KEYS
    for op in CORE_OPERATORS
    for cloud in NULL_B_CLOUD_KEYS
)

DIAGNOSTIC_18_COLUMNS: tuple[str, ...] = tuple(
    f"{prefix}_{depth}_{op}"
    for depth in CANONICAL_DEPTH_KEYS
    for op in CORE_OPERATORS
    for prefix in ("sigma_cross", "gamma_couple")
)

# Repository hygiene / privacy boundary constants (§8.1, §10).
FORBIDDEN_TEXT_COLUMNS: tuple[str, ...] = (
    "full_text",
    "generation",
    "human_written_text",
    "edited_text",
)
MAX_TRACKED_FILE_BYTES: int = 10 * 1024 * 1024

__all__ = [
    "CANONICAL_DEPTH_KEYS",
    "CLOUD_KEYS",
    "CONTENT_POS",
    "CORE_36_COLUMNS",
    "CORE_OPERATORS",
    "DATASET_REPOS",
    "DEBERTA_CLIP_MAX_SUBWORDS",
    "DIAGNOSTIC_18_COLUMNS",
    "DISJOINT_SENSITIVITY_FLOOR",
    "ENCODER_LAYER_TUPLES",
    "FORBIDDEN_TEXT_COLUMNS",
    "FUNCTION_POS",
    "GLOBAL_SEED",
    "MAX_INTERVENTION_FERTILITY",
    "MAX_TRACKED_FILE_BYTES",
    "MIN_ELIGIBLE_PER_POS",
    "MODEL_REPOS",
    "NULL_A_REPEATS",
    "NULL_B_18_COLUMNS",
    "NULL_B_CLOUD_KEYS",
    "NULL_B_FULL_BUDGET_FLOOR",
    "OBSERVER_PER_POS",
    "OPTIONAL_ETA0_9_COLUMNS",
    "OPTIONAL_H1_3_COLUMNS",
    "ROBERTA_CLIP_MAX_SUBWORDS",
    "SCHEMA_45_COLUMNS",
    "SCHEMA_48_COLUMNS",
    "STUDY4_SEED",
    "SUBWORD_BUDGET",
    "TAU0_BY_OPERATOR",
    "TAU0_LANDSCAPE",
    "TAU0_NTS",
    "TAU0_SRTD",
    "WALSH_COMPONENTS",
]
