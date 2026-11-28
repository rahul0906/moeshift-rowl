from __future__ import annotations

from typing import Iterable

import torch
from torch import Tensor

import gguf
from .base import ModelBase, TextModel


@ModelBase.register("DFlash2DraftModel")
class DFlash2DraftModel(TextModel):
    """Exporter for the official DFlash2 draft checkpoint format."""

    model_arch = gguf.MODEL_ARCH.DFLASH

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.vocab_donor_path is None:
            raise ValueError("DFlash2 conversion requires --vocab-donor pointing to a target GGUF")
        if not self.vocab_donor_path.is_file():
            raise FileNotFoundError(f"Vocabulary donor GGUF not found: {self.vocab_donor_path}")

    def set_vocab(self):
        # The DFlash2 HF snapshot intentionally has no tokenizer. Read only
        # tokenizer metadata from the donor GGUF; its tensor payloads are unused.
        donor = gguf.GGUFReader(self.vocab_donor_path)
        fields = donor.fields

        def required(name: str):
            if name not in fields:
                raise ValueError(f"Vocabulary donor is missing required GGUF field {name!r}")
            return fields[name].contents()

        required("tokenizer.ggml.model")
        required("tokenizer.ggml.pre")
        required("tokenizer.ggml.tokens")
        for name, field in fields.items():
            if name.startswith("tokenizer.ggml.") or name == "tokenizer.chat_template":
                if field.types[0] == gguf.GGUFValueType.ARRAY and len(field.types) == 1:
                    continue
                sub_type = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
                self.gguf_writer.add_key_value(name, field.contents(), field.types[0], sub_type)

    def set_gguf_parameters(self):
        hp = self.hparams
        cfg = hp["dflash_config"]
        writer = self.gguf_writer

        writer.add_block_count(self.block_count)
        writer.add_context_length(int(hp["max_position_embeddings"]))
        writer.add_embedding_length(int(hp["hidden_size"]))
        writer.add_feed_forward_length(int(hp["intermediate_size"]))
        writer.add_head_count(int(hp["num_attention_heads"]))
        writer.add_head_count_kv(int(hp["num_key_value_heads"]))
        writer.add_key_length(int(hp["head_dim"]))
        writer.add_value_length(int(hp["head_dim"]))
        writer.add_rope_dimension_count(int(hp["head_dim"]))
        writer.add_causal_attention(False)
        writer.add_layer_norm_rms_eps(float(hp["rms_norm_eps"]))
        writer.add_rope_freq_base(float(hp["rope_parameters"]["rope_theta"]))
        if hp.get("sliding_window"):
            writer.add_sliding_window(int(hp["sliding_window"]))
            writer.add_sliding_window_pattern([layer == "sliding_attention" for layer in hp["layer_types"]])

        visits = [int(x) for x in cfg["target_layer_ids"]]
        reader = gguf.GGUFReader(self.vocab_donor_path)
        fields = reader.fields

        def donor_int(name: str) -> int:
            if name not in fields:
                raise ValueError(f"Target GGUF is missing required loop metadata {name!r}")
            return int(fields[name].contents())

        if "general.architecture" not in fields or fields["general.architecture"].contents() != "inkling2_loop":
            raise ValueError("DFlash2 target GGUF donor must use the inkling2_loop architecture")
        physical_count = donor_int("inkling2_loop.block_count")
        loop_start = donor_int("inkling2_loop.loop.start")
        loop_end = donor_int("inkling2_loop.loop.end")
        loop_count = donor_int("inkling2_loop.loop.count")
        loop_width = loop_end - loop_start
        if physical_count <= 0 or loop_start < 0 or loop_width <= 0 or loop_end > physical_count or loop_count < 1:
            raise ValueError("Target GGUF has inconsistent Inkling loop metadata")
        visit_count = physical_count + loop_width * (loop_count - 1)
        if any(v < 1 or v > visit_count for v in visits) or visits != sorted(set(visits)):
            raise ValueError("DFlash2 target capture visits are invalid for target loop metadata")

        def physical_layer(visit: int) -> int:
            if visit == visit_count:
                return physical_count  # final-normalization sentinel
            zero_based = visit - 1
            if zero_based < loop_start:
                return zero_based
            loop_visits = loop_width * loop_count
            if zero_based < loop_start + loop_visits:
                return loop_start + (zero_based - loop_start) % loop_width
            return zero_based - loop_width * (loop_count - 1)

        writer.add_array("dflash.target_layers", [physical_layer(v) for v in visits])
        # Inkling's capture IDs are visit-indexed. Keep them explicitly so the
        # looping target can distinguish repeated visits to physical layers.
        writer.add_array("dflash.target_visits", visits)
        writer.add_uint32("dflash.block_size", int(cfg["block_size"]))
        writer.add_uint32("dflash.conv_kernel_size", int(cfg["conv_kernel_size"]))
        writer.add_uint32("dflash.conv_group_size", int(cfg["conv_group_size"]))
        writer.add_uint32("dflash.selector_rank", int(cfg["selector_rank"]))
        writer.add_uint32("dflash.selector_top_k", int(cfg["selector_top_k"]))
        if cfg.get("final_logit_softcapping") is not None:
            writer.add_final_logit_softcapping(float(cfg["final_logit_softcapping"]))
        if cfg.get("selector_softcap_mode") == "after_correction":
            writer.add_bool("dflash.selector_softcap_after_correction", True)
        # The target GGUF tokenizer donor may not mark the draft's mask token;
        # Inkling stores the authoritative token ID in dflash_config.
        mask_token_id = int(cfg["mask_token_id"])
        tokenizer_fields = fields.get("tokenizer.ggml.tokens")
        if tokenizer_fields is None:
            raise ValueError("Vocabulary donor is missing tokenizer.ggml.tokens")
        if mask_token_id < 0 or mask_token_id >= len(tokenizer_fields.data):
            raise ValueError(
                f"DFlash2 mask token ID {mask_token_id} is outside the donor tokenizer vocabulary "
                f"({len(tokenizer_fields.data)} tokens)"
            )
        writer.add_mask_token_id(mask_token_id)

        writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        names = {
            "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
            "candidate_selector.predecessor_codebook": "selector_predecessor_codebook.weight",
            "candidate_selector.successor_codebook": "selector_successor_codebook.weight",
            "fc.weight": "fc.weight",
            "hidden_norm.weight": "enc.output_norm.weight",
            "norm.weight": "output_norm.weight",
        }
        if name in names:
            yield names[name], data_torch
            return

        if not name.startswith("layers."):
            raise ValueError(f"Unrecognized DFlash2 tensor {name!r}")

        parts = name.split(".")
        layer = int(parts[1])
        if layer >= self.block_count:
            raise ValueError(f"DFlash2 tensor layer index out of range: {name!r}")
        suffix = ".".join(parts[2:])
        layer_names = {
            "input_layernorm.weight": "attn_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "attention_conv.base_kernel": "attn_conv_base",
            "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
            "mlp_conv.base_kernel": "ffn_conv_base",
            "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
        }
        mapped = layer_names.get(suffix)
        if mapped is None:
            raise ValueError(f"Unrecognized DFlash2 tensor {name!r}")
        yield f"blk.{layer}.{mapped}", data_torch
