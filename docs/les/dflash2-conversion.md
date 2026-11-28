# Converting the Inkling DFlash2 draft

The official `incoai/Inkling-2-Mini-DFlash2` Hugging Face snapshot contains
draft weights and configuration but no tokenizer. Convert it locally with
`convert_hf_to_gguf.py` and point `--vocab-donor` at a GGUF for the matching
Inkling 2 Mini target. The converter copies tokenizer metadata only; it does
not read or convert the donor's model tensors.

For example, with both snapshots already present in the Hugging Face cache:

```sh
python3 convert_hf_to_gguf.py \
  "$HOME/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/<draft-snapshot>" \
  --vocab-donor "$HOME/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/snapshots/<target-snapshot>/Inkling-2-Mini-UD-Q4_K_XL.gguf" \
  --outtype bf16 \
  --outfile "$HOME/.moeshift/models/inkling-2-mini/inkling-dflash2-draft-bf16.gguf"
```

Use a target GGUF that contains Inkling loop metadata (`loop.start`,
`loop.end`, and `loop.count`) so the exporter can translate the draft's
visit-indexed captures to physical target layers. Keep the draft and target
from the same model family. Review the model card and retain its Apache-2.0
license with any redistributed conversion.

The resulting file is an inference draft, not a standalone chat model. Set
`args.spec-type` to `draft-dflash2` and `args.spec-draft-model` to its path in
the Inkling model configuration as described in the
[configuration guide](../../configs/README.md#optional-inkling-dflash2-draft).
