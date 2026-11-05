# Retired internal tools

These files are retained for reference, not as supported commands:

- `check_gcn_equivalence.py`: disabled checker for the retired dense/PyG CLI comparison.
- `build_training_notebook.py`: disabled dense-model notebook generator.
- `amrbart_tokenizer_sandbox.py`: historical single-example tokenizer scratch code.
- `amrbart_postprocess_example.py`: hardcoded decoding example pointing to an author's external evaluation folder.
- `amrbart_debug_eval.sh`: fixed model/dataset debug wrapper; historically run from `archive/finetune/`.

The first two preserve their explicit refusal to execute the retired workflow.
The examples retain historical external model paths and must not be run as
verification commands. Maintained pipeline commands live in `scripts/`.
