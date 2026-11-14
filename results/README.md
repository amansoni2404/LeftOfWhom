# Results

One CSV per run: `results/<member>_<experiment>_<model>.csv`, e.g. `m1_zero_shot_llama.csv`.

Required columns: `model, item_id, frame, object_type, prediction, gold`
Optional extras: `split, prompt_variant, seed, mode, raw_output`

Write them with `leftofwhom.common.results.write_results`, which checks the columns.
Only edit your own member's files.
