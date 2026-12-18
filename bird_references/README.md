# Default Bird Reference Images (`bird_references/`)

This directory provides a lightweight set of labeled raw bird reference images (5 species, 3 images per species) so `run.py` and `scripts/test_integrated.py` can execute out of the box on the bundled `test_images/` sample (`Pine_Grosbeak_0029_38995.jpg`, which is excluded from this reference set).

- **Resolution priority in `scripts/test_integrated.py`:**
  1. Explicit `--reference-dir <dir>` CLI flag (or `reference_dir` argument).
  2. `BIRD_REFERENCE_DIR` environment variable.
  3. Bundled `bird_references/` directory (default when neither above is supplied).
- **Important caveats:**
  - `Pine_Grosbeak` is a base species included in recognition training; `bird_references/` is a demonstration/integration convenience and **must not** be interpreted as an independent recognition accuracy benchmark or a mandatory 155-species support gallery.
  - For an exam or evaluation on a custom set of species, pass `--reference-dir <exam_refs>` or set `BIRD_REFERENCE_DIR`.
  - Individual anchor matching (`scripts/test_unseen_birds.py` / `match_anchor`) does **not** read `bird_references/`; it compares the supplied anchor directly against the supplied candidate folder.
