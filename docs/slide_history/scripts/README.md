# Slide table image export

The November 8 old-versus-corrected table is generated directly from the saved
evaluation comparison JSON:

```bash
../envs/mlspaces/bin/python docs/slide_history/scripts/render_results_table.py
```

Its PNG is saved in `docs/slide_history/media/2026-11-08/`.

Adapted from Part2Action's `docs/slide_history/scripts/export_slide_tables.py` and `media_bundle.py`. These local copies run independently of the Part2Action checkout and preserve MolmoBot's slide titles.

From `LRL_project`, export every Markdown table in a dated deck:

```bash
../envs/mlspaces/bin/python docs/slide_history/scripts/export_slide_tables.py \
  --slides docs/slide_history/2026-10-19_original_model_opening_and_grasp_results.md
```

Use a filename beginning with `YYYY-MM-DD` and slide headings such as `## Slide 2 Molmobot: Opening and Grasp Results`. Tables need a header, separator row, and two to four columns. The exporter wraps text and checks for clipping.

The exporter creates PNGs under `docs/slide_history/media/YYYY-MM-DD/` and replaces visible tables with image links. `tables.json` retains editable cells and column fractions. Edit its `rows` to update an existing image, then rerun the same command; the original Markdown table is not needed again. For a new deck, write its tables normally before the first export.

Keep each slide's explanatory text together. The exporter places table images and their download links after the text, so visuals do not interrupt the content when copying it into slides.

`index.html` previews the generated tables. `YYYY-MM-DD_slide_media.zip` contains their PNGs, the preview, manifest and editable JSON. The manifest records dimensions and SHA256 checksums. Existing unrelated files in the media folder are retained.

The renderer requires Pillow and DejaVu Sans fonts. It renders supplied values; it does not recompute evaluation metrics. Check updated numbers against the source evaluation summaries before exporting.
