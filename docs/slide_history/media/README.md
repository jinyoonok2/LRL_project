# Full validation comparison videos

All 90 paired MP4s: expert ground truth on the left, model inference on the right, 10 fps at 1x playback. The shorter clip holds its final frame.

[Selected comparison GIFs for slides](gif_samples/README.md): grasp-qualified success, opening below the grasp threshold, and failure. GIFs use 2× playback; the failure GIF is a labeled excerpt. The full evaluation remains available as MP4s.

[Opened with qualifying grasp (1)](success/opened_with_grasp/README.md)

[Opened without qualifying grasp (27)](success/opened_without_grasp/README.md)

[Did not open successfully (62)](failure/README.md)

The existing dataset filter requires at least 30 cumulative recorded grasp frames (about 3 seconds at 10 Hz). Below-threshold does not necessarily mean zero grasp contact. The simulator stops successful rollouts upon task success, which can limit recorded grasp duration. Opening success is 28/90 (31.1%); success with qualifying grasp is 1/90 (1.1%).

Metrics: [grasp index](grasp_index.tsv), [summary](grasp_summary.json), and [source/video manifest](manifest.json).

New presentation samples are stored in `YYYY-MM-DD/` folders using the slide date. Existing media retain their current paths.

[2026-09-07: per-door dataset examples](2026-09-07/): four GIFs restored from Git history.

[2026-10-02: expert recovery sample](2026-10-02/README.md).

[2026-10-19: evaluation findings and original multitask result tables](2026-10-19/README.md).

[2026-11-08: corrected-model evaluation table](2026-11-08/corrected_model_results.png).
