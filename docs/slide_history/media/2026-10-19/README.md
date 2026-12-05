# MolmoBot evaluation report tables — October 19, 2026

[This week's five-slide report](../../2026-10-19_original_model_opening_and_grasp_results.md) · [Preview its three PNG tables](index.html) · [Download the table bundle](2026-10-19_slide_media.zip). Edit `tables.json` and rerun the [table exporter](../../scripts/README.md) to regenerate the images.

The new slide tables include the completed 168-start house-validation opening evaluation: 140 openings, 97 openings with 30 handle-contact frames by first success, and 109 with that threshold over the full rollout. These time windows overlap and must not be added together.

Slide 2 presents both original-model evaluations side by side: the authors' 100 benchmark starts and our 168 segmented opening starts. Grasp qualification is higher on our prepared starts, but scene/start distributions and recorded grasp signals differ. This is not a controlled segmentation benefit. Slide 5 proposes testing an external high-level coordinator with navigation and the unchanged MolmoBot opening skill.

[Dataset comparison](molmobot_evaluation_findings.png): two dataset columns with feature availability in the rows, including scenes, expert recordings, model rollouts and paired comparison.

[Original multitask results](molmobot_original_multitask_results.png): the completed 100-episode benchmark evaluation, including opening, grasp qualification, benchmark-reported outcome and process errors.

[Grasp review video gallery](grasp_review/index.html): four head-camera-only model rollout excerpts, including zero-grasp pushes, post-opening grasp and a borderline pull. [Sample details and limitations](grasp_review/README.md).

[Expert demonstration grasp comparison](expert_grasp_comparison/index.html): audit of 601 generated and 197 official expert recordings, with motion-aligned handle-contact metrics and illustrative head-camera videos. [Summary PNG](expert_grasp_comparison/expert_grasp_audit.png) and [methods](expert_grasp_comparison/README.md).

Both PNGs use a white background and 300-DPI metadata. Exact pixel dimensions are stored in the PNGs. `evaluation_table_data.json` records the underlying counts and source-summary path. These are original-model results, separate from the earlier fine-tuned navigation/opening evaluation.

The 197-demonstration evaluation has no scored model episodes: its compatibility pilot failed during scene setup and the dependent full array was canceled. Published scene candidates checked so far did not resolve the first demonstration's object-identity mismatch. This does not establish that matching assets were never released.
