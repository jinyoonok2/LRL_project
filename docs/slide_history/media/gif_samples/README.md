# Slide comparison GIF samples

Expert ground truth is on the left; model inference is on the right. All GIFs loop at 2× playback speed and are labeled with the model outcome. The shorter panel holds its final frame. These are selected examples from the existing 90-episode evaluation.

## Episode 001 opened with grasp

[GIF](episode_001_house_1_success_opened_with_grasp_comparison.gif) | [Full MP4](../success/opened_with_grasp/episode_001_house_1_success_opened_with_grasp_comparison.mp4)

House 1; recorded model grasp: 69 frames. GIF duration: 17.5 seconds. Full paired recording at 2× speed.

## Episode 022 opened without grasp

[GIF](episode_022_house_25_success_opened_without_grasp_comparison.gif) | [Full MP4](../success/opened_without_grasp/episode_022_house_25_success_opened_without_grasp_comparison.mp4)

House 25; recorded model grasp: 0 frames. GIF duration: 11.6 seconds. Full paired recording at 2× speed.

## Episode 000 did not open

[GIF](episode_000_house_1_failure_excerpt_comparison.gif) | [Full MP4](../failure/episode_000_house_1_failure_comparison.mp4)

House 1; recorded model grasp: 0 frames. GIF duration: 12 seconds. Excerpt of source seconds 0–16 and 192–200, with a jump between them.

## Episode 008 opened without grasp

[GIF](episode_008_house_15_success_opened_without_grasp_comparison.gif) | [Full MP4](../success/opened_without_grasp/episode_008_house_15_success_opened_without_grasp_comparison.mp4)

House 15; recorded model grasp: 0 frames. Full paired recording at 2× speed; GIF duration: 14.2 seconds.

## Episode 033 opened without grasp

[GIF](episode_033_house_38_success_opened_without_grasp_comparison.gif) | [Full MP4](../success/opened_without_grasp/episode_033_house_38_success_opened_without_grasp_comparison.mp4)

House 38; recorded model grasp: 0 frames. Full paired recording at 2× speed; GIF duration: 22 seconds.

The grasp filter requires 30 cumulative recorded frames and does not certify grasp accuracy. Overall results: 28 opening successes, one grasp-qualified success, and 62 task failures. See [the full gallery](../README.md) for context.

Embed a sample in a slide Markdown file using `![Expert/model comparison](media/gif_samples/FILENAME.gif)`; substitute one of the GIF filenames above.

Source references and encoding settings: [manifest.json](manifest.json).
