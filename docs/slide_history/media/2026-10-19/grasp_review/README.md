# Original MolmoBot grasp review samples

[Open the video review gallery](index.html).

Four head-camera-only MP4 excerpts from the completed original-model 100-episode benchmark. All opened at least once but fell below 30 cumulative recorded grasp frames. Playback is 1x at the original 10 fps; only the head-camera view is shown. Source H5s and videos are unchanged. These are purposively selected examples, not a random sample.

- [Episode 006, house 446, push](episode_006_house_446_push_opened_below_grasp_threshold.mp4): Zero recorded grasp. The left hand approaches the door/handle as the door opens. Body-contact cause is not verified.
- [Episode 011, house 850, push](episode_011_house_850_push_opened_below_grasp_threshold.mp4): Zero recorded grasp. Review the repeated left-hand approach and eventual door motion. Body-contact cause is not verified.
- [Episode 041, house 856, push](episode_041_house_856_push_opened_below_grasp_threshold.mp4): The door first opens at 11.3 s. The 11 recorded grasp frames occur later, starting at 45.4 s; they do not explain the first opening.
- [Episode 057, house 583, pull](episode_057_house_583_pull_opened_below_grasp_threshold.mp4): Pull example with 29 cumulative handle-grasp frames (2.9 s), just below the 30-frame threshold. Below-threshold does not mean no grasp.

Across all 100 episodes: push 46/50 opened, 4/50 opened with qualifying recorded grasp, and 36 openings had zero grasp frames. Pull 35/50 opened, 33/50 opened with qualifying recorded grasp, and none opened with zero grasp frames.

The task-specific handle-grasp signal agrees with the recorded grasp union for these four examples. It checks simultaneous contact of both fingers with the handle. This does not establish stable force closure or identify which part of the robot caused opening when grasp was absent.

The sampled frames show hands/arms reaching near the door/handle; torso pushing is not established. Exact contact attribution needs contact-pair logging or equivalent state reconstruction. The current metric can count grasp after opening, so temporal overlap with opening should be audited before interpreting the aggregate score as reliable grasp.

`manifest.json` records original paths, per-episode scores, clip frame ranges and selection rationale. Header grasp counts refer to full rollouts; dynamic counts refer to the clip's current frame. All clips start at frame zero. Episode 041 includes late contact around 45-50 seconds; its first opening was at 11.3 seconds. No new simulation or training was launched.

## GIF versions

Head-camera GIFs preserve the MP4 excerpts and labels at 1x speed, 10 fps, resized to 768 pixels wide. They loop continuously.

- [Episode 006 GIF](episode_006_house_446_push_opened_below_grasp_threshold.gif) — 15.3 seconds.
- [Episode 011 GIF](episode_011_house_850_push_opened_below_grasp_threshold.gif) — 27.6 seconds.
- [Episode 041 GIF](episode_041_house_856_push_opened_below_grasp_threshold.gif) — 50.8 seconds.
- [Episode 057 GIF](episode_057_house_583_pull_opened_below_grasp_threshold.gif) — 23.6 seconds.
