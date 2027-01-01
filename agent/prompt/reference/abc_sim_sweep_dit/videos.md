# Videos and stills

`fx video` turns one recorded episode (a demo, a recorded policy run, or a recorded code-check episode) into images for your file-reading tool. After `fx fetch video NAME`:
- `results/videos/NAME/sheet.png`: 4x4 contact sheet labelled with control step (and privileged code node for demos)
- `results/videos/NAME/frames/t<step>_<camera>.png`: key frames from all three policy cameras (`top`, `left`, `right`) at 168x224 plus a higher-resolution overhead view
- `results/videos/NAME/video.mp4`

## Visibility reports

`fx visibility` renders `top`, `left`, and `right` at 168x224 and measures `trash`, `bin`, `table`, `left_arm`, and `right_arm`: median visible pixels (10th-90th percentile), share hidden by other objects or arms, and share of frames in view.
