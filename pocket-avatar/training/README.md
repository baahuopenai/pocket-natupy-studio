# How the networks were trained

This is the research code as it was used, for those who want to understand or repeat it. It is not a one-command recipe: the pictures it learnt from are not included, and the paths are those of the workshop.

**The idea.** A strong but slow network can show any face with any expression. A small one learns to do the same for one frame, if it does not have to find out what the face looks like every time. So the work is split:

1. **Once per photo.** The strong network ([ampixa-talkinghead](https://huggingface.co/suryatmodulus/talkinghead)) draws the photo with eight expressions (`looks.py`). The *reader* (`anynet.py`, 17 MB) turns these eight pictures into maps and numbers: how light and colour move when the lips open, where the teeth are, how the lids close.
2. **Every frame.** The *painter* (`anynet.py`, 2.1 MB, about 3 billion multiplications) gets 63 numbers for the pose and these maps, and makes the picture of 512 x 512. Mouth and eyes are drawn at full size, the rest is moved along (`flow.py`, `lips.py`).

**What it learnt from.** A few thousand pictures of invented people and characters: photos, cartoons, anime, comics, toy blocks. For each, the strong network drew moments from real speech (`read.py`, `draw.py`). `teach.py` holds the losses: pictures, features, extra weight for lips, teeth and lids, and a judge that knows sharp mouths from soft ones.

**Into the browser.** `pack.py` packs the painter for the WebGPU player in `src/photo/light.ts`, `web_reader.py` and `shrink.py` the reader for ONNX Runtime Web, `ship.py` does both and writes `src/photo/one.ts`.

| File | What |
|---|---|
| `anynet.py`, `net.py` | the networks |
| `teach.py` | training |
| `base.py`, `read.py`, `looks.py`, `draw.py` | the pictures to learn from |
| `flow.py`, `lips.py` | how the parts of a face move between two expressions |
| `pack.py`, `web_reader.py`, `shrink.py`, `ship.py` | from PyTorch to the browser |
