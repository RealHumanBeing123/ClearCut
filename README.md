# ClearCut

Remove the background from pictures. Drop in photos, and ClearCut cuts out the subject (a person, an animal, a
product ...) so you can save it with a **transparent** background, or put it on a colour, a blurred copy of the
original, or another picture. It runs entirely on your computer: your pictures are never uploaded. After the one-time
download of an AI model it works with no internet.

## What it does

- Add many pictures, or a whole folder, by dragging them in, **Add pictures...** or pasting (Ctrl+V).
- Pick an AI model (see the table below). The first time a model is needed, ClearCut offers to download it. The
  download can be stopped and continues where it stopped.
- The result is shown on a checkerboard (= transparent). Switch between **Result**, **Original** and **Mask**.
- **Touch-ups:** paint with **Keep (green)** where something was cut away by mistake, and **Erase (red)** where
  old background is left. Undo, Reset, zoom with the mouse wheel, move with the right mouse button.
- Sliders: edge crispness, shrink/grow the edge (to get rid of a thin outline), edge softness.
- "Clean edge colours" removes the coloured fringe of the old background around hair and edges.
- Backgrounds: transparent, one colour, the original blurred, or your own picture. Optional soft shadow.
- Optionally trims the empty space around the subject.
- Saves PNG, WebP (both keep transparency) or JPG (on a white background). Optionally also saves the black-and-white mask.
  It never overwrites: if `photo_cutout.png` exists, the next one is `photo_cutout (2).png`.
- Dark mode: **View > Theme**.

<img width="1920" height="1049" alt="cc2" src="https://github.com/user-attachments/assets/b0a3d18e-2910-49ef-867e-b6ac73b3deb8" />

## How to run it (Windows)

1. Double-click `install_and_run.bat` the first time. It uses your Python 3.11 to 3.13 if you have one; otherwise it
   downloads a private Python 3.12 (about 30 MB, no admin rights). It needs internet once.
2. Next time, double-click `run_clearcut.bat`.
3. For a normal program, double-click `build_exe.bat`; the result appears in `dist\ClearCut`.

## Downloading the AI model

The first time, ClearCut has no AI model yet. Three ways to get one: click **Download this AI model** under "AI model" in the
left panel, use **File > Download AI models...** (shows all models, with Stop and Continue), or answer Yes when ClearCut asks
after you add pictures. If something ever goes wrong, ClearCut writes the details to `crash.log` in
`%APPDATA%\ClearCut` and shows a message instead of closing. If the normal file window misbehaves, use
I added a few other models because I thought that it would be interesting, but they are not that good aside from the 'good' one.

**File > Add pictures (simple file chooser)...**.

## Which model?

| Model | Download | Best for |
|---|---|---|
| Fast | 4.6 MB | quick drafts of simple pictures |
| Standard | 176 MB | everyday use, a bit quicker than Good |
| **Good** (default) | 179 MB | most pictures; the sharpest edges in my tests |
| People | 179 MB + 176 MB helper | portraits and groups: keeps only the people, with the sharp edges of Good. If it finds nobody it acts like Good |
| Drawings and anime | 176 MB | cartoons and illustrations |

**How the smaller models are improved (1.1):** Fast and Standard use small AIs that see the picture at only 320 pixels, so
their edges used to be blurry and they sometimes left holes. ClearCut now lets the real photo decide where the edge runs
(a "guided filter"), fills small holes inside the subject and removes small stray specks. People first finds the people
with a helper AI and then keeps or drops whole objects (so a dog or a table next to a person disappears, and nothing is cut
off with a straight line). Good is unchanged.

The models are the free U2-Net / IS-Net models (Apache-2.0) from the [rembg](https://github.com/danielgatis/rembg) project.

## What to expect (honest notes)

- **Memory:** "Good" needs about 3 GB of free RAM while it works. If a picture fails with a memory message, use Standard or Fast.
- **Not included:** the newest, most accurate cut-out AIs (BiRefNet) need more than 6 GB of free memory even in their small version, so ClearCut does not offer them yet.
- **Speed** (on a sandbox processor, small picture): Fast 0.4 s, Standard 1.3 s, Good 2.5 s. Your computer will differ.
- The AI looks at a version of the picture at most 1800 px wide for the preview; saving uses the full-size picture
  (the mask is enlarged, so extremely fine details like single hairs are only as sharp as the AI's answer).
- Glass, smoke and very thin hair are hard for any automatic tool: use Keep / Erase to fix them.
- Tested on Linux with real models and automated tests. The Windows scripts and `.exe` build have not been run by
  me on Windows.

## Command line (optional)

```
python -m clearcut models
python -m clearcut download good
python -m clearcut cut photo.jpg other.png -m good -f png --bg color:#ffffff --crop --mask
```

## Project files

- `clearcut/models.py` - the model list and the resumable, checksum-verified download.
- `clearcut/matting.py` - runs the AI and returns the "how much is subject" map (alpha).
- `clearcut/refine.py` - edge sliders and the edge-colour clean-up.
- `clearcut/compose.py` - backgrounds, shadow, trimming.
- `clearcut/engine.py` - settings, touch-ups, saving.
- `clearcut/ui.py`, `clearcut/theme.py` - the window and dark mode.
- `tests/` - automated tests (`pip install -r requirements-dev.txt`, then `python -m pytest`).
