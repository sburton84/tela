# MiniMax-H3 Task: Long Videos (10–60 s+), Context Windows & Storyboards (`long-video`)

> Prompt format, multi-window `||` dialogue rules, `17k + 5` frame cadence & samplers: read [`../../models/minimax-h3.md`](../../models/minimax-h3.md).

**When to use:** Generate long clips in one pass (up to `651 f` / `27.1 s` with Spark), stream arbitrarily long constant-VRAM videos via `--window-frames`, scope references to specific windows (`:w<spec>`), continue an existing video+audio clip seamlessly (`--extend`), or render multi-shot scripts via `--shots @storyboard.json`.

## Pick your mode

| Strategy | When to Use | Key Flags |
|---|---|---|
| **Single-pass Spark (default)** | Up to `651 f` (`27.1 s`) when VRAM fits; maximum global consistency | `--spark on --frames 243` (`362`, `651`) — omit `--window-frames` |
| **Windowed `warmup:4:5` (recommended for 10–30 s+)** | Multi-window T2V/I2V/multi-speaker dialogue; eliminates ghosting with 0 extra DiT steps | `--window-frames 124 --window-overlap 22 --window-blend warmup:4:5` |
| **Windowed `pin[:carry]`** | Unguided talking-head speech or multistep samplers (`er_sde`, `res_multistep`, `dpmpp_*`) | `--window-frames 90 --window-overlap 22 --window-blend pin` |
| **Windowed `average`** | Long guided `--ref guide.mp4` swaps (guide already locks timing) | `--window-frames 124 --window-overlap 22 --window-blend average` |
| **Clip continuation (`--extend`)** | Seamlessly continue an existing video+audio clip (or bridge two clips) | `--extend clip.mp4\|clip.safetensors[:<frames>][:at=<idx>][:from=<idx>][:no-audio][:soft]` |
| **Multi-Shot Storyboard (`--shots`)** | Hard cuts across scenes/angles, per-shot refs/RefMods, optional frame chaining | `--shots @/abs/storyboard.json` |

## Context window mechanics

- **Single-pass by default:** Spark's `197,632`-row sparse ceiling keeps single-pass sparse attention active up to `651 f` (`27.1 s`) before dense fallback. Auto-windowing triggers only when single-pass would exceed VRAM.
- **`--window-blend` modes:**
  - `auto` *(default)*: picks `pin` for unguided T2V/I2V and `average` for guided `--ref <video>` swaps.
  - `warmup[:steps[:carry]]`: runs `steps` sequential warmup steps carrying `carry` frames (`>= 5`, default `5`; `auto` = `n - max(1, n/3)`), then finishes with joint MultiDiffusion averaging (`-52%` lower join-frame jumps vs `average`, 0 extra DiT steps, supports multi-speaker standalone audio refs; 0-history samplers only).
  - `pin[:carry]`: freezes carried overlap frames (`mask=0`; `carry`: `full`/`auto` or `>= 5` frames; omitting `:carry` freezes the full `--window-overlap` region) as clean history with a 75 ms linear audio crossfade. **Supports all 9 samplers including multistep solvers** and passes multi-speaker standalone audio refs in full to every window.
  - `average`: joint MultiDiffusion pyramid averaging across overlaps (0-history samplers only).
- **Window partitioning math (for `:w<spec>` and `||` beat counts):**
  - `--window-frames` snaps to `17j + 5` (`j >= 2`, minimum `39 f`, e.g. `90`, `107`, `124`, `141`).
  - Window stride snaps to multiples of `17 f` (~`window_frames - window_overlap`); the final window anchors flush to the end (`total_frames - window_frames`).
  - `--window-frames 124 --window-overlap 22` → stride `102 f`: `209–226 f` = **2 windows (`w0..w1`)**, `243–328 f` = **3 windows (`w0..w2`)**, `362 f` (15 s) = **4 windows (`w0..w3`)**.
  - `--window-frames 141 --window-overlap 22` → stride `119 f`: `243–260 f` = **2 windows (`w0..w1`)**, `277–362 f` (15 s) = **3 windows (`w0..w2`)**.
- **`--window-rope`:** `local` *(default)* resets positional time per window; `global` keeps one continuous time clock.
- **Per-window prompts & `:w<spec>` ref scoping:**
  - Split per-window prompt beats with ` || ` (safe for multi-line prompts) or ` | ` (single-paragraph prompts). Extra windows repeat the last segment (see [`../../models/minimax-h3.md`](../../models/minimax-h3.md) for multi-window dialogue formatting).
  - Append `:w0`, `:w0-2`, or `:w0,2` (0-based indices `0..63`, combinable with `:size` in either order, e.g. `--ref clip.mp4:0.23mp:w0`) to attach an image or video ref (and its embedded audio) only to listed windows while keeping ref indices stable across beats. Scoping any video ref auto-switches to `--audio generate` (rejecting `--audio forced` unless a single standalone audio file is passed). Omitting `:w...` keeps the ref active on all windows.

## Exact CLI recipes

### 1. Multi-window `warmup:4:5` with `:w0` scoped intro video

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --ref /abs/sheet.png:0.92mp --ref /abs/intro.mp4:0.23mp:w0 \
  --size 736x1312 --frames 209 --audio generate --seed 42 \
  --window-frames 124 --window-overlap 22 --window-blend warmup:4:5 --window-rope local \
  --prompt @/abs/beats_2win.txt -o /abs/long_scoped.mp4
```

### 2. Multi-window speech with `pin` seams

```bash
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --spark on \
  --sampler euler --steps 25 --shift 6/3 --cfg 1.0 \
  --size 576x1024 --frames 141 --audio generate --seed 42 \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt @/abs/speech_2win.txt -o /abs/talking_2win.mp4
```

### 3. Multi-shot storyboard (`--shots @storyboard.json`)

Renders every shot on one warm engine instance and concatenates them into `-o`. JSON root can be `[...]` or `{"shots": [...]}`.

| Shot JSON Field | Required | Meaning |
|---|---|---|
| `prompt` | yes | Positive prompt text for this shot |
| `prompt_neg` | no | Negative prompt override (active if `cfg > 1.0`) |
| `frames` or `seconds` | no | Shot length (`seconds` converts at 24 fps and snaps to `17k + 5`; defaults to CLI `--frames`) |
| `seed`, `cfg` | no | Per-shot RNG seed (`-1` random; defaults to `cli.seed + shot_index`) and CFG scale |
| `refmod` | no | String or array overriding CLI `--refmod` (`"none"`/`"off"` clears) |
| `ref` | no | String or array of per-shot image/video/audio refs |
| `first_frame`, `last_frame` | no | Image path, `"prev"` / `"chain"` (previous shot's last frame), or `"none"` / `"off"` |
| `chain` (`continue`) | no | Boolean; defaults to `true` after shot 1 when the shot has no raw visual `ref` |

Example `/tmp/storyboard.json`:

```json
{
  "shots": [
    {
      "prompt": "Wide establishing shot of <Picture 1> entering a quiet stone courtyard in flat morning daylight.",
      "frames": 73,
      "ref": ["/abs/hero_sheet.png:0.92mp"]
    },
    {
      "prompt": "Close handheld shot continuing from the previous frame as she looks toward the camera and smiles.",
      "seconds": 3.0,
      "chain": true,
      "refmod": "hero"
    },
    {
      "prompt": "Cut to a wide reverse angle of her seated at an outdoor stone table with an espresso cup.",
      "frames": 73,
      "chain": false,
      "refmod": "hero"
    }
  ]
}
```

Run:

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0 --cfg 1.0 \
  --size 736x1024 --audio generate --seed 42 \
  --shots @/tmp/storyboard.json -o /abs/story.mp4
```

### 4. Seamless video+audio clip continuation (`--extend`)

`--extend <clip>[:<frames>][:at=<idx>][:no-audio][:soft]` (repeatable; `off`/`none` clears) locks an existing clip's video and audio at frame `0` via mask-bridge on `5 + 17k` / `39 + 51k` boundaries by default, then generates the remaining frames seamlessly. Use `:<frames>` to cap anchor length, `:at=<idx>` for placement (negative counts from the end, e.g. `:at=-22` to bridge into an ending clip), `:no-audio` to skip source audio, and `:soft` for soft conditioning instead of a hard mask lock (supports arbitrary frame counts, `--canvas`, and `--latent-upscaler`). `:from=<idx>` picks the source start frame (negative counts from the end, e.g. `:from=-39` for the last 39 frames).

Lossless latent chaining: render with `--save-latent` to write `<output>.safetensors` beside the `.mp4`, then pass that file (or a ComfyUI MiniMax H3 package folder) to `--extend`. The latent is copied straight into the locked span, skipping the VAE decode/re-encode round trip. Latent sources cannot be rescaled (the render inherits their size), and `:from` must land on a 17-frame boundary (51 with audio). Keep clips at `39 + 51k` frames (90, 141, 192, 243) so `:from=-39` and `:39:at=-39` both stay audio-aligned, e.g. a seamless loop: `--extend a.safetensors:from=-39 --extend a.safetensors:39:at=-39`.

```bash
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:fold \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --extend /abs/intro.mp4:39 --frames 124 --audio generate --seed 42 \
  --prompt "She turns toward the window as rain clears and footsteps fade down the corridor." \
  -o /abs/continued.mp4
```

## Gotchas & hard limits

- **Blended windowing (`average` or `warmup`) rejects multistep samplers.** Only 0-history samplers (`lcm`, `euler`, `piflow`, `res_2s`, `euler_ancestral`) work with `average`/`warmup`. Use `--window-blend pin` or single-pass for `res_multistep`, `er_sde`, `dpmpp_2m`, `dpmpp_2m_sde`, or `dpmpp_3m_sde`.
- **Windowed render hard guards:**
  - Rejects `--cfg > 1.0`, `--dwd-adapter`, active `--keyframe-until > 0`, and guide videos combined with `--ref-tokens codec`/`pcrg` or `--ref-mask`.
  - Auto-disables `--ref-cache` and `--step-cache`.
- **Audio refs do not accept `:w<spec>`.** Only image and video `--ref` entries accept `:w...` (a video ref's embedded soundtrack automatically follows its video's `:w<spec>`).
- **Chaining inside `--shots`:** Shot 2+ auto-sets `first_frame="prev"` when the shot has no raw visual `ref` (`chain` defaults to `true`). `--first-frame` is compatible with `--refmod` (it only conflicts with raw `--ref` images/videos) and does not shift `<Picture K>` numbering. Set `"chain": false` (or `"first_frame": "none"`) for a clean hard cut.
- **Audio cuts in `--shots`:** Shots render individually and concatenate with clean hard audio cuts (no crossfade). No top-level `--prompt` is needed with `--shots`.
- **`--extend` guards:** Requires video generation (`--frames >= 5`), rejects `--dub` and overlapping mask-bridge spans, and rejects combining default locked mask-bridge mode with `--canvas` (pass `:soft` instead).
