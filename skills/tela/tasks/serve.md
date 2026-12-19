# Task: Persistent HTTP Server (`tela serve`) & ComfyUI Thin Nodes

**When to use:** Run multiple renders back-to-back with warm weights and prefix caches (0 MiB VRAM drift), integrate `tela` into an app or service over OpenAI-compatible HTTP endpoints, or drive `tela` from ComfyUI with zero Python CUDA overhead. For model-specific checkpoint names and prompt syntax, read your model guide in `../models/`.

## Endpoint map

| Method & Path | Mode | Purpose |
|---|---|---|
| `GET /health` | sync | Server status (`ok`, `ready`, GPU name, free/total VRAM, queue counts) |
| `POST /free` | sync | Park/unload VRAM without stopping the server (~0.5 s restore) |
| `GET /v1/models` | sync | List installed `.safetensors` checkpoints in active model roots |
| `GET /v1/models/{id}` | sync | Inspect a single installed checkpoint card |
| `GET /v1/refmods` | sync | List `refmods/*.safetensors` bundles (`data[].id`); requires Bearer auth when `--api-key` is set, `405 Allow: GET` on other methods |
| `POST /v1/images/generations` | sync | Image generation (`response_format`: `b64_json` or `url` → `GET /v1/images/{id}/content`) |
| `POST /v1/images/edits` | sync | Reference-conditioned edit or masked inpaint (multipart or JSON) |
| `POST /v1/videos` | async (`202`) | Enqueue video job (JSON or multipart); returns `{"id":"vid_...","status":"queued",...}` |
| `GET /v1/videos/{id}` | sync | Poll async video job (`queued` \| `in_progress` \| `completed` \| `failed`, `progress` `0..100`) |
| `GET /v1/videos/{id}/content` | sync | Download completed `video/mp4` |
| `GET /v1/videos/{id}/latent` | sync | Download the job's `tela_av_latent_v1` `.safetensors` (submit with `"save_latent":"on"`, or an absolute path under `--allow-local-paths`; job JSON reports `latent_path`) |
| `DELETE /v1/videos/{id}` | sync | Delete job entry and temporary `.mp4` |
| `POST /render` *(deprecated)* | sync | Legacy compatibility shim (`prompt` + `out` path) |

## Exact CLI & HTTP recipes

### 1. Start `tela serve`

Default bind is `127.0.0.1:8765` (override with `--listen host:port` or `--port N`). Startup flags become per-request defaults (`--preload-codecs on` is enabled by default on `tela serve`; `--crf` and `--pix-fmt` set server-wide MP4 defaults). **Mixed-model tip:** Omit `--sampler`/`--knots` at startup if you plan to switch `"model"` across different schedules per request so auto-detected checkpoint schedules apply cleanly.

```bash
tela serve \
  --checkpoint <model-int4.safetensors> --spark on \
  --lora <distilled-lora.safetensors>:1.0:branch \
  --listen 127.0.0.1:8765

curl -fsS http://127.0.0.1:8765/health
curl -fsS http://127.0.0.1:8765/v1/models
```

#### API Key Authentication (`--api-key` / `--api-key-file` / `TELA_API_KEY`)

Unauthenticated by default on loopback; binding a non-loopback `--listen` host without a key logs a warning. Pass `--api-key <key>`, `--api-key-file <path>` (preferred so secrets stay out of `ps`/history), or set `TELA_API_KEY` to protect every `/v1/*` route plus `/free` and `/render` (`/health`, `/livez`, `/readyz`, and `/metrics` stay open):

```bash
# Start with a key (mutually exclusive: --api-key vs --api-key-file; empty/CRLF fails closed)
TELA_API_KEY=s3cret tela serve --listen 0.0.0.0:8765
# or: tela serve --listen 0.0.0.0:8765 --api-key-file /etc/tela/api.key

# Send either Authorization: Bearer <key> (case-insensitive scheme) or x-api-key: <key>
curl -fsS http://127.0.0.1:8765/v1/models -H "Authorization: Bearer $TELA_API_KEY"
curl -fsS http://127.0.0.1:8765/v1/models -H "x-api-key: $TELA_API_KEY"
```

Missing or invalid keys return HTTP `401` with `WWW-Authenticate: Bearer` and `{"error":{"type":"authentication_error","code":"invalid_api_key",...}}`.

### 2. Sync image generation (`/v1/images/generations`)

Accepts `"size"` (`"WxH"` or `"<float>mp"`), `"response_format"` (`"b64_json"` default, or `"url"` → `GET /v1/images/{id}/content`), `"output_format"` (`"png"` | `"jpeg"` | `"webp"`), `"seed"`, `"model"`, `"refs"` / `"image"` / `"images"`, and `"options"` (array of `"key=value"` strings).

```bash
curl -fsS -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Overcast 35mm editorial street portrait, deep focus",
    "size": "1216x1664",
    "seed": 42,
    "response_format": "url"
  }'
```

### 3. Sync image edit & inpainting (`/v1/images/edits`)

Accepts `multipart/form-data` (`image`, `image[]`, `ref`, `ref[]`, `mask`) or JSON (`image`/`ref`/`images`/`refs` as file paths, base64, or `data:` URIs).
- **Without `mask`:** reference-conditioned edit.
- **With plain `mask`:** auto-promotes `image` to `canvas=` and sets `mask=` for localized inpainting.
- **With mask modifiers (`:invert`, `:grow=N`, `:feather=N`), `denoise`, or `refmod`:** In JSON requests, pass `"mask"` (or `"inpaint_mask"`) together with `"mask_invert": true`, `"mask_grow": N`, and `"mask_feather": N` (0–256), or pass `"canvas=..."`, `"mask=...:feather=12"`, `"denoise=0.8"`, or `"refmod=..."` inside `"options"` (works on `/v1/images/edits`, `/v1/images/generations`, and `/v1/videos`). Also supports `GET /v1/refmods` and structured ref objects `{"data": "...", "size": "736x1312", "window": "0..1", "prompt_only": true}` in `"refs"` / `"images"` / `"videos"` / `"audios"`.

```bash
curl -fsS -X POST http://127.0.0.1:8765/v1/images/edits \
  -F "image=@/abs/face.png" \
  -F "prompt=Candid daylight cafe portrait matching the reference subject" \
  -F "size=1216x1664" \
  -F "seed=42"
```

### 4. Async video lifecycle (`/v1/videos`)

JSON fields:
- Media arrays (`"refs"`, `"images"`, `"videos"`, `"audios"`): arrays of local paths (supporting `:size` and `:w<spec>`), raw base64, or `data:` URIs. Multi-video (`>= 2`) auto-defaults `"audio"` to `"generate"`.
- Rendering controls: `"frames"` (int), `"size"` (`"WxH"` or `"0.92mp"`), `"seed"` (int, `-1` random), `"audio"` (`"forced"|"forced:<start>-<end>"|"generate"|"none"` with `s`/`ms` units), `"sampler"`, `"steps"`, `"cfg"`, `"quant"` (CSV string or string array), `"crf"` (`0..51`), `"pix_fmt"` (`"yuv420p"|"yuv444p"`), `"window_frames"`, `"window_overlap"`, `"window_blend"`, `"window_rope"`, `"first_frame"`, `"last_frame"`, `"remake"`, `"pins"`, `"keyframe_until"`, `"options"` (`["key=value", ...]`).
- Multipart accepts repeatable `-F "image=@..."`, `-F "video=@..."`, `-F "audio=@..."`, `-F "ref=@..."`, `-F "options=key=value"`.

```bash
BODY=$(jq -n --rawfile p /abs/prompt.txt '{
  prompt: $p,
  refs: ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
  frames: 73,
  seed: 1489
}')
VID=$(curl -fsS -X POST http://127.0.0.1:8765/v1/videos \
  -H "Content-Type: application/json" -d "$BODY" | jq -r .id)

curl -fsS "http://127.0.0.1:8765/v1/videos/$VID"
curl -fsS "http://127.0.0.1:8765/v1/videos/$VID/content" -o /abs/out.mp4
curl -fsS -X DELETE "http://127.0.0.1:8765/v1/videos/$VID"
```

### 5. Reclaim VRAM (`/free`) & ComfyUI thin nodes (`comfyui/`)

```bash
# Unload VRAM without stopping tela serve (~0.5 s restore on next call)
curl -fsS -X POST http://127.0.0.1:8765/free

# ComfyUI thin nodes (stdlib urllib only, zero pip dependencies)
ln -s /path/to/tela/comfyui /path/to/ComfyUI/custom_nodes/tela-comfyui
```

Provides `TelaImageRender` (`/v1/images/*`) and `TelaVideoRender` (`/v1/videos/*`), pointing at your running `tela serve` URL.

## Concrete examples

- **Switch `"model"` and clear startup LoRA for a single `/v1/images/generations` call:**
  ```bash
  curl -fsS -X POST http://127.0.0.1:8765/v1/images/generations \
    -H "Content-Type: application/json" \
    -d '{
      "model": "<still-model-int4.safetensors>",
      "prompt": "Overcast architectural photo of a quiet canal at dawn, 35mm film",
      "size": "3552x4736",
      "seed": 10,
      "options": ["lora=none"],
      "response_format": "url"
    }'
  ```
- **Localized canvas inpainting with `:feather=12` and `denoise=0.8` over HTTP (omitting `"size"` inherits canvas dimensions):**
  ```bash
  curl -fsS -X POST http://127.0.0.1:8765/v1/images/generations \
    -H "Content-Type: application/json" \
    -d '{
      "prompt": "Tailored dark wool coat matching soft daylight",
      "seed": 42,
      "options": [
        "canvas=/abs/portrait.png",
        "mask=/abs/coat_mask.png:grow=8:feather=12",
        "denoise=0.8"
      ],
      "response_format": "url"
    }'
  ```

## Gotchas & hard limits

- **Literal `"prompt"` strings only — never `@/path/to/file`.** HTTP endpoints do not expand `@file`; read file contents client-side (e.g. `jq -n --rawfile p ...`).
- **`Content-Length` is required on every `POST` except `/free`.** Chunked transfer encoding is rejected (max body `64 MiB`). Never pipe `jq ... | curl --data-binary @-`; capture `BODY=$(jq ...)` and pass `-d "$BODY"` (or `--data-binary @/tmp/req.json`).
- **Per-request state resets to startup defaults.** Each call starts fresh from startup flags plus that call's overrides. Startup `--sampler`/`--knots` carry over across same-family `"model"` switches unless overridden (or omitted at startup).
- **Switching LoRAs per request:** Startup `--lora` persists on same-family calls unless `"lora=none"` appears before `"lora=new_lora.safetensors:1.0:branch"` in `"options"`.
- **Top-level `mask` semantics:** On `/v1/images/edits`, `image` + `mask` auto-promotes `image` to `canvas=` and sets inpaint `mask=`. On `/v1/videos`, top-level `mask` (and `inpaint_mask`) now routes through `OptionRole::edit_mask` to inpaint `mask=` on every endpoint, not `ref_mask=`; passing both `mask` and `inpaint_mask` is rejected.
- **Blocked per-request `"options"` keys:** `reset`, `device`, `models`, `spill_dir`, and `ram_budget` can only be set on `tela serve` startup.
- **Artifact retention:** Keeps up to `64` video jobs (`DELETE /v1/videos/{id}` frees temp `.mp4` files) and `32` URL-format image artifacts (oldest auto-evict FIFO; all temp files delete on exit).
