#include "models/h3/pipeline/internal.h"

#include "core/log.h"
#include "core/parse.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/h3/video_vae.h"
#include "models/h3/video_vae_config.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::h3 {

namespace {

CanvasState read_latent_canvas(const model::Options& opts, const tela_inputs& eff) {
  const LatentLabel label{"inpaint", "canvas"};
  const LatentFile probe = probe_latents(opts.canvas, label);
  CanvasState next;
  next.frames = probe.frames;
  next.width = probe.w * vae::k_vae_ratio, next.height = probe.h * vae::k_vae_ratio;
  if (opts.has_explicit_megapixels)
    throw engine::ValidationError(std::format("inpaint: cannot resize {}x{} latent --canvas via megapixels",
                                              next.width, next.height), "size");
  if ((eff.width || eff.height) && (eff.width != next.width || eff.height != next.height))
    throw engine::ValidationError(std::format("inpaint: requested {}x{}, latent --canvas is {}x{}",
                                              eff.width, eff.height, next.width, next.height), "size");
  if (eff.frames != 0 && (eff.frames == 1 ? 1 : engine::round_up_frames(eff.frames)) != next.frames)
    throw engine::ValidationError(std::format("inpaint: requested {} frames, latent --canvas has {}",
                                              eff.frames, next.frames), "frames");
  LatentFile file = read_latents(opts.canvas, label);
  next.encoded.latent = std::move(file.video);
  next.encoded.t = file.t, next.encoded.h = file.h, next.encoded.w = file.w;
  next.encoded.audio_latent = std::move(file.audio);
  next.encoded.audio_t = file.audio_t;
  next.active = true;
  return next;
}

}

void check_canvas_options(const model::Options& opts) {
  if (opts.pack.is_lock_video || !opts.dub.empty()) {
    if (!opts.canvas.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --canvas", "dub");
    if (!opts.guide_clips.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --extend", "dub");
    if (opts.dub.empty())
      throw engine::ValidationError("dub: --dub requires a video file", "dub");
    if (engine::inpaint::is_image_path(opts.dub))
      throw engine::ValidationError("dub: --dub requires a video file, not a still image", "dub");
    if (is_latent_path(opts.dub))
      throw engine::ValidationError("dub: --dub requires a video file, not a latent .safetensors", "dub");
    if (!opts.dwd_adapter.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --dwd-adapter", "dub");
    if (opts.latent_upscaler.active())
      throw engine::ValidationError("dub: --dub cannot be combined with --latent-upscaler", "dub");
    if (opts.upscaler.has_value())
      throw engine::ValidationError("dub: --dub cannot be combined with --upscaler", "dub");
    if (!opts.mask.empty())
      throw engine::ValidationError("dub: --dub cannot be combined with --mask", "dub");
    if (opts.pack.is_facefix)
      throw engine::ValidationError("dub: --dub cannot be combined with --facefix", "dub");
    if (opts.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError("dub: --dub cannot be combined with --denoise < 1.0", "dub");
    if (opts.pack.audio_mode == engine::AudioMode::none)
      throw engine::ValidationError("dub: --dub cannot be combined with --audio none", "dub");
    if (opts.has_explicit_audio_mode && opts.pack.audio_mode == engine::AudioMode::forced &&
        !opts.pack.has_audio_window())
      throw engine::ValidationError(
          "dub: --dub cannot be combined with full --audio forced; use --audio generate or --audio <path>:START-END",
          "dub");
    engine::check_file(opts.dub, "dub");
    return;
  }
  if (opts.canvas.empty()) {
    if (!opts.mask.empty() || opts.pack.is_facefix)
      throw engine::ValidationError("inpaint: --mask and --facefix require --canvas <image|video>",
                                    !opts.mask.empty() ? "mask" : "facefix");
    if (opts.pack.denoise < 1.f - 1e-6f)
      throw engine::ValidationError(
          "inpaint: --denoise < 1.0 requires --canvas; a two-stage refine takes the denoise on "
          "--latent-upscaler <ckpt>:denoise=<d>",
          "denoise");
    return;
  }
  engine::check_file(opts.canvas, "canvas");
  if ((!opts.mask.empty() || opts.pack.is_facefix) && is_latent_path(opts.canvas))
    throw engine::ValidationError(
        "inpaint: latent --canvas cannot be combined with --mask or --facefix; masked edits need a "
        "still or video --canvas",
        !opts.mask.empty() ? "mask" : "facefix");
  if (!opts.mask.empty()) engine::check_file(opts.mask.path, "mask");
  if (opts.pack.is_facefix) {
    if (opts.mask.empty())
      throw engine::ValidationError("inpaint: --facefix requires --mask <mask.png|mask.mp4>", "mask");
    if (opts.pack.is_remake)
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --remake", "facefix");
    if (!opts.first_frame.empty() || !opts.last_frame.empty() || !opts.pack.pins.empty())
      throw engine::ValidationError("inpaint: --facefix cannot be combined with --first-frame, --last-frame, or --pins",
                                    "facefix");
  }
}

void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, tela_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm) {
  check_canvas_options(opts);
  const std::filesystem::path& media_path = pack.is_lock_video ? opts.dub : opts.canvas;
  if (media_path.empty()) return;
  if (pack.is_lock_video && eff.frames == 1)
    throw engine::ValidationError("dub: --dub requires a multi-frame video (--frames >= 5)", "dub");
  if (!pack.is_lock_video && is_latent_path(media_path)) {
    CanvasState next = read_latent_canvas(opts, eff);
    log("inpaint", std::format("mode=canvas_latent shape={}x{}x{}x{} size={}x{} frames={} denoise={:.2f}",
                               model::latent_channels, next.encoded.t, next.encoded.h, next.encoded.w,
                               next.width, next.height, next.frames, pack.denoise));
    canvas = std::move(next);
    cm = {};
    eff.width = canvas.width, eff.height = canvas.height, eff.frames = canvas.frames;
    return;
  }
  if (!pack.is_lock_video && opts.latent_upscaler.active() &&
      opts.latent_upscaler.mode == model::LatentUpscaleMode::refvsr) {
    cm = engine::inpaint::load_canvas(media_path, eff.frames > 0 ? eff.frames : 0);
    init_refvsr_canvas(cm.frames.data(), cm.count, cm.width, cm.height, opts.latent_upscaler, "canvas", eff, canvas);
    if (cm.audio_samples > 0 && cm.audio_rate > 0 && cm.audio.size() >= std::size_t(cm.audio_samples) * 2) {
      canvas.audio = std::move(cm.audio);
      canvas.audio_samples = cm.audio_samples;
      canvas.audio_rate = cm.audio_rate;
      canvas.encode_audio_locked = true;
      cm.audio_samples = 0;
      cm.audio_rate = 0;
    }
    return;
  }
  const int max_frames = eff.frames > 0 ? engine::round_up_frames(eff.frames) : 0;
  cm = engine::inpaint::load_canvas(media_path, max_frames);
  int full_frames = 1;
  if (eff.frames > 1) full_frames = engine::round_up_frames(eff.frames);
  else if (eff.frames == 0 && cm.count >= 5) full_frames = ((cm.count - 5) / 17) * 17 + 5;
  else if (eff.frames == 0 && cm.count != 1)
    throw std::runtime_error(pack.is_lock_video
                                 ? "dub: --dub video needs at least 5 frames"
                                 : "inpaint: canvas video needs at least 5 frames (or pass --frames 1)");
  if (cm.count < full_frames)
    throw std::runtime_error((pack.is_lock_video ? "dub: --dub video has " : "inpaint: canvas has ") +
                             std::to_string(cm.count) + " frames, " + std::to_string(full_frames) + " needed");

  const double scale = opts.has_explicit_megapixels
                           ? std::sqrt(pack.megapixels * 1024.0 * 1024.0 / (double(cm.width) * cm.height))
                           : 1.0;
  const auto round32 = [](double v) { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); };
  const int full_w = (eff.width || eff.height) ? eff.width : round32(cm.width * scale);
  const int full_h = (eff.width || eff.height) ? eff.height : round32(cm.height * scale);
  if (full_w <= 0 || full_h <= 0 || full_w % 32 != 0 || full_h % 32 != 0)
    throw std::runtime_error("inpaint: canvas output size " + std::to_string(full_w) + "x" +
                             std::to_string(full_h) + " must be a positive multiple of 32");

  canvas.active = true;
  canvas.frames = full_frames, canvas.width = full_w, canvas.height = full_h;
  canvas.orig_rgb = vae::fit_cover(cm.frames.data(), full_frames, cm.width, cm.height, full_w, full_h);
  if (!opts.mask.empty())
    canvas.orig_mask = engine::inpaint::load_mask(opts.mask, full_frames, full_h, full_w);

  if (pack.is_facefix) {
    if (canvas.orig_mask.empty())
      throw std::runtime_error("inpaint: --facefix requires --mask <mask.png|mask.mp4>");
    const double explicit_mp = opts.has_explicit_megapixels ? pack.megapixels : 0.0;
    canvas.crop_plan = engine::inpaint::plan_facefix_crop(canvas.orig_mask, full_frames, full_h, full_w, explicit_mp, 32);
    canvas.render_rgb = engine::inpaint::crop_and_resize_rgb(canvas.orig_rgb.data(), full_frames, canvas.crop_plan);
    canvas.render_mask = engine::inpaint::crop_and_resize_mask(canvas.orig_mask, full_frames, canvas.crop_plan);
    eff.width = canvas.crop_plan.render_w, eff.height = canvas.crop_plan.render_h, eff.frames = full_frames;
    log("inpaint", std::format("mode=facefix full={}x{} crop={},{} {}x{} render={}x{} frames={} denoise={:.2f}",
                               full_w, full_h, canvas.crop_plan.x, canvas.crop_plan.y, canvas.crop_plan.w,
                               canvas.crop_plan.h, canvas.crop_plan.render_w, canvas.crop_plan.render_h, full_frames,
                               pack.denoise));
  } else {
    eff.width = full_w, eff.height = full_h, eff.frames = full_frames;
    log(pack.is_lock_video ? "dub" : "inpaint",
        std::format("mode={} size={}x{} frames={} mask={} denoise={:.2f}", pack.is_lock_video ? "dub" : "canvas",
                    full_w, full_h, full_frames, canvas.orig_mask.empty() ? "none" : "yes", pack.denoise));
  }
}

void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out) {
  if (!canvas.active) return;
  const bool need_vid = canvas.encoded.latent.empty();
  const bool need_aud = canvas.encode_audio_locked && canvas.encoded.audio_latent.empty() &&
                        canvas.audio_samples > 0 && canvas.audio_rate > 0 && g.audio_t > 0;
  if (!need_vid && !need_aud) return;
  const auto c0 = Clock::now();
  if (need_vid) {
    const std::uint8_t* rgb = canvas.crop_plan.active ? canvas.render_rgb.data() : canvas.orig_rgb.data();
    const std::span<const float> mask =
        canvas.crop_plan.active ? std::span<const float>(canvas.render_mask) : std::span<const float>(canvas.orig_mask);
    const std::size_t need = codecs.canvas_encode_scratch_bytes(g.frames, g.height, g.width);
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, need, std::size_t(512) << 20);
    canvas.encoded.latent = codecs.encode_canvas(rgb, g.frames, g.height, g.width, model.arena, stream);
    canvas.encoded.t = g.video_t;
    canvas.encoded.h = g.height / 16;
    canvas.encoded.w = g.width / 16;
    if (!mask.empty()) {
      std::vector<int> starts;
      const engine::inpaint::MaskGrid grid = engine::h3_mask_grid(g.frames, starts);
      canvas.encoded.mask = engine::inpaint::reduce_mask_to_latent(mask, g.frames, g.height, g.width, grid);
    }
  }
  if (need_aud) {
    ensure_vram(model, opts.device, opts.vram_budget_bytes, stream, std::size_t(750) << 20, std::size_t(256) << 20);
    const int orig_frames = canvas.refvsr_framing.active ? canvas.refvsr_framing.src_frames : g.frames;
    const int max_samples = std::max(1, int(std::llround(double(orig_frames) * double(canvas.audio_rate) / 24.0)));
    const int use_samples = std::min(canvas.audio_samples, max_samples);
    canvas.encoded.audio_latent =
        codecs.encode_audio_ref_aligned(canvas.audio.data(), use_samples, 2, canvas.audio_rate, g.audio_t, model.arena,
                                        stream);
    canvas.encoded.audio_t = g.audio_t;
  }
  out.encode_ms += since_ms(c0);
}

void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded) {
  if (!canvas.active || decoded.frames.empty()) return;
  if (canvas.refvsr_framing.active) {
    crop_refvsr_decoded(canvas.refvsr_framing, canvas.audio, canvas.audio_samples, canvas.audio_rate, decoded);
    return;
  }
  if (canvas.orig_mask.empty()) return;
  if (canvas.crop_plan.active) {
    if (decoded.width != canvas.crop_plan.render_w || decoded.height != canvas.crop_plan.render_h ||
        decoded.frame_count != canvas.frames)
      throw std::runtime_error("inpaint: decoded facefix crop size does not match canvas plan");
    decoded.frames = engine::inpaint::paste_back_crop(canvas.orig_rgb.data(), decoded.frames.data(), canvas.orig_mask,
                                                      canvas.frames, canvas.crop_plan, mask.feather_px);
    decoded.width = canvas.crop_plan.full_w;
    decoded.height = canvas.crop_plan.full_h;
  } else {
    if (decoded.width != canvas.width || decoded.height != canvas.height || decoded.frame_count != canvas.frames)
      throw std::runtime_error("inpaint: decoded size does not match canvas size");
    decoded.frames = engine::inpaint::composite_full(canvas.orig_rgb.data(), decoded.frames.data(), canvas.orig_mask,
                                                     canvas.frames, canvas.height, canvas.width, mask.feather_px);
  }
}

}
