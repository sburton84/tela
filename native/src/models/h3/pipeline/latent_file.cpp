#include "models/h3/pipeline/internal.h"

#include "core/parse.h"
#include "core/safetensors.h"
#include "models/h3/video_vae.h"
#include "models/h3/video_vae_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::h3 {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_package_latent = "latent.safetensors";

[[noreturn]] void reject(const LatentLabel& label, const std::string& reason) {
  throw engine::ValidationError(std::format("{}: latent --{} {}", label.stage, label.field, reason),
                                std::string(label.field));
}

std::span<const std::int64_t> unbatched(const LatentLabel& label, std::string_view name,
                                        std::span<const std::int64_t> shape, std::size_t rank) {
  if (shape.size() == rank + 1 && shape[0] == 1) return shape.subspan(1);
  if (shape.size() != rank)
    reject(label, std::format("'{}' has unsupported shape {}", name, format_shape(shape)));
  return shape;
}

const TensorView& float_tensor(const Safetensors& st, const LatentLabel& label, std::string_view name) {
  const TensorView& info = st.at(name);
  if (!is_float_dtype(info.dtype)) reject(label, std::format("needs F32, F16 or BF16 '{}' values", name));
  return info;
}

void probe_video(const Safetensors& st, const LatentLabel& label, LatentFile& out) {
  if (!st.has("video")) reject(label, "missing 'video' tensor");
  const TensorView& info = float_tensor(st, label, "video");
  const auto shape = unbatched(label, "video", info.shape, 4);
  if (shape[0] != model::latent_channels)
    reject(label, std::format("needs 'video' shape [{},T,H,W] or [1,{},T,H,W], got {}", model::latent_channels,
                              model::latent_channels, format_shape(info.shape)));
  const std::int64_t t = shape[1], h = shape[2], w = shape[3];
  constexpr int k_int_max = std::numeric_limits<int>::max();
  if (t < 1 || t > ((k_int_max - 5) / vae::k_clip_length) * 5 + 2 || (t != 1 && (t - 2) % 5 != 0))
    reject(label, std::format("has invalid time dimension {}", t));
  if (h < model::patch || w < model::patch || h % model::patch || w % model::patch ||
      h > k_int_max / vae::k_vae_ratio || w > k_int_max / vae::k_vae_ratio)
    reject(label, std::format("has invalid spatial dimensions {}x{}", w, h));
  out.t = int(t), out.h = int(h), out.w = int(w);
  out.frames = vae::Decoder::output_frames(out.t);
  if (engine::latent_frames(out.frames) != out.t) reject(label, "frames do not round-trip");
}

void probe_audio(const Safetensors& st, const LatentLabel& label, LatentFile& out) {
  if (!st.has("audio")) return;
  const TensorView& info = float_tensor(st, label, "audio");
  const auto shape = unbatched(label, "audio", info.shape, 3);
  if (shape[0] != model::audio_in || shape[1] != model::audio_streams || shape[2] <= 0 ||
      shape[2] > std::numeric_limits<int>::max())
    reject(label, std::format("needs 'audio' shape [{},{},A] or [1,{},{},A], got {}", model::audio_in,
                              model::audio_streams, model::audio_in, model::audio_streams, format_shape(info.shape)));
  out.audio_t = int(shape[2]);
}

std::vector<float> read_finite(const Safetensors& st, const LatentLabel& label, std::string_view name,
                               std::size_t count) {
  std::vector<float> values = read_as<float>(st, name);
  if (values.size() != count) reject(label, std::format("'{}' element count mismatch", name));
  if (!std::ranges::all_of(values, [](float v) { return std::isfinite(v); }))
    reject(label, std::format("'{}' contains non-finite values", name));
  return values;
}

fs::path resolve_file(const fs::path& path) {
  std::error_code ec;
  return fs::is_directory(path, ec) ? path / k_package_latent : path;
}

LatentFile probe_open(const Safetensors& st, const fs::path& file, const LatentLabel& label) {
  LatentFile out;
  out.path = file;
  probe_video(st, label, out);
  probe_audio(st, label, out);
  return out;
}

}

bool is_latent_path(const fs::path& path) {
  std::error_code ec;
  if (fs::is_directory(path, ec)) return fs::is_regular_file(path / k_package_latent, ec);
  return parse::ascii_lower(path.extension().string()) == ".safetensors";
}

LatentFile probe_latents(const fs::path& path, const LatentLabel& label) {
  const fs::path file = resolve_file(path);
  return probe_open(Safetensors(file), file, label);
}

LatentFile read_latents(const fs::path& path, const LatentLabel& label) {
  const fs::path file = resolve_file(path);
  const Safetensors st(file);
  LatentFile out = probe_open(st, file, label);
  const std::size_t plane = std::size_t(out.h) * std::size_t(out.w);
  const std::size_t depth = std::size_t(model::latent_channels) * std::size_t(out.t);
  if (plane > out.video.max_size() / depth) reject(label, "exceeds float storage limit");
  out.video = read_finite(st, label, "video", depth * plane);
  if (out.audio_t > 0)
    out.audio = read_finite(st, label, "audio", std::size_t(model::audio_in) * model::audio_streams * out.audio_t);
  return out;
}

int resolve_source_frame(int from_frame, int source_frames, std::string_view field) {
  const int resolved = from_frame >= 0 ? from_frame : source_frames + from_frame;
  if (resolved < 0 || resolved >= source_frames)
    throw engine::ValidationError(std::format("{}: :from={} is outside the {}-frame source", field, from_frame,
                                              source_frames),
                                  std::string(field));
  return resolved;
}

engine::Keyframe slice_latent_keyframe(const LatentFile& src, const engine::GuideClipSpec& spec,
                                       const engine::Geometry& g, bool want_audio) {
  const LatentLabel label{"extend", "extend"};
  if (src.h * vae::k_vae_ratio != g.height || src.w * vae::k_vae_ratio != g.width)
    reject(label, std::format("is {}x{} but the render is {}x{}; latents cannot be rescaled (drop --size)",
                              src.w * vae::k_vae_ratio, src.h * vae::k_vae_ratio, g.width, g.height));
  const int from = resolve_source_frame(spec.from_frame, src.frames, "extend");
  if (from % vae::k_clip_length != 0)
    reject(label, std::format(":from resolves to frame {}, which must be a multiple of {} (5-latent boundary)", from,
                              vae::k_clip_length));
  const int avail = src.frames - from;
  const int frames = engine::snap_guide_frames(spec.max_frames > 0 ? std::min(avail, spec.max_frames) : avail);
  const int t0 = from / vae::k_clip_length * 5;
  engine::Keyframe kf;
  kf.frame_index = engine::resolve_guide_frame_index(spec.frame_index, g.frames, frames);
  kf.t = engine::latent_frames(frames), kf.h = src.h, kf.w = src.w;
  kf.is_mask_bridge = spec.mode == engine::AnchorMode::mask;
  if (kf.is_mask_bridge)
    engine::validate_mask_bridge_span(kf.frame_index, frames, g.frames, want_audio && src.audio_t > 0);
  const std::size_t hw = std::size_t(src.h) * std::size_t(src.w);
  kf.latent.resize(std::size_t(model::latent_channels) * kf.t * hw);
  for (int c = 0; c < model::latent_channels; ++c)
    std::copy_n(src.video.begin() + std::ptrdiff_t((std::size_t(c) * src.t + t0) * hw), std::size_t(kf.t) * hw,
                kf.latent.begin() + std::ptrdiff_t(std::size_t(c) * kf.t * hw));
  if (!want_audio || src.audio_t <= 0) return kf;
  if (from % 3 != 0)
    reject(label, std::format("audio needs :from on a 51-frame boundary, got frame {}; pass :no-audio", from));
  const int a0 = from / 3 * 5;
  const int a_len = kf.is_mask_bridge ? frames / 3 * 5 : std::min(src.audio_t - a0, int(std::lround(frames * 5.0 / 3.0)));
  if (a_len <= 0 || a0 + a_len > src.audio_t)
    reject(label, std::format("has {} audio steps, {} needed from step {}; pass :no-audio", src.audio_t, a_len, a0));
  const std::size_t lanes = std::size_t(model::audio_in) * model::audio_streams;
  kf.audio_latent.resize(lanes * std::size_t(a_len));
  for (std::size_t lane = 0; lane < lanes; ++lane)
    std::copy_n(src.audio.begin() + std::ptrdiff_t(lane * src.audio_t + a0), a_len,
                kf.audio_latent.begin() + std::ptrdiff_t(lane * a_len));
  kf.audio_t = a_len;
  return kf;
}

}
