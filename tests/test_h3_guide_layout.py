import torch

from engine.h3_engine import build_packed_layout
from engine.continuation import audio_latent_frames, video_latent_frames


def test_39_frame_guide_matches_video_and_audio_latent_rates():
    assert video_latent_frames(39) == 12
    assert audio_latent_frames(39) == 65


def test_fl2va_packs_synchronized_video_and_audio_guides_as_fixed_context():
    guide_video = torch.zeros(1, 24, 12, 30, 30)
    guide_audio = torch.zeros(1, 32, 2, 65)
    layout = build_packed_layout(
        text_length=10,
        latent_t=22,
        latent_h=30,
        latent_w=30,
        audio_t=122,
        keyframes=[{
            "latent": guide_video,
            "audio_latent": guide_audio,
            "resolved_frame_index": 0,
        }],
        fps=24.0,
    )

    assert [kind for _, _, kind in layout["segments"]] == [
        "text", "cond", "cond_audio", "audio", "video"
    ]
    assert layout["keyframe_segments"] == [(10, 2710)]
    assert layout["keyframe_audio_segments"] == [(2710, 2840)]
    assert layout["audio_count"] == 244
    assert layout["video_count"] == 22 * 15 * 15
    assert layout["seq_len"] == 10 + 2700 + 130 + 244 + 22 * 225
    assert tuple(layout["position_ids"].shape) == (layout["seq_len"], 3)


def test_fl2va_still_image_keyframe_layout_remains_compatible():
    guide_video = torch.zeros(1, 24, 1, 30, 30)
    layout = build_packed_layout(
        text_length=8,
        latent_t=7,
        latent_h=30,
        latent_w=30,
        audio_t=37,
        keyframes=[{"latent": guide_video, "resolved_frame_index": 0}],
        fps=24.0,
    )
    assert [kind for _, _, kind in layout["segments"]] == [
        "text", "cond", "audio", "video"
    ]
    assert layout["keyframe_segments"] == [(8, 233)]
    assert layout["keyframe_audio_segments"] == []
