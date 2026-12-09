import pytest
import torch

from engine.continuation import (
    ContinuationWindow,
    append_window_latents,
    audio_latent_frames,
    plan_continuation_windows,
    video_latent_frames,
)


def test_h3_latent_boundary_mapping():
    assert video_latent_frames(22) == 7
    assert video_latent_frames(39) == 12
    assert audio_latent_frames(22) == 37
    assert audio_latent_frames(39) == 65


def test_plan_windows_keeps_video_audio_boundaries_synchronized():
    windows = plan_continuation_windows(379, 141, 22)
    assert windows == [
        ContinuationWindow(0, 141, 0),
        ContinuationWindow(119, 260, 22),
        ContinuationWindow(238, 379, 22),
    ]
    assert all(item.overlap_video_latents == 7 for item in windows[1:])
    assert all(item.overlap_audio_latents == 37 for item in windows[1:])


def test_initial_prefix_is_hidden_overlap_of_first_window():
    windows = plan_continuation_windows(141, 141, 22, first_overlap=22, origin=119)
    assert windows[0] == ContinuationWindow(119, 260, 22)
    assert windows[0].audio_start == 198
    assert windows[0].audio_end == 433


def test_append_discards_only_the_duplicate_av_overlap():
    prefix_v = torch.zeros(1, 24, 7, 2, 2)
    prefix_a = torch.zeros(1, 32, 2, 37)
    sampled_v = torch.ones(1, 24, 12, 2, 2)
    sampled_a = torch.ones(1, 32, 2, 65)
    video, audio = append_window_latents(
        prefix_v, prefix_a, sampled_v, sampled_a, overlap_frames=22
    )
    assert video.shape == (1, 24, 12, 2, 2)
    assert audio.shape == (1, 32, 2, 65)
    assert torch.count_nonzero(video[:, :, :7]) == 0
    assert torch.all(video[:, :, 7:] == 1)
    assert torch.count_nonzero(audio[:, :, :, :37]) == 0
    assert torch.all(audio[:, :, :, 37:] == 1)


@pytest.mark.parametrize("frames", [0, 4, 6, 21, 23])
def test_invalid_h3_video_frame_grid_rejected(frames):
    with pytest.raises(ValueError):
        video_latent_frames(frames)
