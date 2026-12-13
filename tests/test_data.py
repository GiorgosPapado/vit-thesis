import numpy as np
import pytest
import scipy.io as sio

from conftest import N_CHANNELS
from emg_gesture import (
    EMGDataset,
    channel_stats,
    extract_group_from_filename,
    extract_label_from_filename,
    list_mat_files,
    load_sample,
    report_eval,
    set_seed,
)


def test_filename_parsing():
    p = "/x/session1_participant13_gesture10_trial2.mat"
    assert extract_label_from_filename(p) == 10
    assert extract_group_from_filename(p) == 13
    assert extract_label_from_filename("/x/foo.mat") is None
    assert extract_group_from_filename("participant3_gesture2_s1.mat") == 3


def test_list_and_load_pad_truncate(mat_dir):
    files = list_mat_files(str(mat_dir))
    assert len(files) == 36
    assert load_sample(files[0], 30).shape == (N_CHANNELS, 30)  # truncate
    x = load_sample(files[0], 80)  # pad
    assert x.shape == (N_CHANNELS, 80) and np.all(x[:, 60:] == 0)
    assert load_sample(files[0], 20, image_shape=(3, 4, 4)).shape == (3, 4, 4)


def test_nan_is_zeroed(tmp_path):
    p = tmp_path / "participant1_gesture1_s1.mat"
    sio.savemat(str(p), {"data_emg": np.array([[np.nan, np.inf], [1.0, -np.inf]])})
    assert np.array_equal(load_sample(str(p), 2), [[0, 1], [0, 0]])


def test_stats_and_dataset_normalisation(mat_dir):
    files = list_mat_files(str(mat_dir))
    mean, std = channel_stats(files, 40)
    assert mean.shape == std.shape == (N_CHANNELS,)
    ds = EMGDataset(files, [0] * len(files), 40, norm_stats=(mean, std))
    xs = np.stack([ds[i][0] for i in range(len(ds))])
    assert len(ds) == len(files) and xs.dtype == np.float32
    np.testing.assert_allclose(xs.mean(axis=(0, 2)), 0, atol=1e-4)
    np.testing.assert_allclose(xs.std(axis=(0, 2)), 1, atol=1e-4)


def test_zero_std_guard(tmp_path):
    p = tmp_path / "participant1_gesture1_s1.mat"
    sio.savemat(str(p), {"data_emg": np.ones((5, 2))})
    mean, std = channel_stats([str(p)], 5)
    assert np.all(std == 1.0) and np.all(mean == 1.0)


def test_report_eval():
    r = report_eval([0, 0, 1, 2], [0, 1, 1, 2], labels=[0, 1, 2], plot=False)
    assert r["accuracy"] == 0.75
    assert r["chance_uniform"] == 1 / 3 and r["chance_majority"] == 0.5
    assert list(r["support"]) == [2, 1, 1]
    assert list(r["per_class_accuracy"]) == [0.5, 1.0, 1.0]
    assert r["confusion_matrix"].shape == (3, 3)


def test_report_eval_plot():
    import matplotlib

    matplotlib.use("Agg")
    assert "fig" in report_eval([0, 1], [0, 1], labels=[0, 1])


def test_set_seed_reproducible():
    set_seed(1)
    a = np.random.rand(3)
    set_seed(1)
    assert np.array_equal(a, np.random.rand(3))


def test_extract_int_is_strict():
    from emg_gesture.data import extract_group_from_filename as grp
    from emg_gesture.data import extract_session_from_filename as sess

    assert sess("/x/session2_participant7_gesture10_trial1.mat") == 2
    assert extract_label_from_filename("gesture10.mat") == 10
    assert sess("/x/mysession2_participant7.mat") is None  # substring no longer matches
    assert sess("/x/session_participant7.mat") is None  # no digits
    assert grp("/x/session1_participant7x_gesture1.mat") is None
    assert extract_label_from_filename("/x/session1_gesturefoo_gesture3.mat") == 3


def _window(tmp_path, n_time, n_ch=2):
    p = tmp_path / "participant1_gesture1_s1.mat"
    sio.savemat(str(p), {"data_emg": np.arange(n_time * n_ch, dtype=float).reshape(n_time, n_ch)})
    return str(p)


def test_decimate_1_matches_legacy_truncation_exactly(tmp_path):
    """decimate=1 (and the default) is the old pad/truncate/flatten; literal expected array."""
    path = _window(tmp_path, 6)  # 6 rows of 2 values: 0..11
    expected = np.array([[[0, 1, 2, 3], [4, 5, 6, 7]]], dtype=float)  # first 8 of 12 values, shape (1, 2, 4)
    np.testing.assert_array_equal(load_sample(path, 6, (1, 2, 4)), expected)
    np.testing.assert_array_equal(load_sample(path, 6, (1, 2, 4), decimate=1), expected)


def test_decimate_fits_whole_5s_window_at_real_size(tmp_path):
    from emg_gesture.data import VIT_IMAGE_SHAPE, image_input_report

    n_time, n_ch, cap = 10240, 28, 3 * 224 * 224
    data = np.zeros((n_time, n_ch))
    data[-200:, 0] = 1.0  # step in the last ~0.1 s of the window
    p = tmp_path / "participant1_gesture1_s1.mat"
    sio.savemat(str(p), {"data_emg": data})
    r = image_input_report(str(p), n_time, VIT_IMAGE_SHAPE, decimate=2, fs=2048)
    assert r["input_values"] == 5120 * 28 == 143_360 <= cap
    assert r["truncated"] is False and r["padded"] is True and r["time_covered"] == 1.0
    assert r["decimate"] == 2 and r["effective_fs"] == 1024.0 and r["retained_time_samples"] == 5120
    flat = load_sample(str(p), n_time, VIT_IMAGE_SHAPE, decimate=2).reshape(-1)
    assert flat.size == cap and np.all(flat[143_360:] == 0)  # zero padding only after the content
    assert flat[:143_360].reshape(5120, n_ch)[-50:, 0].mean() > 0.9  # the end of the window reaches the image
    legacy = load_sample(str(p), n_time, VIT_IMAGE_SHAPE, decimate=1).reshape(-1, n_ch)
    assert legacy[:, 0].max() == 0.0  # legacy truncation never sees the step
    rl = image_input_report(str(p), n_time, VIT_IMAGE_SHAPE, decimate=1)
    assert rl["truncated"] is True and rl["time_covered"] < 0.6 and rl["decimate"] == 1


def test_decimate_antialiasing(tmp_path):
    fs, n = 2048, 10240
    t = np.arange(n) / fs
    amps = {}
    for f in (100, 700):
        p = tmp_path / f"participant1_gesture1_s{f}.mat"
        sio.savemat(str(p), {"data_emg": np.sin(2 * np.pi * f * t)[:, None]})
        out = load_sample(str(p), n, (1, 5120, 1), decimate=2).reshape(-1)[1000:-1000]  # skip edge effects
        amps[f] = np.sqrt(2) * out.std()
    assert amps[100] >= 0.95
    assert amps[700] <= 0.1  # >= 20 dB attenuation of the tone that would alias to 324 Hz


def test_decimate_too_short_window_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="too short to decimate"):
        load_sample(_window(tmp_path, 10), 10, (1, 4, 4), decimate=2)
    with pytest.raises(ValueError, match="decimate must be"):
        load_sample(_window(tmp_path, 100), 100, (1, 10, 10), decimate=0)


def test_decimate_threaded_through_stats_and_dataset(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(3):
        p = tmp_path / f"participant{i}_gesture1_s1.mat"
        sio.savemat(str(p), {"data_emg": rng.normal(size=(100, 2))})
        paths.append(str(p))
    shape = (1, 10, 10)  # capacity 100 = the 50 x 2 decimated window
    mean, std = channel_stats(paths, 100, shape, decimate=2)
    ds = EMGDataset(paths, [0, 0, 0], 100, norm_stats=(mean, std), image_shape=shape, decimate=2)
    x = ds[0][0]
    raw = load_sample(paths[0], 100, shape, decimate=2)
    assert x.shape == shape and x.dtype == np.float32
    np.testing.assert_allclose(x, ((raw - mean[:, None, None]) / std[:, None, None]).astype(np.float32), rtol=1e-5)
    assert not np.allclose(mean, channel_stats(paths, 100, shape, decimate=1)[0])


def test_load_flattened_is_float32_and_matches_the_float64_window(mat_dir):
    from emg_gesture import load_flattened

    f = list_mat_files(str(mat_dir))[0]
    x = load_flattened(f, 40)
    ref = load_sample(f, 40).T.flatten()  # the previous float64 row
    assert x.dtype == np.float32 and x.shape == (40 * N_CHANNELS,) == ref.shape
    np.testing.assert_allclose(x, ref, rtol=1e-6)


def test_check_expected_channels(mat_dir):
    from emg_gesture.data import check_expected_channels

    f = list_mat_files(str(mat_dir))[0]
    check_expected_channels(f, N_CHANNELS)
    check_expected_channels(f, None)  # check off
    with pytest.raises(ValueError, match=rf"{N_CHANNELS} channels but expected_channels=28.*convert with --channels"):
        check_expected_channels(f, 28)


def test_check_expected_channels_needs_the_data_emg_variable(tmp_path):
    from emg_gesture.data import check_expected_channels

    p = tmp_path / "x.mat"
    sio.savemat(str(p), {"other": np.zeros((3, 2))})
    with pytest.raises(ValueError, match="data_emg"):
        check_expected_channels(str(p), 2)


def test_check_expected_channels_needs_a_2d_array(tmp_path):
    from emg_gesture.data import check_expected_channels

    p = tmp_path / "x.mat"
    sio.savemat(str(p), {"data_emg": np.zeros((3, 2, 2))})
    with pytest.raises(ValueError, match=r"2-D \(time, channels\)"):
        check_expected_channels(str(p), 2)
