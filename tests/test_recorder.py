import os
import threading
import time

import numpy as np
import pytest
import soundfile as sf

import audio_recorder
from conftest import dominant_freq, record


def test_mic_to_wav(fake_sc, tmp_path):
    path, error = record(tmp_path, "mic", output_format="wav")
    assert not error
    data, sr = sf.read(path)
    assert len(data) > sr  # sped up fake device, should be several seconds
    assert abs(dominant_freq(data, sr) - 440) < 5


def test_loopback_to_mp3(fake_sc, tmp_path):
    path, error = record(tmp_path, "loopback", output_format="mp3")
    assert not error
    assert path.endswith(".mp3")
    data, sr = sf.read(path)
    assert abs(dominant_freq(data, sr) - 1000) < 5


def test_both_contains_mic_and_system_audio(fake_sc, tmp_path):
    path, error = record(tmp_path, "both", output_format="wav")
    assert not error
    data, sr = sf.read(path, always_2d=True)
    spectrum = np.abs(np.fft.rfft(data.mean(axis=1)))
    freqs = np.fft.rfftfreq(len(data), 1 / sr)
    peak = spectrum.max()
    for f in (440, 1000):
        assert spectrum[np.abs(freqs - f) < 3].max() > peak * 0.3, f"{f} Hz missing"


def test_normalize_lifts_quiet_recording(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.05
    path, error = record(tmp_path, "mic", output_format="wav", normalize=True)
    assert not error
    data, _ = sf.read(path)
    assert np.abs(data).max() > 0.9


def test_device_failure_is_reported(fake_sc, tmp_path):
    fake_sc.mic.fail_with = RuntimeError("invalid argument")
    path, error = record(tmp_path, "mic", seconds=0.1, output_format="wav")
    assert error
    assert "invalid argument" in error


def test_temp_files_are_cleaned_up(fake_sc, tmp_path, monkeypatch):
    import tempfile
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))
    out = tmp_path / "out"
    path, error = record(out, "both", output_format="mp3")
    assert not error
    assert os.listdir(tmp) == []


def test_loopback_stays_stereo(fake_sc, tmp_path):
    path, error = record(tmp_path, "loopback", output_format="wav")
    assert not error
    assert sf.info(path).channels == 2


def test_both_with_different_device_rates(fake_sc, tmp_path):
    fake_sc.mic.rates = {44100}
    fake_sc.loop.rates = {48000}
    path, error = record(tmp_path, "both", output_format="wav")
    assert not error
    assert sf.info(path).samplerate == 44100


def test_mix_resamples_second_source(tmp_path):
    import audio_recorder
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, 0.5 * np.sin(2 * np.pi * 440 * np.arange(44100 * 2) / 44100), 44100)
    sf.write(b, 0.5 * np.sin(2 * np.pi * 1000 * np.arange(48000 * 2) / 48000), 48000)

    rec = audio_recorder.AudioRecorder("x", "both", str(tmp_path), output_format="wav")
    out = tmp_path / "out.wav"
    with sf.SoundFile(a) as fa, sf.SoundFile(b) as fb:
        rec._write_output([fa, fb], str(out))
    data, sr = sf.read(out)
    assert sr == 44100
    spectrum = np.abs(np.fft.rfft(data))
    freqs = np.fft.rfftfreq(len(data), 1 / sr)
    # the 48 kHz source must not come out pitched down
    assert spectrum[np.abs(freqs - 1000) < 3].max() > spectrum.max() * 0.3


def test_mix_stretches_small_clock_drift(tmp_path):
    import audio_recorder
    sr = 8000
    t = np.arange(sr * 60) / sr
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    sf.write(a, np.sin(2 * np.pi * 100 * t), sr)
    # second device ran 0.2% slow: fewer frames for the same wall time
    sf.write(b, np.sin(2 * np.pi * 100 * t[: int(len(t) * 0.998)]), sr)

    rec = audio_recorder.AudioRecorder("x", "both", str(tmp_path), output_format="wav")
    out = tmp_path / "out.wav"
    with sf.SoundFile(a) as fa, sf.SoundFile(b) as fb:
        rec._write_output([fa, fb], str(out))
    data, _ = sf.read(out)
    assert len(data) == len(t)
    # without stretching, b would end 0.12 s early and leave a silent tail
    assert np.abs(data[-sr // 10:]).max() > 0.5


def test_flac_output(fake_sc, tmp_path):
    path, error = record(tmp_path, "loopback", output_format="flac")
    assert not error
    info = sf.info(path)
    assert path.endswith(".flac") and info.format == "FLAC"
    data, sr = sf.read(path)
    assert abs(dominant_freq(data, sr) - 1000) < 5


@pytest.mark.parametrize("fmt", ["mp3", "wav", "flac"])
def test_mono_output(fake_sc, tmp_path, fmt):
    path, error = record(tmp_path, "both", output_format=fmt, mono=True)
    assert not error
    assert sf.info(path).channels == 1


def test_empty_device_errors_still_say_something(fake_sc, tmp_path, monkeypatch):
    import audio_recorder
    monkeypatch.setattr(audio_recorder.PortAudioDevice, "find", classmethod(lambda cls, name: None))
    fake_sc.mic.fail_with = AssertionError()
    path, error = record(tmp_path, "mic", seconds=0.1, output_format="wav")
    assert "AssertionError" in error


def test_normalize_levels_quiet_mic_against_loud_system_audio(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.02
    fake_sc.loop.amplitude = 0.8
    path, error = record(tmp_path, "both", output_format="wav", normalize=True)
    assert not error
    data, sr = sf.read(path, always_2d=True)
    spectrum = np.abs(np.fft.rfft(data.mean(axis=1)))
    freqs = np.fft.rfftfreq(len(data), 1 / sr)
    mic = spectrum[np.abs(freqs - 440) < 3].max()
    system = spectrum[np.abs(freqs - 1000) < 3].max()
    assert 0.5 < mic / system < 2


@pytest.mark.parametrize("normalize", [False, True])
def test_saving_reports_progress_up_to_done(fake_sc, tmp_path, normalize):
    steps = []
    path, error = record(tmp_path, "both", output_format="mp3", normalize=normalize,
                         on_progress=steps.append)
    assert not error
    assert steps == sorted(steps)
    assert steps[-1] == 1.0


def _gated(tmp_path, mode, on_started, on_finish, silence_s=0.3, output_format="wav",
          threshold_db=-35, stop_threshold_db=-50, **kwargs):
    rec = audio_recorder.AudioRecorder(
        mic_id="Fake Mic", source_mode=mode, output_folder=str(tmp_path),
        output_format=output_format, gated=True, threshold_db=threshold_db,
        stop_threshold_db=stop_threshold_db, silence_s=silence_s,
        on_triggered=on_started, on_finish_callback=on_finish, **kwargs)
    rec.start()
    return rec


def test_arm_starts_on_rise_and_stops_when_audio_drops(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.0
    started = threading.Event()
    done = threading.Event()
    result = {}

    def on_finish(path, error):
        result["path"], result["error"] = path, error
        done.set()

    rec = _gated(tmp_path, "mic", started.set, on_finish)
    time.sleep(0.4)  # a long quiet stretch must not end up in the file
    assert not started.is_set()
    fake_sc.mic.amplitude = 0.5
    assert started.wait(5), "the rise never started the recording"
    time.sleep(0.15)
    fake_sc.mic.amplitude = 0.0
    assert done.wait(10), "quiet audio did not stop the recording"
    assert not result["error"]
    data, sr = sf.read(result["path"])
    mono = data if data.ndim == 1 else np.abs(data).max(axis=1)
    loud = np.flatnonzero(np.abs(mono) > 0.1)
    assert len(loud), "the tone was clipped off"
    assert loud[0] / sr < 0.5, "the wait before the rise was recorded"
    assert abs(dominant_freq(data, sr) - 440) < 5
    rec.join(5)


def test_trigger_records_what_you_hear_not_the_mic(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.8
    fake_sc.loop.amplitude = 0.0
    started = threading.Event()
    done = threading.Event()
    result = {}

    def on_finish(path, error):
        result["path"], result["error"] = path, error
        done.set()

    rec = _gated(tmp_path, "loopback", started.set, on_finish, silence_s=0.3)
    deadline = time.time() + 5
    while time.time() < deadline and not rec.recorders:
        time.sleep(0.02)
    assert rec.recorders[0].device.name == "Fake Speakers"
    assert rec.temp_files == []
    time.sleep(0.25)
    assert not started.is_set(), "the microphone started a loopback arm"
    assert list(tmp_path.glob("Recording_*")) == []
    fake_sc.loop.amplitude = 0.5
    assert started.wait(5), "earpiece audio never started the recording"
    time.sleep(0.15)
    fake_sc.loop.amplitude = 0.0
    assert done.wait(10), "the recording stayed open after the earpiece went quiet"
    assert not result["error"]
    data, sr = sf.read(result["path"])
    assert abs(dominant_freq(data, sr) - 1000) < 5
    assert os.path.getsize(result["path"]) > 0
    rec.join(5)


def test_silence_stop_drops_the_quiet_tail(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.5
    started = threading.Event()
    done = threading.Event()
    result = {}

    def on_finish(path, error):
        result["path"], result["error"] = path, error
        done.set()

    # The quiet wait is long on purpose. Those samples must not stay in the file.
    rec = _gated(tmp_path, "mic", started.set, on_finish, silence_s=0.6)
    assert started.wait(5)
    time.sleep(0.15)
    fake_sc.mic.amplitude = 0.0
    assert done.wait(10)
    assert not result["error"]
    data, sr = sf.read(result["path"])
    mono = data if data.ndim == 1 else data[:, 0]
    loud = np.flatnonzero(np.abs(mono) > 0.05)
    assert len(loud)
    trailing = (len(mono) - 1 - loud[-1]) / sr
    assert trailing < 0.35, f"left {trailing:.2f}s of silence on the end"
    rec.join(5)


def test_quiet_passage_above_stop_threshold_does_not_end_the_take(fake_sc, tmp_path):
    """Start at -20 dB, stop only under -50 dB. A level in between keeps going."""
    fake_sc.mic.amplitude = 0.0
    started = threading.Event()
    done = threading.Event()

    def on_finish(path, error):
        done.set()

    rec = _gated(tmp_path, "mic", started.set, on_finish, silence_s=0.25,
                 threshold_db=-20, stop_threshold_db=-50)
    fake_sc.mic.amplitude = 0.5
    assert started.wait(5)
    # RMS of a 0.03 sine is about -33 dB: under the start line, over the stop line.
    fake_sc.mic.amplitude = 0.03
    time.sleep(0.6)
    assert rec.is_alive()
    assert not done.is_set()
    fake_sc.mic.amplitude = 0.0
    assert done.wait(10)
    rec.join(5)


def test_armed_mp3_is_written_when_the_take_ends(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.0
    started = threading.Event()
    done = threading.Event()
    result = {}

    def on_finish(path, error):
        result["path"], result["error"] = path, error
        done.set()

    rec = _gated(tmp_path, "mic", started.set, on_finish, silence_s=0.3, output_format="mp3")
    deadline = time.time() + 5
    while time.time() < deadline and not rec.recorders:
        time.sleep(0.02)
    time.sleep(0.15)
    assert list(tmp_path.glob("Recording_*")) == []
    fake_sc.mic.amplitude = 0.5
    assert started.wait(5)
    time.sleep(0.2)
    assert list(tmp_path.glob("Recording_*")) == [], "the MP3 was created before the take ended"
    fake_sc.mic.amplitude = 0.0
    assert done.wait(10)
    assert not result["error"]
    assert result["path"].endswith(".mp3")
    assert os.path.getsize(result["path"]) > 1000
    data, sr = sf.read(result["path"])
    assert len(data) > sr // 2
    assert abs(dominant_freq(data, sr) - 440) < 5
    rec.join(5)


def test_disarm_before_audio_saves_nothing(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.0
    done = threading.Event()
    result = {}

    def on_finish(path, error):
        result["path"], result["error"] = path, error
        done.set()

    rec = _gated(tmp_path, "mic", lambda: None, on_finish)
    time.sleep(0.15)
    assert not rec.started.is_set()
    rec.stop()
    assert done.wait(10)
    assert result["path"] is None
    assert result["error"] is None
    assert list(tmp_path.iterdir()) == []


def test_manual_recording_does_not_stop_when_audio_drops(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.5
    done = threading.Event()

    def on_finish(path, error):
        done.set()

    rec = audio_recorder.AudioRecorder(
        mic_id="Fake Mic", source_mode="mic", output_folder=str(tmp_path),
        output_format="wav", on_finish_callback=on_finish)
    rec.start()
    time.sleep(0.2)
    fake_sc.mic.amplitude = 0.0
    time.sleep(0.5)
    assert rec.is_alive()
    rec.stop()
    assert done.wait(10)


def test_quiet_stop_releases_the_device_before_the_file_is_saved(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.0
    started = threading.Event()
    done = threading.Event()
    order = []
    alive = {}

    def on_release():
        alive["recorders"] = [r.is_alive() for r in rec.recorders]
        order.append("released")

    def on_finish(path, error):
        order.append("finished")
        done.set()

    rec = _gated(tmp_path, "mic", started.set, on_finish, on_capture_released=on_release)
    time.sleep(0.2)
    fake_sc.mic.amplitude = 0.5
    assert started.wait(5)
    time.sleep(0.12)
    fake_sc.mic.amplitude = 0.0
    assert done.wait(10)
    assert order == ["released", "finished"]
    assert alive["recorders"] == [False]
    rec.join(5)


def test_manual_stop_does_not_offer_a_rearm(fake_sc, tmp_path):
    fake_sc.mic.amplitude = 0.0
    started = threading.Event()
    done = threading.Event()
    released = threading.Event()

    rec = _gated(
        tmp_path, "mic", started.set, lambda path, error: done.set(),
        silence_s=30, on_capture_released=released.set)
    time.sleep(0.15)
    fake_sc.mic.amplitude = 0.5
    assert started.wait(5)
    time.sleep(0.1)
    rec.stop()
    assert done.wait(10)
    assert not released.is_set()
    rec.join(5)
