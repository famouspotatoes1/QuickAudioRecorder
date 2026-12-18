import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

import gui


@pytest.fixture
def tray(fake_sc, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # settings.json and icons land here
    monkeypatch.setattr(gui, "sc", fake_sc)
    monkeypatch.setattr(gui, "get_devices", lambda include_loopback=False: [{"id": "Fake Mic", "name": "Fake Mic"}])
    app = QApplication.instance() or QApplication([])
    t = gui.TrayApplication(app)
    t.settings_window.lbl_folder.setText(str(tmp_path / "out"))
    t.settings_window.combo_fmt.setCurrentText("WAV")
    yield t
    seen = []
    for rec in (t.recorder, getattr(t, "saving_recorder", None)):
        if rec and rec not in seen:
            seen.append(rec)
            rec.stop()
            rec.join(10)


def wait_for(cond, timeout=15):
    app = QApplication.instance()
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_record_and_stop_from_tray(tray, tmp_path):
    tray.start_recording("mic")
    assert tray.action_stop.isEnabled()
    time.sleep(0.3)
    tray.stop_recording()
    assert wait_for(lambda: tray.recorder is None)
    assert not tray.action_stop.isEnabled()
    assert len(os.listdir(tmp_path / "out")) == 1


def test_stop_twice_is_harmless(tray):
    tray.start_recording("mic")
    time.sleep(0.2)
    tray.stop_recording()
    tray.stop_recording()
    assert wait_for(lambda: tray.recorder is None)


def test_hotkey_from_other_thread_toggles_recording(tray):
    import threading
    # keyboard fires hotkeys on its own thread
    threading.Thread(target=lambda: tray.signals.hotkey.emit("mic")).start()
    assert wait_for(lambda: tray.recorder is not None and tray.recorder.is_alive())
    time.sleep(0.2)
    threading.Thread(target=lambda: tray.signals.hotkey.emit("mic")).start()
    assert wait_for(lambda: tray.recorder is None)


def test_hotkey_field_captures_alt_shift_letter(tray):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    edit = tray.settings_window.hk_mic
    tray.settings_window.show()
    edit.setFocus()
    QTest.keyClick(edit, Qt.Key.Key_R, Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ShiftModifier)
    assert edit.text() == "shift+alt+r"


def test_notifications_can_be_turned_off_but_errors_still_show(tray, monkeypatch):
    shown = []
    monkeypatch.setattr(tray.tray_icon, "showMessage", lambda title, *a: shown.append(title))
    tray.settings_window.chk_notifications.setChecked(False)
    tray.start_recording("mic")
    time.sleep(0.2)
    tray.stop_recording()
    assert wait_for(lambda: tray.recorder is None)
    tray.on_recording_finished("", "boom")
    assert shown == ["Error"]


def test_tooltip_shows_elapsed_time(tray):
    tray.start_recording("mic")
    tray.rec_started -= 75
    tray.on_recording_tick()
    assert tray.tray_icon.toolTip() == "Recording (mic) 01:15"


def test_auto_stop(tray):
    tray.settings_window.spin_auto_stop.setValue(1)
    tray.start_recording("mic")
    time.sleep(0.2)
    tray.rec_started -= 59
    tray.on_recording_tick()
    assert tray.recorder.is_alive()
    tray.rec_started -= 1
    tray.on_recording_tick()
    assert wait_for(lambda: tray.recorder is None)


def test_tray_shows_saving_progress(tray):
    tray.start_recording("mic")
    time.sleep(0.2)
    tray.stop_recording()
    QApplication.instance().processEvents()
    assert tray.tray_icon.toolTip().startswith("Saving recording...")
    assert wait_for(lambda: tray.recorder is None)
    assert tray.tray_icon.toolTip() == "Simple Audio Recorder (Idle)"
    assert tray.action_stop.text() == "Stop Recording"


def test_saving_progress_updates_tooltip_and_menu(tray):
    tray.on_save_progress(0.42)
    assert tray.tray_icon.toolTip() == "Saving recording... 42%"
    assert tray.action_stop.text() == "Saving... 42%"


def test_arm_records_loopback_and_stops_when_quiet(tray, fake_sc, tmp_path):
    fake_sc.loop.amplitude = 0.0
    fake_sc.mic.amplitude = 0.9  # the microphone must not trip a loopback arm
    tray.settings_window.combo_audio_source.setCurrentText("Loopback")
    tray.settings_window.spin_audio_silence.setValue(400)
    tray.arm_audio()
    assert wait_for(lambda: tray._armed_waiting())
    assert "Loopback" in tray.tray_icon.toolTip()
    assert "waiting for audio" in tray.tray_icon.toolTip()
    time.sleep(0.25)
    assert tray._armed_waiting()
    fake_sc.loop.amplitude = 0.5
    assert wait_for(lambda: tray.tray_icon.toolTip().startswith("Recording (Loopback)"))
    time.sleep(0.15)
    fake_sc.loop.amplitude = 0.0
    assert wait_for(lambda: tray.recorder is None)
    saved = list((tmp_path / "out").iterdir())
    assert len(saved) == 1
    assert saved[0].stat().st_size > 0
    assert tray.tray_icon.toolTip() == "Simple Audio Recorder (Idle)"


def test_disarm_from_tray_and_stop_saves_nothing(tray, fake_sc, tmp_path):
    fake_sc.loop.amplitude = 0.0
    fake_sc.mic.amplitude = 0.0

    def no_files():
        out = tmp_path / "out"
        return (not out.exists()) or list(out.iterdir()) == []

    tray.arm_audio()
    assert wait_for(lambda: tray._armed_waiting())
    tray.on_tray_activated(gui.QSystemTrayIcon.ActivationReason.Trigger)
    assert wait_for(lambda: tray.recorder is None)
    assert no_files()

    tray.arm_audio()
    assert wait_for(lambda: tray._armed_waiting())
    tray.on_hotkey("stop")
    assert wait_for(lambda: tray.recorder is None)
    assert no_files()


def test_record_hotkey_while_armed_starts_without_audio(tray, fake_sc, tmp_path):
    fake_sc.loop.amplitude = 0.0
    tray.settings_window.spin_audio_silence.setValue(5000)
    tray.arm_audio()
    assert wait_for(lambda: tray._armed_waiting())
    tray.on_hotkey("loopback")
    assert wait_for(lambda: tray.tray_icon.toolTip().startswith("Recording (Loopback)"))
    tray.stop_recording()
    assert wait_for(lambda: tray.recorder is None)
    saved = list((tmp_path / "out").iterdir())
    assert len(saved) == 1
    assert saved[0].stat().st_size > 0


def _saved(tmp_path):
    out = tmp_path / "out"
    if not out.exists():
        return []
    return list(out.glob("Recording_*"))


def test_auto_reset_is_only_available_with_stop_on_quiet(tray):
    window = tray.settings_window
    assert window.chk_audio_stop.isChecked()
    assert window.chk_audio_reset.isEnabled()
    assert not window.chk_audio_reset.isChecked()
    window.chk_audio_stop.setChecked(False)
    assert not window.chk_audio_reset.isEnabled()
    assert not window.chk_audio_reset.isChecked()
    window.chk_audio_stop.setChecked(True)
    window.chk_audio_reset.setChecked(True)
    assert window.get_settings()["audio_auto_reset"] is True


def test_auto_reset_saves_each_stream_and_arms_for_the_next(tray, fake_sc, tmp_path):
    fake_sc.loop.amplitude = 0.0
    fake_sc.mic.amplitude = 0.0
    tray.settings_window.chk_audio_reset.setChecked(True)
    tray.settings_window.spin_audio_silence.setValue(300)
    tray.arm_audio()
    assert wait_for(lambda: tray._armed_waiting())

    fake_sc.loop.amplitude = 0.5
    assert wait_for(lambda: tray.recorder and tray.recorder.started.is_set())
    time.sleep(0.12)
    fake_sc.loop.amplitude = 0.0
    assert wait_for(lambda: tray._armed_waiting() and len(_saved(tmp_path)) >= 1)

    fake_sc.loop.amplitude = 0.5
    assert wait_for(lambda: tray.recorder and tray.recorder.started.is_set())
    time.sleep(0.12)
    fake_sc.loop.amplitude = 0.0
    assert wait_for(lambda: tray._armed_waiting() and len(_saved(tmp_path)) >= 2)
    assert "waiting for audio" in tray.tray_icon.toolTip()

    tray.stop_recording()
    assert wait_for(lambda: tray.recorder is None)
    assert tray.tray_icon.toolTip() == "Simple Audio Recorder (Idle)"
    assert len(_saved(tmp_path)) == 2
    assert all(path.stat().st_size > 0 for path in _saved(tmp_path))


def test_manual_stop_does_not_auto_reset(tray, fake_sc, tmp_path):
    fake_sc.loop.amplitude = 0.0
    tray.settings_window.chk_audio_reset.setChecked(True)
    tray.settings_window.spin_audio_silence.setValue(8000)
    tray.arm_audio()
    assert wait_for(lambda: tray._armed_waiting())
    fake_sc.loop.amplitude = 0.5
    assert wait_for(lambda: tray.recorder and tray.recorder.started.is_set())
    time.sleep(0.1)
    tray.stop_recording()
    assert wait_for(lambda: tray.recorder is None)
    assert not tray.action_arm.isChecked()
    time.sleep(0.4)
    assert tray.recorder is None
    assert len(_saved(tmp_path)) == 1
