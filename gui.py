import sys
import os
import json
import shutil
import tempfile
import time
from PyQt6.QtWidgets import (QApplication, QSystemTrayIcon, QMenu, QMainWindow, 
                             QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, 
                             QPushButton, QFileDialog, QMessageBox, QGroupBox, 
                             QLineEdit, QFormLayout, QCheckBox, QSpinBox, QScrollArea)
from PyQt6.QtGui import QIcon, QAction, QColor, QPixmap, QPainter, QBrush, QKeySequence
from PyQt6.QtCore import pyqtSignal, QObject, Qt, QUrl, QMimeData, QDir, QEvent, QTimer
import soundcard as sc
import keyboard
from audio_recorder import AudioRecorder, get_devices
from clipboard_utils import copy_file_to_clipboard

CONFIG_FILE = "settings.json"

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

class SignalManager(QObject):
    saving = pyqtSignal()
    progress = pyqtSignal(float)
    hotkey = pyqtSignal(str)
    recording_notice = pyqtSignal(str)  # device lost while recording
    audio_started = pyqtSignal()  # armed session heard a rise
    capture_released = pyqtSignal(object)  # quiet stop closed the device; encode follows
    recording_finished = pyqtSignal(str, str, object)

class HotkeyEdit(QLineEdit):
    """
    Custom widget to capture hotkeys by pressing them.
    Maps Qt events to 'keyboard' library compatible strings.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setPlaceholderText("Click to set hotkey...")
        self.setReadOnly(True) 
        self.current_sequence = None

    def mousePressEvent(self, event):
        self.setFocus()
        super().mousePressEvent(event)

    def event(self, event):
        # Alt+<key> arrives as a shortcut first and never reaches keyPressEvent
        # unless we claim it here (#3)
        if event.type() == QEvent.Type.ShortcutOverride and self.hasFocus():
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        key = event.key()
        modifiers = event.modifiers()
        
        if key == Qt.Key.Key_Backspace or key == Qt.Key.Key_Delete:
            self.clear()
            self.current_sequence = None
            return
            
        if key == Qt.Key.Key_Escape:
            self.clearFocus()
            return

        if key in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
            return

        parts = []
        if modifiers & Qt.KeyboardModifier.ControlModifier: parts.append("ctrl")
        if modifiers & Qt.KeyboardModifier.ShiftModifier:   parts.append("shift")
        if modifiers & Qt.KeyboardModifier.AltModifier:     parts.append("alt")
        if modifiers & Qt.KeyboardModifier.MetaModifier:    parts.append("windows")

        key_text = ""
        if key >= 0x20 and key <= 0x7E:
            key_text = chr(key).lower()
        else:
            key_map = {
                Qt.Key.Key_F1: "f1", Qt.Key.Key_F2: "f2", Qt.Key.Key_F3: "f3", Qt.Key.Key_F4: "f4",
                Qt.Key.Key_F5: "f5", Qt.Key.Key_F6: "f6", Qt.Key.Key_F7: "f7", Qt.Key.Key_F8: "f8",
                Qt.Key.Key_F9: "f9", Qt.Key.Key_F10: "f10", Qt.Key.Key_F11: "f11", Qt.Key.Key_F12: "f12",
                Qt.Key.Key_Left: "left", Qt.Key.Key_Right: "right", Qt.Key.Key_Up: "up", Qt.Key.Key_Down: "down",
                Qt.Key.Key_Space: "space", Qt.Key.Key_Tab: "tab", Qt.Key.Key_Return: "enter", Qt.Key.Key_Enter: "enter",
                Qt.Key.Key_Backspace: "backspace", Qt.Key.Key_Delete: "delete", Qt.Key.Key_Insert: "insert",
                Qt.Key.Key_Home: "home", Qt.Key.Key_End: "end", Qt.Key.Key_PageUp: "pageup", Qt.Key.Key_PageDown: "pagedown",
                Qt.Key.Key_CapsLock: "capslock", Qt.Key.Key_NumLock: "numlock", Qt.Key.Key_ScrollLock: "scrolllock",
                Qt.Key.Key_Print: "print_screen", Qt.Key.Key_Pause: "pause"
            }
            key_text = key_map.get(key)
            if not key_text:
                try: key_text = QKeySequence(key).toString().lower()
                except: pass

        if key_text:
            parts.append(key_text)
            
        final_hotkey = "+".join(parts)
        self.setText(final_hotkey)
        self.current_sequence = final_hotkey
        self.clearFocus()

class SettingsWindow(QMainWindow):
    settings_saved = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings - Simple Audio Recorder")
        self.setGeometry(100, 100, 520, 720)
        
        self.init_ui()
        self.load_settings()

    def init_ui(self):
        layout = QVBoxLayout()
        container = QWidget()
        container.setLayout(layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        self.setCentralWidget(scroll)

        # Microphone
        group_mic = QGroupBox("Input Device")
        layout_mic = QVBoxLayout()
        self.combo_mic = QComboBox()
        layout_mic.addWidget(self.combo_mic)
        btn_refresh = QPushButton("Refresh Devices")
        btn_refresh.clicked.connect(self.refresh_devices)
        layout_mic.addWidget(btn_refresh)
        group_mic.setLayout(layout_mic)
        layout.addWidget(group_mic)

        # Output
        group_out = QGroupBox("Output Configuration")
        layout_out = QFormLayout()
        
        layout_folder_inner = QHBoxLayout()
        self.lbl_folder = QLabel(os.getcwd())
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self.browse_folder)
        layout_folder_inner.addWidget(self.lbl_folder)
        layout_folder_inner.addWidget(btn_browse)
        
        self.combo_fmt = QComboBox()
        self.combo_fmt.addItems(["MP3", "WAV", "FLAC"])
        self.chk_mono = QCheckBox("Save as mono (half the size, good for voice)")
        
        layout_out.addRow("Folder:", layout_folder_inner)
        layout_out.addRow("Format:", self.combo_fmt)
        layout_out.addRow("", self.chk_mono)
        group_out.setLayout(layout_out)
        layout.addWidget(group_out)

        # Tray Interaction
        group_tray = QGroupBox("Tray Icon Behavior")
        layout_tray = QFormLayout()
        self.combo_left_click = QComboBox()
        self.combo_left_click.addItems(["Last Used", "Microphone", "Loopback", "Both"])
        layout_tray.addRow("Left Click Action:", self.combo_left_click)
        self.spin_auto_stop = QSpinBox()
        self.spin_auto_stop.setRange(0, 24 * 60)
        self.spin_auto_stop.setSuffix(" min")
        self.spin_auto_stop.setSpecialValueText("Off")
        layout_tray.addRow("Stop Automatically After:", self.spin_auto_stop)
        self.chk_notifications = QCheckBox("Show notifications (errors are always shown)")
        self.chk_notifications.setChecked(True)
        layout_tray.addRow(self.chk_notifications)
        group_tray.setLayout(layout_tray)
        layout.addWidget(group_tray)

        # Audio trigger: arm from the tray, then the next rise starts the take.
        group_audio = QGroupBox("Audio Trigger")
        group_audio.setToolTip(
            "Arm from the tray menu. Loopback records what you hear through the speakers or earpiece. "
            "Recording starts when that audio rises, and can stop when it stays quiet."
        )
        layout_audio = QFormLayout()
        self.combo_audio_source = QComboBox()
        self.combo_audio_source.addItems(["Loopback", "Microphone", "Both"])
        self.combo_audio_source.setCurrentText("Loopback")
        self.combo_audio_source.setToolTip("Loopback is the audio playing through your earpiece.")
        layout_audio.addRow("When armed, record:", self.combo_audio_source)
        self.spin_audio_threshold = QSpinBox()
        self.spin_audio_threshold.setRange(-60, -6)
        self.spin_audio_threshold.setSuffix(" dB")
        self.spin_audio_threshold.setValue(-35)
        self.spin_audio_threshold.setToolTip("Lower this if a quiet track never starts the recording.")
        layout_audio.addRow("Start above:", self.spin_audio_threshold)
        self.chk_audio_stop = QCheckBox("Stop when audio goes quiet")
        self.chk_audio_stop.setChecked(True)
        self.spin_audio_stop_threshold = QSpinBox()
        self.spin_audio_stop_threshold.setRange(-90, -6)
        self.spin_audio_stop_threshold.setSuffix(" dB")
        self.spin_audio_stop_threshold.setValue(-50)
        self.spin_audio_stop_threshold.setToolTip(
            "End the take only after the audio stays under this level. "
            "Set it lower than Start above so a quiet passage does not stop the recording."
        )
        self.spin_audio_silence = QSpinBox()
        self.spin_audio_silence.setRange(100, 10000)
        self.spin_audio_silence.setSingleStep(100)
        self.spin_audio_silence.setSuffix(" ms")
        self.spin_audio_silence.setValue(600)
        self.chk_audio_reset = QCheckBox("Auto Reset Audio Trigger")
        self.chk_audio_reset.setChecked(False)
        self.chk_audio_reset.setToolTip(
            "After the audio goes quiet, save that file and arm again for the next one. "
            "Each new sound starts its own file. Disarm, or stop a recording yourself, to end it."
        )
        self.chk_audio_stop.toggled.connect(self._sync_audio_stop_options)
        layout_audio.addRow(self.chk_audio_stop)
        layout_audio.addRow("Stop below:", self.spin_audio_stop_threshold)
        layout_audio.addRow("Quiet for:", self.spin_audio_silence)
        layout_audio.addRow(self.chk_audio_reset)
        self._sync_audio_stop_options(self.chk_audio_stop.isChecked())
        group_audio.setLayout(layout_audio)
        layout.addWidget(group_audio)

        # Post-Processing
        group_post = QGroupBox("Post-Processing & Clipboard")
        layout_post = QVBoxLayout()
        self.chk_normalize = QCheckBox("Normalize Audio (Apply first)")
        self.chk_clipboard = QCheckBox("Copy File to Clipboard")
        self.chk_delete = QCheckBox("Delete after Copy (Move to Temp)")
        self.chk_delete.setToolTip("Moves the file to the system temp folder before copying, keeping your output folder clean.")
        self.chk_delete.setEnabled(False)
        self.chk_clipboard.toggled.connect(lambda c: self.chk_delete.setEnabled(c))
        
        layout_post.addWidget(self.chk_normalize)
        layout_post.addWidget(self.chk_clipboard)
        layout_post.addWidget(self.chk_delete)
        group_post.setLayout(layout_post)
        layout.addWidget(group_post)

        # Hotkeys
        group_hotkeys = QGroupBox("Global Hotkeys")
        layout_hotkeys = QFormLayout()
        self.hk_mic = HotkeyEdit()
        self.hk_loop = HotkeyEdit()
        self.hk_both = HotkeyEdit()
        self.hk_stop = HotkeyEdit()
        layout_hotkeys.addRow("Record Mic:", self.hk_mic)
        layout_hotkeys.addRow("Record Loopback:", self.hk_loop)
        layout_hotkeys.addRow("Record Both:", self.hk_both)
        layout_hotkeys.addRow("Stop Recording:", self.hk_stop)
        group_hotkeys.setLayout(layout_hotkeys)
        layout.addWidget(group_hotkeys)

        btn_save = QPushButton("Save Settings")
        btn_save.clicked.connect(self.save_settings)
        layout.addWidget(btn_save)

        self.refresh_devices()

    def refresh_devices(self):
        self.combo_mic.clear()
        try:
            mics = get_devices(include_loopback=False)
            default_mic = sc.default_microphone()
            default_index = 0
            for i, m in enumerate(mics):
                self.combo_mic.addItem(f"{m['name']}", m['id'])
                if m['id'] == default_mic.id:
                    default_index = i
            self.combo_mic.setCurrentIndex(default_index)
        except Exception as e:
            print(f"Error refreshing devices: {e}")

    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder", options=QFileDialog.Option.DontUseNativeDialog)
        if folder:
            self.lbl_folder.setText(folder)

    def load_settings(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    data = json.load(f)
                    
                self.lbl_folder.setText(data.get("output_folder", os.getcwd()))
                fmt_idx = self.combo_fmt.findText(data.get("format", "MP3"))
                if fmt_idx >= 0: self.combo_fmt.setCurrentIndex(fmt_idx)
                
                saved_id = data.get("device_id")
                if saved_id:
                    idx = self.combo_mic.findData(saved_id)
                    if idx >= 0: self.combo_mic.setCurrentIndex(idx)

                mode = data.get("tray_click_mode", "Last Used")
                mode_idx = self.combo_left_click.findText(mode)
                if mode_idx >= 0: self.combo_left_click.setCurrentIndex(mode_idx)
                self.spin_auto_stop.setValue(data.get("auto_stop_min", 0))
                self.chk_notifications.setChecked(data.get("notifications", True))

                self.chk_mono.setChecked(data.get("mono", False))
                self.chk_normalize.setChecked(data.get("normalize", False))
                self.chk_clipboard.setChecked(data.get("clipboard", False))
                self.chk_delete.setChecked(data.get("delete_after", False))
                self.chk_delete.setEnabled(self.chk_clipboard.isChecked())

                source = data.get("audio_trigger_source", "Loopback")
                if self.combo_audio_source.findText(source) >= 0:
                    self.combo_audio_source.setCurrentText(source)
                self.spin_audio_threshold.setValue(data.get("audio_threshold_db", -35))
                self.chk_audio_stop.setChecked(data.get("audio_stop_on_silence", True))
                self.spin_audio_stop_threshold.setValue(data.get("audio_stop_threshold_db", -50))
                self.spin_audio_silence.setValue(data.get("audio_silence_ms", 600))
                self.chk_audio_reset.setChecked(
                    bool(data.get("audio_auto_reset", False)) and self.chk_audio_stop.isChecked()
                )
                self._sync_audio_stop_options(self.chk_audio_stop.isChecked())

                self.hk_mic.setText(data.get("hk_mic", ""))
                self.hk_loop.setText(data.get("hk_loop", ""))
                self.hk_both.setText(data.get("hk_both", ""))
                self.hk_stop.setText(data.get("hk_stop", ""))
            except Exception as e:
                print(f"Error loading settings: {e}")

    def save_settings(self):
        data = self.get_settings()
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(data, f)
            QMessageBox.information(self, "Settings", "Settings saved successfully.")
            self.settings_saved.emit()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save settings: {e}")

    def get_settings(self):
        return {
            "device_id": self.combo_mic.currentData(),
            "output_folder": self.lbl_folder.text(),
            "format": self.combo_fmt.currentText(),
            "mono": self.chk_mono.isChecked(),
            "tray_click_mode": self.combo_left_click.currentText(),
            "auto_stop_min": self.spin_auto_stop.value(),
            "notifications": self.chk_notifications.isChecked(),
            "normalize": self.chk_normalize.isChecked(),
            "clipboard": self.chk_clipboard.isChecked(),
            "delete_after": self.chk_delete.isChecked(),
            "hk_mic": self.hk_mic.text(),
            "hk_loop": self.hk_loop.text(),
            "hk_both": self.hk_both.text(),
            "hk_stop": self.hk_stop.text(),
            "audio_trigger_source": self.combo_audio_source.currentText(),
            "audio_threshold_db": self.spin_audio_threshold.value(),
            "audio_stop_threshold_db": self.spin_audio_stop_threshold.value(),
            "audio_stop_on_silence": self.chk_audio_stop.isChecked(),
            "audio_silence_ms": self.spin_audio_silence.value(),
            "audio_auto_reset": self.chk_audio_reset.isChecked()
        }

    def _sync_audio_stop_options(self, on):
        self.spin_audio_stop_threshold.setEnabled(on)
        self.spin_audio_silence.setEnabled(on)
        self.chk_audio_reset.setEnabled(on)
        if not on:
            self.chk_audio_reset.setChecked(False)

class TrayApplication(QObject):
    def __init__(self, app):
        super().__init__()
        self.app = app
        self.recorder = None
        self.saving_recorder = None  # previous take, encoding while the next one listens
        self.last_mode = "mic" 
        
        self.signals = SignalManager()
        self.signals.recording_finished.connect(self.on_recording_finished)
        self.signals.saving.connect(self.on_saving)
        self.signals.progress.connect(self.on_save_progress)
        self.save_percent = -1
        self.signals.hotkey.connect(self.on_hotkey)
        self.signals.recording_notice.connect(self.on_recording_notice)
        self.signals.audio_started.connect(self.on_audio_started)
        self.signals.capture_released.connect(self.on_capture_released)

        # ticks while recording: elapsed time in the tooltip, auto stop
        self.rec_timer = QTimer(self)
        self.rec_timer.setInterval(1000)
        self.rec_timer.timeout.connect(self.on_recording_tick)
        self.rec_started = 0

        self.icon_idle_path = resource_path("icon_idle.png")
        self.icon_rec_path = resource_path("icon_rec.png")
        self.icon_armed_path = resource_path("icon_armed.png")
        self.generate_icons()
            
        self.tray_icon = QSystemTrayIcon(QIcon(self.icon_idle_path), self.app)
        self.tray_icon.setToolTip("Simple Audio Recorder (Idle)")
        self.tray_icon.activated.connect(self.on_tray_activated)
        
        self.build_menu()
        self.tray_icon.show()
        
        self.settings_window = SettingsWindow()
        self.settings_window.settings_saved.connect(self.register_hotkeys)
        
        self.notify("Ready", "Left-click to record. Arm from the menu to wait for audio.", QSystemTrayIcon.MessageIcon.Information, 2000)
        self.register_hotkeys()

    def generate_icons(self):
        if not os.path.exists(self.icon_idle_path):
            pix = QPixmap(64, 64)
            pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QBrush(QColor(80, 80, 80)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(4, 4, 56, 56)
            painter.end()
            pix.save(self.icon_idle_path)

        if not os.path.exists(self.icon_rec_path):
            pix = QPixmap(64, 64)
            pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QBrush(QColor(220, 0, 0)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(4, 4, 56, 56)
            painter.setBrush(QBrush(QColor(255, 255, 255)))
            painter.drawEllipse(22, 22, 20, 20)
            painter.end()
            pix.save(self.icon_rec_path)

        if not os.path.exists(self.icon_armed_path):
            pix = QPixmap(64, 64)
            pix.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QBrush(QColor(224, 160, 0)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(4, 4, 56, 56)
            painter.end()
            pix.save(self.icon_armed_path)

    def build_menu(self):
        self.menu = QMenu()
        self.action_record_mic = QAction("Start Recording (Mic)", self)
        self.action_record_mic.triggered.connect(lambda: self.start_recording("mic"))
        self.action_record_loop = QAction("Start Recording (Loopback)", self)
        self.action_record_loop.triggered.connect(lambda: self.start_recording("loopback"))
        self.action_record_both = QAction("Start Recording (Both)", self)
        self.action_record_both.triggered.connect(lambda: self.start_recording("both"))
        self.action_arm = QAction("Arm for Audio Trigger", self)
        self.action_arm.setCheckable(True)
        self.action_arm.setToolTip("Wait until the audio rises, then record. Stop by hand, or when it goes quiet.")
        self.action_arm.triggered.connect(self.on_arm_toggled)
        self.action_stop = QAction("Stop Recording", self)
        self.action_stop.triggered.connect(self.stop_recording)
        self.action_stop.setEnabled(False)
        self.action_settings = QAction("Settings", self)
        self.action_settings.triggered.connect(self.open_settings)
        self.action_exit = QAction("Exit", self)
        self.action_exit.triggered.connect(self.exit_app)
        
        self.menu.addAction(self.action_record_mic)
        self.menu.addAction(self.action_record_loop)
        self.menu.addAction(self.action_record_both)
        self.menu.addAction(self.action_arm)
        self.menu.addAction(self.action_stop)
        self.menu.addSeparator()
        self.menu.addAction(self.action_settings)
        self.menu.addAction(self.action_exit)
        self.tray_icon.setContextMenu(self.menu)

    def register_hotkeys(self):
        try: keyboard.unhook_all_hotkeys() # Ensure no old hotkeys are active
        except: pass
        settings = self.settings_window.get_settings()
        hk_mic = settings.get("hk_mic")
        hk_loop = settings.get("hk_loop")
        hk_both = settings.get("hk_both")
        hk_stop = settings.get("hk_stop")
        try:
            # keyboard runs callbacks on its own thread, hand them to the Qt thread
            if hk_mic: keyboard.add_hotkey(hk_mic, lambda: self.signals.hotkey.emit("mic"))
            if hk_loop: keyboard.add_hotkey(hk_loop, lambda: self.signals.hotkey.emit("loopback"))
            if hk_both: keyboard.add_hotkey(hk_both, lambda: self.signals.hotkey.emit("both"))
            if hk_stop: keyboard.add_hotkey(hk_stop, lambda: self.signals.hotkey.emit("stop"))
        except Exception as e: print(f"Failed to register hotkeys: {e}")

    def on_hotkey(self, mode):
        # While armed, space-style record keys start the take now; Stop disarms.
        if self._armed_waiting():
            if mode == "stop":
                self.stop_recording()
            else:
                self.recorder.trigger()
            return
        # a record hotkey pressed again stops the recording
        if mode == "stop" or (self.recorder and self.recorder.is_alive()):
            self.stop_recording()
        else:
            self.start_recording(mode)

    def notify(self, title, msg, icon=QSystemTrayIcon.MessageIcon.Information, ms=2000):
        if self.settings_window.chk_notifications.isChecked():
            self.tray_icon.showMessage(title, msg, icon, ms)

    def on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            if self._armed_waiting() or (self.recorder and self.recorder.is_alive()):
                self.stop_recording()
            else:
                settings = self.settings_window.get_settings()
                click_mode = settings.get("tray_click_mode", "Last Used")
                target_mode = self.last_mode
                if click_mode == "Microphone": target_mode = "mic"
                elif click_mode == "Loopback": target_mode = "loopback"
                elif click_mode == "Both": target_mode = "both"
                self.start_recording(target_mode)

    def open_settings(self):
        self.settings_window.show()
        self.settings_window.raise_()
        self.settings_window.activateWindow()

    def _selected_input_label(self):
        name = (self.settings_window.combo_mic.currentText() or "").strip()
        return name or "Input"

    def _audio_mode(self):
        settings = self.settings_window.get_settings()
        return {
            "Microphone": "mic",
            "Loopback": "loopback",
            "Both": "both",
        }.get(settings.get("audio_trigger_source", "Loopback"), "loopback")

    def _armed_waiting(self):
        rec = self.recorder
        return bool(rec and rec.is_alive() and rec.gated and not rec.started.is_set())

    def _set_start_actions(self, enabled):
        self.action_record_mic.setEnabled(enabled)
        self.action_record_loop.setEnabled(enabled)
        self.action_record_both.setEnabled(enabled)

    def _set_arm_checked(self, checked):
        # Programmatic checks must not look like a menu click.
        self.action_arm.blockSignals(True)
        self.action_arm.setChecked(checked)
        self.action_arm.blockSignals(False)

    def _make_recorder(self, mode, gated=False):
        settings = self.settings_window.get_settings()
        silence_s = (settings["audio_silence_ms"] / 1000.0) if settings["audio_stop_on_silence"] else 0

        def finish_callback(path, error, rec=None):
            # The slot decides whether this take still owns the tray. A quiet
            # stop may already have armed the next take before this file lands.
            self.signals.recording_finished.emit(path or "", error or "", rec)

        def started_callback(rec=None):
            if self.recorder is rec:
                self.signals.audio_started.emit()

        def auto_stop(rec=None):
            if self.recorder is not rec:
                return
            # Auto reset keeps the armed icon; the save runs in the background.
            if self.settings_window.chk_audio_reset.isChecked():
                return
            self.signals.saving.emit()

        def released(rec=None):
            self.signals.capture_released.emit(rec)

        def report_progress(fraction, rec=None):
            if self.recorder is rec:
                self.signals.progress.emit(fraction)

        recorder = AudioRecorder(
            mic_id=settings['device_id'],
            source_mode=mode,
            output_folder=settings['output_folder'],
            output_format=settings['format'],
            normalize=settings['normalize'],
            mono=settings['mono'],
            on_finish_callback=lambda path, error: finish_callback(path, error, recorder),
            on_progress=lambda fraction: report_progress(fraction, recorder),
            on_notice=self.signals.recording_notice.emit,
            gated=gated,
            threshold_db=settings["audio_threshold_db"],
            stop_threshold_db=settings["audio_stop_threshold_db"],
            silence_s=silence_s if gated else 0,
            on_triggered=lambda: started_callback(recorder),
            on_auto_stop=lambda: auto_stop(recorder),
            on_capture_released=lambda: released(recorder),
            input_name=self._selected_input_label()
        )
        return recorder

    def _show_recording(self, mode):
        self._set_start_actions(False)
        self.action_arm.setEnabled(False)
        self._set_arm_checked(False)
        self.action_stop.setEnabled(True)
        self.action_stop.setText("Stop Recording")
        self.rec_label = mode
        self.tray_icon.setIcon(QIcon(self.icon_rec_path))
        self.tray_icon.setToolTip(f"Recording ({mode}) 00:00")
        self.rec_started = time.monotonic()
        self.rec_timer.start()

    def _show_armed(self, mode):
        self.rec_timer.stop()
        self._set_start_actions(False)
        self.action_arm.setEnabled(True)
        self._set_arm_checked(True)
        self.action_stop.setEnabled(True)
        self.action_stop.setText("Disarm")
        self.tray_icon.setIcon(QIcon(self.icon_armed_path))
        self.tray_icon.setToolTip(f"Armed ({mode}) — waiting for audio")

    def on_arm_toggled(self, checked):
        if checked:
            if not self.arm_audio():
                self._set_arm_checked(False)
        elif self._armed_waiting():
            self.stop_recording()

    def arm_audio(self, announce=True):
        if self.recorder and self.recorder.is_alive():
            return False
        mode = self._audio_mode()
        self.last_mode = mode
        labels = {"mic": "Microphone", "loopback": "Loopback", "both": "Both"}
        self.armed_label = labels.get(mode, "Loopback")
        self.recorder = self._make_recorder(mode, gated=True)
        self.recorder.start()
        self._show_armed(self.armed_label)
        if announce:
            heard = "what you hear" if mode != "mic" else self._selected_input_label()
            self.notify("Armed", f"Waiting for {heard}.", QSystemTrayIcon.MessageIcon.Information, 2000)
        return True

    def on_capture_released(self, rec):
        """Quiet stop closed the device. Arm the next take while this file saves."""
        if self.recorder is not rec:
            return
        if not self.settings_window.chk_audio_reset.isChecked():
            return
        if not rec.trim_quiet or rec.cancelled:
            return
        self.saving_recorder = rec
        self.recorder = None
        if not self.arm_audio(announce=False):
            self.recorder = rec
            self.saving_recorder = None
            self.signals.saving.emit()

    def on_audio_started(self):
        rec = self.recorder
        if not rec or rec.cancelled or not rec.started.is_set():
            return
        label = self.armed_label or rec.source_mode
        self._show_recording(label)
        self.notify("Started", f"Recording {label}", QSystemTrayIcon.MessageIcon.NoIcon, 1000)

    def start_recording(self, mode="mic"):
        if self.recorder and self.recorder.is_alive(): return
        self.last_mode = mode
        self.recorder = self._make_recorder(mode, gated=False)
        self.recorder.start()
        self._show_recording(mode)
        self.notify("Started", f"Recording {mode}", QSystemTrayIcon.MessageIcon.NoIcon, 1000)

    def on_recording_tick(self):
        elapsed = int(time.monotonic() - self.rec_started)
        minutes, seconds = divmod(elapsed, 60)
        label = getattr(self, "rec_label", None) or self.last_mode
        self.tray_icon.setToolTip(f"Recording ({label}) {minutes:02d}:{seconds:02d}")
        limit = self.settings_window.get_settings()["auto_stop_min"]
        if limit and elapsed >= limit * 60:
            self.stop_recording()

    def stop_recording(self):
        rec = self.recorder
        if not rec or rec.stop_event.is_set():
            return
        rec.stop()
        # Re-check after stop(): a rise can land between the click and the call,
        # and that take should be saved instead of discarded.
        if rec.cancelled and not rec.started.is_set():
            # The device is still closing; the finish callback re-enables the menu.
            self._set_arm_checked(False)
            self.action_stop.setEnabled(False)
            self.action_stop.setText("Stop Recording")
            self.tray_icon.setIcon(QIcon(self.icon_idle_path))
            self.tray_icon.setToolTip("Simple Audio Recorder (Idle)")
        else:
            # hotkeys call this from the keyboard thread, so update the UI via a signal
            self.signals.saving.emit()

    def on_saving(self):
        self.rec_timer.stop()
        # Encoding a long recording takes a while, show right away that the click worked
        self.action_arm.setEnabled(False)
        self.action_stop.setEnabled(False)
        self.save_percent = -1
        self.on_save_progress(0.0)

    def on_save_progress(self, fraction):
        percent = int(fraction * 100)
        if percent == self.save_percent:
            return
        self.save_percent = percent
        self.tray_icon.setIcon(self.saving_icon(percent))
        self.tray_icon.setToolTip(f"Saving recording... {percent}%")
        self.action_stop.setText(f"Saving... {percent}%")

    @staticmethod
    def saving_icon(percent):
        # dim orange disc that fills up bright orange clockwise from the top,
        # orange from the start so it never looks like the idle icon
        pix = QPixmap(64, 64)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(120, 70, 10)))
        painter.drawEllipse(4, 4, 56, 56)
        painter.setBrush(QBrush(QColor(255, 150, 0)))
        painter.drawPie(4, 4, 56, 56, 90 * 16, -int(360 * 16 * percent / 100))
        painter.setBrush(QBrush(QColor(255, 255, 255)))
        painter.drawEllipse(24, 24, 16, 16)
        painter.end()
        return QIcon(pix)

    def on_recording_notice(self, message):
        # the recorder stopped itself, shown even with notifications off
        self.tray_icon.showMessage("Recording", message, QSystemTrayIcon.MessageIcon.Warning, 3000)
        self.on_saving()

    def on_recording_finished(self, path, error, rec=None):
        if rec is self.saving_recorder:
            self.saving_recorder = None
        # A newer take already owns the tray. Announce this file and leave it.
        if self.recorder is not None and self.recorder is not rec:
            self._report_saved(path, error)
            return

        self.rec_timer.stop()
        self._set_start_actions(True)
        self.action_arm.setEnabled(True)
        self._set_arm_checked(False)
        self.action_stop.setEnabled(False)
        self.action_stop.setText("Stop Recording")
        self.tray_icon.setIcon(QIcon(self.icon_idle_path))
        self.tray_icon.setToolTip("Simple Audio Recorder (Idle)")
        self.recorder = None
        self._report_saved(path, error)

    def _report_saved(self, path, error):
        # disarmed before any audio, or a failure with nothing saved
        if not path or not os.path.exists(path):
            if error:
                self.tray_icon.showMessage("Error", f"Recording failed: {error}", QSystemTrayIcon.MessageIcon.Critical, 4000)
            return
            
        settings = self.settings_window.get_settings()
        final_path = path
        msg = f"Saved to {os.path.basename(path)}"
        if error:
            msg += f"\nWarning: {error}"
        
        if settings['clipboard'] and os.path.exists(path):
            try:
                if settings['delete_after']:
                    temp_dir = tempfile.gettempdir()
                    new_path = os.path.join(temp_dir, os.path.basename(path))
                    if os.path.exists(new_path):
                        base, ext = os.path.splitext(new_path)
                        new_path = f"{base}_{int(time.time())}{ext}"
                    shutil.move(path, new_path)
                    final_path = new_path
                    msg = "Moved to Temp & Copied to Clipboard."
                else:
                    msg += "\nCopied to clipboard."

                # Use Robust Clipboard Utility
                success, status = copy_file_to_clipboard(final_path)
                if not success:
                    msg += f"\nClipboard Error: {status}"
                else:
                    # Optional: Log success?
                    pass
                
            except Exception as e:
                msg += f"\nClipboard/Move error: {e}"

        self.notify("Finished", msg, QSystemTrayIcon.MessageIcon.Information, 2000)

    def exit_app(self):
        if self.recorder:
            self.recorder.stop()
        if self.saving_recorder and self.saving_recorder.is_alive():
            self.saving_recorder.join(2)
        self.app.quit()
