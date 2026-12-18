import soundcard as sc
import soundfile as sf
import contextlib
import io
import queue
import types
import threading
import time
import os
import lameenc
import numpy as np
import tempfile
from collections import deque

# Kept so the start of a sound is not clipped when a level trigger fires
# a block or two after the rise.
PREROLL_SECONDS = 0.25
# Left on the end after a silence stop, so the cutoff is not abrupt.
QUIET_TAIL_SECONDS = 0.1


def rms_level(data):
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data), dtype=np.float64)))


def rms_from_db(db):
    return 10 ** (float(db) / 20.0)

class PortAudioDevice:
    """
    Fallback for microphones soundcard can't open. soundcard only handles
    devices whose Windows mix format is float, some USB mics report 16 bit
    PCM and fail with an empty AssertionError (#11, bastibe/SoundCard#93).
    Mirrors the small part of the soundcard device API that RawRecorder uses.
    """
    def __init__(self, name, index, channels):
        self.name = name
        self.index = index
        self.channels = channels

    @classmethod
    def find(cls, name):
        try:
            import sounddevice as sd
        except Exception:
            return None
        wasapi = [i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"]]
        for i, d in enumerate(sd.query_devices()):
            if d["hostapi"] in wasapi and d["max_input_channels"] > 0 and d["name"] == name:
                return cls(name, i, d["max_input_channels"])
        return None

    @contextlib.contextmanager
    def recorder(self, samplerate, channels):
        import sounddevice as sd
        # Callback mode: blocking reads of 2048 frames dropped audio over WASAPI
        blocks = queue.Queue()
        stream = sd.InputStream(device=self.index, samplerate=samplerate, channels=channels,
                                dtype="float32", extra_settings=sd.WasapiSettings(auto_convert=True),
                                callback=lambda data, frames, t, status: blocks.put(data.copy()))
        pending = np.zeros((0, channels), dtype="float32")

        def record(numframes):
            nonlocal pending
            while len(pending) < numframes:
                pending = np.concatenate((pending, blocks.get(timeout=2)))
            data, pending = pending[:numframes], pending[numframes:]
            return data

        stream.start()
        try:
            yield types.SimpleNamespace(record=record)
        finally:
            stream.stop()
            stream.close()

class RawRecorder(threading.Thread):
    """
    Helper thread to record a single device to a WAV file.
    """
    def __init__(self, device, filepath, samplerate=44100, channels=2,
                 wait_for_trigger=False, role="mic"):
        super().__init__()
        self.device = device
        self.filepath = filepath
        self.samplerate = samplerate
        self.channels = channels
        self.role = role
        self.stop_event = threading.Event()
        self.triggered = threading.Event()
        if not wait_for_trigger:
            self.triggered.set()
        self.error = None
        self.frames = 0  # written so far, kept if the device is lost midway
        self.level = 0.0
        self.hot_rms = None  # when set, remember the last block at or above this level
        self.last_hot_frame = 0
        self.preroll_frames = max(1, int(samplerate * PREROLL_SECONDS))
        self._preroll = deque()
        self._preroll_count = 0

    def _probe_params(self):
        """Find working (samplerate, channels) for this device."""
        channels = self.channels
        if hasattr(self.device, 'channels'):
            channels = min(self.channels, self.device.channels)

        # requested values first, fallbacks after (dict keeps order, drops dupes)
        rates = dict.fromkeys([self.samplerate, 48000, 44100])
        channel_options = dict.fromkeys([channels, 1])

        failures = []
        for sr in rates:
            for ch in channel_options:
                try:
                    with self.device.recorder(samplerate=sr, channels=ch):
                        return sr, ch
                except Exception as e:
                    # soundcard raises a bare AssertionError for some mics, keep the type visible
                    failures.append(f"  {sr}Hz/{ch}ch: {str(e) or type(e).__name__}")

        if not isinstance(self.device, PortAudioDevice):
            fallback = PortAudioDevice.find(self.device.name)
            if fallback:
                print(f"soundcard can't open '{self.device.name}', trying PortAudio")
                self.device = fallback
                return self._probe_params()

        raise Exception(
            f"Device '{self.device.name}' rejected all parameter combinations:\n"
            + "\n".join(failures)
        )

    def probe(self):
        self.samplerate, self.channels = self._probe_params()

    def run(self):
        try:
            samplerate, channels = self.samplerate, self.channels
            if self.filepath:
                with sf.SoundFile(self.filepath, mode='w', samplerate=samplerate, channels=channels) as f_wav:
                    self._capture(lambda data: self._write_block(f_wav, data))
            else:
                # Armed takes keep samples in memory and write one file at the end.
                self.captured = []
                self._capture(self._keep_block)
        except Exception as e:
            # an unplugged device ends up here, the WAV keeps what was written
            self.error = str(e) or type(e).__name__

    def _capture(self, on_audio):
        with self.device.recorder(samplerate=self.samplerate, channels=self.channels) as mic:
            while not self.stop_event.is_set():
                data = np.array(mic.record(numframes=2048), dtype=np.float32, copy=True)
                self.level = rms_level(data)
                if self.triggered.is_set():
                    self._flush(on_audio)
                    on_audio(data)
                    self.frames += len(data)
                    if self.hot_rms is not None and self.level >= self.hot_rms:
                        self.last_hot_frame = self.frames
                else:
                    self._keep(data)

    def _write_block(self, f_wav, data):
        f_wav.write(data)

    def _keep_block(self, data):
        self.captured.append(data)

    def _keep(self, data):
        """Hold the latest preroll while armed and still waiting for a rise."""
        self._preroll.append(data)
        self._preroll_count += len(data)
        while len(self._preroll) > 1 and self._preroll_count - len(self._preroll[0]) >= self.preroll_frames:
            dropped = self._preroll.popleft()
            self._preroll_count -= len(dropped)

    def _flush(self, on_audio):
        while self._preroll:
            chunk = self._preroll.popleft()
            on_audio(chunk)
            self.frames += len(chunk)
            self._preroll_count -= len(chunk)

    def stop(self):
        self.stop_event.set()
        self.join()

class AudioRecorder(threading.Thread):
    """
    Orchestrates recording from Microphone, Loopback, or Both.
    """
    def __init__(self, mic_id, source_mode, output_folder, output_format="mp3", 
                 normalize=False, mono=False, on_finish_callback=None, on_progress=None,
                 on_notice=None, gated=False, threshold_db=-35, stop_threshold_db=-50,
                 silence_s=0.6, on_triggered=None, on_auto_stop=None, input_name=None,
                 on_capture_released=None):
        super().__init__()
        self.mic_id = mic_id
        self.input_name = input_name
        self.source_mode = source_mode # "mic", "loopback", "both"
        self.output_folder = output_folder
        self.output_format = output_format.lower()
        self.normalize = normalize
        self.mono = mono
        self.callback = on_finish_callback
        self.on_progress = on_progress  # called with 0..1 while saving
        self.on_notice = on_notice  # called with a message if a device is lost
        # Armed: listen until the level rises, then record. silence_s == 0
        # keeps going until something else calls stop().
        self.gated = gated
        self.trim_quiet = False
        self.threshold_rms = rms_from_db(threshold_db)
        # Stop sits lower than start so a quiet passage does not end the take.
        self.stop_threshold_rms = rms_from_db(stop_threshold_db)
        self.silence_s = max(0.0, float(silence_s or 0))
        self.on_triggered = on_triggered
        self.on_auto_stop = on_auto_stop
        # Fired after a quiet stop, once the device is closed and before the
        # file is encoded, so the next take can arm while this one is saved.
        self.on_capture_released = on_capture_released
        
        self.recording = False
        self.stop_event = threading.Event()
        self.started = threading.Event()
        self._lock = threading.Lock()
        self.cancelled = False
        if not gated:
            self.started.set()
        self.error_message = None
        self.final_filepath = None
        
        # Temp files
        self.temp_files = []
        self.recorders = []

    def _get_device(self, is_loopback):
        if is_loopback:
            default_speaker = sc.default_speaker()
            mics = sc.all_microphones(include_loopback=True)
            loopback_mic = next((m for m in mics if m.name == default_speaker.name), None)
            if not loopback_mic:
                loopback_mic = next((m for m in mics if default_speaker.name in m.name), None)
            if not loopback_mic:
                available = [m.name for m in mics if m.isloopback] if any(hasattr(m, 'isloopback') for m in mics) else [m.name for m in mics]
                raise Exception(
                    f"No loopback device found for speaker '{default_speaker.name}'. "
                    f"Available loopback devices: {available}"
                )
            return loopback_mic
        else:
            mics = list(sc.all_microphones(include_loopback=False))
            selected = next((m for m in mics if m.id == self.mic_id), None)
            if selected is None and self.input_name:
                selected = next((m for m in mics if m.name == self.input_name), None)
            if selected is not None:
                return selected
            available = [m.name for m in mics]
            raise Exception(
                f"Input device '{self.input_name or self.mic_id}' not found. "
                f"Available: {available}"
            )

    def run(self):
        self.recording = True
        self.error_message = None
        self.temp_files = []
        self.recorders = []
        
        try:
            # 1. Setup Recorders. An armed take keeps samples in memory so the
            # output file is created only when the take is saved.
            if self.source_mode == "both":
                self._add_recorder(self._get_device(is_loopback=False), "mic")
                self._add_recorder(self._get_device(is_loopback=True), "loopback")
            elif self.source_mode == "loopback":
                self._add_recorder(self._get_device(is_loopback=True), "loopback")
            else: # mic
                self._add_recorder(self._get_device(is_loopback=False), "mic")

            # Probe before starting so both sources start close together.
            # The loopback gets asked for the mic's rate first, so mixing
            # rarely has to resample.
            for r in self.recorders:
                if r is not self.recorders[0]:
                    r.samplerate = self.recorders[0].samplerate
                try:
                    r.probe()
                except Exception as e:
                    raise Exception(f"Recording failed on '{r.device.name}': {e}") from e

            for r in self.recorders:
                r.preroll_frames = max(1, int(r.samplerate * PREROLL_SECONDS))

            if self.gated:
                # The file is written once, at the end, by the same encoder a
                # manual recording uses. Creating it now would leave a 0-byte
                # MP3 in the output folder for the whole take.
                for r in self._gate_recorders():
                    r.hot_rms = self.stop_threshold_rms
                names = ", ".join(r.device.name for r in self._gate_recorders())
                print(f"Listening for audio trigger on '{names}'")

            # 2. Start capture. A gated session only writes once the level rises;
            # until then each recorder keeps a short preroll.
            if self.started.is_set():
                for r in self.recorders:
                    r.triggered.set()
            for r in self.recorders:
                r.start()

            if self.gated and not self.started.is_set():
                self._wait_for_audio()
            elif not self.gated:
                print(f"Starting recording mode: {self.source_mode}")

            if self.started.is_set() and not self.cancelled:
                self._wait_until_stop()

            # 3. Stop capture. Fails only if nothing was captured at all.
            for r in self.recorders:
                r.stop()

            # The device is free now. A quiet stop can arm the next take
            # while this one is still being encoded.
            if self.gated and self.trim_quiet and not self.cancelled and self.on_capture_released:
                try:
                    self.on_capture_released()
                except Exception as e:
                    print(f"Could not re-arm after the take: {e}")

            if not self.started.is_set() or self.cancelled:
                # Disarmed before the rise: nothing to save.
                if not self.error_message:
                    self.cancelled = True
            else:
                failed = next((r for r in self.recorders if r.error), None)
                if failed and not any(r.frames for r in self.recorders):
                    raise Exception(f"Recording failed on '{failed.device.name}': {failed.error}")

                if self.gated:
                    if self.trim_quiet:
                        self._trim_trailing_quiet()
                    self._reserve_output_path()
                    self._write_captured(self.recorders, self.final_filepath)
                else:
                    # Mix, normalize and encode block by block. Loading a long
                    # recording at once needs several GB of RAM (see #7).
                    if not os.path.exists(self.output_folder):
                        os.makedirs(self.output_folder)

                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"Recording_{timestamp}.{self.output_format}"
                    self.final_filepath = os.path.join(self.output_folder, filename)

                    sources = [sf.SoundFile(t) for t in self.temp_files]
                    try:
                        self._write_output(sources, self.final_filepath)
                    finally:
                        for s in sources:
                            s.close()

                # saved, but shorter than asked for: the GUI keeps the file and warns
                if failed:
                    self.error_message = f"Recording on '{failed.device.name}' stopped early: {failed.error}"

        except Exception as e:
            self.error_message = str(e)
            print(f"Error during recording process: {e}")
        finally:
            self.recording = False
            # Clean up all temp files
            for t in self.temp_files:
                if os.path.exists(t):
                    try:
                        os.remove(t)
                    except: pass
                
            if self.cancelled or self._output_is_empty():
                self._discard_empty_output()
            if self.callback:
                path = self.final_filepath
                if path and os.path.exists(path):
                    self.callback(path, self.error_message)
                else:
                    self.callback(None, self.error_message)

    def stop(self):
        if self.gated and not self.started.is_set():
            self.cancel()
            return
        self.stop_event.set()

    def cancel(self):
        """Drop an armed session that has not started saving audio."""
        with self._lock:
            if self.started.is_set():
                return
            self.cancelled = True
        self.stop_event.set()

    def trigger(self):
        """Start saving now, including the preroll. Used while armed."""
        self._engage()

    def _add_recorder(self, device, role):
        if self.gated:
            self.recorders.append(RawRecorder(device, None, wait_for_trigger=True, role=role))
            return
        path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        self.temp_files.append(path)
        self.recorders.append(RawRecorder(device, path, role=role))

    def _gate_recorders(self):
        # What you hear (loopback) starts and stops the take. In Both mode the
        # microphone is still recorded; room noise must not hold the gate open.
        if self.source_mode in ("loopback", "both"):
            loop = [r for r in self.recorders if r.role == "loopback"]
            if loop:
                return loop
        return list(self.recorders)

    def _trim_trailing_quiet(self):
        """Remove the silence listened through before a quiet stop.

        Every recorder ends at the same moment as the gate, plus a short tail.
        """
        gates = [r for r in self._gate_recorders() if r.last_hot_frame > 0 and r.samplerate]
        if not gates:
            return
        end_seconds = max(r.last_hot_frame / r.samplerate for r in gates) + QUIET_TAIL_SECONDS
        for r in self.recorders:
            if not r.samplerate:
                continue
            self._trim_recorder(r, int(round(r.samplerate * end_seconds)))

    def _trim_recorder(self, recorder, keep_frames):
        blocks = getattr(recorder, "captured", None)
        if not blocks or keep_frames <= 0:
            return
        kept = []
        total = 0
        for block in blocks:
            remaining = keep_frames - total
            if remaining <= 0:
                break
            if len(block) <= remaining:
                kept.append(block)
                total += len(block)
            else:
                kept.append(block[:remaining])
                total += remaining
                break
        recorder.captured = kept
        recorder.frames = total

    def _reserve_output_path(self):
        """Pick the one output path. The file itself is created by the encoder."""
        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"Recording_{timestamp}.{self.output_format}"
        path = os.path.join(self.output_folder, filename)
        n = 2
        while os.path.exists(path):
            filename = f"Recording_{timestamp}_{n}.{self.output_format}"
            path = os.path.join(self.output_folder, filename)
            n += 1
        self.final_filepath = path

    def _output_is_empty(self):
        path = self.final_filepath
        return (not path) or (not os.path.exists(path)) or os.path.getsize(path) == 0

    def _discard_empty_output(self):
        path = self.final_filepath
        if path and os.path.exists(path) and os.path.getsize(path) == 0:
            try:
                os.remove(path)
            except OSError:
                pass
        if self.cancelled or not path or not os.path.exists(path):
            self.final_filepath = None

    def _write_captured(self, recorders, path):
        """Hand the armed take to the same writer a manual recording uses."""
        sources = []
        try:
            for recorder in recorders:
                blocks = getattr(recorder, "captured", None) or []
                if not blocks:
                    continue
                channels = blocks[0].shape[1] if blocks[0].ndim == 2 else 1
                buf = io.BytesIO()
                with sf.SoundFile(buf, mode="w", samplerate=int(recorder.samplerate), channels=int(channels), format="WAV") as wav:
                    for block in blocks:
                        data = np.asarray(block, dtype=np.float32)
                        if data.ndim == 1:
                            data = data[:, None]
                        wav.write(data)
                buf.seek(0)
                sources.append(sf.SoundFile(buf))
            if not sources:
                raise Exception("No audio captured")
            self._write_output(sources, path)
        finally:
            for source in sources:
                source.close()

    def _lost_recorder(self):
        return next((r for r in self.recorders if r.error and not r.is_alive()), None)

    def _engage(self):
        with self._lock:
            if self.cancelled or self.started.is_set():
                return
            for r in self.recorders:
                r.triggered.set()
            self.started.set()
            callback = self.on_triggered
        print(f"Starting recording mode: {self.source_mode}")
        if callback:
            callback()

    def _wait_for_audio(self):
        while not self.stop_event.is_set() and not self.started.is_set():
            lost = self._lost_recorder()
            if lost:
                self.error_message = f"Lost '{lost.device.name}': {lost.error}"
                self.stop_event.set()
                return
            if any(r.level >= self.threshold_rms for r in self._gate_recorders()):
                self._engage()
                return
            self.stop_event.wait(0.05)

    def _wait_until_stop(self):
        """Block until stop(), a lost device, or (when gated) a sustained drop."""
        quiet_since = None
        while not self.stop_event.wait(0.05):
            lost = self._lost_recorder()
            if lost:
                if self.on_notice:
                    self.on_notice(f"Lost '{lost.device.name}', saving recording...")
                self.stop_event.set()
                return
            if not (self.gated and self.silence_s):
                continue
            if any(r.level >= self.stop_threshold_rms for r in self._gate_recorders()):
                quiet_since = None
                continue
            now = time.monotonic()
            if quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= self.silence_s:
                # The quiet wait is in the capture. Drop it when saving.
                self.trim_quiet = True
                if self.on_auto_stop:
                    self.on_auto_stop()
                self.stop_event.set()
                return

    def _plan_mix(self, sources):
        """Output rate, channels and length, plus a read ratio per source.

        The first source (the mic in "both" mode) sets the rate. A source
        that is off by less than 0.5% gets stretched to the full length,
        which fixes clock drift between devices on long recordings instead
        of letting mic and system audio slowly drift apart.
        """
        samplerate = sources[0].samplerate
        channels = max(s.channels for s in sources)
        lengths = [s.frames * samplerate / s.samplerate for s in sources]
        length = int(round(max(lengths)))

        ratios = []
        for s, n in zip(sources, lengths):
            if length and abs(n - length) / length < 0.005:
                ratios.append(s.frames / length)
            else:
                ratios.append(s.samplerate / samplerate)
        return samplerate, channels, length, ratios

    @staticmethod
    def _read_block(source, start, count, ratio):
        """Reads `count` output frames starting at output frame `start`."""
        if ratio == 1:
            source.seek(min(start, source.frames))
            data = source.read(count, dtype='float32', always_2d=True)
        else:
            pos = (start + np.arange(count)) * ratio
            lo = min(int(pos[0]), source.frames)
            hi = min(int(pos[-1]) + 2, source.frames)
            source.seek(lo)
            chunk = source.read(hi - lo, dtype='float32', always_2d=True)
            data = np.zeros((count, source.channels), dtype='float32')
            inside = pos <= hi - 1
            if len(chunk) and inside.any():
                idx = np.arange(lo, hi)
                for c in range(source.channels):
                    data[inside, c] = np.interp(pos[inside], idx, chunk[:, c])
            return data

        if len(data) < count:
            data = np.concatenate((data, np.zeros((count - len(data), data.shape[1]), dtype='float32')))
        return data

    def _mixed_blocks(self, sources, gains=None, block=65536):
        samplerate, channels, length, ratios = self._plan_mix(sources)
        gains = gains or [1.0] * len(sources)
        for start in range(0, length, block):
            count = min(block, length - start)
            mixed = np.zeros((count, channels), dtype='float32')
            for s, ratio, g in zip(sources, ratios, gains):
                # mono into stereo: same signal on both sides
                mixed += g * self._read_block(s, start, count, ratio)
            yield np.clip(mixed, -1.0, 1.0)

    def _write_output(self, sources, path):
        samplerate, channels, length, _ = self._plan_mix(sources)
        per_source = self.normalize and len(sources) > 1

        # progress over all passes: per-source peaks, mix peak, final write.
        # Encoding is far slower than scanning for peaks, so it counts more
        # (measured on a 30 min recording: mp3 ~25x, wav/flac ~3x a scan)
        write_cost = 25 if self.output_format == "mp3" else 3
        total = length * write_cost
        if self.normalize:
            total += length
        if per_source:
            total += sum(s.frames for s in sources)
        done = 0

        def tick(b, cost=1):
            nonlocal done
            done += len(b) * cost
            if self.on_progress and total:
                self.on_progress(min(done / total, 1.0))
            return b

        source_gains = None
        if per_source:
            # Level mic and system audio first, otherwise loud system audio
            # sets the peak and a quiet mic stays quiet in the mix
            source_gains = []
            for s in sources:
                s.seek(0)
                peak = max((np.abs(tick(b)).max() for b in s.blocks(65536, dtype='float32')), default=0)
                source_gains.append(1.0 / peak if peak > 0 else 1.0)

        blocks = lambda: self._mixed_blocks(sources, source_gains)
        if self.mono and channels > 1:
            channels = 1
            blocks = lambda: (b.mean(axis=1, keepdims=True) for b in self._mixed_blocks(sources, source_gains))

        gain = 1.0
        if self.normalize:
            peak = max((np.abs(tick(b)).max() for b in blocks()), default=0)
            if peak > 0:
                gain = 0.99 / peak

        if self.output_format == "mp3":
            encoder = lameenc.Encoder()
            encoder.set_bit_rate(192)
            encoder.set_in_sample_rate(samplerate)
            encoder.set_channels(channels)
            encoder.set_quality(2)
            with open(path, "wb") as f_mp3:
                for b in blocks():
                    tick(b, write_cost)
                    pcm = (b * gain * 32767).clip(-32768, 32767).astype(np.int16)
                    f_mp3.write(encoder.encode(pcm.tobytes()))
                f_mp3.write(encoder.flush())
        else:
            # WAV or FLAC, soundfile picks the container from the extension
            with sf.SoundFile(path, 'w', samplerate=samplerate, channels=channels) as f_out:
                for b in blocks():
                    f_out.write(tick(b, write_cost) * gain)

def get_devices(include_loopback=False):
    try:
        devices = sc.all_microphones(include_loopback=include_loopback)
        return [{"id": d.id, "name": d.name} for d in devices]
    except Exception as e:
        print(f"Error fetching devices: {e}")
        return []
