"""
AudioMonitor uses sounddevice to compute short-term audio energy as a proxy
for loud/agitated sound spikes.

If sounddevice isn't available this class will be a noop.
"""
from utils.preamble import log, HAS_SOUNDDEVICE, sd
import numpy as np
import threading
import time

class AudioMonitor:
    def __init__(self, device=None, samplerate=16000, block_duration=0.5, energy_threshold=1e-3):
        self.enabled = HAS_SOUNDDEVICE
        self.device = device
        self.samplerate = samplerate
        self.block_duration = block_duration
        self.energy_threshold = energy_threshold
        self._running = False
        self._thread = None
        self.last_energy = 0.0

    def _audio_callback(self, indata, frames, time_info, status):
        # compute RMS energy
        e = float(np.sqrt(np.mean(indata**2)))
        self.last_energy = e

    def start(self):
        if not self.enabled:
            log.info("AudioMonitor disabled (sounddevice not available).")
            return
        if self._running:
            return
        self._running = True
        def run():
            try:
                with sd.InputStream(channels=1, samplerate=self.samplerate, callback=self._audio_callback, device=self.device, blocksize=int(self.samplerate * self.block_duration)):
                    while self._running:
                        time.sleep(self.block_duration)
            except Exception as e:
                log.warning("AudioMonitor stream error: %s", e)
                self._running = False
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        log.info("AudioMonitor started.")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        log.info("AudioMonitor stopped.")

    def is_agitated(self) -> bool:
        return self.last_energy > self.energy_threshold 