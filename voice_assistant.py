#!/usr/bin/env python3
"""
Voice Assistant: Real-Time Voice Chat (Production-Hardened)

- Vosk STT (16kHz)
- Ollama chat (HTTP)
- Piper TTS (ONNX) via CLI
- Low-latency duplex with mic mute during playback
- Robust device selection + safe fallbacks
- Correct Piper sample-rate handling (reads .onnx.json)
- Bounded audio queue to prevent lag/memory growth
- Graceful error handling (no thread death)

License: MIT
"""

from __future__ import annotations

import io
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pyaudio
import requests
import soxr
from vosk import Model, KaldiRecognizer

# =========================
# Timing utility
# =========================

class Timer:
    def __init__(self, label: str, enabled: bool = True):
        self.label = label
        self.enabled = enabled
        self.start = 0.0

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.enabled:
            elapsed_ms = (time.time() - self.start) * 1000.0
            print(f"[Timing] {self.label}: {elapsed_ms:.0f} ms")


# =========================
# Config
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_CONFIG: Dict[str, Any] = {
    "volume": 9,
    "mic_name": "Plantronics",
    "mic_device_index": None,          # optional override
    "audio_output_device": "Plantronics",
    "audio_output_device_index": None, # optional override
    "model_name": "qwen2.5:1.5b-instruct-q4_K_M",
    "ollama_url": "http://localhost:11434/api/chat",
    "ollama_timeout_sec": 45,
    "ollama_options": {  # optional; Ollama supports these
        "temperature": 0.2,
        "num_ctx": 2048,
    },
    "voice": "ru_RU-ruslan-medium.onnx",
    "piper_bin": None,  # optional override; env PIPER_BIN also supported
    "enable_audio_processing": False,
    "history_length": 6,
    "system_prompt": "You are a helpful assistant.",
    "max_queue_chunks": 64,  # bounded queue to prevent runaway latency
    "stt_target_rate": 16000,
    "print_partial": False,
}

def _candidate_config_paths() -> list[str]:
    # Prefer config next to the script; fallback to CWD and XDG
    paths = []
    env_path = os.getenv("VA_CONFIG")
    if env_path:
        paths.append(env_path)
    paths.append(os.path.join(BASE_DIR, "va_config.json"))
    paths.append(os.path.abspath("va_config.json"))
    xdg = os.getenv("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    paths.append(os.path.join(xdg, "local-voice", "va_config.json"))
    return paths

def load_config() -> Dict[str, Any]:
    for p in _candidate_config_paths():
        if p and os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    user_config = json.load(f)
                merged = {**DEFAULT_CONFIG, **user_config}
                print(f"[Debug] Loaded config: {p}")
                return merged
            except Exception as e:
                print(f"[Warning] Failed to load config {p}: {e}")

    print("[Debug] Using DEFAULT_CONFIG (no config file found).")
    return dict(DEFAULT_CONFIG)


# =========================
# Audio + Device utilities
# =========================

@dataclass
class DeviceInfo:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: int

def _get_device_info(pa: pyaudio.PyAudio, i: int) -> DeviceInfo:
    info = pa.get_device_info_by_index(i)
    return DeviceInfo(
        index=i,
        name=str(info.get("name", "")),
        max_input_channels=int(info.get("maxInputChannels", 0)),
        max_output_channels=int(info.get("maxOutputChannels", 0)),
        default_sample_rate=int(info.get("defaultSampleRate", 48000)),
    )

def list_devices(pa: pyaudio.PyAudio) -> None:
    print("[Debug] Available devices:")
    for i in range(pa.get_device_count()):
        d = _get_device_info(pa, i)
        caps = []
        if d.max_input_channels > 0:
            caps.append(f"in:{d.max_input_channels}")
        if d.max_output_channels > 0:
            caps.append(f"out:{d.max_output_channels}")
        cap_str = ",".join(caps) if caps else "no-io"
        print(f"  {i}: {d.name} ({d.default_sample_rate} Hz, {cap_str})")

def find_input_device_index(pa: pyaudio.PyAudio, preferred_name: str) -> Optional[int]:
    pref = (preferred_name or "").lower()
    for i in range(pa.get_device_count()):
        d = _get_device_info(pa, i)
        if d.max_input_channels > 0 and pref and pref in d.name.lower():
            print(f"[Debug] Selected input device {i}: {d.name} ({d.default_sample_rate} Hz)")
            return i
    return None

def find_output_device_index(pa: pyaudio.PyAudio, preferred_name: str) -> Optional[int]:
    pref = (preferred_name or "").lower()
    for i in range(pa.get_device_count()):
        d = _get_device_info(pa, i)
        if d.max_output_channels > 0 and pref and pref in d.name.lower():
            print(f"[Debug] Selected output device {i}: {d.name} ({d.default_sample_rate} Hz)")
            return i
    return None

def parse_alsa_card_number_from_device_name(device_name: str) -> Optional[int]:
    """
    Attempts to parse ALSA card number from common patterns like:
      "Something (hw:2,0)" -> card 2
      "plughw:3,0" -> card 3
    """
    if not device_name:
        return None

    m = re.search(r"hw:(\d+),\d+", device_name)
    if m:
        return int(m.group(1))

    m = re.search(r"(?:plug)?hw:(\d+),\d+", device_name)
    if m:
        return int(m.group(1))

    # Some devices include "card X" patterns
    m = re.search(r"\bcard\s*(\d+)\b", device_name, re.IGNORECASE)
    if m:
        return int(m.group(1))

    return None

def set_output_volume(volume_level_1_to_10: int, card_id: Optional[int]) -> None:
    """
    Best-effort volume control:
      - uses amixer if installed and card is known
      - tries common controls: Master, PCM, Speaker
    """
    vol = max(1, min(int(volume_level_1_to_10), 10))
    percent = vol * 10

    amixer = shutil.which("amixer")
    if not amixer:
        print("[Warning] 'amixer' not found (alsa-utils). Skipping hardware volume control.")
        return

    if card_id is None:
        print("[Warning] ALSA card id unknown. Skipping hardware volume control.")
        return

    for control in ("Master", "PCM", "Speaker"):
        try:
            subprocess.run(
                [amixer, "-c", str(card_id), "sset", control, f"{percent}%"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"[Debug] Volume set to {percent}% on card {card_id} ({control})")
            return
        except Exception:
            continue

    print(f"[Warning] Volume control failed on card {card_id} (tried Master/PCM/Speaker).")


# =========================
# Piper utilities
# =========================

def find_piper_bin(config_value: Optional[str]) -> Optional[str]:
    """
    Search order:
      1) config["piper_bin"]
      2) env PIPER_BIN
      3) ./bin/piper/piper
      4) PATH (shutil.which("piper"))
    """
    candidates = []
    if config_value:
        candidates.append(config_value)
    env = os.getenv("PIPER_BIN")
    if env:
        candidates.append(env)
    candidates.append(os.path.join(BASE_DIR, "bin", "piper", "piper"))
    which = shutil.which("piper")
    if which:
        candidates.append(which)

    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None

def load_piper_voice_sample_rate(voice_model_path: str) -> int:
    """
    Piper voice packs normally ship with a sidecar JSON:
      <voice>.onnx.json
    We read it to get the real sample rate.
    """
    sidecar = voice_model_path + ".json"  # ru_RU-*.onnx.json
    if not os.path.isfile(sidecar):
        # safe default for many Piper "medium" voices
        return 22050

    try:
        with open(sidecar, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Common structure: {"audio":{"sample_rate":22050, ...}, ...}
        if isinstance(data, dict):
            audio = data.get("audio")
            if isinstance(audio, dict) and isinstance(audio.get("sample_rate"), (int, float)):
                return int(audio["sample_rate"])

            # fallback: search any nested "sample_rate"
            def _walk(obj: Any) -> Optional[int]:
                if isinstance(obj, dict):
                    if "sample_rate" in obj and isinstance(obj["sample_rate"], (int, float)):
                        return int(obj["sample_rate"])
                    for v in obj.values():
                        r = _walk(v)
                        if r is not None:
                            return r
                elif isinstance(obj, list):
                    for v in obj:
                        r = _walk(v)
                        if r is not None:
                            return r
                return None

            found = _walk(data)
            if found is not None:
                return found

    except Exception as e:
        print(f"[Warning] Failed reading Piper voice sidecar JSON: {e}")

    return 22050

def sanitize_for_tts(text: str) -> str:
    clean = re.sub(r"[\*]+", "", text)                 # remove asterisks
    clean = re.sub(r"\(.*?\)", "", clean)              # remove parenthetical stage directions
    clean = re.sub(r"<.*?>", "", clean)                # remove HTML tags
    clean = clean.replace("\n", " ").replace("\r", " ")
    clean = re.sub(r"\s+", " ", clean).strip()
    # remove emojis/symbols
    clean = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]+", "", clean)
    return clean


# =========================
# Core assistant
# =========================

class VoiceAssistant:
    def __init__(self, config: Dict[str, Any]):
        self.cfg = config

        self.pa = pyaudio.PyAudio()
        list_devices(self.pa)

        # --- Devices ---
        self.mic_name = self.cfg.get("mic_name", "")
        self.out_name = self.cfg.get("audio_output_device", "")

        mic_override = self.cfg.get("mic_device_index", None)
        out_override = self.cfg.get("audio_output_device_index", None)

        if mic_override is not None:
            self.in_index = int(mic_override)
            d = _get_device_info(self.pa, self.in_index)
            print(f"[Debug] Using mic_device_index={self.in_index}: {d.name}")
        else:
            found = find_input_device_index(self.pa, self.mic_name)
            self.in_index = found if found is not None else None
            if self.in_index is None:
                print("[Warning] Preferred mic not found. Using default input device.")

        if out_override is not None:
            self.out_index = int(out_override)
            d = _get_device_info(self.pa, self.out_index)
            print(f"[Debug] Using audio_output_device_index={self.out_index}: {d.name}")
        else:
            found = find_output_device_index(self.pa, self.out_name)
            self.out_index = found if found is not None else None
            if self.out_index is None:
                print("[Warning] Preferred output not found. Using default output device.")

        # Determine input/output sample rates from devices (best effort)
        self.in_rate = 48000
        self.out_rate = 48000
        try:
            if self.in_index is not None:
                self.in_rate = _get_device_info(self.pa, self.in_index).default_sample_rate
            else:
                self.in_rate = int(self.pa.get_default_input_device_info().get("defaultSampleRate", 48000))
        except Exception:
            pass
        try:
            if self.out_index is not None:
                self.out_rate = _get_device_info(self.pa, self.out_index).default_sample_rate
            else:
                self.out_rate = int(self.pa.get_default_output_device_info().get("defaultSampleRate", 48000))
        except Exception:
            pass

        # --- Volume control (best effort) ---
        out_device_name_for_card = ""
        try:
            if self.out_index is not None:
                out_device_name_for_card = _get_device_info(self.pa, self.out_index).name
        except Exception:
            out_device_name_for_card = self.out_name

        card_id = parse_alsa_card_number_from_device_name(out_device_name_for_card)
        set_output_volume(int(self.cfg.get("volume", 9)), card_id)

        # --- STT ---
        self.stt_target_rate = int(self.cfg.get("stt_target_rate", 16000))
        self.chunk = 1024
        self.channels = 1  # mono
        self.max_queue_chunks = int(self.cfg.get("max_queue_chunks", 64))
        self.audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=self.max_queue_chunks)

        # Gate mic during playback; Event is safer than a shared bool
        self.mic_gate = threading.Event()
        self.mic_gate.set()

        # --- Vosk model ---
        self.vosk_model_path = os.path.join(BASE_DIR, "vosk-model")
        if not os.path.isdir(self.vosk_model_path):
            raise RuntimeError(f"Vosk model directory not found: {self.vosk_model_path}")

        # --- LLM ---
        self.model_name = str(self.cfg.get("model_name"))
        self.ollama_url = str(self.cfg.get("ollama_url"))
        self.ollama_timeout = float(self.cfg.get("ollama_timeout_sec", 45))
        self.ollama_options = self.cfg.get("ollama_options") or {}
        self.session = requests.Session()

        # --- Conversation ---
        self.history_length = int(self.cfg.get("history_length", 6))
        self.messages = [{"role": "system", "content": str(self.cfg.get("system_prompt", ""))}]

        # --- Piper ---
        voices_dir = os.path.join(BASE_DIR, "voices")
        os.makedirs(voices_dir, exist_ok=True)
        self.voice_model = os.path.join(voices_dir, str(self.cfg.get("voice")))
        if not os.path.isfile(self.voice_model):
            raise RuntimeError(f"Piper voice model not found: {self.voice_model}")

        self.piper_bin = find_piper_bin(self.cfg.get("piper_bin"))
        if not self.piper_bin:
            # Don’t hard crash the whole app; we can still do STT+LLM. But TTS will be disabled.
            print("[Error] Piper binary not found. Set config 'piper_bin' or env PIPER_BIN, or install piper-tts.")
            self.tts_enabled = False
        else:
            self.tts_enabled = True

        self.voice_sr = load_piper_voice_sample_rate(self.voice_model)
        self.enable_audio_processing = bool(self.cfg.get("enable_audio_processing", False))
        self.sox_bin = shutil.which("sox")
        if self.enable_audio_processing and not self.sox_bin:
            print("[Warning] enable_audio_processing=true but 'sox' not found. Disabling audio processing.")
            self.enable_audio_processing = False

        print("[Debug] Available Piper voices:")
        for f in os.listdir(voices_dir):
            if f.endswith(".onnx"):
                print("  ", f)
        print(f"[Debug] Using VOICE_MODEL: {self.voice_model}")
        print(f"[Debug] Piper bin: {self.piper_bin if self.piper_bin else 'DISABLED'}")
        print(f"[Debug] Voice sample rate: {self.voice_sr} Hz")
        print(f"[Debug] Config loaded: model={self.model_name}, voice={self.cfg.get('voice')}, vol={self.cfg.get('volume')}, mic={self.mic_name}")
        print(f"[Debug] Input device rate: {self.in_rate} Hz | Output device rate: {self.out_rate} Hz")

        self.stop_event = threading.Event()
        self.stream = None

    # ---------- Audio callback ----------
    def _audio_callback(self, in_data, frame_count, time_info, status):
        if not self.mic_gate.is_set():
            return (None, pyaudio.paContinue)

        # Avoid backlog: if queue is full, drop the newest chunk (prevents latency spirals)
        if self.audio_queue.full():
            return (None, pyaudio.paContinue)

        # Resample mic to STT rate
        audio_np = np.frombuffer(in_data, dtype=np.int16)
        resampled = soxr.resample(audio_np, self.in_rate, self.stt_target_rate)
        self.audio_queue.put(resampled.astype(np.int16).tobytes())
        return (None, pyaudio.paContinue)

    # ---------- Stream ----------
    def start_stream(self):
        # Open at device native rate; callback resamples to 16k for Vosk
        self.stream = self.pa.open(
            rate=int(self.in_rate),
            format=pyaudio.paInt16,
            channels=self.channels,
            input=True,
            input_device_index=self.in_index,
            frames_per_buffer=self.chunk,
            stream_callback=self._audio_callback,
        )
        self.stream.start_stream()
        print(f"[Debug] Input stream started @ {self.in_rate}Hz (STT target {self.stt_target_rate}Hz)")

    # ---------- Ollama ----------
    def query_ollama(self) -> str:
        # Keep system prompt first; cap message history (exclude system from cap)
        recent = self.messages[1:]
        if len(recent) > self.history_length:
            recent = recent[-self.history_length:]

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [self.messages[0]] + recent,
            "stream": False,
        }

        # Ollama supports "options" for speed/behavior
        if isinstance(self.ollama_options, dict) and self.ollama_options:
            payload["options"] = self.ollama_options

        try:
            with Timer("Inference"):
                resp = self.session.post(self.ollama_url, json=payload, timeout=self.ollama_timeout)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message") or {}
            content = (msg.get("content") or "").strip()
            return content
        except Exception as e:
            print(f"[Error] Ollama query failed: {e}")
            return "Извините, у меня сейчас проблема с моделью. Попробуйте ещё раз."

    # ---------- TTS + Playback ----------
    def _drain_audio_queue(self):
        try:
            while True:
                self.audio_queue.get_nowait()
        except queue.Empty:
            return

    def _piper_raw(self, text: str) -> bytes:
        assert self.piper_bin is not None
        clean = sanitize_for_tts(text)
        if not clean:
            return b""

        # Piper: output raw int16 PCM at voice sample rate
        # NOTE: Piper auto-uses the sidecar JSON (voice.onnx.json) if present.
        with Timer("Piper inference"):
            proc = subprocess.Popen(
                [self.piper_bin, "--model", self.voice_model, "--output_raw"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            out, err = proc.communicate(input=clean.encode("utf-8", errors="ignore"))
            if proc.returncode != 0:
                print(f"[Error] Piper failed (code {proc.returncode}): {err.decode('utf-8', errors='ignore')[:300]}")
                return b""
            return out

    def _apply_fx_and_resample_to_output_raw(self, pcm_voice_sr: bytes) -> bytes:
        """
        FX path uses SoX (optional):
          raw@voice_sr -> wav -> mix noise -> high/lowpass -> resample to out_rate -> raw@out_rate
        Output: signed int16 raw mono at out_rate.
        """
        if not pcm_voice_sr:
            return b""
        if not self.sox_bin:
            return b""

        # Compute duration correctly using voice_sr
        duration_sec = len(pcm_voice_sr) / (self.voice_sr * self.channels * 2)

        NOISE_LEVEL = "0.04"
        BANDPASS_HIGHPASS = "300"
        BANDPASS_LOWPASS = "800"

        sox_start = time.time()

        # 1) raw -> wav@voice_sr
        pcm_to_wav = subprocess.Popen(
            [
                self.sox_bin,
                "-t", "raw",
                "-r", str(self.voice_sr),
                "-c", str(self.channels),
                "-b", "16",
                "-e", "signed-integer",
                "-",  # stdin
                "-t", "wav",
                "-",  # stdout
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        tts_wav, _ = pcm_to_wav.communicate(input=pcm_voice_sr)

        # 2) noise wav@voice_sr
        noise_wav = subprocess.check_output(
            [
                self.sox_bin, "-n",
                "-r", str(self.voice_sr),
                "-c", str(self.channels),
                "-b", "16",
                "-e", "signed-integer",
                "-t", "wav", "-",
                "synth", str(duration_sec),
                "whitenoise", "vol", NOISE_LEVEL,
            ],
            stderr=subprocess.DEVNULL,
        )

        # 3) mix wav + wav -> wav
        # Use tempfiles avoided by piping via process substitution style? Not portable.
        # We'll do in-memory temp files for reliability.
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav") as tts_f, tempfile.NamedTemporaryFile(suffix=".wav") as noise_f:
            tts_f.write(tts_wav); tts_f.flush()
            noise_f.write(noise_wav); noise_f.flush()

            mixer = subprocess.Popen(
                [self.sox_bin, "-m", tts_f.name, noise_f.name, "-t", "wav", "-"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            mixed_wav, _ = mixer.communicate()

        # 4) filter + resample -> raw@out_rate
        filter_proc = subprocess.Popen(
            [
                self.sox_bin,
                "-t", "wav", "-",
                "-r", str(self.out_rate),
                "-c", "1",
                "-b", "16",
                "-e", "signed-integer",
                "-t", "raw", "-",
                "highpass", BANDPASS_HIGHPASS,
                "lowpass", BANDPASS_LOWPASS,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        out_raw, _ = filter_proc.communicate(input=mixed_wav)

        sox_elapsed = (time.time() - sox_start) * 1000
        print(f"[Timing] SoX (total): {int(sox_elapsed)} ms")

        return out_raw

    def _resample_to_output_raw_fast(self, pcm_voice_sr: bytes) -> bytes:
        """
        Fast path: pure Python resample voice_sr -> out_rate using soxr.
        Output: signed int16 raw mono at out_rate.
        """
        if not pcm_voice_sr:
            return b""
        pcm = np.frombuffer(pcm_voice_sr, dtype=np.int16)
        resampled = soxr.resample(pcm, self.voice_sr, self.out_rate)
        return resampled.astype(np.int16).tobytes()

    def play_response(self, text: str) -> None:
        # Always re-enable mic no matter what
        self.mic_gate.clear()
        self._drain_audio_queue()
        try:
            if not self.tts_enabled:
                print("[Warning] TTS disabled (missing Piper).")
                return

            pcm = self._piper_raw(text)
            if not pcm:
                print("[Warning] Empty TTS audio. Skipping playback.")
                return

            if self.enable_audio_processing:
                out_raw = self._apply_fx_and_resample_to_output_raw(pcm)
            else:
                out_raw = self._resample_to_output_raw_fast(pcm)

            if not out_raw:
                print("[Warning] Final audio empty. Skipping playback.")
                return

            with Timer("Playback"):
                # Open output stream per playback (safe + simple).
                # If you want max performance, you can keep it open and reuse.
                out_stream = self.pa.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=int(self.out_rate),
                    output=True,
                    output_device_index=self.out_index,
                    frames_per_buffer=self.chunk,
                )

                # Write in chunks
                step = self.chunk * 2  # int16 mono => 2 bytes/sample
                for i in range(0, len(out_raw), step):
                    out_stream.write(out_raw[i : i + step])

                out_stream.stop_stream()
                out_stream.close()

        except Exception as e:
            print(f"[Error] Playback/TTS failed: {e}")
        finally:
            # cooldown reduces accidental echo pickup
            time.sleep(0.25)
            self.mic_gate.set()

    # ---------- Main processing loop ----------
    def processing_loop(self):
        model = Model(self.vosk_model_path)
        rec = KaldiRecognizer(model, self.stt_target_rate)

        MAX_DEBUG_LEN = 240
        LOW_EFFORT = {"huh", "uh", "um", "erm", "hmm"}

        partial_enabled = bool(self.cfg.get("print_partial", False))

        while not self.stop_event.is_set():
            try:
                data = self.audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if rec.AcceptWaveform(data):
                start = time.time()
                r = json.loads(rec.Result())
                elapsed_ms = int((time.time() - start) * 1000)

                user = (r.get("text") or "").strip()
                if not user:
                    continue

                print(f"[Timing] STT parse: {elapsed_ms} ms")
                print("User:", user)

                if user.lower().strip(".,!? ") in LOW_EFFORT:
                    print("[Debug] Ignored low-effort utterance.")
                    rec = KaldiRecognizer(model, self.stt_target_rate)
                    continue

                # Append full user message
                self.messages.append({"role": "user", "content": user})

                # Query LLM
                resp_text = self.query_ollama().strip()

                if resp_text:
                    # Print a shortened debug line, but store full text in history
                    clean_debug = resp_text.replace("\n", " ").replace("\r", " ")
                    if len(clean_debug) > MAX_DEBUG_LEN:
                        clean_debug = clean_debug[:MAX_DEBUG_LEN] + "..."
                    print("Assistant:", clean_debug)

                    self.messages.append({"role": "assistant", "content": resp_text})

                    # Cap total stored messages (system + recent)
                    # Keep system + last N messages
                    keep = 1 + max(self.history_length * 2, self.history_length)
                    if len(self.messages) > keep:
                        self.messages = [self.messages[0]] + self.messages[-(keep - 1):]

                    # Speak
                    self.play_response(resp_text)
                else:
                    print("[Debug] Empty response, skipping TTS.")

                # Reset recognizer after each interaction
                rec = KaldiRecognizer(model, self.stt_target_rate)

            elif partial_enabled:
                pr = json.loads(rec.PartialResult()).get("partial", "").strip()
                if pr:
                    print("[Partial]", pr)

    def shutdown(self):
        self.stop_event.set()
        try:
            if self.stream is not None:
                self.stream.stop_stream()
                self.stream.close()
        except Exception:
            pass
        try:
            self.pa.terminate()
        except Exception:
            pass
        try:
            self.session.close()
        except Exception:
            pass


# =========================
# Entry point
# =========================

def main():
    cfg = load_config()
    va = VoiceAssistant(cfg)

    va.start_stream()

    t = threading.Thread(target=va.processing_loop, daemon=True)
    t.start()

    try:
        while va.stream and va.stream.is_active():
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[Debug] Shutting down...")
    finally:
        va.shutdown()


if __name__ == "__main__":
    main()
