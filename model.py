# model.py (v0.3.3 - Fast DP Alignment, Punctuation/Outlier Fixes, Anomaly Detection, 2nd-Pass Window ASR, LRC Export)

import os
import sys
import tempfile
import math
import time
import gc
import subprocess
import re
import difflib
import unicodedata
import struct
from pathlib import Path
import argparse

try:
    import signal
    if sys.platform == "win32":
        if not hasattr(signal, "SIGKILL"):
            signal.SIGKILL = signal.CTRL_BREAK_EVENT

    import nemo.collections.asr as nemo_asr
    from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
    import torch
    NEMO_AVAILABLE = True
except ImportError:
    NEMO_AVAILABLE = False

try:
    from pydub import AudioSegment
    from pydub.effects import normalize as pydub_normalize
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False


# --- Custom Exceptions ---

class FFmpegNotFoundError(Exception):
    pass

class NemoInitializationError(Exception):
    pass

class TranscriptionError(Exception):
    pass

class InvalidAudioFileError(Exception):
    pass

class SRTParseError(Exception):
    pass

class SRTWriteError(Exception):
    pass

class LRCWriteError(Exception):
    pass


# --- Helper Functions ---

_STOPWORDS = {
    "i", "a", "an", "the", "my", "your", "our", "in", "on", "at", "to", "of",
    "is", "it", "im", "you", "we", "me", "this", "that", "and", "or", "but",
    "as", "be", "for", "no", "so", "up", "by", "all",
}


def check_ffmpeg_available() -> bool:
    try:
        startupinfo = None
        if sys.platform == "win32":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE
        process = subprocess.run(
            ["ffmpeg", "-version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            startupinfo=startupinfo,
        )
        return process.returncode == 0
    except FileNotFoundError:
        return False
    except Exception:
        return False


def format_srt_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    total_ms = round(seconds * 1000.0)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{int(hours):02}:{int(minutes):02}:{int(secs):02},{int(ms):03}"


def parse_srt_timestamp(timestamp_str: str) -> float:
    match = re.match(r"(\d{1,2}):(\d{2}):(\d{2})[,\.](\d{3})", timestamp_str.strip())
    if not match:
        raise ValueError(f"Timestamp format incorrect: {timestamp_str}")
    h, m, s, ms = map(int, match.groups())
    return h * 3600.0 + m * 60.0 + s + ms / 1000.0


def format_lrc_timestamp(seconds: float) -> str:
    """Formats seconds into [mm:ss.xx] standard LRC timestamp."""
    if seconds < 0:
        seconds = 0.0
    total_cs = round(seconds * 100.0)
    minutes, rem_cs = divmod(total_cs, 6_000)
    secs, cs = divmod(rem_cs, 100)
    return f"{int(minutes):02}:{int(secs):02}.{int(cs):02}"


def parse_lrc_timestamp(ts_str: str) -> float:
    match = re.match(r"(\d{1,3}):(\d{2})(?:[.:](\d{2,3}))?", ts_str.strip())
    if not match:
        raise ValueError(f"LRC timestamp invalid: {ts_str}")
    m = int(match.group(1))
    s = int(match.group(2))
    frac = match.group(3)
    if frac is None:
        sub = 0.0
    elif len(frac) == 2:
        sub = int(frac) / 100.0
    else:
        sub = int(frac) / 1000.0
    return m * 60.0 + s + sub


# --- ASR Model Loading ---

_asr_model = None
_last_model_name = None
_model_load_error = None


def get_asr_model(model_name: str = "nvidia/parakeet-tdt-0.6b-v2"):
    import gc
    global _asr_model, _last_model_name, _model_load_error

    if _model_load_error:
        raise _model_load_error

    if _asr_model is None or _last_model_name != model_name:
        if not NEMO_AVAILABLE:
            _model_load_error = NemoInitializationError(
                "NeMo toolkit or PyTorch is not installed."
            )
            raise _model_load_error

        print(f"Loading ASR model '{model_name}'...", file=sys.stderr)
        try:
            if not hasattr(torch, "cuda") or not torch.cuda.is_available():
                _model_load_error = NemoInitializationError(
                    "CUDA is not available. NeMo Parakeet requires a CUDA-enabled GPU."
                )
                raise _model_load_error

            _asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name)
            _asr_model = _asr_model.cuda()
            _asr_model.eval()
            _last_model_name = model_name

            gc.collect()
            torch.cuda.empty_cache()
            print("Model loaded successfully.", file=sys.stderr)
            return _asr_model
        except Exception as e:
            _model_load_error = NemoInitializationError(f"Failed to load ASR model '{model_name}': {e}")
            raise _model_load_error
    return _asr_model

def unload_asr_model():
    """Frees the cached ASR model and reclaims GPU VRAM."""
    import gc
    global _asr_model, _last_model_name, _model_load_error
    _asr_model = None
    _last_model_name = None
    _model_load_error = None
    gc.collect()
    if NEMO_AVAILABLE and hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

# --- Audio Processing & Waveform Extraction ---

def process_audio_for_nemo(audio_path: str, segment_length_sec: int = 60):
    if not PYDUB_AVAILABLE:
        raise InvalidAudioFileError("pydub is not installed.")
    if not os.path.exists(audio_path):
        raise InvalidAudioFileError(f"Input audio file not found: {audio_path}")
    if not check_ffmpeg_available():
        raise FFmpegNotFoundError("FFmpeg executable not found in PATH.")

    temp_files = []
    segment_times = []
    try:
        audio = AudioSegment.from_file(audio_path)
        if audio.channels > 1:
            audio = audio.set_channels(1)
        if audio.frame_rate != 16000:
            audio = audio.set_frame_rate(16000)

        seg_ms = max(1, int(segment_length_sec)) * 1000
        total_ms = len(audio)
        total_sec = total_ms / 1000.0
        num_segments = max(1, math.ceil(total_ms / seg_ms))

        temp_dir = tempfile.gettempdir()
        os.makedirs(temp_dir, exist_ok=True)

        for i in range(num_segments):
            s_ms = i * seg_ms
            e_ms = min((i + 1) * seg_ms, total_ms)
            segment_times.append((s_ms / 1000.0, e_ms / 1000.0))

            fd, wav_path = tempfile.mkstemp(suffix=f"_{i}.wav", prefix="parakeet_gui_", dir=temp_dir)
            os.close(fd)
            temp_files.append(wav_path)
            audio[s_ms:e_ms].export(wav_path, format="wav")

        return temp_files, total_sec, segment_times
    except FFmpegNotFoundError:
        raise
    except Exception as e:
        for p in temp_files:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        raise InvalidAudioFileError(f"Error processing audio file '{audio_path}': {e}")


def extract_waveform_envelope(audio_path: str, samples_per_sec: int = 20) -> tuple[list, float]:
    """
    Returns (normalized_peaks, duration_sec) for fast GUI timeline drawing.
    """
    if not PYDUB_AVAILABLE or not os.path.exists(audio_path):
        return [], 0.0
    try:
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_channels(1).set_frame_rate(4000).set_sample_width(2)
        duration_sec = len(audio) / 1000.0
        raw = audio.raw_data
        total_samples = len(raw) // 2
        if total_samples == 0:
            return [], duration_sec

        step = max(1, 4000 // samples_per_sec)
        peaks = []
        # Unpack chunks quickly
        fmt = f"<{total_samples}h"
        pcm = struct.unpack(fmt, raw[: total_samples * 2])
        for i in range(0, total_samples, step):
            chunk = pcm[i : i + step]
            peak = max(abs(x) for x in chunk) / 32768.0
            peaks.append(peak)
        return peaks, duration_sec
    except Exception as e:
        print(f"WARNING: Waveform extraction failed: {e}", file=sys.stderr)
        return [], 0.0


# --- ASR Word Extraction ---

def _sanitize_word_timings(timed_words: list, max_word_duration_sec: float = 2.0) -> list:
    cleaned = []
    prev_end = 0.0
    for w in timed_words:
        if not isinstance(w, dict):
            continue
        text = str(w.get("text", "")).strip()
        if not text:
            continue

        start = max(0.0, float(w.get("start_time", prev_end)))
        if start < prev_end:
            start = prev_end

        raw_end = float(w.get("end_time", start + 0.15))
        if raw_end < start:
            raw_end = start + 0.05

        if raw_end - start > max_word_duration_sec:
            est_dur = min(max_word_duration_sec, max(0.25, len(text) * 0.11))
            end = start + est_dur
        else:
            end = raw_end

        cleaned.append({"text": text, "start_time": start, "end_time": end})
        prev_end = end
    return cleaned


def _extract_words_from_hypotheses(results, segment_times) -> list:
    words = []
    if not isinstance(results, list):
        return words
    for i, seg_res in enumerate(results):
        if i >= len(segment_times):
            break
        seg_start, seg_end = segment_times[i]
        if isinstance(seg_res, Hypothesis):
            if hasattr(seg_res, "timestamp") and isinstance(seg_res.timestamp, dict) and "word" in seg_res.timestamp:
                for w_info in seg_res.timestamp["word"]:
                    if not (isinstance(w_info, dict) and "word" in w_info and "start" in w_info and "end" in w_info):
                        continue
                    w_start = max(seg_start, float(w_info.get("start", 0.0)) + seg_start)
                    w_end = min(seg_end + 0.15, max(w_start + 0.02, float(w_info.get("end", 0.0)) + seg_start))
                    words.append({
                        "text": str(w_info.get("word", "")),
                        "start_time": w_start,
                        "end_time": w_end,
                    })
            elif hasattr(seg_res, "text") and seg_res.text:
                words.append({
                    "text": str(seg_res.text),
                    "start_time": float(seg_start),
                    "end_time": float(seg_end),
                })
    return words


def extract_raw_timed_words(
    audio_path: str,
    segment_length_sec: int = 60,
    model_name: str = "nvidia/parakeet-tdt-0.6b-v2",
    max_word_duration_sec: float = 2.0,
) -> list:
    if not (
        NEMO_AVAILABLE
        and PYDUB_AVAILABLE
        and check_ffmpeg_available()
        and hasattr(torch, "cuda")
        and torch.cuda.is_available()
    ):
        raise NemoInitializationError("Missing required dependencies (NeMo, PyTorch CUDA, pydub, or FFmpeg).")

    asr_model = get_asr_model(model_name)
    temp_files = []
    try:
        t0 = time.perf_counter()
        temp_files, _, segment_times = process_audio_for_nemo(audio_path, segment_length_sec)
        print(f"[DIAG] Audio split: {len(temp_files)} segs in {time.perf_counter() - t0:.2f}s", file=sys.stderr)
        if not temp_files:
            return []

        torch.cuda.reset_peak_memory_stats()
        alloc_before = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"[DIAG] VRAM before transcribe: {alloc_before:.2f} GB", file=sys.stderr)

        batch_sz = 2 if alloc_before > 3.5 else 4
        t1 = time.perf_counter()
        try:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                results = asr_model.transcribe(temp_files, batch_size=batch_sz, timestamps=True)
        except Exception as e:
            raise TranscriptionError(f"Error during NeMo transcription: {e}")

        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"[DIAG] transcribe(batch_size={batch_sz}) took {time.perf_counter() - t1:.2f}s | peak VRAM: {peak_gb:.2f} GB", file=sys.stderr)

        torch.cuda.empty_cache()
        alloc_after = torch.cuda.memory_allocated() / (1024 ** 3)
        res_after = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"[DIAG] VRAM after empty_cache: alloc={alloc_after:.2f} GB, reserved={res_after:.2f} GB", file=sys.stderr)

        raw_words = _extract_words_from_hypotheses(results, segment_times)
        return _sanitize_word_timings(raw_words, max_word_duration_sec=max_word_duration_sec)
    except (FFmpegNotFoundError, InvalidAudioFileError, NemoInitializationError, TranscriptionError):
        raise
    except Exception as e:
        raise TranscriptionError(f"Unexpected transcription error: {e}")
    finally:
        for p in temp_files:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def extract_raw_timed_words_window(
    audio_path: str,
    window_start_sec: float,
    window_end_sec: float,
    model_name: str = "nvidia/parakeet-tdt-0.6b-v2",
    vocal_boost: bool = True,
) -> list:
    """
    Slices a specific [window_start_sec, window_end_sec] clip from audio_path,
    optionally applies vocal-range filtering & normalization, and runs Parakeet on just that slice.
    """
    if not (
        NEMO_AVAILABLE
        and PYDUB_AVAILABLE
        and check_ffmpeg_available()
        and hasattr(torch, "cuda")
        and torch.cuda.is_available()
    ):
        raise NemoInitializationError("Missing required dependencies for 2nd-pass transcription.")

    asr_model = get_asr_model(model_name)
    temp_path = None
    try:
        audio = AudioSegment.from_file(audio_path)
        total_sec = len(audio) / 1000.0
        s_sec = max(0.0, float(window_start_sec))
        e_sec = min(total_sec, float(window_end_sec))
        if e_sec - s_sec < 0.3:
            return []

        clip = audio[int(s_sec * 1000) : int(e_sec * 1000)]
        clip = clip.set_channels(1).set_frame_rate(16000)
        if vocal_boost:
            # Reduce deep sub-bass rumble & normalize volume to help ASR pick up buried vocals
            clip = clip.high_pass_filter(180)
            clip = pydub_normalize(clip)

        fd, temp_path = tempfile.mkstemp(suffix="_win.wav", prefix="parakeet_2nd_")
        os.close(fd)
        clip.export(temp_path, format="wav")

        with torch.inference_mode():
            results = asr_model.transcribe([temp_path], batch_size=1, timestamps=True)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        words = _extract_words_from_hypotheses(results, [(s_sec, e_sec)])
        return _sanitize_word_timings(words, max_word_duration_sec=2.0)
    except Exception as e:
        raise TranscriptionError(f"2nd-pass window transcription failed: {e}")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def transcribe_audio_and_time(
    audio_path: str,
    segment_length_sec: int = 60,
    model_name: str = "nvidia/parakeet-tdt-0.6b-v2",
    reference_lyrics: str = None,
    strip_section_headers: bool = True,
    max_chars: int = 48,
    max_pause_sec: float = 0.8,
    max_duration_sec: float = 6.0,
) -> list:
    raw_words = extract_raw_timed_words(audio_path, segment_length_sec, model_name)
    if not raw_words:
        return []
    if reference_lyrics and reference_lyrics.strip():
        return align_reference_lyrics(raw_words, reference_lyrics, strip_section_headers=strip_section_headers)
    return structure_timed_words_into_sentences(
        raw_words, max_chars=max_chars, max_pause_sec=max_pause_sec, max_duration_sec=max_duration_sec
    )


# --- Structuring & Anomaly Detection ---

def _finalize_word_group(words: list) -> dict:
    sentence_text = " ".join(w.get("text", "").strip() for w in words).strip()
    start = float(words[0].get("start_time", 0.0))
    end = max(start + 0.02, float(words[-1].get("end_time", start + 0.1)))
    return {
        "text": sentence_text,
        "start_time": start,
        "end_time": end,
        "words": [dict(w) for w in words],
    }


def structure_timed_words_into_sentences(
    timed_words: list,
    max_chars: int = 48,
    max_pause_sec: float = 0.8,
    max_duration_sec: float = 6.0,
) -> list:
    if not timed_words:
        return []
    sanitized = _sanitize_word_timings(timed_words)
    if not sanitized:
        return []

    structured = []
    current_words = []
    current_chars = 0

    for word in sanitized:
        w_text = word["text"]
        w_start = word["start_time"]
        w_end = word["end_time"]

        if current_words:
            prev_word = current_words[-1]
            pause_gap = w_start - prev_word["end_time"]
            projected_chars = current_chars + 1 + len(w_text)
            projected_dur = w_end - current_words[0]["start_time"]
            if pause_gap > max_pause_sec or projected_chars > max_chars or projected_dur > max_duration_sec:
                structured.append(_finalize_word_group(current_words))
                current_words = []
                current_chars = 0

        current_words.append(word)
        current_chars += len(w_text) + (1 if len(current_words) > 1 else 0)

        if re.search(r'[.?!;]["\')\]]*\s*$', w_text):
            structured.append(_finalize_word_group(current_words))
            current_words = []
            current_chars = 0
        elif re.search(r',["\')\]]*\s*$', w_text) and current_chars >= int(max_chars * 0.7):
            structured.append(_finalize_word_group(current_words))
            current_words = []
            current_chars = 0

    if current_words:
        structured.append(_finalize_word_group(current_words))

    return detect_timing_anomalies(structured)


def detect_timing_anomalies(
    structured_data: list,
    fast_cps_multiplier: float = 1.9,
    slow_cps_multiplier: float = 0.38,
    min_abs_fast_cps: float = 34.0,
    max_abs_slow_cps: float = 4.5,
) -> list:
    """
    Analyzes character rate (CPS = non-space chars / duration) across all blocks
    and annotates each item in-place with 'cps' and 'anomaly' ('too_fast', 'too_slow', or None).
    """
    if not structured_data:
        return structured_data

    rates = []
    for item in structured_data:
        txt = re.sub(r"\s+", "", str(item.get("text", "")))
        dur = max(0.02, float(item.get("end_time", 0.0)) - float(item.get("start_time", 0.0)))
        cps = len(txt) / dur
        item["cps"] = round(cps, 2)
        if len(txt) >= 6 and dur >= 0.25:
            rates.append(cps)

    if rates:
        sorted_rates = sorted(rates)
        median_cps = sorted_rates[len(sorted_rates) // 2]
    else:
        median_cps = 16.0

    fast_threshold = max(min_abs_fast_cps, median_cps * fast_cps_multiplier)
    slow_threshold = min(max_abs_slow_cps, median_cps * slow_cps_multiplier)

    for item in structured_data:
        txt = re.sub(r"\s+", "", str(item.get("text", "")))
        dur = max(0.02, float(item.get("end_time", 0.0)) - float(item.get("start_time", 0.0)))
        cps = item["cps"]
        if len(txt) >= 5 and (cps > fast_threshold or dur < max(0.28, len(txt) * 0.022)):
            item["anomaly"] = "too_fast"
        elif len(txt) >= 5 and (cps < slow_threshold or dur > 8.5):
            item["anomaly"] = "too_slow"
        else:
            item["anomaly"] = None

    return structured_data


def build_flagged_windows(
    structured_data: list,
    pad_before_sec: float = 1.5,
    pad_after_sec: float = 1.5,
    merge_gap_sec: float = 3.5,
) -> list:
    """
    Groups contiguous or nearby anomaly blocks into padded (start_idx, end_idx, win_start_sec, win_end_sec)
    windows for 2nd-pass re-transcription.
    """
    flagged_indices = [i for i, item in enumerate(structured_data) if item.get("anomaly")]
    if not flagged_indices:
        return []

    windows = []
    cur_start_idx = flagged_indices[0]
    cur_end_idx = flagged_indices[0]

    for idx in flagged_indices[1:]:
        prev_end_t = float(structured_data[cur_end_idx]["end_time"])
        cur_start_t = float(structured_data[idx]["start_time"])
        if idx - cur_end_idx <= 2 or (cur_start_t - prev_end_t) <= merge_gap_sec:
            cur_end_idx = idx
        else:
            windows.append((cur_start_idx, cur_end_idx))
            cur_start_idx = idx
            cur_end_idx = idx
    windows.append((cur_start_idx, cur_end_idx))

    result = []
    for s_idx, e_idx in windows:
        # Include 1 clean context line before/after if close, to anchor boundaries
        ctx_s = max(0, s_idx - 1)
        ctx_e = min(len(structured_data) - 1, e_idx + 1)
        win_start = max(0.0, float(structured_data[ctx_s]["start_time"]) - pad_before_sec)
        win_end = float(structured_data[ctx_e]["end_time"]) + pad_after_sec
        result.append({
            "start_idx": ctx_s,
            "end_idx": ctx_e,
            "flagged_start_idx": s_idx,
            "flagged_end_idx": e_idx,
            "win_start": win_start,
            "win_end": win_end,
        })
    return result


# --- Reference Lyrics / Script Alignment ---

def _normalize_token(word: str) -> str:
    nfkd = unicodedata.normalize("NFKD", word)
    ascii_str = nfkd.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", ascii_str.lower())


def _phonetic_skeleton(norm: str) -> str:
    if not norm:
        return ""
    s = norm.replace("ph", "f").replace("ck", "k").replace("qu", "k").replace("x", "ks")
    s = s.replace("c", "k").replace("q", "k").replace("z", "s").replace("v", "f")
    first = s[0]
    rest = re.sub(r"[aeiouy]", "", s[1:])
    dedup = []
    for ch in first + rest:
        if not dedup or dedup[-1] != ch:
            dedup.append(ch)
    return "".join(dedup)


def parse_reference_lyrics(reference_text: str, strip_section_headers: bool = True) -> list:
    """
    Parses multi-line reference lyrics into clean line dictionaries.
    Merges pure-punctuation tokens like '...' onto adjacent words so they never form empty alignment tokens.
    """
    lines = []
    for raw_line in reference_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if strip_section_headers:
            if re.match(r"^\[.*\]$", line):
                continue
            line = re.sub(r"\[[^\]]*\]", "", line).strip()
            if not line:
                continue

        # Skip lines with no alphanumeric content at all (e.g. lone "...")
        if not _normalize_token(line):
            continue

        raw_words = line.split()
        merged_words = []
        pending_prefix = ""
        for w in raw_words:
            if not _normalize_token(w):
                if merged_words:
                    merged_words[-1] = merged_words[-1] + w
                else:
                    pending_prefix += w
            else:
                if pending_prefix:
                    w = pending_prefix + w
                    pending_prefix = ""
                merged_words.append(w)

        if merged_words:
            lines.append({
                "raw_text": " ".join(merged_words),
                "words": merged_words,
            })
    return lines


def _prune_outlier_anchors(
    matched_asr_idx: list,
    ref_tokens: list,
    asr_tokens: list,
    sim_scores: list,
) -> list:
    """
    Removes isolated low-confidence / stopword anchors that cause impossible time compressions
    (e.g., matching a random single 'my' in noise and squeezing 20 preceding words into 0.4s).
    """
    pruned = list(matched_asr_idx)
    n = len(pruned)

    # Pass 1: Remove isolated stopword anchors with no nearby neighbor within 4 tokens
    for k in range(n):
        if pruned[k] is None:
            continue
        has_neighbor = any(
            pruned[m] is not None
            for m in range(max(0, k - 4), min(n, k + 5))
            if m != k
        )
        if not has_neighbor and (ref_tokens[k]["norm"] in _STOPWORDS or sim_scores[k] < 0.75):
            pruned[k] = None

    # Pass 2: Iteratively remove single anchors that squeeze > 4 words into < 0.10s/word
    changed = True
    while changed:
        changed = False
        anchors = [k for k, v in enumerate(pruned) if v is not None]
        for idx_pos in range(len(anchors) - 1):
            a1 = anchors[idx_pos]
            a2 = anchors[idx_pos + 1]
            word_gap = a2 - a1 - 1
            if word_gap >= 4:
                t_gap = asr_tokens[pruned[a2]]["start_time"] - asr_tokens[pruned[a1]]["end_time"]
                if t_gap < word_gap * 0.09:
                    # Drop the weaker / less-supported of the two anchors
                    if sim_scores[a2] <= sim_scores[a1]:
                        pruned[a2] = None
                    else:
                        pruned[a1] = None
                    changed = True
                    break
    return pruned


def align_reference_lyrics(
    timed_words: list,
    reference_text: str,
    strip_section_headers: bool = True,
    avg_word_dur_fallback: float = 0.28,
) -> list:
    """
    Fast, memoized Needleman-Wunsch alignment with consonant-skeleton fuzzy matching
    and outlier anchor pruning.
    """
    ref_lines = parse_reference_lyrics(reference_text, strip_section_headers=strip_section_headers)
    if not ref_lines:
        return []

    asr_words = _sanitize_word_timings(timed_words)
    if not asr_words:
        structured = []
        cursor_t = 0.0
        for line in ref_lines:
            w_list = []
            for w_txt in line["words"]:
                w_end = cursor_t + avg_word_dur_fallback
                w_list.append({"text": w_txt, "start_time": cursor_t, "end_time": w_end})
                cursor_t = w_end + 0.02
            structured.append(_finalize_word_group(w_list))
            cursor_t += 0.3
        return detect_timing_anomalies(structured)

    ref_tokens = []
    for l_idx, line in enumerate(ref_lines):
        for w_idx, w_txt in enumerate(line["words"]):
            norm = _normalize_token(w_txt)
            ref_tokens.append({
                "line_idx": l_idx,
                "word_idx": w_idx,
                "display": w_txt,
                "norm": norm,
                "norm_set": frozenset(norm),
                "skel": _phonetic_skeleton(norm),
            })

    asr_tokens = []
    for a_idx, w in enumerate(asr_words):
        norm = _normalize_token(w["text"])
        if not norm:
            continue
        asr_tokens.append({
            "asr_idx": a_idx,
            "norm": norm,
            "norm_set": frozenset(norm),
            "skel": _phonetic_skeleton(norm),
            "start_time": w["start_time"],
            "end_time": w["end_time"],
        })

    if not asr_tokens:
        return align_reference_lyrics([], reference_text, strip_section_headers, avg_word_dur_fallback)

    n = len(ref_tokens)
    m = len(asr_tokens)

    # Memoized similarity function with fast pre-filter (makes 500x500 DP run in <100ms)
    sim_cache = {}

    def fast_sim(rt, at) -> float:
        rn, an = rt["norm"], at["norm"]
        if rn == an:
            return 1.0
        key = (rn, an)
        cached = sim_cache.get(key)
        if cached is not None:
            return cached
        la, lb = len(rn), len(an)
        if la == 0 or lb == 0 or (min(la, lb) / max(la, lb) < 0.42):
            sim_cache[key] = 0.0
            return 0.0
        if not (rt["norm_set"] & at["norm_set"]):
            sim_cache[key] = 0.0
            return 0.0
        r1 = difflib.SequenceMatcher(None, rn, an).ratio()
        rs, as_ = rt["skel"], at["skel"]
        r2 = difflib.SequenceMatcher(None, rs, as_).ratio() if (rs and as_) else 0.0
        val = 0.65 * r1 + 0.35 * r2
        sim_cache[key] = val
        return val

    gap_ref = -0.35
    gap_asr = -0.35
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * gap_ref
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j * gap_asr
        bt[0][j] = 3

    for i in range(1, n + 1):
        rt = ref_tokens[i - 1]
        dp_i = dp[i]
        dp_prev = dp[i - 1]
        bt_i = bt[i]
        for j in range(1, m + 1):
            at = asr_tokens[j - 1]
            sim = fast_sim(rt, at)
            if sim >= 0.99:
                m_score = 3.0
            elif sim >= 0.55:
                m_score = 2.2 * sim
            else:
                m_score = -0.8

            diag = dp_prev[j - 1] + m_score
            up = dp_prev[j] + gap_ref
            left = dp_i[j - 1] + gap_asr

            if diag >= up and diag >= left:
                dp_i[j] = diag
                bt_i[j] = 1
            elif up >= left:
                dp_i[j] = up
                bt_i[j] = 2
            else:
                dp_i[j] = left
                bt_i[j] = 3

    matched_asr_idx = [None] * n
    sim_scores = [0.0] * n
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 1 and i > 0 and j > 0:
            sim = fast_sim(ref_tokens[i - 1], asr_tokens[j - 1])
            if sim >= 0.54:
                matched_asr_idx[i - 1] = j - 1
                sim_scores[i - 1] = sim
            i -= 1
            j -= 1
        elif move == 2 and i > 0:
            i -= 1
        else:
            j -= 1

    matched_asr_idx = _prune_outlier_anchors(matched_asr_idx, ref_tokens, asr_tokens, sim_scores)

    matched_durs = [
        asr_tokens[a_idx]["end_time"] - asr_tokens[a_idx]["start_time"]
        for a_idx in matched_asr_idx
        if a_idx is not None and 0.06 <= (asr_tokens[a_idx]["end_time"] - asr_tokens[a_idx]["start_time"]) <= 1.2
    ]
    typical_word_dur = (sum(matched_durs) / len(matched_durs)) if matched_durs else avg_word_dur_fallback

    word_times = [None] * n
    for k, a_idx in enumerate(matched_asr_idx):
        if a_idx is not None:
            word_times[k] = (asr_tokens[a_idx]["start_time"], asr_tokens[a_idx]["end_time"])

    first_anchor = next((k for k, t in enumerate(word_times) if t is not None), None)
    if first_anchor is None:
        t0 = asr_tokens[0]["start_time"]
        t1 = max(t0 + n * typical_word_dur, asr_tokens[-1]["end_time"])
        step = (t1 - t0) / max(1, n)
        for k in range(n):
            word_times[k] = (t0 + k * step, t0 + (k + 0.9) * step)
    else:
        if first_anchor > 0:
            anchor_start = word_times[first_anchor][0]
            earliest_asr = max(0.0, asr_tokens[0]["start_time"])
            span = max(0.0, anchor_start - earliest_asr)
            needed = first_anchor * typical_word_dur
            start_t = max(0.0, anchor_start - (min(span, needed * 1.15) if span >= needed * 0.6 else needed))
            step = (anchor_start - start_t) / first_anchor if anchor_start > start_t else typical_word_dur
            for k in range(first_anchor):
                ws = start_t + k * step
                word_times[k] = (ws, ws + step * 0.92)

        prev_anchor = first_anchor
        while prev_anchor < n - 1:
            next_anchor = next((k for k in range(prev_anchor + 1, n) if word_times[k] is not None), None)
            if next_anchor is None:
                break
            gap_count = next_anchor - prev_anchor - 1
            if gap_count > 0:
                t_start = word_times[prev_anchor][1]
                t_end = max(t_start + 0.05 * gap_count, word_times[next_anchor][0])
                available = t_end - t_start
                natural_needed = gap_count * (typical_word_dur * 1.15)

                if available > natural_needed * 1.8 and gap_count <= 14:
                    step = typical_word_dur * 1.1
                    offset = min((available - gap_count * step) * 0.35, 2.0)
                    base = t_start + max(0.0, offset)
                    for m_idx in range(gap_count):
                        ws = base + m_idx * step
                        we = min(t_end, ws + step * 0.92)
                        word_times[prev_anchor + 1 + m_idx] = (ws, max(ws + 0.03, we))
                else:
                    step = available / gap_count
                    for m_idx in range(gap_count):
                        ws = t_start + m_idx * step
                        we = ws + step * 0.94
                        word_times[prev_anchor + 1 + m_idx] = (ws, max(ws + 0.02, we))
            prev_anchor = next_anchor

        if prev_anchor < n - 1:
            rem = n - 1 - prev_anchor
            t_start = word_times[prev_anchor][1]
            last_asr_end = asr_tokens[-1]["end_time"]
            available = max(rem * typical_word_dur, min(rem * 0.6, last_asr_end - t_start))
            step = available / rem
            for m_idx in range(rem):
                ws = t_start + m_idx * step
                we = ws + step * 0.92
                word_times[prev_anchor + 1 + m_idx] = (ws, max(ws + 0.02, we))

    line_buckets = [[] for _ in ref_lines]
    for k, tok in enumerate(ref_tokens):
        ws, we = word_times[k]
        line_buckets[tok["line_idx"]].append({
            "text": tok["display"],
            "start_time": float(ws),
            "end_time": float(max(ws + 0.02, we)),
        })

    structured = [_finalize_word_group(words) for words in line_buckets if words]
    return detect_timing_anomalies(structured)


def run_second_pass_on_flagged(
    audio_path: str,
    structured_data: list,
    model_name: str = "nvidia/parakeet-tdt-0.6b-v2",
) -> tuple[list, dict]:
    """
    Finds flagged anomaly windows in structured_data, runs 2nd-pass trimmed ASR on each window,
    re-aligns just that window's lines, and applies the update if it reduces timing anomalies.
    Returns (updated_structured_data, stats_dict).
    """
    windows = build_flagged_windows(structured_data)
    if not windows:
        return structured_data, {"windows_checked": 0, "windows_improved": 0}

    updated = [dict(item) for item in structured_data]
    improved_count = 0

    for win in windows:
        s_idx, e_idx = win["start_idx"], win["end_idx"]
        win_lines_text = "\n".join(updated[i]["text"] for i in range(s_idx, e_idx + 1))

        # Count anomalies before
        before_anom = sum(1 for i in range(s_idx, e_idx + 1) if updated[i].get("anomaly"))

        pass2_words = extract_raw_timed_words_window(
            audio_path=audio_path,
            window_start_sec=win["win_start"],
            window_end_sec=win["win_end"],
            model_name=model_name,
            vocal_boost=True,
        )
        if not pass2_words:
            continue

        realigned = align_reference_lyrics(pass2_words, win_lines_text, strip_section_headers=False)
        if len(realigned) != (e_idx - s_idx + 1):
            continue

        after_anom = sum(1 for item in realigned if item.get("anomaly"))
        # Accept if anomalies dropped OR average duration sanity improved
        before_min_dur = min(updated[i]["end_time"] - updated[i]["start_time"] for i in range(s_idx, e_idx + 1))
        after_min_dur = min(item["end_time"] - item["start_time"] for item in realigned)

        if after_anom < before_anom or (after_anom == before_anom and after_min_dur > before_min_dur * 1.35):
            # Preserve monotonic bounds with outside neighbors
            min_bound = updated[s_idx - 1]["end_time"] if s_idx > 0 else 0.0
            max_bound = updated[e_idx + 1]["start_time"] if e_idx < len(updated) - 1 else float("inf")
            for offset, new_item in enumerate(realigned):
                if new_item["start_time"] < min_bound:
                    new_item["start_time"] = min_bound
                if new_item["end_time"] > max_bound:
                    new_item["end_time"] = max(new_item["start_time"] + 0.05, max_bound)
                updated[s_idx + offset] = new_item
            improved_count += 1

    detect_timing_anomalies(updated)
    return updated, {"windows_checked": len(windows), "windows_improved": improved_count}


# --- SRT & LRC Loading / Saving ---

def load_srt_timed_text(srt_path: str) -> list:
    if not os.path.exists(srt_path):
        raise FileNotFoundError(f"SRT file not found: {srt_path}")

    structured = []
    block_sep = re.compile(r"\r?\n\s*\r?\n")
    html_word_pat = re.compile(r"<font[^>]*>(.*?)</font>", re.DOTALL)

    try:
        with open(srt_path, "r", encoding="utf-8-sig") as f:
            content = f.read()
        blocks = [b.strip() for b in block_sep.split(content.strip() + "\n\n") if b.strip()]
        for raw_block in blocks:
            lines = raw_block.splitlines()
            if len(lines) < 2:
                continue
            try:
                int(lines[0].strip())
            except ValueError:
                continue
            tm = re.match(
                r"(\d{1,2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{3})",
                lines[1].strip(),
            )
            if not tm:
                continue
            s_t = parse_srt_timestamp(tm.group(1))
            e_t = max(s_t + 0.01, parse_srt_timestamp(tm.group(2)))
            txt_block = "\n".join(lines[2:]).strip()
            clean_txt = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", txt_block)).strip()

            matches = [w.strip() for w in html_word_pat.findall(txt_block) if w.strip()]
            words_src = matches if matches else (clean_txt.split() if clean_txt else [])
            seg_words = []
            if words_src:
                wd = max(0.1, e_t - s_t) / len(words_src)
                for j, wt in enumerate(words_src):
                    seg_words.append({"text": wt, "start_time": s_t + j * wd, "end_time": s_t + (j + 1) * wd})

            if clean_txt or seg_words:
                structured.append({"text": clean_txt, "start_time": s_t, "end_time": e_t, "words": seg_words})
        return detect_timing_anomalies(structured)
    except FileNotFoundError:
        raise
    except Exception as e:
        raise SRTParseError(f"Error parsing SRT file '{srt_path}': {e}")


def load_lrc_timed_text(lrc_path: str) -> list:
    if not os.path.exists(lrc_path):
        raise FileNotFoundError(f"LRC file not found: {lrc_path}")
    entries = []
    line_pat = re.compile(r"^\s*((?:\[\d{1,3}:\d{2}(?:[.:]\d{2,3})?\])+)\s*(.*)$")
    tag_pat = re.compile(r"\[(\d{1,3}:\d{2}(?:[.:]\d{2,3})?)\]")
    word_pat = re.compile(r"<(\d{1,3}:\d{2}(?:[.:]\d{2,3})?)>([^<]+)")

    with open(lrc_path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            m = line_pat.match(raw_line.rstrip("\r\n"))
            if not m:
                continue
            ts_list = tag_pat.findall(m.group(1))
            body = m.group(2).strip()
            if not body:
                continue
            w_matches = word_pat.findall(body)
            clean_txt = re.sub(r"<\d{1,3}:\d{2}(?:[.:]\d{2,3})?>", "", body).strip()
            for ts in ts_list:
                start_t = parse_lrc_timestamp(ts)
                entries.append((start_t, clean_txt, w_matches))

    entries.sort(key=lambda x: x[0])
    structured = []
    for idx, (s_t, clean_txt, w_matches) in enumerate(entries):
        if idx + 1 < len(entries):
            e_t = max(s_t + 0.1, min(s_t + 5.0, entries[idx + 1][0] - 0.02))
        else:
            e_t = s_t + max(1.5, len(clean_txt) * 0.06)

        words = []
        if w_matches:
            for k, (wts, wtxt) in enumerate(w_matches):
                ws = parse_lrc_timestamp(wts)
                we = parse_lrc_timestamp(w_matches[k + 1][0]) if k + 1 < len(w_matches) else e_t
                words.append({"text": wtxt.strip(), "start_time": ws, "end_time": max(ws + 0.05, we)})
        else:
            split_w = clean_txt.split()
            if split_w:
                wd = (e_t - s_t) / len(split_w)
                for k, wtxt in enumerate(split_w):
                    words.append({"text": wtxt, "start_time": s_t + k * wd, "end_time": s_t + (k + 1) * wd})
        structured.append({"text": clean_txt, "start_time": s_t, "end_time": e_t, "words": words})
    return detect_timing_anomalies(structured)


def split_sentence_into_chunks(
    sentence_data: dict,
    max_chars: int = 80,
    tolerance: int = 20,
    max_pause_sec: float = 0.8,
    max_duration_sec: float = 7.0,
) -> list:
    text = str(sentence_data.get("text", "")).strip()
    words = sentence_data.get("words", [])
    if not text and not words:
        return []
    if not words:
        return [sentence_data]

    hard_limit = max_chars + tolerance
    total_dur = float(sentence_data.get("end_time", 0.0)) - float(sentence_data.get("start_time", 0.0))
    has_pause = any(
        float(words[k].get("start_time", 0.0)) - float(words[k - 1].get("end_time", 0.0)) > max_pause_sec
        for k in range(1, len(words))
    )
    if len(text) <= hard_limit and total_dur <= max_duration_sec and not has_pause:
        return [sentence_data]

    chunks = []
    cur_words = []
    cur_len = 0
    for w in words:
        w_txt = str(w.get("text", "")).strip()
        if not w_txt:
            continue
        w_start = float(w.get("start_time", 0.0))
        w_end = float(w.get("end_time", w_start + 0.1))

        if cur_words:
            prev_end = float(cur_words[-1].get("end_time", 0.0))
            pause_gap = w_start - prev_end
            added_len = len(w_txt) + 1
            chunk_dur = w_end - float(cur_words[0].get("start_time", w_start))
            if (
                pause_gap > max_pause_sec
                or cur_len + added_len > hard_limit
                or (cur_len + added_len > max_chars and chunk_dur > 2.5)
                or chunk_dur > max_duration_sec
            ):
                chunks.append(_finalize_word_group(cur_words))
                cur_words = []
                cur_len = 0

        cur_words.append({"text": w_txt, "start_time": w_start, "end_time": w_end})
        cur_len += len(w_txt) + (1 if len(cur_words) > 1 else 0)

    if cur_words:
        chunks.append(_finalize_word_group(cur_words))
    return chunks


def save_timed_text_as_srt(
    structured_data: list,
    file_path: str | Path,
    max_chars: int = 80,
    tolerance: int = 20,
    max_pause_sec: float = 0.8,
    max_duration_sec: float = 7.0,
    include_word_tags: bool = False,
):
    if not isinstance(structured_data, list):
        raise TypeError("Input data must be a list of sentence dictionaries.")

    all_chunks = []
    for s in structured_data:
        if isinstance(s, dict) and "text" in s:
            all_chunks.extend(
                split_sentence_into_chunks(
                    s, max_chars=max_chars, tolerance=tolerance,
                    max_pause_sec=max_pause_sec, max_duration_sec=max_duration_sec,
                )
            )

    last_end = 0.0
    for ch in all_chunks:
        s = max(last_end, float(ch.get("start_time", last_end)))
        e = max(s + 0.05, float(ch.get("end_time", s + 0.2)))
        ch["start_time"] = s
        ch["end_time"] = e
        last_end = e

    try:
        with open(file_path, "w", encoding="utf-8") as f:
            idx = 1
            for ch in all_chunks:
                txt = str(ch.get("text", "")).strip()
                if not txt:
                    continue
                rendered = (
                    " ".join(f"<font>{w['text']}</font>" for w in ch["words"] if w.get("text"))
                    if (include_word_tags and ch.get("words"))
                    else txt
                )
                f.write(f"{idx}\n{format_srt_timestamp(ch['start_time'])} --> {format_srt_timestamp(ch['end_time'])}\n{rendered}\n\n")
                idx += 1
    except Exception as e:
        raise SRTWriteError(f"Error writing SRT file '{file_path}': {e}")


def save_timed_text_as_lrc(
    structured_data: list,
    file_path: str | Path,
    title: str = "",
    artist: str = "",
    enhanced: bool = False,
):
    """Exports structured timed text data to standard or Enhanced (.lrc) lyrics format."""
    if not isinstance(structured_data, list):
        raise TypeError("Input data must be a list of sentence dictionaries.")
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            if title:
                f.write(f"[ti:{title}]\n")
            if artist:
                f.write(f"[ar:{artist}]\n")
            f.write("[re:Parakeet_GUI]\n")
            for item in structured_data:
                txt = str(item.get("text", "")).strip()
                if not txt:
                    continue
                line_ts = format_lrc_timestamp(float(item.get("start_time", 0.0)))
                if enhanced and item.get("words"):
                    w_parts = [
                        f"<{format_lrc_timestamp(float(w.get('start_time', 0.0)))}>{w['text']}"
                        for w in item["words"]
                        if w.get("text")
                    ]
                    f.write(f"[{line_ts}]{' '.join(w_parts)}\n")
                else:
                    f.write(f"[{line_ts}]{txt}\n")
    except Exception as e:
        raise LRCWriteError(f"Error writing LRC file '{file_path}': {e}")


# --- Standalone Test Suite ---

def run_model_tests(level: int):
    print(f"--- Running Model Tests up to Level {level} ---", file=sys.stderr)
    overall = True

    if level >= 1:
        t1 = PYDUB_AVAILABLE
        print(f"Level 1: FFmpeg={check_ffmpeg_available()}, NeMo={NEMO_AVAILABLE}, pydub={PYDUB_AVAILABLE}", file=sys.stderr)
        overall &= t1

    can_asr = NEMO_AVAILABLE and PYDUB_AVAILABLE and check_ffmpeg_available() and hasattr(torch, "cuda") and torch.cuda.is_available()

    if level >= 2 and can_asr:
        test_audio = Path(__file__).parent / "test_audio.wav"
        t2 = False
        if test_audio.exists():
            segs = []
            try:
                segs, dur, _ = process_audio_for_nemo(str(test_audio), 1)
                t2 = len(segs) > 0 and dur > 0
            finally:
                for p in segs:
                    if os.path.exists(p):
                        os.remove(p)
        print(f"Level 2: {'PASSED' if t2 else 'FAILED'}", file=sys.stderr)
        overall &= t2

    if level >= 3 and can_asr:
        test_audio = Path(__file__).parent / "test_audio.wav"
        t3 = False
        if test_audio.exists():
            res = transcribe_audio_and_time(str(test_audio), 5)
            t3 = bool(res)
        print(f"Level 3: {'PASSED' if t3 else 'FAILED'}", file=sys.stderr)
        overall &= t3

    if level >= 4:
        dummy = Path(tempfile.gettempdir()) / "dummy_l4.srt"
        dummy.write_text("1\n00:00:01,000 --> 00:00:02,500\nHello world.\n\n", encoding="utf-8")
        try:
            loaded = load_srt_timed_text(str(dummy))
            t4 = len(loaded) == 1 and loaded[0]["text"] == "Hello world."
        finally:
            if dummy.exists():
                dummy.unlink()
        print(f"Level 4: {'PASSED' if t4 else 'FAILED'}", file=sys.stderr)
        overall &= t4

    if level >= 5:
        sample = [{
            "text": "checkmate Yo",
            "start_time": 10.0, "end_time": 28.0,
            "words": [
                {"text": "checkmate", "start_time": 10.0, "end_time": 11.0},
                {"text": "Yo", "start_time": 26.5, "end_time": 27.0},
            ],
        }]
        out = Path(tempfile.gettempdir()) / "dummy_l5.srt"
        try:
            save_timed_text_as_srt(sample, out, max_pause_sec=0.8)
            reloaded = load_srt_timed_text(str(out))
            t5 = len(reloaded) == 2 and reloaded[0]["end_time"] < 12.0
        finally:
            if out.exists():
                out.unlink()
        print(f"Level 5: {'PASSED' if t5 else 'FAILED'}", file=sys.stderr)
        overall &= t5

    if level >= 6:
        asr = [
            {"text": "territory", "start_time": 8.0, "end_time": 8.7},
            {"text": "stay", "start_time": 8.7, "end_time": 9.3},
            {"text": "checkmate", "start_time": 11.0, "end_time": 12.0},
            {"text": "Product", "start_time": 26.5, "end_time": 27.1},
            {"text": "on", "start_time": 27.1, "end_time": 27.3},
            {"text": "my", "start_time": 27.3, "end_time": 27.6},
            {"text": "feet", "start_time": 27.6, "end_time": 28.1},
        ]
        ref = "[Chorus]\nterritory state\n...checkmate\nPrada on my feet"
        aligned = align_reference_lyrics(asr, ref)
        t6 = len(aligned) == 3 and aligned[1]["text"] == "...checkmate" and aligned[2]["text"] == "Prada on my feet"
        print(f"Level 6: {'PASSED' if t6 else 'FAILED'}", file=sys.stderr)
        overall &= t6

    if level >= 7:
        sample = [
            {"text": "Normal speed lyric line", "start_time": 1.0, "end_time": 2.5,
             "words": [{"text": "Normal", "start_time": 1.0, "end_time": 1.4}, {"text": "speed", "start_time": 1.4, "end_time": 1.8}, {"text": "lyric", "start_time": 1.8, "end_time": 2.1}, {"text": "line", "start_time": 2.1, "end_time": 2.5}]},
            {"text": "Way too fast popped line here", "start_time": 2.5, "end_time": 2.6,
             "words": [{"text": "Way", "start_time": 2.5, "end_time": 2.52}, {"text": "too", "start_time": 2.52, "end_time": 2.54}, {"text": "fast", "start_time": 2.54, "end_time": 2.56}, {"text": "popped", "start_time": 2.56, "end_time": 2.58}, {"text": "line", "start_time": 2.58, "end_time": 2.59}, {"text": "here", "start_time": 2.59, "end_time": 2.6}]},
        ]
        detect_timing_anomalies(sample)
        lrc_out = Path(tempfile.gettempdir()) / "dummy_l7.lrc"
        try:
            save_timed_text_as_lrc(sample, lrc_out, title="Test", enhanced=True)
            lrc_loaded = load_lrc_timed_text(str(lrc_out))
            t7 = sample[1]["anomaly"] == "too_fast" and len(lrc_loaded) == 2 and len(lrc_loaded[0]["words"]) == 4
        finally:
            if lrc_out.exists():
                lrc_out.unlink()
        print(f"Level 7: {'PASSED' if t7 else 'FAILED'}", file=sys.stderr)
        overall &= t7

    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    script_path_arg = Path(sys.argv[0])
    this_file_path = Path(__file__).resolve()
    if script_path_arg.samefile(this_file_path) and "--test" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--test", type=int, required=True)
        args = parser.parse_args(sys.argv[1:])
        run_model_tests(args.test)
    elif script_path_arg.samefile(this_file_path):
        print("Run `python model.py --test LEVEL` or `python main.py`.", file=sys.stderr)