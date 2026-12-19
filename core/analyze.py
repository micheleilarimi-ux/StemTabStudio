import argparse
import concurrent.futures
from datetime import datetime
import gc
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
import torch

from audio_guard import inspect_audio, validate_processed_audio, atomic_copy, staged_song_dir

from dettato_refinement import options_for_engine
from tab_engine import (
    build_sixteenth_timeline,
    SCORE_INSTRUMENT_RANGES,
    TUNING_PRESETS,
    WIND_TRANSPOSITION_PRESETS,
    build_alphatex,
    build_ascii_score,
    build_ascii_tab,
    build_musicxml,
    build_score_alphatex,
    build_score_musicxml,
    get_tuning,
    get_wind_transposition,
    map_notes_score,
    map_notes_viterbi,
)

BASE_DIR = Path(__file__).resolve().parent.parent
LIBRARY_DIR = BASE_DIR / "library"
MODELS_DIR = BASE_DIR / "models"
CONFIG_FILE = BASE_DIR / "config.json"

VALID_SELECTABLE_INSTRUMENTS = ("bass", "guitar", "piano", "trumpet", "sax")
VALID_SELECTABLE_STEMS = ("bass", "guitar", "piano", "drums", "vocals", "other")

DEFAULT_CONFIG = {
    "hf_token": "",
    "quality_profile": "ultra",        # legacy fallback
    "separator_engine": "bs_roformer", # bs_roformer | demucs
    "transcriber_engine": "dettato",  # hybrid_pro | dettato | muscriptor_large | fcpe_onset
    "bass_tuning": "standard_4",
    "guitar_tuning": "standard_6",
    "trumpet_key": "bb",               # bb | c
    "sax_key": "alto_eb",              # alto_eb | tenor_bb | soprano_bb | c
    "selected_instruments": ["bass", "guitar"],
    "guitar_split_mode": "none",       # none | mid_side | lr | roformer_ai
    "split_guitar_timbres": True,
    "filter_ghost_notes": True,
    "suppress_octaves": True,
    "merge_sustain": False,
    "strum_grouping": True,
    "detect_articulations": False,
    "adaptive_quantization": True,
    "roformer_fp32": False,
    "roformer_overlap_4": False,
    "refine_bass_ensemble": False,
    "dereverb_guitar": False,
    "isolate_winds": False,
    "keep_versions": True,
    "selected_stems": ["bass", "guitar", "piano", "drums", "vocals", "other"],
    "create_backing_track": True,
}


class JobCancelledError(Exception):
    """Sollevata quando l'utente ferma manualmente un'analisi o una trascrizione."""


def kill_process_tree(pid: int):
    """Termina un processo e tutti i suoi figli (inclusi audio-separator / muscriptor su GPU)."""
    try:
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                timeout=8,
            )
        else:
            os.kill(pid, 9)
    except Exception:
        pass


def _check_cancel(cancel_event: Optional[threading.Event]):
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Operazione interrotta dall'utente.")


def _run_cancellable(
    cmd: list[str],
    cancel_event: Optional[threading.Event] = None,
    env: Optional[dict] = None,
) -> subprocess.CompletedProcess:
    """Esegue un sottoprocesso controllando cancel_event ogni 200 ms e killando l'intero albero su stop."""
    _check_cancel(cancel_event)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=creationflags,
    )
    try:
        while True:
            try:
                out, err = proc.communicate(timeout=0.25)
                return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
            except subprocess.TimeoutExpired:
                if cancel_event is not None and cancel_event.is_set():
                    kill_process_tree(proc.pid)
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    raise JobCancelledError("Operazione interrotta dall'utente.")
    except JobCancelledError:
        raise
    except Exception:
        kill_process_tree(proc.pid)
        raise


BS_ROFORMER_MODEL = "BS-Roformer-SW.ckpt"

FRIENDLY_TAB_LABELS = {
    "bass": "Tab Basso",
    "guitar": "Tab Chitarra",
    "guitar_ai_lead": "Chitarra Lead (RoFormer AI)",
    "guitar_ai_rhythm": "Chitarra Ritmica (RoFormer AI)",
    "guitar_lead": "Chitarra Lead (Mid)",
    "guitar_rhythm": "Chitarra Ritmica (Side)",
    "guitar_left": "Chitarra Sinistra (L)",
    "guitar_right": "Chitarra Destra (R)",
    "guitar_clean": "Chitarra Pulita",
    "guitar_distorted": "Chitarra Distorta",
    "guitar_acoustic": "Chitarra Acustica",
    "piano": "Spartito Piano",
    "trumpet": "Spartito Tromba",
    "sax": "Spartito Sax",
}


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        try:
            saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            cfg.update({k: v for k, v in saved.items() if k in DEFAULT_CONFIG})
            if cfg.get("transcriber_engine") in ("basic_pitch", "commercial_auto", "yourmt3", "hybrid_pro", "fcpe_onset"):
                cfg["transcriber_engine"] = "dettato"
            # Migrazione trasparente da v3.2 (target_instruments)
            if "selected_instruments" not in saved and "target_instruments" in saved:
                legacy = saved["target_instruments"]
                if legacy == "bass":
                    cfg["selected_instruments"] = ["bass"]
                elif legacy == "guitar":
                    cfg["selected_instruments"] = ["guitar"]
                else:
                    cfg["selected_instruments"] = ["bass", "guitar"]
        except Exception:
            pass
    return cfg


def save_config(new_values: dict) -> dict:
    cfg = load_config()
    for k, v in new_values.items():
        if k in DEFAULT_CONFIG and v is not None:
            if k == "selected_instruments":
                cleaned = [x for x in v if x in VALID_SELECTABLE_INSTRUMENTS]
                cfg[k] = cleaned
            elif k == "selected_stems":
                cleaned = [x for x in v if x in VALID_SELECTABLE_STEMS]
                cfg[k] = cleaned or ["bass"]
            else:
                cfg[k] = v
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg


def ensure_ffmpeg_in_path() -> Optional[str]:
    existing = shutil.which("ffmpeg")
    if existing:
        return existing

    candidates = []
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.exists():
            candidates.extend(winget_dir.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"))
        winget_links = Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if winget_links.exists():
            candidates.append(winget_links)

    for fallback in (
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
        Path("C:/Program Files/ffmpeg/bin/ffmpeg.exe"),
    ):
        if fallback.exists():
            candidates.append(fallback)

    for exe in candidates:
        if exe.exists():
            os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ.get("PATH", "")
            return str(exe)

    return None



def ensure_deno_in_path() -> Optional[str]:
    """Assicura che Deno (e/o Node.js) siano nel PATH per il solver EJS di yt-dlp."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    user_prof = os.environ.get("USERPROFILE", "")
    prog_files = os.environ.get("PROGRAMFILES", "C:/Program Files")

    # Aggiungi anche Node.js se presente su Windows (utile come runtime EJS alternativo)
    if not shutil.which("node"):
        for node_cand in (
            Path(prog_files) / "nodejs" / "node.exe",
            Path(local_app) / "Programs" / "nodejs" / "node.exe" if local_app else Path(""),
        ):
            if node_cand.is_file():
                os.environ["PATH"] = str(node_cand.parent) + os.pathsep + os.environ.get("PATH", "")
                break

    existing = shutil.which("deno")
    if existing:
        return existing

    candidates = []
    if local_app:
        winget_links = Path(local_app) / "Microsoft" / "WinGet" / "Links" / "deno.exe"
        if winget_links.exists():
            candidates.append(winget_links)
        winget_dir = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_dir.exists():
            candidates.extend(winget_dir.glob("DenoLand.Deno*/**/deno.exe"))
    if user_prof:
        deno_bin = Path(user_prof) / ".deno" / "bin" / "deno.exe"
        if deno_bin.exists():
            candidates.append(deno_bin)

    for exe in candidates:
        if exe.exists():
            os.environ["PATH"] = str(exe.parent) + os.pathsep + os.environ.get("PATH", "")
            return str(exe)
    return shutil.which("node")


def strip_youtube_playlist_params(url: str) -> str:
    """Rimuove &list=, &start_radio=, &index= dagli URL YouTube per scaricare sempre il singolo brano."""
    try:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.netloc.lower()
        if "youtube.com" in host or "youtu.be" in host:
            qs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
            filtered = [(k, v) for k, v in qs if k.lower() not in ("list", "index", "start_radio", "rv", "pp")]
            new_query = urllib.parse.urlencode(filtered)
            return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, ""))
    except Exception:
        pass
    return url


def _venv_script(name: str) -> Optional[str]:
    scripts_dir = Path(sys.executable).parent
    for cand in (scripts_dir / f"{name}.exe", scripts_dir / name):
        if cand.exists():
            return str(cand)
    return shutil.which(name)


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()
    return slug[:80] or "brano"


def clean_display_title(raw: str) -> str:
    text = html.unescape(raw or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text[:120] or "Brano senza titolo"


def resolve_streaming_metadata(url: str) -> Optional[str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9,it;q=0.8",
    }
    parsed_url = url.strip()
    html_text = ""
    final_url = parsed_url

    try:
        req = urllib.request.Request(parsed_url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as resp:
            final_url = resp.geturl()
            html_text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        html_text = ""

    if "spotify.com" in final_url or "spotify.link" in parsed_url:
        m_title = re.search(r"<title>(.*?)</title>", html_text, re.IGNORECASE | re.DOTALL)
        if m_title:
            t = clean_display_title(m_title.group(1))
            m_sp = re.match(
                r"^(.+?)\s*-\s*song(?:\s+and\s+lyrics)?\s+by\s+(.+?)\s*\|\s*Spotify$",
                t,
                re.IGNORECASE,
            )
            if m_sp:
                return f"{m_sp.group(2).strip()} - {m_sp.group(1).strip()}"

        og_t = re.search(r'property=["\']og:title["\']\s+content=["\'](.*?)["\']', html_text, re.I)
        og_d = re.search(r'property=["\']og:description["\']\s+content=["\'](.*?)["\']', html_text, re.I)
        if og_t:
            track = clean_display_title(og_t.group(1))
            artist = ""
            if og_d:
                desc = clean_display_title(og_d.group(1))
                desc = re.sub(r"^Listen to .*? on Spotify\.\s*", "", desc, flags=re.I)
                parts = re.split(r"\s*[·•]\s*", desc)
                if parts:
                    artist = parts[0].strip()
            return f"{artist} - {track}" if artist else track

        try:
            oembed_url = "https://open.spotify.com/oembed?url=" + urllib.parse.quote(final_url, safe="")
            req2 = urllib.request.Request(oembed_url, headers=headers)
            with urllib.request.urlopen(req2, timeout=10) as resp2:
                data = json.loads(resp2.read().decode("utf-8", errors="ignore"))
                if data.get("title"):
                    return clean_display_title(data["title"])
        except Exception:
            pass

    m_title = re.search(r"<title>(.*?)</title>", html_text, re.IGNORECASE | re.DOTALL)
    if m_title:
        t = clean_display_title(m_title.group(1))
        t = re.sub(r"\s*[-|]\s*(Apple Music|Deezer|TIDAL|Spotify).*$", "", t, flags=re.I)
        t = re.sub(r"\s+on\s+Apple Music$", "", t, flags=re.I)
        if t and len(t) > 2:
            return t

    return None


def download_audio_from_source(
    source: str,
    dest_dir: Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, str]:
    import yt_dlp

    def report(pct: int, msg: str):
        _check_cancel(cancel_event)
        print(f"[{pct:3d}%] {msg}", flush=True)
        if progress_cb:
            progress_cb(pct, msg)

    ffmpeg_exe = ensure_ffmpeg_in_path()
    ensure_deno_in_path()
    if not ffmpeg_exe:
        raise RuntimeError("FFmpeg non trovato nel sistema.")

    query = strip_youtube_playlist_params(source.strip())
    is_url = bool(re.match(r"^https?://", query, re.IGNORECASE))
    preferred_title: Optional[str] = None
    target = query

    drm_hosts = ("spotify.com", "spotify.link", "music.apple.com", "deezer.com", "tidal.com")

    if is_url and any(h in query.lower() for h in drm_hosts):
        report(3, "Lettura metadati brano dal link streaming...")
        resolved = resolve_streaming_metadata(query)
        if not resolved:
            raise RuntimeError(
                "Impossibile leggere titolo e artista dal link. "
                "Scrivi direttamente 'Artista - Canzone' o incolla un link YouTube."
            )
        preferred_title = resolved
        target = f"ytsearch1:{resolved} official audio"
        report(6, f"Trovato '{resolved}' — ricerca audio migliore...")
    elif not is_url:
        preferred_title = clean_display_title(query)
        target = f"ytsearch1:{query} audio"
        report(5, f"Ricerca audio per '{preferred_title}'...")
    else:
        report(5, "Connessione alla sorgente audio...")

    def hook(d):
        _check_cancel(cancel_event)
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            if total > 0:
                frac = min(1.0, downloaded / total)
                report(6 + int(frac * 8), f"Download audio ({int(frac * 100)}%)...")
        elif d.get("status") == "finished":
            report(15, "Conversione in WAV lossless per i motori AI...")

    base_ydl_opts = {
        "noplaylist": True,
        "cachedir": False,
        "source_address": "0.0.0.0",
        "socket_timeout": 30,
        "retries": 4,
        "fragment_retries": 4,
        "extractor_retries": 3,
        "outtmpl": str(dest_dir / "source_audio.%(ext)s"),
        "ffmpeg_location": str(Path(ffmpeg_exe).parent),
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "wav", "preferredquality": "0"}
        ],
    }

    # Catena download YouTube:
    # 1. Client nativo yt-dlp (usa Deno/Node EJS e client predefiniti senza override forzati)
    # 2. Client nativo auto-formato (lascia scegliere a yt-dlp qualsiasi stream con audio)
    # 3. Client alternativi (tv / web_safari e android_vr / ios) con formato permissivo best*
    attempts = [
        {
            "label": "client nativo yt-dlp (audio migliore)",
            "format": "bestaudio[ext=m4a]/bestaudio/best/best*",
            "extractor_args": None,
        },
        {
            "label": "client nativo yt-dlp (auto-formato)",
            "format": None,
            "extractor_args": None,
        },
        {
            "label": "client tv / web_safari",
            "format": "bestaudio/best/best*",
            "extractor_args": {"youtube": {"player_client": ["tv", "web_safari"]}},
        },
        {
            "label": "client android_vr / ios",
            "format": "bestaudio/best/best*",
            "extractor_args": {"youtube": {"player_client": ["android_vr", "ios"]}},
        },
    ]

    is_yt_target = (
        (is_url and ("youtube.com" in target.lower() or "youtu.be" in target.lower()))
        or target.startswith("ytsearch")
    )

    info = None
    last_exc = None
    for idx_att, att in enumerate(attempts):
        _check_cancel(cancel_event)
        opts = dict(base_ydl_opts)
        if att["format"]:
            opts["format"] = att["format"]
        if is_yt_target and att["extractor_args"]:
            opts["extractor_args"] = att["extractor_args"]

        try:
            if idx_att > 0:
                report(5, f"Retry download ({att['label']})...")
                for old_part in dest_dir.glob("source_audio.*"):
                    try:
                        old_part.unlink()
                    except Exception:
                        pass
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target, download=True)
                if info and "entries" in info and info["entries"]:
                    info = info["entries"][0]
            last_exc = None
            break
        except JobCancelledError:
            raise
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Download interrotto dall'utente.") from exc
            last_exc = exc
            err_str = str(exc).lower()
            retry_tokens = ("403", "forbidden", "unable to download", "format", "not available", "sign in", "nsig", "challenge")
            if idx_att < len(attempts) - 1 and any(k in err_str for k in retry_tokens):
                continue
            break

    if last_exc is not None:
        raise RuntimeError(
            f"Download fallito: {last_exc}. Prova a cliccare 'Aggiorna YouTube' in alto."
        ) from last_exc

    wav_path = dest_dir / "source_audio.wav"
    if not wav_path.exists():
        wavs = list(dest_dir.glob("*.wav"))
        if not wavs:
            raise RuntimeError("Nessun file WAV prodotto dopo il download.")
        wav_path = wavs[0]

    extracted_title = preferred_title
    if not extracted_title and info:
        extracted_title = info.get("track") or info.get("title")
        if info.get("artist") and info.get("track"):
            extracted_title = f"{info['artist']} - {info['track']}"

    return wav_path, clean_display_title(extracted_title or "Brano_Scaricato")


def convert_wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate: str = "192k") -> str:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(wav_path),
        "-codec:a", "libmp3lame", "-b:a", bitrate,
        str(mp3_path),
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(cmd, check=True, creationflags=creationflags)
    return mp3_path.stem


def split_guitar_stereo(guitar_wav: Path, out_dir: Path, mode: str) -> dict[str, Path]:
    data, sr = sf.read(str(guitar_wav), always_2d=True)
    if data.shape[1] < 2:
        return {}

    left = data[:, 0].astype(np.float32)
    right = data[:, 1].astype(np.float32)

    if mode == "mid_side":
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        rms_mid = float(np.sqrt(np.mean(mid ** 2)) + 1e-9)
        rms_side = float(np.sqrt(np.mean(side ** 2)) + 1e-9)
        if rms_side < rms_mid * 0.08:
            return {}
        lead_wav = out_dir / "guitar_lead.wav"
        rhythm_wav = out_dir / "guitar_rhythm.wav"
        sf.write(str(lead_wav), np.column_stack([mid, mid]), sr)
        sf.write(str(rhythm_wav), np.column_stack([side, -side]), sr)
        return {"guitar_lead": lead_wav, "guitar_rhythm": rhythm_wav}

    if mode == "lr":
        l_wav = out_dir / "guitar_left.wav"
        r_wav = out_dir / "guitar_right.wav"
        sf.write(str(l_wav), np.column_stack([left, left]), sr)
        sf.write(str(r_wav), np.column_stack([right, right]), sr)
        return {"guitar_left": l_wav, "guitar_right": r_wav}

    return {}



def mix_wavs_to_backing(wav_paths: list[Path], out_wav: Path) -> Optional[Path]:
    """Somma più stem WAV in una singola traccia 'backing' (Base con gli altri strumenti)."""
    if not wav_paths:
        return None
    mix_acc = None
    target_sr = None
    for wp in wav_paths:
        data, sr = sf.read(str(wp), always_2d=True)
        data = data.astype(np.float32)
        if data.shape[1] == 1:
            data = np.column_stack([data[:, 0], data[:, 0]])
        if mix_acc is None:
            mix_acc = data
            target_sr = sr
        else:
            min_len = min(len(mix_acc), len(data))
            mix_acc = mix_acc[:min_len] + data[:min_len]
    if mix_acc is None or target_sr is None:
        return None
    peak = float(np.max(np.abs(mix_acc)))
    if peak > 0.99:
        mix_acc = mix_acc * (0.99 / peak)
    sf.write(str(out_wav), mix_acc, target_sr)
    return out_wav


def analyze_rhythm(
    audio_path: Path,
    manual_bpm: Optional[int],
    report: Callable[[int, str], None],
) -> tuple[int, Optional[list[float]], Optional[list[float]], str]:
    from rhythm_engine import (clean_times, validate_beats, valid_downbeats,
        nominal_bpm, adapt_manual_tempo, track_librosa)
    try:
        duration=float(sf.info(str(audio_path)).duration)
    except Exception:
        duration=None
    devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    try:
        from beat_this.inference import File2Beats
    except Exception as exc:
        print(f"[Beat This import] {exc}", flush=True)
        File2Beats=None
    if File2Beats is not None:
        for device in devices:
            for dbn in (True,False):
                f2b=None
                try:
                    report(18,f"Analisi battute Beat This! ({device.upper()}, DBN={dbn})...")
                    f2b=File2Beats(checkpoint_path="final0",device=device,dbn=dbn)
                    beats,downbeats=f2b(str(audio_path))
                    beats=clean_times(beats)
                    if not validate_beats(beats,duration):
                        raise ValueError("Griglia Beat This incompleta o anomala")
                    downbeats=valid_downbeats(beats,downbeats)
                    beats,downbeats=adapt_manual_tempo(beats,downbeats,manual_bpm)
                    est=nominal_bpm(beats)
                    label=f"Beat This! (final0, {device.upper()})"
                    if not downbeats: label+=" — downbeat non verificati"
                    if manual_bpm and abs(est-manual_bpm)>max(4,manual_bpm*.08):
                        label+=f" — BPM manuale {manual_bpm} non confermato"
                    report(24,f"Ritmo rilevato: {est} BPM, {len(beats)} beat.")
                    return est,beats,downbeats,label
                except Exception as exc:
                    print(f"[Beat This {device} DBN={dbn}] {exc}",flush=True)
                finally:
                    del f2b
                    gc.collect()
                    if torch.cuda.is_available():
                        try:torch.cuda.empty_cache()
                        except Exception:pass
    try:
        report(20,"Rilevamento pulsazioni con librosa (fallback CPU)...")
        y,sr=librosa.load(str(audio_path),sr=22050,mono=True)
        beats=track_librosa(y,sr,manual_bpm)
        beats,_=adapt_manual_tempo(beats,None,manual_bpm)
        est=nominal_bpm(beats)
        label="librosa (beat audio; downbeat non verificati)"
        if manual_bpm and abs(est-manual_bpm)>max(4,manual_bpm*.08):
            label+=f" — BPM manuale {manual_bpm} non confermato"
        report(24,f"Ritmo librosa: {est} BPM, {len(beats)} beat.")
        return est,beats,None,label
    except Exception as exc:
        print(f"[Librosa fallback] {exc}",flush=True)
        est=int(manual_bpm) if manual_bpm and 40<=manual_bpm<=260 else 120
        report(24,f"Griglia costante di emergenza: {est} BPM — ritmo da verificare")
        return est,None,None,"BPM costante (ritmo non verificato)"



def detect_song_sections(
    audio_path: Path,
    stem_wavs: dict[str, Path],
    beats: Optional[list[float]],
    downbeats: Optional[list[float]],
    bpm: int,
    bpm_multiplier: float = 1.0,
    downbeat_shift: int = 0,
) -> list[dict]:
    """
    Segmentazione strutturale su battute con chroma, MFCC, energia e voce.
    I nomi sono euristici: in assenza di indizi sufficienti usa Sezione N.
    Nessuna dipendenza aggiuntiva, elaborazione CPU.
    """
    try:
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        total_dur = float(len(y)) / float(sr)
        if total_dur < 18.0:
            return [{"label": "Sezione 1", "bar": 0, "start_sec": 0.0, "end_sec": round(total_dur, 2)}]

        # Stessa origine, fase e metro usati dal motore di notazione.
        rhythm_grid, meter, _ = build_sixteenth_timeline(beats,downbeats,bpm,total_dur,bpm_multiplier=bpm_multiplier,downbeat_shift=downbeat_shift)
        bar_times = [t for t in rhythm_grid[::meter*4] if t < total_dur]

        n_bars = len(bar_times)
        if n_bars < 8:
            return [{"label": "Sezione 1", "bar": 0, "start_sec": 0.0, "end_sec": round(total_dur, 2)}]

        hop = 512
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=9, hop_length=hop)[1:]

        # Energia voce (se presente lo stem vocals)
        voc_rms = None
        if "vocals" in stem_wavs and stem_wavs["vocals"].exists():
            try:
                yv, _ = librosa.load(str(stem_wavs["vocals"]), sr=22050, mono=True)
                voc_rms = librosa.feature.rms(y=yv, hop_length=hop)[0]
            except Exception:
                voc_rms = None

        bar_frames = librosa.time_to_frames(bar_times + [total_dur], sr=sr, hop_length=hop)
        bar_frames = np.clip(bar_frames, 0, chroma.shape[1] - 1)

        bar_chroma = np.zeros((12, n_bars), dtype=np.float32)
        bar_mfcc = np.zeros((8, n_bars), dtype=np.float32)
        bar_energy = np.zeros(n_bars, dtype=np.float32)
        bar_voc = np.zeros(n_bars, dtype=np.float32)

        for i in range(n_bars):
            f0, f1 = int(bar_frames[i]), max(int(bar_frames[i]) + 1, int(bar_frames[i + 1]))
            bar_chroma[:, i] = np.mean(chroma[:, f0:f1], axis=1)
            bar_mfcc[:, i] = np.mean(mfcc[:, f0:f1], axis=1)
            bar_energy[i] = float(np.mean(rms[f0:f1]))
            if voc_rms is not None:
                vf0 = min(f0, len(voc_rms) - 1)
                vf1 = max(vf0 + 1, min(f1, len(voc_rms)))
                bar_voc[i] = float(np.mean(voc_rms[vf0:vf1]))

        # Normalizza energia
        e_max = float(np.max(bar_energy)) + 1e-9
        bar_energy_norm = bar_energy / e_max
        v_max = float(np.max(bar_voc)) + 1e-9 if voc_rms is not None else 1.0
        bar_voc_norm = (bar_voc / v_max) if voc_rms is not None else np.zeros(n_bars, dtype=np.float32)

        # Segmentazione agglomerativa per battuta
        # Numero di sezioni proporzionato alla durata fisica, non al solo BPM.
        # I confini restano sui battere della stessa griglia della partitura.
        k_segs = max(2, min(18, n_bars // 4, int(round(total_dur / 16.0))))
        mfcc_scaled = (bar_mfcc - np.median(bar_mfcc, axis=1, keepdims=True)) / (np.std(bar_mfcc, axis=1, keepdims=True) + 1e-6)
        feats = np.vstack([bar_chroma, np.clip(mfcc_scaled,-3,3)*0.20,
                           bar_energy_norm[None, :] * 1.5, bar_voc_norm[None, :] * 1.2])
        bounds = librosa.segment.agglomerative(feats, k=k_segs)
        bounds = sorted(set([0] + [int(b) for b in bounds if 0 < int(b) < n_bars]))

        # Unisce segmenti troppo corti (< 4 battute)
        merged_bounds = [0]
        for b in bounds[1:]:
            if b - merged_bounds[-1] >= 4:
                merged_bounds.append(b)
        if len(merged_bounds) > 1 and (n_bars - merged_bounds[-1]) < 3:
            merged_bounds.pop()

        # Se una regione eccezionalmente lunga contiene un cambio acustico,
        # aggiungi un confine sul massimo di novità; non dividere a tempo fisso.
        novelty = np.zeros(n_bars)
        for b in range(4,n_bars-4):
            novelty[b] = float(np.linalg.norm(feats[:,b-4:b].mean(axis=1)-feats[:,b:b+4].mean(axis=1)))
        threshold = max(0.25, float(np.percentile(novelty,70)))
        refined = [merged_bounds[0]]
        for a,b in zip(merged_bounds,merged_bounds[1:]+[n_bars]):
            while (bar_times[b] if b<n_bars else total_dur)-bar_times[a]>30 and b-a>=12:
                candidates=[i for i in range(a+4,b-4) if bar_times[i]-bar_times[a]>=8 and (bar_times[b] if b<n_bars else total_dur)-bar_times[i]>=8]
                if not candidates: break
                cut=max(candidates,key=lambda i: novelty[i])
                if novelty[cut]<threshold: break
                refined.append(cut); a=cut
            if b<n_bars: refined.append(b)
        merged_bounds=sorted(set(refined))

        # Le variazioni interne a una breve introduzione senza voce non sono
        # necessariamente sezioni distinte. Accorpa fino all'ingresso vocale.
        if voc_rms is not None and len(merged_bounds)>1:
            intro_end=0
            for a,b in zip(merged_bounds,merged_bounds[1:]+[n_bars]):
                end_time=bar_times[b] if b<n_bars else total_dur
                if end_time>26 or float(np.mean(bar_voc_norm[a:b]))>=0.22: break
                intro_end=b
            if 0<intro_end<n_bars:
                merged_bounds=[0]+[b for b in merged_bounds[1:] if b>=intro_end]

        # Calcola firma media per ogni segmento
        seg_infos = []
        for idx, b0 in enumerate(merged_bounds):
            b1 = merged_bounds[idx + 1] if idx + 1 < len(merged_bounds) else n_bars
            s_chroma = np.mean(bar_chroma[:, b0:b1], axis=1)
            norm_c = float(np.linalg.norm(s_chroma)) + 1e-9
            s_chroma = s_chroma / norm_c
            seg_infos.append({
                "bar": b0,
                "end_bar": b1,
                "start_sec": round(bar_times[b0], 2),
                "end_sec": round(bar_times[b1] if b1 < n_bars else total_dur, 2),
                "energy": float(np.mean(bar_energy_norm[b0:b1])),
                "vocal": float(np.mean(bar_voc_norm[b0:b1])),
                "chroma": s_chroma,
                "timbre": np.mean(mfcc_scaled[:,b0:b1],axis=1),
                "label": "",
            })

        # Etichettatura musicale euristica
        if len(seg_infos) >= 2:
            if (voc_rms is not None and seg_infos[0]["vocal"] < 0.22) or (seg_infos[0]["energy"]<0.6 and (seg_infos[0]["end_bar"] - seg_infos[0]["bar"]) <= 8):
                seg_infos[0]["label"] = "Intro"
            if (voc_rms is not None and seg_infos[-1]["vocal"] < 0.25) or seg_infos[-1]["energy"] < 0.55:
                seg_infos[-1]["label"] = "Outro"

        # Classificazione prudente: il solo volume non basta a chiamare un
        # segmento ritornello. Richiedi una ripresa con armonia/timbro/durata
        # compatibili e voce presente. Altrimenti conserva un nome neutro.
        mid_indices = [i for i, seg in enumerate(seg_infos) if not seg["label"]]
        med_e = float(np.median([seg_infos[i]["energy"] for i in mid_indices])) if mid_indices else 0.0
        repeated=set()
        for i in mid_indices:
            a=seg_infos[i]
            for j in mid_indices:
                if j<=i+1: continue
                b=seg_infos[j]
                da=a["end_sec"]-a["start_sec"]; db=b["end_sec"]-b["start_sec"]
                if min(da,db)/max(da,db,1e-6)<0.70: continue
                if float(a["chroma"] @ b["chroma"])<0.92: continue
                if float(np.linalg.norm(a["timbre"]-b["timbre"]))/math.sqrt(len(a["timbre"]))>0.65: continue
                if abs(a["vocal"]-b["vocal"])>0.22: continue
                repeated.update((i,j))
        chorus_n=verse_n=instrumental_n=0
        for i in mid_indices:
            seg=seg_infos[i]
            if voc_rms is None:
                seg["label"]=f"Sezione {i+1}"
            elif seg["vocal"]<0.16 and seg["end_sec"]-seg["start_sec"]>=5:
                instrumental_n+=1;seg["label"]=f"Strumentale {instrumental_n}"
            elif i in repeated and seg["vocal"]>=0.28 and seg["energy"]>=med_e*0.98 and 5<=seg["end_sec"]-seg["start_sec"]<=30:
                chorus_n+=1;seg["label"]=f"Ritornello {chorus_n}"
            elif seg["vocal"]>=0.28 and seg["energy"]<med_e*0.90:
                verse_n+=1;seg["label"]=f"Strofa {verse_n}"
            else:
                seg["label"]=f"Sezione {i+1}"

        return [
            {
                "label": s["label"] or f"Sezione {i + 1}",
                "bar": int(s["bar"]),
                "start_sec": float(s["start_sec"]),
                "end_sec": float(s["end_sec"]),
            }
            for i, s in enumerate(seg_infos)
        ]
    except Exception as exc:
        print(f"[detect_song_sections warning] {exc}", flush=True)
        return []


def detect_library_sections(song_dir, meta, beats, downbeats):
    """Ricostruzione temporanea del mix dagli stem del mixer, senza modificare audio."""
    sources={p.stem:p for p in (song_dir/"stems").glob("*.mp3") if not p.stem.startswith("guitar_ai_")}
    if not sources:
        sources={p.stem:p for p in (song_dir/"original_stems").glob("*.wav")}
    if not sources:
        return []
    mix=np.zeros(0,dtype=np.float32)
    for path in sources.values():
        try:
            y,_=librosa.load(str(path),sr=22050,mono=True)
        except Exception:
            alternate=song_dir/"original_stems"/f"{path.stem}.wav"
            if not alternate.exists(): continue
            y,_=librosa.load(str(alternate),sr=22050,mono=True)
        if len(y)>len(mix): mix=np.pad(mix,(0,len(y)-len(mix)))
        mix[:len(y)]+=y
    if not len(mix): return []
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"mix.wav"
        sf.write(str(path),mix,22050,subtype="FLOAT")
        return detect_song_sections(path,sources,beats,downbeats,int(meta.get("bpm",120)),
            meta.get("bpm_multiplier",1),meta.get("downbeat_shift",0))


def _normalize_stem_name(filename: str) -> Optional[str]:
    low = filename.lower()
    for name in ("bass", "guitar", "drums", "vocals", "piano", "other"):
        if f"({name})" in low or low.startswith(f"{name}.") or low.endswith(f"_{name}.wav"):
            return name
    return None


def separate_stems(
    safe_input: Path,
    out_wav_dir: Path,
    use_roformer: bool,
    report: Callable[[int, str], None],
    roformer_fp32: bool = False,
    roformer_overlap_4: bool = False,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[dict[str, Path], str]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()

    if use_roformer:
        sep_cli = _venv_script("audio-separator")
        if sep_cli:
            report(28, "Separazione 6 strumenti con BS-RoFormer-SW (prima volta scarica ~700 MB)...")
            cmd = [
                sep_cli,
                str(safe_input),
                "--model_filename", BS_ROFORMER_MODEL,
                "--model_file_dir", str(MODELS_DIR),
                "--output_dir", str(out_wav_dir),
                "--output_format", "WAV",
                "--mdxc_batch_size", "1",
                "--use_soundfile",
            ]
            if roformer_overlap_4:
                cmd.extend(["--mdxc_overlap", "4"])
            if use_cuda and not roformer_fp32:
                cmd.append("--use_autocast")

            res = _run_cancellable(cmd, cancel_event=cancel_event)
            if res.returncode == 0:
                stem_map: dict[str, Path] = {}
                for wf in out_wav_dir.glob("*.wav"):
                    norm = _normalize_stem_name(wf.name)
                    if norm:
                        clean_dest = out_wav_dir / f"{norm}.wav"
                        if wf != clean_dest:
                            shutil.move(str(wf), str(clean_dest))
                        stem_map[norm] = clean_dest
                if len(stem_map) >= 4:
                    tags = []
                    if roformer_fp32:
                        tags.append("FP32")
                    if roformer_overlap_4:
                        tags.append("Overlap 4")
                    suffix = f" ({', '.join(tags)})" if tags else ""
                    return stem_map, f"BS-RoFormer-SW{suffix}"
                print(f"[BS-RoFormer warning] Stems trovati insufficienti: {list(stem_map.keys())}", flush=True)
            else:
                print(f"[BS-RoFormer fallback to Demucs] {res.stderr or res.stdout}", flush=True)
                report(34, "BS-RoFormer non riuscito — passaggio automatico a Demucs htdemucs_6s...")

    device = "cuda" if use_cuda else "cpu"
    report(34, f"Separazione 6 strumenti con Demucs htdemucs_6s ({device.upper()})...")
    demucs_tmp = out_wav_dir / "_demucs"
    demucs_tmp.mkdir(exist_ok=True)
    cmd = [
        sys.executable, "-m", "demucs",
        "-n", "htdemucs_6s",
        "-d", device,
        "--segment", "7",
        "-o", str(demucs_tmp),
        str(safe_input),
    ]
    res = _run_cancellable(cmd, cancel_event=cancel_event)
    if res.returncode != 0:
        raise RuntimeError(f"Errore Demucs:\n{res.stderr or res.stdout}")

    stem_map = {}
    for wf in (demucs_tmp / "htdemucs_6s").glob("*/*.wav"):
        norm = wf.stem.lower()
        clean_dest = out_wav_dir / f"{norm}.wav"
        shutil.move(str(wf), str(clean_dest))
        stem_map[norm] = clean_dest

    if not stem_map:
        raise RuntimeError("Nessuno stem WAV generato dalla separazione.")

    return stem_map, "Demucs htdemucs_6s"




DEREVERB_MODELS = (
    "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    "UVR-DeEcho-DeReverb.pth",
)


def _blend_wavs_weighted(primary_wav: Path, secondary_wav: Path, out_wav: Path, w_primary: float = 0.65) -> Path:
    """Media pesata di due stem WAV stereo (Ensemble) con protezione clipping."""
    d1, sr1 = sf.read(str(primary_wav), always_2d=True)
    d2, sr2 = sf.read(str(secondary_wav), always_2d=True)
    if sr1 != sr2 or abs(len(d1)-len(d2)) > 0.10*sr1:
        raise ValueError("Ensemble: sample rate o durata incompatibile")
    if not np.isfinite(d1).all() or not np.isfinite(d2).all():
        raise ValueError("Ensemble: audio non finito")
    d1 = d1.astype(np.float32)
    d2 = d2.astype(np.float32)
    if d1.shape[1] == 1:
        d1 = np.column_stack([d1[:, 0], d1[:, 0]])
    if d2.shape[1] == 1:
        d2 = np.column_stack([d2[:, 0], d2[:, 0]])
    if d1.shape[1] != d2.shape[1]:
        raise ValueError("Ensemble: canali incompatibili")
    # Mantieni la durata del primario anche quando Demucs ha pochi frame in meno.
    n = min(len(d1), len(d2))
    mixed = d1.copy()
    mixed[:n] = (w_primary * d1[:n]) + ((1.0 - w_primary) * d2[:n])
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    sf.write(str(out_wav), mixed, sr1)
    return out_wav


def _apply_bass_ensemble_refinement(
    safe_input: Path,
    primary_bass_wav: Path,
    work_dir: Path,
    report: Callable[[int, str], None],
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, str]:
    """
    Ultra Studio — Raffina Basso (Ensemble):
    estrae un secondo stem basso con htdemucs_ft (specializzato anti-rientro cassa)
    e lo fonde al 65%/35% con BS-RoFormer-SW.
    """
    _check_cancel(cancel_event)
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    ens_dir = work_dir / "_bass_ens"
    ens_dir.mkdir(exist_ok=True)

    report(44, f"Ultra Studio: Ensemble Basso con htdemucs_ft ({device.upper()})...")
    cmd = [
        sys.executable, "-m", "demucs",
        "-n", "htdemucs_ft",
        "--two-stems", "bass",
        "-d", device,
        "--segment", "7",
        "-o", str(ens_dir),
        str(safe_input),
    ]
    res = _run_cancellable(cmd, cancel_event=cancel_event)
    if res.returncode == 0:
        found = list((ens_dir / "htdemucs_ft").glob("*/bass.wav"))
        if found:
            blended = work_dir / "bass_ensemble.wav"
            try:
                ok, reason = validate_processed_audio(primary_bass_wav, found[0])
                if not ok:
                    raise ValueError(reason)
                _blend_wavs_weighted(primary_bass_wav, found[0], blended, w_primary=0.65)
                ok, reason = validate_processed_audio(primary_bass_wav, blended)
                if not ok:
                    raise ValueError(reason)
                print(f"[Safe Audio] Ensemble: {reason}", flush=True)
                return blended, "Ensemble Basso (SW + htdemucs_ft)"
            except Exception as exc:
                report(45, f"Ensemble rifiutato: {exc}; mantengo il basso originale.")
    print(f"[Ultra Studio Bass Ensemble warning] Fallback su singolo stem: {res.stderr or res.stdout}", flush=True)
    return primary_bass_wav, ""


def apply_dereverb_to_wav(
    wav_path: Path, work_dir: Path, report: Callable[[int, str], None],
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, str]:
    """Produce un WAV derivato, mai sovrascrive il primario. FP32 prudenziale."""
    _check_cancel(cancel_event)
    started=time.perf_counter()
    try:
        stats=inspect_audio(wav_path)
        if stats.rms_db < -65 or stats.peak < 1e-5:
            report(47,"DeReverb saltato: chitarra sorgente silenziosa.")
            return wav_path,""
    except Exception as exc:
        report(47,f"DeReverb saltato: {exc}")
        return wav_path,""
    sep_cli=_venv_script("audio-separator")
    if not sep_cli:
        report(47,"DeReverb non disponibile; mantengo l'originale.")
        return wav_path,""
    dr_dir=work_dir/f"_dereverb_{wav_path.stem}"
    dr_dir.mkdir(exist_ok=True)
    for i,model_name in enumerate(DEREVERB_MODELS):
        _check_cancel(cancel_event)
        # Una cartella per tentativo evita di confondere output vecchi e nuovi.
        with tempfile.TemporaryDirectory(prefix=f"attempt_{i}_",dir=dr_dir) as attempt:
            report(47,f"DeReverb Chitarra FP32 ({model_name})...")
            cmd=[sep_cli,str(wav_path),"--model_filename",model_name,
                 "--model_file_dir",str(MODELS_DIR),"--output_dir",attempt,
                 "--output_format","WAV","--single_stem","No Reverb","--use_soundfile"]
            try:
                res=_run_cancellable(cmd,cancel_event=cancel_event)
                _check_cancel(cancel_event)
                if res.returncode != 0:
                    print(f"[Safe Audio] DeReverb {model_name}: {res.stderr or res.stdout}",flush=True)
                    continue
                cands=[p for p in Path(attempt).glob("*.wav")
                       if re.search(r"(?:^|[^a-z0-9])(?:no[ _-]*reverb|dry)(?:[^a-z0-9]|$)",p.stem,re.I)]
                if not cands:
                    print(f"[Safe Audio] Nessuna uscita No Reverb/Dry riconoscibile: {list(Path(attempt).glob('*.wav'))}",flush=True)
                for candidate in sorted(cands):
                    ok,reason=validate_processed_audio(wav_path,candidate)
                    if ok:
                        result=dr_dir/f"{wav_path.stem}_dry.wav"
                        atomic_copy(candidate,result)
                        print(f"[Safe Audio] DeReverb {model_name}: {reason}; {time.perf_counter()-started:.1f} s",flush=True)
                        return result,f"DeReverb Chitarra ({model_name})"
                    print(f"[Safe Audio] Uscita DeReverb rifiutata: {candidate.name}: {reason}",flush=True)
            except JobCancelledError:
                raise
            except Exception as exc:
                print(f"[Safe Audio] DeReverb fallito: {exc}",flush=True)
    report(47,f"DeReverb non valido ({time.perf_counter()-started:.1f} s); uso chitarra originale.")
    return wav_path,""


def isolate_winds_from_other(
    other_wav: Path,
    work_dir: Path,
    report: Callable[[int, str], None],
    cancel_event: Optional[threading.Event] = None,
) -> tuple[Path, str]:
    """
    Ultra Studio — Isola Fiati (Tromba / Sax):
    estrae la componente armonica pulita in banda fiati (110 Hz - 4800 Hz)
    rimuovendo transienti percussivi e sub-bassi dallo stem 'other'.
    """
    _check_cancel(cancel_event)
    report(49, "Ultra Studio: Pulizia armonica Fiati (Tromba / Sax)...")
    try:
        data, sr = sf.read(str(other_wav), always_2d=True)
        mono = np.mean(data.astype(np.float32), axis=1)
        # Separazione armonica (elimina colpi percussivi residui e synth rumorosi)
        harm = librosa.effects.harmonic(mono, margin=2.0).astype(np.float32)
        try:
            from scipy.signal import butter, sosfiltfilt
            sos = butter(4, [110.0, min(4800.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
            harm = sosfiltfilt(sos, harm).astype(np.float32)
        except Exception:
            pass
        peak = float(np.max(np.abs(harm)))
        if peak > 0.98:
            harm = harm * (0.98 / peak)
        _check_cancel(cancel_event)
        out_wav = work_dir / "other_winds.wav"
        sf.write(str(out_wav), np.repeat(harm[:,None],data.shape[1],axis=1), sr)
        ok, reason = validate_processed_audio(other_wav, out_wav)
        if not ok:
            report(49, f"Filtro armonico rifiutato: {reason}; uso l'originale.")
            return other_wav, ""
        print(f"[Safe Audio] Filtro armonico: {reason}",flush=True)
        return out_wav, "Isola Fiati (Armonico)"
    except JobCancelledError:
        raise
    except Exception as exc:
        print(f"[Ultra Studio Winds warning] {exc}", flush=True)
        return other_wav, ""


_CACHED_MUSCRIPTOR_INSTRUMENTS: Optional[set[str]] = None


def _get_muscriptor_instruments(env: dict) -> set[str]:
    global _CACHED_MUSCRIPTOR_INSTRUMENTS
    if _CACHED_MUSCRIPTOR_INSTRUMENTS is not None:
        return _CACHED_MUSCRIPTOR_INSTRUMENTS

    cli = _venv_script("muscriptor")
    if not cli:
        return set()
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    res = subprocess.run([cli, "list-instruments"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, creationflags=creationflags)
    found = set()
    if res.returncode == 0:
        for line in res.stdout.splitlines():
            token = re.sub(r"[^a-z0-9_]", "", line.strip().lower())
            if token:
                found.add(token)
    _CACHED_MUSCRIPTOR_INSTRUMENTS = found
    return found


def _select_muscriptor_targets(base_instrument: str, valid_insts: set[str]) -> list[str]:
    preferred_map = {
        "bass": ["electric_bass", "acoustic_bass", "bass", "synth_bass", "fretless_bass"],
        "guitar": ["electric_guitar", "clean_electric_guitar", "distorted_electric_guitar", "acoustic_guitar"],
        "piano": ["piano", "acoustic_piano", "grand_piano", "electric_piano", "acoustic_grand_piano", "keyboard"],
        "trumpet": ["trumpet", "muted_trumpet", "brass", "brass_section", "flugelhorn", "cornet"],
        "sax": [
            "saxophone", "alto_sax", "tenor_sax", "soprano_sax", "baritone_sax",
            "alto_saxophone", "tenor_saxophone", "soprano_saxophone", "baritone_saxophone", "sax",
        ],
    }
    preferred = preferred_map.get(base_instrument, [])
    selected = [i for i in preferred if i in valid_insts]
    if selected:
        return selected

    # Fallback su match parziale nel catalogo reale di MuScriptor
    keywords = {
        "bass": ("bass",),
        "guitar": ("guitar",),
        "piano": ("piano", "keyboard", "epiano"),
        "trumpet": ("trumpet", "brass", "cornet", "flugel"),
        "sax": ("sax",),
    }.get(base_instrument, ())
    return sorted([i for i in valid_insts if any(k in i for k in keywords)])


def transcribe_with_muscriptor(
    wav_path: Path,
    out_midi_path: Path,
    base_instrument: str,
    model_size: str,
    hf_token: str,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[pretty_midi.PrettyMIDI, str]:
    cli = _venv_script("muscriptor")
    if not cli:
        raise RuntimeError("CLI 'muscriptor' non installata nell'ambiente.")

    env = os.environ.copy()
    env["HF_TOKEN"] = hf_token.strip()
    env["HUGGING_FACE_HUB_TOKEN"] = hf_token.strip()

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = "float16" if use_cuda else "float32"

    valid_insts = _get_muscriptor_instruments(env)
    selected = _select_muscriptor_targets(base_instrument, valid_insts)

    # Run both attempts in a separate directory; stale or partial output cannot
    # replace the active MIDI when the inference fails or is cancelled.
    out_midi_path = Path(out_midi_path)
    with tempfile.TemporaryDirectory(prefix="muscriptor_", dir=out_midi_path.parent) as td:
        def run_size(size: str):
            target=Path(td)/f"{size}.mid"
            cmd = [cli, "transcribe", "--model", size, "--device", device, "--dtype", dtype,
                   str(wav_path), "-o", str(target)]
            if selected: cmd.extend(["--instruments", ",".join(selected)])
            return _run_cancellable(cmd,cancel_event=cancel_event,env=env),target

        res,target=run_size(model_size)
        used_size=model_size
        if res.returncode != 0 and model_size == "large":
            err_low=((res.stderr or "")+"\n"+(res.stdout or "")).lower()
            if any(k in err_low for k in ("out of memory", "cublas_status_alloc_failed", "cuda_error_out_of_memory")):
                res,target=run_size("medium")
                used_size="medium (fallback VRAM)"
        if res.returncode != 0 or not target.is_file():
            err_msg=((res.stderr or "")+"\n"+(res.stdout or "")).strip()
            if "401" in err_msg or "403" in err_msg or "gated" in err_msg.lower():
                raise PermissionError("Accesso negato a MuScriptor: verifica licenza e Token HF.")
            raise RuntimeError(f"Errore MuScriptor ({used_size}): {err_msg[-500:]}")
        pm=pretty_midi.PrettyMIDI(str(target))
        if not any(i.notes for i in pm.instruments if not i.is_drum):
            raise ValueError("MuScriptor non ha riconosciuto note melodiche; MIDI precedente conservato.")
        _check_cancel(cancel_event)
        if base_instrument == "bass":
            from bass_tracks import consolidate
            if consolidate(pm):
                raw_dir=out_midi_path.parent/"muscriptor_raw"
                raw_dir.mkdir(exist_ok=True)
                shutil.copy2(target,raw_dir/out_midi_path.name)
                pm.write(str(target))
        os.replace(target,out_midi_path)
        return pm, f"MuScriptor {used_size}"


def check_commercial_engines() -> dict[str, bool]:
    """Verifica FCPE e ambiente dedicato YourMT3+."""
    import importlib.util

    has_fcpe = importlib.util.find_spec("torchfcpe") is not None
    from yourmt3_env import ready
    has_yourmt3 = ready()
    return {"has_fcpe": has_fcpe, "has_yourmt3": has_yourmt3}


def _f0_frames_to_pretty_midi(
    f0_hz: np.ndarray,
    rms_frames: np.ndarray,
    onset_frames: set[int],
    frame_sec: float,
    base_instrument: str,
    min_midi: int,
    max_midi: int,
) -> pretty_midi.PrettyMIDI:
    """
    Converte una curva F0 (Hz per frame) + inviluppo RMS + onset rilevati
    in note MIDI discrete pulite (ottimizzato per sedicesimi veloci su basso e fiati).
    """
    n_frames = len(f0_hz)
    midi_track = np.zeros(n_frames, dtype=np.int32)

    valid = (f0_hz > 15.0) & np.isfinite(f0_hz)
    if np.any(valid):
        pitches = np.rint(69.0 + 12.0 * np.log2(f0_hz[valid] / 440.0)).astype(np.int32)
        pitches = np.where((pitches >= min_midi) & (pitches <= max_midi), pitches, 0)
        midi_track[valid] = pitches

    # Smoothing mediano a 3 frame (30 ms) per eliminare spike di 1 singolo frame
    if n_frames >= 3:
        smoothed = midi_track.copy()
        for i in range(1, n_frames - 1):
            a, b, c = midi_track[i - 1], midi_track[i], midi_track[i + 1]
            if a == c and b != a:
                smoothed[i] = a
        midi_track = smoothed

    rms_max = float(np.max(rms_frames)) if len(rms_frames) else 1.0
    if rms_max <= 1e-9:
        rms_max = 1.0
    rms_norm = rms_frames / rms_max
    rms_gate = 0.05 if base_instrument == "bass" else 0.06

    min_note_frames = max(2, int(round(0.038 / frame_sec)))
    min_reartic_frames = max(2, int(round(0.045 / frame_sec)))

    pm = pretty_midi.PrettyMIDI()
    gm_prog = {"bass": 33, "guitar": 27, "piano": 0, "trumpet": 56, "sax": 65}.get(base_instrument, 33)
    inst = pretty_midi.Instrument(program=gm_prog, name=base_instrument)

    cur_pitch = 0
    cur_start = 0

    def flush_note(start_f: int, end_f: int, pitch: int):
        if pitch <= 0 or (end_f - start_f) < min_note_frames:
            return
        seg_rms = rms_norm[start_f:min(end_f, len(rms_norm))]
        peak = float(np.max(seg_rms)) if len(seg_rms) else 0.5
        if peak < rms_gate:
            return
        vel = int(max(32, min(127, round(30.0 + (peak ** 0.65) * 97.0))))
        t0 = start_f * frame_sec
        t1 = max(t0 + 0.035, end_f * frame_sec)
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=int(pitch), start=float(t0), end=float(t1)))

    for i in range(n_frames):
        p = int(midi_track[i])
        r = float(rms_norm[i]) if i < len(rms_norm) else 0.0
        if r < rms_gate * 0.7:
            p = 0

        if cur_pitch == 0:
            if p > 0:
                cur_pitch = p
                cur_start = i
        else:
            is_reartic = (i in onset_frames) and ((i - cur_start) >= min_reartic_frames)
            if p != cur_pitch or is_reartic:
                flush_note(cur_start, i, cur_pitch)
                if p > 0:
                    cur_pitch = p
                    cur_start = i
                else:
                    cur_pitch = 0

    if cur_pitch > 0:
        flush_note(cur_start, n_frames, cur_pitch)

    pm.instruments.append(inst)
    return pm


def transcribe_with_fcpe_onset(
    wav_path: Path,
    out_midi_path: Path,
    base_instrument: str,
    tuning_preset: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    force_pyin: bool = False,
) -> tuple[pretty_midi.PrettyMIDI, str]:
    """
    Trascrizione monofonica ultra-precisa per Basso e Fiati (licenza MIT):
    usa FCPE (torchfcpe su CUDA/CPU) + rilevamento onset librosa per separare
    ribattute veloci in sedicesimi. Fallback automatico a librosa.pyin se torchfcpe
    non è ancora installato nel .venv.
    """
    _check_cancel(cancel_event)

    if base_instrument in ("bass", "guitar"):
        t_cfg = get_tuning(base_instrument, tuning_preset)
        min_f, max_f = float(t_cfg["min_freq"]), float(t_cfg["max_freq"])
        min_midi = min(s[1] for s in t_cfg["strings"])
        max_midi = max(s[1] for s in t_cfg["strings"]) + 20
    else:
        rng = SCORE_INSTRUMENT_RANGES.get(base_instrument, SCORE_INSTRUMENT_RANGES["piano"])
        min_f, max_f = float(rng["min_freq"]), float(rng["max_freq"])
        min_midi, max_midi = int(rng["min_pitch"]), int(rng["max_pitch"])

    sr = 16000
    hop_size = 160  # 10 ms per frame
    frame_sec = hop_size / float(sr)

    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    if len(y) == 0:
        pm_empty = pretty_midi.PrettyMIDI()
        pm_empty.write(str(out_midi_path))
        return pm_empty, "pYIN + Onset (CPU)" if force_pyin else "FCPE + Onset"

    # Pre-filtro leggero sul basso per attenuare sub-rumble cassa e rientri alti
    if base_instrument == "bass":
        try:
            from scipy.signal import butter, sosfiltfilt
            low_hz = max(24.0, min_f * 0.85)
            high_hz = min(2800.0, sr * 0.45)
            sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
            y_proc = sosfiltfilt(sos, y).astype(np.float32)
        except Exception:
            y_proc = y.astype(np.float32)
    else:
        y_proc = y.astype(np.float32)

    n_frames = (len(y_proc) // hop_size) + 1
    rms_frames = librosa.feature.rms(y=y_proc, frame_length=1024, hop_length=hop_size, center=True)[0]
    if len(rms_frames) < n_frames:
        rms_frames = np.pad(rms_frames, (0, n_frames - len(rms_frames)))
    else:
        rms_frames = rms_frames[:n_frames]

    # Rilevamento onset ad alta sensibilità per separare note ribattute sulla stessa corda
    onset_env = librosa.onset.onset_strength(y=y_proc, sr=sr, hop_length=hop_size)
    onset_delta = 0.07 if base_instrument == "bass" else 0.09
    onset_idx = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_size,
        backtrack=True,
        delta=onset_delta,
        wait=4,  # minimo 40 ms tra due attacchi
    )
    onset_frames = set(int(x) for x in onset_idx)

    _check_cancel(cancel_event)

    engine_label = "FCPE + Onset (MIT)"
    f0_hz: Optional[np.ndarray] = None

    try:
        if force_pyin: raise ImportError("pYIN richiesto")
        from torchfcpe import spawn_bundled_infer_model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        audio_t = torch.from_numpy(y_proc).float().unsqueeze(0).unsqueeze(-1).to(device)
        model = spawn_bundled_infer_model(device=device)
        with torch.no_grad():
            f0_t = model.infer(
                audio_t,
                sr=sr,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=min_f,
                f0_max=max_f,
                interp_uv=False,
                output_interp_target_length=n_frames,
            )
        f0_hz = f0_t.squeeze().detach().cpu().numpy().astype(np.float32)
        del model, audio_t, f0_t
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        # Fallback immediato senza crash se torchfcpe non è ancora stato installato
        f0_pyin, _, _ = librosa.pyin(
            y_proc,
            fmin=min_f,
            fmax=max_f,
            sr=sr,
            frame_length=2048,
            hop_length=hop_size,
        )
        f0_hz = np.nan_to_num(f0_pyin, nan=0.0).astype(np.float32)
        if len(f0_hz) < n_frames:
            f0_hz = np.pad(f0_hz, (0, n_frames - len(f0_hz)))
        else:
            f0_hz = f0_hz[:n_frames]
        engine_label = "pYIN + Onset (CPU)" if force_pyin else "pYIN + Onset (installa torchfcpe per FCPE GPU)"

    _check_cancel(cancel_event)

    pm = _f0_frames_to_pretty_midi(
        f0_hz=f0_hz,
        rms_frames=rms_frames,
        onset_frames=onset_frames,
        frame_sec=frame_sec,
        base_instrument=base_instrument,
        min_midi=min_midi,
        max_midi=max_midi,
    )
    pm.write(str(out_midi_path))
    return pm, engine_label


def transcribe_with_yourmt3(
    wav_path: Path,
    out_midi_path: Path,
    base_instrument: str,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[pretty_midi.PrettyMIDI, str]:
    """Run YourMT3+ only in its dedicated environment; publish validated MIDI."""
    import yourmt3_env as mt3
    _check_cancel(cancel_event)
    if not mt3.ready():
        raise RuntimeError("YourMT3+ non pronto: avvia INSTALLA_YOURMT3.bat nella cartella principale.")
    out_midi_path = Path(out_midi_path)
    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "mt3").mkdir(parents=True, exist_ok=True)
    env = mt3.environment(MODELS_DIR)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix="yourmt3_", dir=out_midi_path.parent) as td:
        target = Path(td)/"output.mid"
        cmd = [str(mt3.python_path()), "-c", "from mt3_infer.cli import main; raise SystemExit(main())", "transcribe", str(Path(wav_path).resolve()), "-o", str(target.resolve()), "--model", "yourmt3", "--device", "cuda"]
        res = _run_cancellable(cmd, cancel_event=cancel_event, env=env)
        if res.returncode or not target.is_file():
            detail = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            raise RuntimeError("Errore YourMT3+ (.venv_yourmt3): " + (detail[-4000:] or "MIDI mancante"))
        pm = pretty_midi.PrettyMIDI(str(target))
        if not any(i.notes for i in pm.instruments if not i.is_drum):
            raise ValueError("YourMT3+: nessuna nota melodica; MIDI precedente conservato.")
        _check_cancel(cancel_event)
        os.replace(target, out_midi_path)
        return pm, "YourMT3+ CUDA (Apache 2.0)"


def transcribe_commercial_dispatch(
    wav_path: Path,
    out_midi_path: Path,
    base_instrument: str,
    tuning_preset: Optional[str],
    engine_mode: str,
    report_fn: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[pretty_midi.PrettyMIDI, str]:
    """
    Smista la trascrizione sui motori commerciali 100% open-license:
      - fcpe_onset: FCPE + Onset (MIT)
      - yourmt3: YourMT3+ (Apache 2.0)
      - commercial_auto: FCPE + Onset per Basso/Fiati, YourMT3+ per Chitarra/Piano
    """
    from dettato_engine import resolve_engine, transcribe as dettato_transcribe
    engine_mode = resolve_engine(engine_mode, base_instrument)
    if engine_mode == "dettato":
        if report_fn: report_fn(f"Trascrizione {base_instrument.upper()} con Dettato CUDA...")
        return dettato_transcribe(wav_path, out_midi_path, base_instrument, cancel_event=cancel_event)
    if engine_mode == "fcpe_onset":
        if report_fn:
            report_fn(f"Trascrizione {base_instrument.upper()} con FCPE + Onset...")
        return transcribe_with_fcpe_onset(wav_path, out_midi_path, base_instrument, tuning_preset, cancel_event=cancel_event)

    if engine_mode == "pyin_onset":
        if report_fn: report_fn(f"Trascrizione {base_instrument.upper()} con pYIN + Onset...")
        return transcribe_with_fcpe_onset(wav_path, out_midi_path, base_instrument, tuning_preset, cancel_event=cancel_event, force_pyin=True)

    want_yourmt3 = (engine_mode == "yourmt3") or (engine_mode == "commercial_auto" and base_instrument in ("guitar", "piano"))
    if want_yourmt3:
        try:
            if report_fn:
                report_fn(f"Trascrizione {base_instrument.upper()} con YourMT3+ (Apache 2.0)...")
            return transcribe_with_yourmt3(wav_path, out_midi_path, base_instrument, cancel_event=cancel_event)
        except JobCancelledError:
            raise
        except Exception as exc:
            if base_instrument in ("guitar","piano"): raise RuntimeError(f"YourMT3+ fallito: {exc}") from exc
            print(f"[YourMT3+ fallback to FCPE+Onset] {exc}", flush=True)
            if report_fn:
                report_fn(f"YourMT3+ non disponibile ({exc}) — fallback FCPE + Onset...")
            return transcribe_with_fcpe_onset(wav_path, out_midi_path, base_instrument, tuning_preset, cancel_event=cancel_event)

    if report_fn:
        report_fn(f"Trascrizione {base_instrument.upper()} con FCPE + Onset...")
    return transcribe_with_fcpe_onset(wav_path, out_midi_path, base_instrument, tuning_preset, cancel_event=cancel_event)


def _classify_guitar_track_timbre(pm_inst) -> str:
    name = (getattr(pm_inst, "name", "") or "").lower()
    prog = int(getattr(pm_inst, "program", 27))
    if "acoustic" in name or "nylon" in name or "steel" in name or prog in (24, 25):
        return "guitar_acoustic"
    if "distort" in name or "overdrive" in name or "drive" in name or prog in (29, 30, 31):
        return "guitar_distorted"
    return "guitar_clean"


def guitar_treated_audio(meta, tab):
    """Legacy timbre children inherit provenance only if no explicit tag exists."""
    if not tab.startswith("guitar"): return False
    tags=meta.get("transcription_preprocessing") or {}
    tag=tags.get(tab, tags.get("guitar") if tab in ("guitar_clean","guitar_distorted","guitar_acoustic") else None)
    return bool(tag and tag!="Originale")


def _write_tab_outputs(
    tabs_dir: Path,
    tab_key: str,
    display_label: str,
    base_inst: str,
    midi_data,
    midi_instruments: Optional[list],
    bpm: int,
    tuning_preset: str,
    beats: Optional[list[float]],
    downbeats: Optional[list[float]],
    title: str,
    cleanup_options: Optional[dict] = None,
    sections: Optional[list[dict]] = None,
    bpm_multiplier: float = 1.0,
    downbeat_shift: int = 0,
    midi_offset_ms: int = 0,
):
    eff_bpm = max(30, min(300, int(round(bpm * (bpm_multiplier or 1.0)))))
    opts=dict(cleanup_options or {})
    if base_inst == "guitar" and not opts.get("guitar_audio_duration"):
        from guitar_timing import with_duration
        try: opts=with_duration(opts,json.loads((tabs_dir.parent/"meta.json").read_text(encoding="utf-8")))
        except (OSError,ValueError): pass
    if base_inst == "guitar":
        from guitar_cleanup import inspect_tail, stem_path, diagnostics, sidecar
        treated=bool(opts.get("guitar_treated_audio"))
        profile=opts.get("guitar_tail_profile")
        source=opts.pop("guitar_validation_source",None) or stem_path(tabs_dir.parent,tab_key)
        if treated:
            profile={"revision":1,"status":"treated_audio","cutoff_sec":None}
        elif profile is None:
            profile=inspect_tail(source)
        profile=dict(profile)
        # New sidecars record the corrected order. Existing saved notation keeps
        # its historical preview until the user regenerates it.
        profile['guard_order']=2
        from guitar_validation import inspect_notes, isolated_phrases, timbre_overlap
        if treated:
            profile["acoustic_validation"]={"status":"treated_audio","rejected":[]}
        elif opts.get("filter_ghost_notes",True):
            profile["acoustic_validation"]=inspect_notes(source,midi_data,midi_offset_ms,profile,midi_instruments)
        if tab_key == "guitar_distorted":
            profile["timbre_review"]=isolated_phrases(midi_data,midi_offset_ms,profile,midi_instruments)
        combined=opts.pop("guitar_combined_source",None) or tabs_dir/"guitar.mid"
        profile["timbre_overlap"]=timbre_overlap(midi_data,tab_key,midi_offset_ms,profile,midi_instruments,combined)
        from guitar_debleed import TABS as DEBLEED_TABS, inspect_pair, verify_first_attack
        if tab_key in DEBLEED_TABS:
            enabled=bool(opts.get("guitar_debleed_enabled",True) and opts.get("filter_ghost_notes",True))
            confirmed=opts.get("guitar_debleed_sync_confirmed")
            if treated:
                profile["debleed"]={"revision":2,"status":"treated_audio","enabled":enabled,"offset_ms":int(midi_offset_ms or 0),"rejected":[],"trimmed":[],"modulation_groups":[]}
            else:
                if confirmed is None:
                    # A nonzero/manual offset is a setting, not a sync proof.
                    confirmed=enabled and verify_first_attack(source,midi_data,midi_offset_ms,midi_instruments).get("confirmed",False)
                profile["debleed"]=inspect_pair(source,tab_key,midi_data,midi_offset_ms,midi_instruments,enabled=enabled,sync_confirmed=confirmed)
        if tab_key=="guitar_distorted" and opts.get("muscriptor_riff_engine"):
            from guitar_riff import inspect as inspect_riff
            if bpm_multiplier!=1.0 or downbeat_shift!=0:
                profile["riff_refinement"]={"status":"unsupported_grid"}
            else:
                proof,beats,downbeats=inspect_riff(source,midi_data,midi_instruments,combined,midi_offset_ms,beats,downbeats,bpm,opts,profile)
                profile["riff_refinement"]=proof
                if proof.get("grid_repairs") and sections:
                    # Only the derived distorted TAB changes; shared rhythm.json
                    # and the other instruments keep their existing anchors.
                    duration=opts.get("guitar_audio_duration")
                    grid,meter,_=build_sixteenth_timeline([t for t in beats if t<duration],[t for t in downbeats if t<duration],bpm,duration)
                    starts=list(grid[::meter*4])
                    sections=[dict(sec,bar=min(range(len(starts)),key=lambda j:abs(starts[j]-float(sec["start_sec"])))) if "start_sec" in sec else dict(sec) for sec in sections]
        opts["guitar_tail_profile"]=profile
        # Match the saved, shifted MIDI timeline. Do not shorten the shared grid.
        guard=diagnostics(profile,midi_data,midi_offset_ms,opts.get("guitar_audio_duration"),opts.get("filter_ghost_notes",True),midi_instruments)
    slots, beats_per_bar, total_steps, sync_points = map_notes_viterbi(
        midi_data,
        instrument=base_inst,
        bpm=bpm,
        tuning_preset=tuning_preset,
        beats=beats,
        downbeats=downbeats,
        midi_instruments=midi_instruments,
        cleanup_options=opts,
        bpm_multiplier=bpm_multiplier,
        downbeat_shift=downbeat_shift,
        midi_offset_ms=midi_offset_ms,
    )
    (tabs_dir / f"{tab_key}.atex").write_text(
        build_alphatex(slots, beats_per_bar, total_steps, base_inst, title, eff_bpm, tuning_preset, display_label, sections=sections),
        encoding="utf-8",
    )
    (tabs_dir / f"{tab_key}.txt").write_text(
        build_ascii_tab(slots, beats_per_bar, total_steps, base_inst, tuning_preset, sections=sections),
        encoding="utf-8",
    )
    (tabs_dir / f"{tab_key}.musicxml").write_text(
        build_musicxml(slots, beats_per_bar, total_steps, base_inst, title, eff_bpm, tuning_preset, display_label, sections=sections),
        encoding="utf-8",
    )
    (tabs_dir / f"{tab_key}.sync.json").write_text(
        json.dumps(sync_points, separators=(",", ":")),
        encoding="utf-8",
    )
    if base_inst == "guitar":
        if sync_points and sync_points[0]["millisecondOffset"]>0:
            guard["silent_intro_ms"]=sync_points[0]["millisecondOffset"]
        sidecar(tabs_dir / f"{tab_key}.mid").write_text(json.dumps(guard,indent=2),encoding="utf-8")


def _write_score_outputs(
    tabs_dir: Path,
    tab_key: str,
    display_label: str,
    base_inst: str,
    midi_data,
    bpm: int,
    beats: Optional[list[float]],
    downbeats: Optional[list[float]],
    title: str,
    transpose_cfg: Optional[dict] = None,
    cleanup_options: Optional[dict] = None,
    sections: Optional[list[dict]] = None,
    bpm_multiplier: float = 1.0,
    downbeat_shift: int = 0,
    midi_offset_ms: int = 0,
):
    eff_bpm = max(30, min(300, int(round(bpm * (bpm_multiplier or 1.0)))))
    shift = int(transpose_cfg.get("written_shift", 0)) if transpose_cfg else 0
    treble_slots, bass_slots, beats_per_bar, total_steps, sync_points = map_notes_score(
        midi_data,
        instrument=base_inst,
        bpm=bpm,
        transposition_shift=shift,
        beats=beats,
        downbeats=downbeats,
        cleanup_options=cleanup_options,
        bpm_multiplier=bpm_multiplier,
        downbeat_shift=downbeat_shift,
        midi_offset_ms=midi_offset_ms,
    )
    (tabs_dir / f"{tab_key}.atex").write_text(
        build_score_alphatex(treble_slots, bass_slots, beats_per_bar, total_steps, base_inst, title, eff_bpm, display_label, sections=sections),
        encoding="utf-8",
    )
    (tabs_dir / f"{tab_key}.txt").write_text(
        build_ascii_score(treble_slots, bass_slots, beats_per_bar, total_steps, base_inst, display_label, sections=sections),
        encoding="utf-8",
    )
    (tabs_dir / f"{tab_key}.musicxml").write_text(
        build_score_musicxml(
            treble_slots, bass_slots, beats_per_bar, total_steps, base_inst, title, eff_bpm, display_label, transpose_cfg, sections=sections
        ),
        encoding="utf-8",
    )
    (tabs_dir / f"{tab_key}.sync.json").write_text(
        json.dumps(sync_points, separators=(",", ":")),
        encoding="utf-8",
    )



def _resolve_cleanup_options(
    base: dict,
    filter_ghost_notes: Optional[bool] = None,
    suppress_octaves: Optional[bool] = None,
    merge_sustain: Optional[bool] = None,
    strum_grouping: Optional[bool] = None,
    detect_articulations: Optional[bool] = None,
    adaptive_quantization: Optional[bool] = None,
    smart_cleanup: Optional[bool] = None,
    guitar_riff_refinement: Optional[bool] = None,
) -> dict:
    return {
        "smart_cleanup": bool(base.get("smart_cleanup", False)) if smart_cleanup is None else bool(smart_cleanup),
        "guitar_riff_refinement": bool(base.get("guitar_riff_refinement", False)) if guitar_riff_refinement is None else bool(guitar_riff_refinement),
        "filter_ghost_notes": base.get("filter_ghost_notes", True) if filter_ghost_notes is None else bool(filter_ghost_notes),
        "suppress_octaves": base.get("suppress_octaves", True) if suppress_octaves is None else bool(suppress_octaves),
        "merge_sustain": base.get("merge_sustain", False) if merge_sustain is None else bool(merge_sustain),
        "strum_grouping": base.get("strum_grouping", True) if strum_grouping is None else bool(strum_grouping),
        "detect_articulations": False,
        "adaptive_quantization": base.get("adaptive_quantization", True) if adaptive_quantization is None else bool(adaptive_quantization),
    }


def _load_rhythm_data(song_dir: Path, meta: dict) -> tuple[Optional[list[float]], Optional[list[float]], list[dict]]:
    beats, downbeats = None, None
    sections = list(meta.get("sections") or [])
    rhythm_file = song_dir / "rhythm.json"
    if rhythm_file.exists():
        try:
            r_data = json.loads(rhythm_file.read_text(encoding="utf-8"))
            beats = r_data.get("beats")
            downbeats = r_data.get("downbeats")
            if not sections and r_data.get("sections"):
                sections = list(r_data.get("sections") or [])
        except Exception:
            pass
    from rhythm_engine import validate_beats, clean_times, valid_downbeats
    if validate_beats(beats):
        beats=clean_times(beats); downbeats=valid_downbeats(beats,downbeats)
    else:
        beats,downbeats=None,None
    return beats, downbeats, sections


def recover_library_rhythm(song_dir,meta,beats,downbeats,sections):
    """Recover only missing/invalid grids. Preserve valid grids and manual markers."""
    from rhythm_engine import (validate_beats,library_audio,track_librosa,
        adapt_manual_tempo,nominal_bpm,midi_grid_comparison,compatible_grids,first_bar_diagnostics,estimate_metric_phase)
    if validate_beats(beats):
        # If a previous recovery wrote rhythm but regeneration was interrupted,
        # restore its nominal tempo/source before rebuilding the remaining outputs.
        try:
            saved=json.loads((song_dir/"rhythm.json").read_text(encoding="utf-8"))
            diagnostic=saved.get("diagnostics") or {}
            if diagnostic.get("source") and diagnostic.get("bpm"):
                meta["bpm"]=int(diagnostic["bpm"])
                meta.setdefault("engines",{})["beat_tracker"]=diagnostic["source"]
                meta["rhythm_diagnostics"]=diagnostic
                meta["rhythm_recovery"]="ok"
        except (OSError,ValueError,TypeError,AttributeError):pass
        if meta.get("rhythm_revision")!=397 and not downbeats and not int(meta.get("downbeat_shift") or 0):
            try:
                mix,drums,_=library_audio(song_dir)
                diagnostics=meta.setdefault("rhythm_diagnostics",{})
                # Retry the actual downbeat model on the reconstructed mix, if installed.
                neural=None
                if mix is not None:
                    try:
                        from beat_this.inference import File2Beats
                        with tempfile.TemporaryDirectory(prefix="stemtab_meter_") as td:
                            src=Path(td)/"mix.wav"; sf.write(src,mix,22050,subtype="FLOAT")
                            nbpm,nb,nd,engine=analyze_rhythm(src,meta.get("rhythm_manual_bpm"),lambda *a:None)
                        if nd and compatible_grids(beats,nb): neural=(nbpm,nb,nd,engine)
                    except Exception as exc: diagnostics["downbeat_retry"]=str(exc)
                if neural:
                    bpm,beats,downbeats,engine=neural
                    meta["bpm"]=bpm
                    meta.setdefault("engines",{})["beat_tracker"]=engine
                    diagnostics.update(source=engine,bpm=bpm,downbeats_estimated=False,downbeats_verified=True)
                else:
                    phase=estimate_metric_phase(beats,mix,drums)
                    diagnostics["metric_phase"]=phase
                    if phase.get("downbeats"):
                        downbeats=phase["downbeats"]
                        diagnostics["downbeats_estimated"]=True
                path=song_dir/"rhythm.json"; backup=song_dir/"rhythm.pre397.json"
                if path.exists() and not backup.exists(): shutil.copy2(path,backup)
                meta["rhythm_revision"]=397
                return beats,downbeats,bool(downbeats)
            except Exception as exc:
                meta.setdefault("rhythm_diagnostics",{})["metric_phase"]={"error":str(exc)}
        meta["rhythm_revision"]=397
        return beats,downbeats,False
    if meta.get("rhythm_revision")==397:
        return beats,downbeats,False
    meta["rhythm_revision"]=397
    prior=int(meta.get("rhythm_manual_bpm") or meta.get("bpm") or 120)
    path=song_dir/"rhythm.json"
    try:
        mix,drums,used=library_audio(song_dir)
        if mix is None:raise ValueError("Nessuno stem primario utilizzabile")
        # Beat This on reconstructed mix, then Librosa timestamps. If no verified
        # downbeats and a drum stem exists, prefer its percussive beat grid provided
        # it agrees with the mix's pulse rate (do not guess a new metric level).
        with tempfile.TemporaryDirectory(prefix="stemtab_rhythm_") as td:
            src=Path(td)/"mix.wav"; sf.write(src,mix,22050,subtype="FLOAT")
            bpm,b,d,engine=analyze_rhythm(src,prior,lambda p,m:print(f"[Rhythm recovery] {m}",flush=True))
        if not d and drums is not None:
            try:
                db=track_librosa(drums,22050,prior)
                db,_=adapt_manual_tempo(db,None,prior)
                drum_bpm=nominal_bpm(db)
                if not validate_beats(b,len(mix)/22050) or compatible_grids(b,db):
                    b,d,bpm,engine=db,None,drum_bpm,"librosa (batteria; downbeat non verificati)"
            except Exception as exc:print(f"[Drum beat fallback] {exc}",flush=True)
        if not validate_beats(b,len(mix)/22050):raise ValueError("Nessuna griglia audio affidabile")
        try:old=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (ValueError,OSError):old={}
        if not isinstance(old,dict):old={}
        backup=song_dir/"rhythm.pre396.json"
        if path.exists() and not backup.exists():shutil.copy2(path,backup)
        diagnostics={"source":engine,"bpm":bpm,"beats":len(b),"downbeats_verified":bool(d),"stems":used,
          "midi_comparison":midi_grid_comparison(song_dir,b,meta.get("midi_offsets_ms")),
          **first_bar_diagnostics(b,d,bpm,meta.get("bpm_multiplier",1),meta.get("downbeat_shift",0))}
        if not d and not int(meta.get("downbeat_shift") or 0):
            phase=estimate_metric_phase(b,mix,drums)
            diagnostics["metric_phase"]=phase
            if phase.get("downbeats"):
                d=phase["downbeats"]
                diagnostics["downbeats_estimated"]=True
                diagnostics.update(first_bar_diagnostics(b,d,bpm,meta.get("bpm_multiplier",1),meta.get("downbeat_shift",0)))
        old.update(beats=b,downbeats=d,sections=sections or [],source=engine,diagnostics=diagnostics)
        # atomic write protects prior rhythm on interruption
        fd,tmp=tempfile.mkstemp(prefix=".rhythm_",suffix=".tmp",dir=song_dir)
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f:json.dump(old,f,separators=(",",":"))
            os.replace(tmp,path)
        finally:Path(tmp).unlink(missing_ok=True)
        meta["bpm"]=bpm
        meta.setdefault("engines",{})["beat_tracker"]=engine
        meta["rhythm_diagnostics"]=diagnostics
        meta["rhythm_recovery"]="ok"
        return b,d,True
    except Exception as exc:
        meta["rhythm_recovery"]="no_result"
        meta.setdefault("engines",{})["beat_tracker"]="BPM costante (ritmo non verificato)"
        meta["rhythm_diagnostics"]={"error":str(exc),"downbeats_verified":False}
        print(f"[Rhythm recovery] {exc}",flush=True)
        return beats,downbeats,False


def _write_guitar_timbre_splits(
    tabs_dir: Path,
    midi_data,
    bpm: int,
    g_tuning: str,
    beats: Optional[list[float]],
    downbeats: Optional[list[float]],
    title: str,
    cleanup_opts: dict,
    sections: Optional[list[dict]],
    bpm_multiplier: float,
    downbeat_shift: int,
    available_tabs: list[str],
    tab_labels: dict[str, str],
    tab_kinds: dict[str, str],
    midi_offset_ms: int = 0,
):
    """Se MuScriptor distingue più timbri chitarra (Pulita/Distorta/Acustica), salva tab e MIDI separati."""
    if len(getattr(midi_data, "instruments", [])) < 2:
        return []
    buckets: dict[str, list] = {}
    for pm_inst in midi_data.instruments:
        if getattr(pm_inst, "is_drum", False) or len(pm_inst.notes) < 8:
            continue
        t_key = _classify_guitar_track_timbre(pm_inst)
        buckets.setdefault(t_key, []).append(pm_inst)

    if len(buckets) < 2:
        return []

    for t_key, inst_group in buckets.items():
        t_label = FRIENDLY_TAB_LABELS.get(t_key, t_key)
        sub_pm = pretty_midi.PrettyMIDI()
        for g_inst in inst_group:
            sub_pm.instruments.append(g_inst)
        sub_pm.write(str(tabs_dir / f"{t_key}.mid"))

        _write_tab_outputs(
            tabs_dir=tabs_dir,
            tab_key=t_key,
            display_label=t_label,
            base_inst="guitar",
            midi_data=midi_data,
            midi_instruments=inst_group,
            bpm=bpm,
            tuning_preset=g_tuning,
            beats=beats,
            downbeats=downbeats,
            title=title,
            cleanup_options=cleanup_opts,
            sections=sections,
            bpm_multiplier=bpm_multiplier,
            downbeat_shift=downbeat_shift,
            midi_offset_ms=midi_offset_ms,
        )
        if t_key not in available_tabs:
            available_tabs.append(t_key)
        tab_labels[t_key] = t_label
        tab_kinds[t_key] = "tab"
    return list(buckets)


def process_song(
    input_path: Path,
    manual_bpm: Optional[int] = None,
    custom_title: Optional[str] = None,
    source_label: Optional[str] = None,
    quality_profile: Optional[str] = None,
    separator_engine: Optional[str] = None,
    transcriber_engine: Optional[str] = None,
    bass_tuning: Optional[str] = None,
    guitar_tuning: Optional[str] = None,
    trumpet_key: Optional[str] = None,
    sax_key: Optional[str] = None,
    selected_instruments: Optional[list[str]] = None,
    guitar_split_mode: Optional[str] = None,
    split_guitar_timbres: Optional[bool] = None,
    filter_ghost_notes: Optional[bool] = None,
    suppress_octaves: Optional[bool] = None,
    merge_sustain: Optional[bool] = None,
    strum_grouping: Optional[bool] = None,
    detect_articulations: Optional[bool] = None,
    adaptive_quantization: Optional[bool] = None,
    roformer_fp32: Optional[bool] = None,
    roformer_overlap_4: Optional[bool] = None,
    refine_bass_ensemble: Optional[bool] = None,
    dereverb_guitar: Optional[bool] = None,
    isolate_winds: Optional[bool] = None,
    keep_versions: Optional[bool] = None,
    selected_stems: Optional[list[str]] = None,
    create_backing_track: Optional[bool] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    def report(pct: int, msg: str):
        _check_cancel(cancel_event)
        print(f"[{pct:3d}%] {msg}", flush=True)
        if progress_cb:
            progress_cb(pct, msg)

    ensure_ffmpeg_in_path()
    cfg = load_config()
    profile = quality_profile or cfg.get("quality_profile", "ultra")
    b_tuning = bass_tuning or cfg.get("bass_tuning", "standard_4")
    g_tuning = guitar_tuning or cfg.get("guitar_tuning", "standard_6")
    t_key_preset = trumpet_key or cfg.get("trumpet_key", "bb")
    s_key_preset = sax_key or cfg.get("sax_key", "alto_eb")
    if selected_instruments is None:
        sel_insts = cfg.get("selected_instruments", [])
    else:
        sel_insts = selected_instruments
    sel_insts = [x for x in sel_insts if x in VALID_SELECTABLE_INSTRUMENTS]
    g_split = guitar_split_mode or cfg.get("guitar_split_mode", "none")
    split_timbres = cfg.get("split_guitar_timbres", True) if split_guitar_timbres is None else bool(split_guitar_timbres)
    cleanup_opts = _resolve_cleanup_options(
        cfg, filter_ghost_notes, suppress_octaves, merge_sustain, strum_grouping, detect_articulations, adaptive_quantization
    )
    use_fp32 = cfg.get("roformer_fp32", False) if roformer_fp32 is None else bool(roformer_fp32)
    use_ov4 = cfg.get("roformer_overlap_4", False) if roformer_overlap_4 is None else bool(roformer_overlap_4)
    use_bass_ens = cfg.get("refine_bass_ensemble", False) if refine_bass_ensemble is None else bool(refine_bass_ensemble)
    use_dereverb = cfg.get("dereverb_guitar", False) if dereverb_guitar is None else bool(dereverb_guitar)
    use_winds = cfg.get("isolate_winds", False) if isolate_winds is None else bool(isolate_winds)
    keep_vers = cfg.get("keep_versions", True) if keep_versions is None else bool(keep_versions)
    sel_stems = selected_stems if selected_stems else cfg.get("selected_stems", list(VALID_SELECTABLE_STEMS))
    sel_stems = [x for x in sel_stems if x in VALID_SELECTABLE_STEMS] or ["bass"]
    make_backing = cfg.get("create_backing_track", True) if create_backing_track is None else bool(create_backing_track)
    hf_token = (cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()

    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"File non trovato: {input_path}")

    title = clean_display_title(custom_title or input_path.stem)
    base_slug = slugify(title)
    version_num = 1
    if keep_vers and (LIBRARY_DIR / base_slug).exists():
        version_num = 2
        while (LIBRARY_DIR / f"{base_slug}_v{version_num}").exists():
            version_num += 1
        slug = f"{base_slug}_v{version_num}"
    else:
        slug = base_slug

    phase_timings = {}
    overall_started = time.perf_counter()
    final_song_dir = LIBRARY_DIR / slug
    with staged_song_dir(final_song_dir) as song_dir:
        stems_dir = song_dir / "stems"
        tabs_dir = song_dir / "tabs"
        stems_dir.mkdir(parents=True, exist_ok=True)
        tabs_dir.mkdir(parents=True, exist_ok=True)

        phase_started = time.perf_counter()
        bpm, beats, downbeats, beat_engine = analyze_rhythm(input_path, manual_bpm, report)
        phase_timings["rhythm"] = round(time.perf_counter()-phase_started,3)

        sep_eng = separator_engine or cfg.get("separator_engine")
        if sep_eng in ("bs_roformer", "demucs"):
            use_roformer = (sep_eng == "bs_roformer")
        else:
            use_roformer = profile in ("ultra", "high", "no_token")
        tr_mode=transcriber_engine or cfg.get("transcriber_engine", "dettato")
        want_muscriptor=tr_mode in ("muscriptor_large","muscriptor_medium")
        muscriptor_size="medium" if tr_mode=="muscriptor_medium" else "large"

        with tempfile.TemporaryDirectory(prefix="stemtab_work_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            safe_input = tmp_path / f"track_input{input_path.suffix.lower() or '.wav'}"
            shutil.copy2(input_path, safe_input)
            out_wav_dir = tmp_path / "stems_wav"
            out_wav_dir.mkdir()

            phase_started = time.perf_counter()
            stem_wavs, sep_engine = separate_stems(
                safe_input, out_wav_dir, use_roformer, report,
                roformer_fp32=use_fp32, roformer_overlap_4=use_ov4, cancel_event=cancel_event,
            )
            phase_timings["separation"] = round(time.perf_counter()-phase_started,3)
            phase_started = time.perf_counter()
            # Salva i WAV primari (lossless, fuori dal mixer e dal normale ZIP export).
            original_dir = song_dir / "original_stems"
            original_dir.mkdir(exist_ok=True)
            audio_warnings=[]
            primary_stats={}
            for name, wf in stem_wavs.items():
                _check_cancel(cancel_event)
                stats=inspect_audio(wf)  # invalid/NaN: stop before replacing old song
                primary_stats[name]={"rms_dbfs":round(stats.rms_db,2),"peak":stats.peak,
                                     "duration_sec":stats.frames/stats.samplerate}
                if stats.rms_db < -65:
                    audio_warnings.append(f"Stem {name}: silenzioso o molto debole (può essere assente nel mix).")
                atomic_copy(wf,original_dir/f"{name}.wav")
            phase_timings["original_wav_archive"] = round(time.perf_counter()-phase_started,3)
            ultra_tags=[]
            if use_bass_ens and "bass" in stem_wavs:
                start_time=time.perf_counter()
                refined,b_tag=_apply_bass_ensemble_refinement(safe_input,stem_wavs["bass"],tmp_path,report,cancel_event=cancel_event)
                phase_timings["bass_ensemble"] = round(time.perf_counter()-start_time,3)
                print(f"[Timing] Ensemble basso: {phase_timings['bass_ensemble']:.1f} s",flush=True)
                if b_tag:
                    stem_wavs["bass"]=refined
                    ultra_tags.append(b_tag)
                    atomic_copy(refined,song_dir/"processed_stems"/"bass.wav")
                else:
                    audio_warnings.append("Ensemble basso non valido/non disponibile; usato originale.")
            if ultra_tags:
                sep_engine=f"{sep_engine} + {' + '.join(ultra_tags)}"
            # Con fallback ritmico, la batteria può dare pulsazioni più stabili.
            # Non sostituire una griglia Beat This verificata; richiedi accordo di fase.
            if not downbeats and "drums" in stem_wavs and (not beats or beat_engine.startswith("librosa")):
                try:
                    from rhythm_engine import track_librosa,adapt_manual_tempo,nominal_bpm,compatible_grids,validate_beats
                    dy,dsr=librosa.load(str(stem_wavs["drums"]),sr=22050,mono=True)
                    candidate=track_librosa(dy,dsr,manual_bpm or bpm)
                    candidate,_=adapt_manual_tempo(candidate,None,manual_bpm)
                    if not validate_beats(beats) or compatible_grids(beats,candidate):
                        beats=candidate; bpm=nominal_bpm(beats)
                        beat_engine="librosa (batteria; downbeat non verificati)"
                except Exception as exc:print(f"[Drum beat fallback] {exc}",flush=True)
            metric_phase={}
            if beats and not downbeats:
                try:
                    from rhythm_engine import estimate_metric_phase
                    mix_y,_=librosa.load(str(safe_input),sr=22050,mono=True)
                    drum_y=librosa.load(str(stem_wavs["drums"]),sr=22050,mono=True)[0] if "drums" in stem_wavs else None
                    metric_phase=estimate_metric_phase(beats,mix_y,drum_y)
                    downbeats=metric_phase.get("downbeats")
                except Exception as exc:metric_phase={"error":str(exc)}
            # DeReverb e filtro fiati sono esclusivamente pre-MIDI; mai sul mixer.
            report(50, "Analisi struttura brano (Intro, Strofa, Ritornello)...")
            phase_started = time.perf_counter()
            sections = detect_song_sections(safe_input, stem_wavs, beats, downbeats, bpm)
            phase_timings["sections"] = round(time.perf_counter()-phase_started,3)

            guitar_split_wavs: dict[str, Path] = {}
            guitar_ai_info = None
            if g_split == "roformer_ai" and "guitar" in stem_wavs and "guitar" in sel_stems:
                from guitar_roformer import separate_saved, KEYS
                guitar_ai_info = separate_saved(song_dir, {}, lambda p,m: report(52,m), cancel_event)
                primary_stats.update(guitar_ai_info["stats"])
                guitar_split_wavs = {k:song_dir/"processed_stems"/f"{k}.wav" for k in KEYS}
                guitar_ai_info["default_view"] = "ai"
            if g_split in ("mid_side", "lr") and "guitar" in stem_wavs:
                report(52, f"Separazione stereo chitarra ({g_split.upper()})...")
                guitar_split_wavs = split_guitar_stereo(stem_wavs["guitar"], out_wav_dir, g_split)
                if guitar_split_wavs:
                    del stem_wavs["guitar"]
                    stem_wavs.update(guitar_split_wavs)
                    for key,path in guitar_split_wavs.items():
                        atomic_copy(path,song_dir/"processed_stems"/f"{key}.wav")

            # Filtra quali stem esportare in MP3 nel mixer (mantenendo stem_wavs intatto per la trascrizione)
            stems_to_export: dict[str, Path] = {}
            excluded_wavs: list[Path] = []
            for name, wf in stem_wavs.items():
                base_s = "guitar" if name.startswith("guitar_") else name
                if base_s in sel_stems:
                    stems_to_export[name] = wf
                else:
                    excluded_wavs.append(wf)

            if not stems_to_export:
                stems_to_export = dict(stem_wavs)
                excluded_wavs = []

            if make_backing and excluded_wavs:
                report(55, "Creazione traccia Base (altri strumenti)...")
                backing_wav = mix_wavs_to_backing(excluded_wavs, out_wav_dir / "backing.wav")
                if backing_wav:
                    stems_to_export["backing"] = backing_wav

            report(58, f"Codifica {len(stems_to_export)} tracce MP3 192 kbps su CPU ({sep_engine})...")
            phase_started = time.perf_counter()
            available_stems = []
            max_workers = min(len(stems_to_export), os.cpu_count() or 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(convert_wav_to_mp3, wf, stems_dir / f"{name}.mp3"): name
                    for name, wf in stems_to_export.items()
                }
                for fut in concurrent.futures.as_completed(futures):
                    available_stems.append(fut.result())

            phase_timings["encode_mp3"] = round(time.perf_counter()-phase_started,3)
            order = [
                "bass", "guitar", "guitar_lead", "guitar_rhythm",
                "guitar_left", "guitar_right", "piano", "drums", "vocals", "other", "backing",
            ]
            available_stems.sort(key=lambda s: order.index(s) if s in order else 99)

            # Costruisce la coda di trascrizione: (tab_key, base_inst, kind['tab'|'score'], preset, wav_src, display_label)
            transcribe_jobs: list[tuple[str, str, str, Optional[str], Path, str]] = []

            if "bass" in sel_insts and "bass" in stem_wavs:
                transcribe_jobs.append(("bass", "bass", "tab", b_tuning, stem_wavs["bass"], FRIENDLY_TAB_LABELS["bass"]))

            if "guitar" in sel_insts:
                if guitar_split_wavs:
                    for g_key, g_path in guitar_split_wavs.items():
                        transcribe_jobs.append(
                            (g_key, "guitar", "tab", g_tuning, g_path, FRIENDLY_TAB_LABELS.get(g_key, g_key))
                        )
                elif "guitar" in stem_wavs:
                    transcribe_jobs.append(
                        ("guitar", "guitar", "tab", g_tuning, stem_wavs["guitar"], FRIENDLY_TAB_LABELS["guitar"])
                    )

            if "piano" in sel_insts and "piano" in stem_wavs:
                transcribe_jobs.append(("piano", "piano", "score", None, stem_wavs["piano"], FRIENDLY_TAB_LABELS["piano"]))

            other_wav = stem_wavs.get("other") or safe_input
            if "trumpet" in sel_insts:
                tr_cfg = get_wind_transposition("trumpet", t_key_preset)
                lbl = f"Tromba ({tr_cfg['short']})"
                transcribe_jobs.append(("trumpet", "trumpet", "score", t_key_preset, other_wav, lbl))

            if "sax" in sel_insts:
                sx_cfg = get_wind_transposition("sax", s_key_preset)
                lbl = f"Sax ({sx_cfg['short']})"
                transcribe_jobs.append(("sax", "sax", "score", s_key_preset, other_wav, lbl))

            available_tabs: list[str] = []
            transcriber_by_tab={}
            tab_labels: dict[str, str] = {}
            tab_kinds: dict[str, str] = {}
            trans_engine_used = "Non ancora trascritto" if not transcribe_jobs else "Commerciale Pro (FCPE / YourMT3+)"
            notes_warning = None

            n_jobs = max(1, len(transcribe_jobs))
            pre_midi_cache={}
            preprocessing={}
            for idx, (tab_key, base_inst, kind, preset, wav_src, label) in enumerate(transcribe_jobs):
                job_started = time.perf_counter()
                pct = 65 + int((idx / n_jobs) * 28)
                def prep_report(_p,msg):
                    report(pct,msg)
                treatment="dereverb" if base_inst=="guitar" and use_dereverb else ("winds" if base_inst in ("trumpet","sax") and use_winds else None)
                tag=""
                if treatment:
                    cache_key=(treatment,str(wav_src))
                    if cache_key not in pre_midi_cache:
                        if treatment=="dereverb":
                            pre_midi_cache[cache_key]=apply_dereverb_to_wav(wav_src,tmp_path,prep_report,cancel_event=cancel_event)
                        else:
                            pre_midi_cache[cache_key]=isolate_winds_from_other(wav_src,tmp_path,prep_report,cancel_event=cancel_event)
                    wav_src,tag=pre_midi_cache[cache_key]
                    if not tag:
                        audio_warnings.append(f"{label}: pretrattamento non valido/non disponibile; usato originale.")
                preprocessing[tab_key]=tag or "Originale"
                midi_out = tabs_dir / f"{tab_key}.mid"
                midi_data = None

                if want_muscriptor:
                    if not hf_token: raise ValueError("Token HF necessario per MuScriptor.")
                    report(pct, f"Trascrizione {label.upper()} con MuScriptor ({muscriptor_size})...")
                    midi_data, trans_engine_used = transcribe_with_muscriptor(wav_src,midi_out,base_inst,muscriptor_size,hf_token,cancel_event=cancel_event)
                else:
                    midi_data, trans_engine_used = transcribe_commercial_dispatch(wav_src,midi_out,base_inst,preset,tr_mode,report_fn=lambda m:report(pct+2,m),cancel_event=cancel_event)
                transcriber_by_tab[tab_key]=trans_engine_used

                if kind == "tab":
                    report(pct + 4, f"Pulizia note, Viterbi DP e MusicXML ({label})...")
                    _write_tab_outputs(
                        tabs_dir=tabs_dir,
                        tab_key=tab_key,
                        display_label=label,
                        base_inst=base_inst,
                        midi_data=midi_data,
                        midi_instruments=None,
                        bpm=bpm,
                        tuning_preset=preset or "standard_6",
                        beats=beats,
                        downbeats=downbeats,
                        title=title,
                        cleanup_options=options_for_engine(dict(cleanup_opts,guitar_audio_duration=primary_stats.get("guitar",{}).get("duration_sec"),guitar_treated_audio=bool(tag) and base_inst=="guitar"), trans_engine_used),
                        sections=sections,
                    )
                else:
                    report(pct + 4, f"Scrittura pentagramma sincronizzato e MusicXML ({label})...")
                    tr_cfg = get_wind_transposition(base_inst, preset) if base_inst in ("trumpet", "sax") else None
                    _write_score_outputs(
                        tabs_dir=tabs_dir,
                        tab_key=tab_key,
                        display_label=label,
                        base_inst=base_inst,
                        midi_data=midi_data,
                        bpm=bpm,
                        beats=beats,
                        downbeats=downbeats,
                        title=title,
                        transpose_cfg=tr_cfg,
                        cleanup_options=cleanup_opts,
                        sections=sections,
                    )

                phase_timings[f"transcribe_{tab_key}"] = round(time.perf_counter()-job_started,3)
                available_tabs.append(tab_key)
                tab_labels[tab_key] = label
                tab_kinds[tab_key] = kind

                if base_inst == "guitar" and tab_key == "guitar" and split_timbres and trans_engine_used.startswith("MuScriptor"):
                    created_splits=_write_guitar_timbre_splits(
                        tabs_dir, midi_data, bpm, g_tuning, beats, downbeats, title,
                        dict(cleanup_opts,guitar_audio_duration=primary_stats.get("guitar",{}).get("duration_sec"),guitar_treated_audio=bool(tag)), sections, 1.0, 0, available_tabs, tab_labels, tab_kinds,
                    )
                    for key in created_splits: preprocessing[key]=preprocessing[tab_key]

        for key in available_tabs:
            if key.startswith("guitar_") and key not in transcriber_by_tab:
                transcriber_by_tab[key]=transcriber_by_tab.get("guitar",trans_engine_used)

        phase_timings["total_before_commit"] = round(time.perf_counter()-overall_started,3)
        print(f"[Timing] {json.dumps(phase_timings)}",flush=True)
        created_at_str = datetime.now().strftime("%d/%m %H:%M")
        from rhythm_engine import first_bar_diagnostics, midi_grid_comparison
        rhythm_diagnostics={"source":beat_engine,"bpm":bpm,"beats":len(beats or []),"downbeats_verified":bool(downbeats) and not bool(metric_phase.get("downbeats")),"downbeats_estimated":bool(metric_phase.get("downbeats")),"metric_phase":metric_phase,
                            **first_bar_diagnostics(beats,downbeats,bpm)}
        if beats and available_tabs:
            rhythm_diagnostics["midi_comparison"]=midi_grid_comparison(song_dir,beats)
        meta = {
            "slug": slug,
            "base_slug": base_slug,
            "version": version_num,
            "created_at": created_at_str,
            "profile": profile,
            "cleanup_options": cleanup_opts,
            "roformer_fp32": use_fp32,
            "dereverb_guitar": use_dereverb,
            "isolate_winds": use_winds,
            "audio_integrity": primary_stats,
            **({"guitar_ai":guitar_ai_info} if guitar_ai_info else {}),
            "phase_timings_sec": phase_timings,
            "audio_warnings": list(dict.fromkeys(audio_warnings)),
            "transcription_preprocessing": preprocessing,
            "transcriber_by_tab":transcriber_by_tab,
            "midi_offsets_ms": {},
            "notation_revision": 3100,
            "rhythm_revision": 397 if beats else 0,
            "rhythm_manual_bpm": manual_bpm,
            "rhythm_diagnostics": rhythm_diagnostics,
            "sections_checked": bool(sections),
            "sections_source": "auto" if sections else None,
            "title": title,
            "bpm": bpm,
            "bpm_multiplier": 1.0,
            "downbeat_shift": 0,
            "sections": sections,
            "source": source_label or "file",
            "stems": available_stems,
            "tabs": available_tabs,
            "tab_labels": tab_labels,
            "tab_kinds": tab_kinds,
            "tunings": {
                "bass": b_tuning,
                "guitar": g_tuning,
                "trumpet": t_key_preset,
                "sax": s_key_preset,
            },
            "engines": {
                "separator": sep_engine + (f" + {g_split.upper()}" if guitar_split_wavs else ""),
                "transcriber": trans_engine_used,
                "beat_tracker": beat_engine,
                "fingering": "Viterbi DP v2 + Score",
            },
            "warning": notes_warning,
        }
        (song_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (song_dir / "rhythm.json").write_text(
            json.dumps({"beats": beats, "downbeats": downbeats, "sections": sections, "source": beat_engine,"diagnostics":rhythm_diagnostics}, separators=(",", ":")),
            encoding="utf-8",
        )
        done_msg = f"Completato! '{title}' ({meta['engines']['separator']})" if not available_tabs else f"Completato! '{title}' ({meta['engines']['separator']} + {trans_engine_used})"
        if notes_warning:
            done_msg += f" — Nota: {notes_warning}"
        if audio_warnings:
            done_msg += f" — {len(set(audio_warnings))} avviso/i audio (vedi dettagli brano)."
        _check_cancel(cancel_event)
    from first_transcription import preserve_first
    preserve_first(final_song_dir, meta)
    report(100, done_msg)
    return meta



def _normalize_sections_with_timing(
    raw_sections: list[dict],
    beats: Optional[list[float]],
    downbeats: Optional[list[float]],
    bpm: int,
    bpm_multiplier: float = 1.0,
    downbeat_shift: int = 0,
    fallback_duration: float = 180.0,
) -> list[dict]:
    """Ordina le sezioni per battuta e ricalcola start_sec / end_sec coerenti con la griglia ritmica."""
    from tab_engine import build_sixteenth_timeline

    cleaned = []
    for item in raw_sections:
        if not isinstance(item, dict):
            continue
        lbl = str(item.get("label", "")).strip()[:40]
        if not lbl:
            continue
        try:
            bar = max(0, int(item.get("bar", 0)))
        except Exception:
            bar = 0
        cleaned.append({"label": lbl, "bar": bar})

    if not cleaned:
        return []

    cleaned.sort(key=lambda x: x["bar"])
    # Deduplica eventuali sezioni sulla stessa battuta (mantiene l'ultima modifica)
    dedup: dict[int, dict] = {}
    for c in cleaned:
        dedup[c["bar"]] = c
    ordered = [dedup[k] for k in sorted(dedup.keys())]

    max_bar = ordered[-1]["bar"] + 8
    est_max_time = max(fallback_duration, max_bar * (60.0 / max(30.0, bpm * (bpm_multiplier or 1.0))) * 4.0)
    grid_times, bpb, total_steps = build_sixteenth_timeline(
        beats, downbeats, bpm, est_max_time,
        bpm_multiplier=bpm_multiplier, downbeat_shift=downbeat_shift,
    )
    spb = bpb * 4

    def bar_to_sec(b_idx: int) -> float:
        st = b_idx * spb
        if 0 <= st < len(grid_times):
            return max(0.0, round(float(grid_times[st]), 2))
        bar_dur = (60.0 / max(30.0, bpm * (bpm_multiplier or 1.0))) * bpb
        return max(0.0, round(b_idx * bar_dur, 2))

    result = []
    for i, sec in enumerate(ordered):
        s_sec = bar_to_sec(sec["bar"])
        if i + 1 < len(ordered):
            e_sec = bar_to_sec(ordered[i + 1]["bar"])
        else:
            e_sec = max(s_sec + 0.01, round(fallback_duration, 2))
        result.append({
            "label": sec["label"],
            "bar": sec["bar"],
            "start_sec": s_sec,
            "end_sec": max(s_sec + 0.01, e_sec),
        })
    return result


def regenerate_song_tabs(
    slug: str,
    filter_ghost_notes: Optional[bool] = None,
    suppress_octaves: Optional[bool] = None,
    merge_sustain: Optional[bool] = None,
    strum_grouping: Optional[bool] = None,
    detect_articulations: Optional[bool] = None,
    adaptive_quantization: Optional[bool] = None,
    bass_tuning: Optional[str] = None,
    guitar_tuning: Optional[str] = None,
    trumpet_key: Optional[str] = None,
    sax_key: Optional[str] = None,
    bpm_multiplier: Optional[float] = None,
    downbeat_shift: Optional[int] = None,
    sections: Optional[list[dict]] = None,
    midi_offset_tab: Optional[str] = None,
    midi_offset_ms: Optional[int] = None,
    smart_cleanup: Optional[bool] = None,
    auto_prepare: bool = False,
    auto_sections: bool = False,
    guitar_riff_refinement: Optional[bool] = None,
    guitar_riff_confirm_offset_ms: Optional[int] = None,
) -> dict:
    """
    Rigenera tutte le tablature e gli spartiti di un brano
    già in libreria rileggendo i file .mid salvati, senza ripetere BS-RoFormer o MuScriptor.
    """
    song_dir = LIBRARY_DIR / slug
    meta_file = song_dir / "meta.json"
    tabs_dir = song_dir / "tabs"
    if not meta_file.exists():
        raise FileNotFoundError(f"Brano '{slug}' non trovato in libreria.")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    cleanup_opts = _resolve_cleanup_options(
        meta.get("cleanup_options") or {},
        filter_ghost_notes, suppress_octaves, merge_sustain, strum_grouping, detect_articulations, adaptive_quantization,
        True if auto_prepare and smart_cleanup is None and "smart_cleanup" not in (meta.get("cleanup_options") or {}) else smart_cleanup,
        guitar_riff_refinement,
    )

    old_tunings = meta.get("tunings") or {}
    b_tuning = bass_tuning or old_tunings.get("bass", "standard_4")
    g_tuning = guitar_tuning or old_tunings.get("guitar", "standard_6")
    t_key_preset = trumpet_key or old_tunings.get("trumpet", "bb")
    s_key_preset = sax_key or old_tunings.get("sax", "alto_eb")

    rhythm_file = song_dir / "rhythm.json"
    beats, downbeats, existing_sections = _load_rhythm_data(song_dir, meta)
    beats,downbeats,rhythm_recovered=recover_library_rhythm(song_dir,meta,beats,downbeats,existing_sections)

    eff_mult = float(bpm_multiplier) if bpm_multiplier in (0.5, 1.0, 2.0) else float(meta.get("bpm_multiplier", 1.0))
    eff_shift = int(downbeat_shift) if downbeat_shift is not None else int(meta.get("downbeat_shift", 0))

    title = meta.get("title", slug)
    bpm = int(meta.get("bpm", 120))

    if sections is None and (auto_sections or (auto_prepare and not existing_sections and not meta.get("sections_checked"))):
        try:
            proposed = detect_library_sections(song_dir, dict(meta,bpm_multiplier=eff_mult,downbeat_shift=eff_shift), beats, downbeats)
        except Exception as exc:
            print(f"[Sezioni] {exc}", flush=True)
            proposed = []
        meta["sections_checked"] = True
        meta["sections_last_attempt"] = "ok" if proposed else "no_result"
        if proposed:
            existing_sections = proposed
            meta["sections"] = proposed
            meta["sections_source"] = "auto"
    if sections is not None:
        meta["sections_checked"] = True
        meta["sections_source"] = "manual"
        old_secs = meta.get("sections") or []
        fallback_dur = float(old_secs[-1].get("end_sec",0)) if old_secs else (float(beats[-1])+60/max(30,bpm) if beats else 180.0)
        sections = _normalize_sections_with_timing(
            sections, beats, downbeats, bpm,
            bpm_multiplier=eff_mult, downbeat_shift=eff_shift,
            fallback_duration=fallback_dur,
        )
        meta["sections"] = sections
    else:
        sections = existing_sections
        if sections:
            # L'ancora dei marker è l'audio, anche quando il numero di battute cambia.
            duration = max([float(sec.get("end_sec",0)) for sec in sections] + [1.0])
            grid,meter,_=build_sixteenth_timeline(beats,downbeats,bpm,duration,bpm_multiplier=eff_mult,downbeat_shift=eff_shift)
            bar_times=list(grid[::meter*4])
            remapped=[]
            for sec in sections:
                if "start_sec" in sec:
                    bar=min(range(len(bar_times)),key=lambda i:abs(bar_times[i]-float(sec["start_sec"])))
                else:
                    bar=int(sec.get("bar",0))
                remapped.append({"label":sec.get("label",""),"bar":bar})
            sections=_normalize_sections_with_timing(remapped,beats,downbeats,bpm,eff_mult,eff_shift,duration)
            meta["sections"]=sections
    midi_offsets=dict(meta.get("midi_offsets_ms") or {})
    old_riff_offset=int(midi_offsets.get("guitar_distorted",0))
    if guitar_riff_confirm_offset_ms is not None and (midi_offset_tab!="guitar_distorted" or int(guitar_riff_confirm_offset_ms)!=old_riff_offset or (midi_offset_ms is not None and int(midi_offset_ms)!=old_riff_offset)):
        raise ValueError("Prima applica il nuovo offset, ascolta e poi conferma Smart Riff.")
    if midi_offset_ms is not None:
        if midi_offset_tab not in meta.get("tabs",[]):
            raise ValueError("Seleziona una tablatura valida per l'offset MIDI.")
        midi_offsets[midi_offset_tab]=max(-2000,min(2000,int(midi_offset_ms)))
    sync_results=dict(meta.get("auto_sync_results") or {})
    from midi_sync import load_sync_cache
    tab_labels = dict(meta.get("tab_labels") or {})
    tab_kinds = dict(meta.get("tab_kinds") or {})

    for tab_key in meta.get("tabs", []):
        midi_path = tabs_dir / f"{tab_key}.mid"
        if not midi_path.exists():
            continue
        midi_data = pretty_midi.PrettyMIDI(str(midi_path))
        treated=guitar_treated_audio(meta,tab_key)
        cached=load_sync_cache(tabs_dir / f"{tab_key}.slides.json",midi_path)
        if cached.get("diagnostics") and tab_key not in sync_results:
            sync_results[tab_key]=cached["diagnostics"]
            if auto_prepare and not treated and tab_key not in midi_offsets and cached["diagnostics"].get("auto_safe"):
                midi_offsets[tab_key]=cached["diagnostics"]["offset_ms"]
        if auto_prepare and tab_key not in midi_offsets and tab_key not in sync_results:
            try:
                from midi_sync import estimate_song_offset
                result=estimate_song_offset(song_dir,tab_key,smart_cleanup=True,detect_slides=False)
                sync_results[tab_key]=result
                if result.get("auto_safe") and not treated:
                    midi_offsets[tab_key]=result["offset_ms"]
            except Exception as exc:
                sync_results[tab_key]={"auto_safe":False,"error":str(exc)}
        if tab_key in sync_results:
            sync_results[tab_key].pop("acoustic_slides",None)
            if treated:
                sync_results[tab_key]["auto_safe"]=False
                sync_results[tab_key]["confidence"]="da verificare (audio trattato)"
            if auto_prepare and tab_key not in midi_offsets and sync_results[tab_key].get("auto_safe"):
                midi_offsets[tab_key]=int(sync_results[tab_key]["offset_ms"])

        if tab_key == "bass":
            base_inst, kind, preset = "bass", "tab", b_tuning
            label = tab_labels.get(tab_key, FRIENDLY_TAB_LABELS["bass"])
        elif tab_key.startswith("guitar"):
            base_inst, kind, preset = "guitar", "tab", g_tuning
            label = tab_labels.get(tab_key, FRIENDLY_TAB_LABELS.get(tab_key, tab_key))
        elif tab_key == "piano":
            base_inst, kind, preset = "piano", "score", None
            label = tab_labels.get(tab_key, FRIENDLY_TAB_LABELS["piano"])
        elif tab_key == "trumpet":
            base_inst, kind, preset = "trumpet", "score", t_key_preset
            tr_cfg = get_wind_transposition("trumpet", t_key_preset)
            label = f"Tromba ({tr_cfg['short']})"
        elif tab_key == "sax":
            base_inst, kind, preset = "sax", "score", s_key_preset
            sx_cfg = get_wind_transposition("sax", s_key_preset)
            label = f"Sax ({sx_cfg['short']})"
        else:
            continue

        if kind == "tab":
            tab_opts=options_for_engine(dict(cleanup_opts,guitar_treated_audio=guitar_treated_audio(meta,tab_key)), (meta.get("transcriber_by_tab") or {}).get(tab_key, ""))
            if tab_key=="guitar_distorted":
                from guitar_riff import authorize,eligible
                from guitar_cleanup import stem_path
                tab_opts["guitar_riff_authorized"]=authorize(meta,midi_path,stem_path(song_dir,tab_key),tabs_dir/"guitar.mid",
                    int(midi_offsets.get(tab_key,0)),old_riff_offset,guitar_riff_confirm_offset_ms,eligible(tab_key,tab_opts))
            _write_tab_outputs(
                tabs_dir=tabs_dir,
                tab_key=tab_key,
                display_label=label,
                base_inst=base_inst,
                midi_data=midi_data,
                midi_instruments=None,
                bpm=bpm,
                tuning_preset=preset or "standard_6",
                beats=beats,
                downbeats=downbeats,
                title=title,
                cleanup_options=tab_opts,
                sections=sections,
                bpm_multiplier=eff_mult,
                downbeat_shift=eff_shift,
                midi_offset_ms=int(midi_offsets.get(tab_key,0)),
            )
            if tab_key=="guitar_distorted":
                from guitar_cleanup import load
                from guitar_riff import summary
                meta["guitar_riff_result"]=summary(load(midi_path).get("riff_refinement"))
        else:
            tr_cfg = get_wind_transposition(base_inst, preset) if base_inst in ("trumpet", "sax") else None
            _write_score_outputs(
                tabs_dir=tabs_dir,
                tab_key=tab_key,
                display_label=label,
                base_inst=base_inst,
                midi_data=midi_data,
                bpm=bpm,
                beats=beats,
                downbeats=downbeats,
                title=title,
                transpose_cfg=tr_cfg,
                cleanup_options=cleanup_opts,
                sections=sections,
                bpm_multiplier=eff_mult,
                downbeat_shift=eff_shift,
                midi_offset_ms=int(midi_offsets.get(tab_key,0)),
            )
        tab_labels[tab_key] = label
        tab_kinds[tab_key] = kind

    meta["notation_revision"] = 3100
    meta["cleanup_options"] = cleanup_opts
    meta["midi_offsets_ms"] = midi_offsets
    meta["auto_sync_results"] = sync_results
    meta["bpm_multiplier"] = eff_mult
    meta["downbeat_shift"] = eff_shift
    meta["tunings"] = {
        "bass": b_tuning,
        "guitar": g_tuning,
        "trumpet": t_key_preset,
        "sax": s_key_preset,
    }
    meta["tab_labels"] = tab_labels
    meta["tab_kinds"] = tab_kinds
    try:r_data=json.loads(rhythm_file.read_text(encoding="utf-8")) if rhythm_file.exists() else {}
    except (OSError,ValueError):r_data={}
    if not isinstance(r_data,dict):r_data={}
    r_data.update(beats=beats,downbeats=downbeats,sections=sections or [])
    from rhythm_engine import first_bar_diagnostics, midi_grid_comparison
    diagnostic=dict(meta.get("rhythm_diagnostics") or {})
    diagnostic.update(source=(meta.get("engines") or {}).get("beat_tracker","BPM costante"),bpm=bpm,beats=len(beats or []),downbeats_verified=bool(downbeats) and not diagnostic.get("downbeats_estimated",False),**first_bar_diagnostics(beats,downbeats,bpm,eff_mult,eff_shift))
    if beats and meta.get("tabs"):
        diagnostic["midi_comparison"]=midi_grid_comparison(song_dir,beats,midi_offsets)
    meta["rhythm_diagnostics"]=diagnostic
    r_data["source"]=diagnostic["source"]
    r_data["diagnostics"]=diagnostic
    rhythm_file.write_text(json.dumps(r_data,separators=(",",":")),encoding="utf-8")
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta



def transcribe_instrument_for_song(
    slug: str,
    instrument: str,
    quality_profile: Optional[str] = None,
    transcriber_engine: Optional[str] = None,
    bass_tuning: Optional[str] = None,
    guitar_tuning: Optional[str] = None,
    trumpet_key: Optional[str] = None,
    sax_key: Optional[str] = None,
    split_guitar_timbres: Optional[bool] = None,
    filter_ghost_notes: Optional[bool] = None,
    suppress_octaves: Optional[bool] = None,
    merge_sustain: Optional[bool] = None,
    strum_grouping: Optional[bool] = None,
    detect_articulations: Optional[bool] = None,
    adaptive_quantization: Optional[bool] = None,
    dereverb_guitar: Optional[bool] = None,
    isolate_winds: Optional[bool] = None,
    auto_sync: bool = False,
    guitar_audio_source: str = "standard",
    smart_cleanup: Optional[bool] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """
    Trascrive on-demand un singolo strumento (bass, guitar, piano, trumpet, sax)
    partendo dagli stem MP3 già separati nella libreria, senza ripetere BS-RoFormer né Beat This!.
    """
    def report(pct: int, msg: str):
        _check_cancel(cancel_event)
        print(f"[{pct:3d}%] {msg}", flush=True)
        if progress_cb:
            progress_cb(pct, msg)

    ensure_ffmpeg_in_path()
    if instrument not in VALID_SELECTABLE_INSTRUMENTS:
        raise ValueError(f"Strumento non supportato: {instrument}")

    song_dir = LIBRARY_DIR / slug
    meta_file = song_dir / "meta.json"
    stems_dir = song_dir / "stems"
    tabs_dir = song_dir / "tabs"
    tabs_dir.mkdir(parents=True, exist_ok=True)
    if not meta_file.exists():
        raise FileNotFoundError(f"Brano '{slug}' non trovato in libreria.")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    cfg = load_config()

    tr_eng = transcriber_engine or cfg.get("transcriber_engine", "dettato")
    if tr_eng == "basic_pitch":
        tr_eng = "commercial_auto"
    if tr_eng == "muscriptor_large":
        want_muscriptor, muscriptor_size, commercial_mode = True, "large", "commercial_auto"
    elif tr_eng == "muscriptor_medium":
        want_muscriptor, muscriptor_size, commercial_mode = True, "medium", "commercial_auto"
    elif tr_eng in ("commercial_auto", "fcpe_onset", "pyin_onset", "yourmt3", "hybrid_pro", "dettato"):
        want_muscriptor, muscriptor_size, commercial_mode = False, "medium", tr_eng
    else:
        want_muscriptor, muscriptor_size, commercial_mode = False, "medium", "commercial_auto"
    from dettato_engine import resolve_engine
    resolve_engine(tr_eng, instrument)
    hf_token = (cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()
    use_dereverb = bool(cfg.get("dereverb_guitar",False)) if dereverb_guitar is None else bool(dereverb_guitar)
    use_winds = bool(cfg.get("isolate_winds",False)) if isolate_winds is None else bool(isolate_winds)

    old_tunings = meta.get("tunings") or {}
    b_tuning = bass_tuning or old_tunings.get("bass") or cfg.get("bass_tuning", "standard_4")
    g_tuning = guitar_tuning or old_tunings.get("guitar") or cfg.get("guitar_tuning", "standard_6")
    t_key_preset = trumpet_key or old_tunings.get("trumpet") or cfg.get("trumpet_key", "bb")
    s_key_preset = sax_key or old_tunings.get("sax") or cfg.get("sax_key", "alto_eb")
    split_timbres = cfg.get("split_guitar_timbres", True) if split_guitar_timbres is None else bool(split_guitar_timbres)

    cleanup_opts = _resolve_cleanup_options(
        meta.get("cleanup_options") or {},
        filter_ghost_notes, suppress_octaves, merge_sustain, strum_grouping, detect_articulations, adaptive_quantization, smart_cleanup,
    )

    beats, downbeats, sections = _load_rhythm_data(song_dir, meta)
    if meta.get("rhythm_revision")!=397:
        meta=regenerate_song_tabs(slug,auto_prepare=False)
        beats,downbeats,sections=_load_rhythm_data(song_dir,meta)
    audio_warnings = list(meta.get("audio_warnings") or [])
    preprocessing = dict(meta.get("transcription_preprocessing") or {})
    # Freeze legacy child provenance before replacing the parent's tag.
    if "guitar" in preprocessing:
        for key in ("guitar_clean","guitar_distorted","guitar_acoustic"):
            if key in (meta.get("tabs") or []):preprocessing.setdefault(key,preprocessing["guitar"])
    timings = dict(meta.get("phase_timings_sec") or {})
    midi_offsets = dict(meta.get("midi_offsets_ms") or {})
    sync_results = dict(meta.get("auto_sync_results") or {})
    eff_mult = float(meta.get("bpm_multiplier", 1.0))
    eff_shift = int(meta.get("downbeat_shift", 0))

    # Trova gli stem MP3 sorgente già presenti sul disco
    sources_to_run: list[tuple[str, str, str, Optional[str], Path, str]] = []
    if instrument == "bass":
        mp3 = stems_dir / "bass.mp3"
        if not mp3.exists():
            raise FileNotFoundError("Stem 'Basso' non presente in questa versione del brano.")
        sources_to_run.append(("bass", "bass", "tab", b_tuning, mp3, FRIENDLY_TAB_LABELS["bass"]))
    elif instrument == "guitar":
        if guitar_audio_source in ("ai", "ai_lead", "ai_rhythm"):
            from guitar_roformer import ready, KEYS
            if not ready(song_dir,meta): raise ValueError("Genera prima gli STEM RoFormer AI.")
            chosen = KEYS if guitar_audio_source=="ai" else ("guitar_"+guitar_audio_source,)
            for key in chosen:
                sources_to_run.append((key,"guitar","tab",g_tuning,stems_dir/f"{key}.mp3",FRIENDLY_TAB_LABELS[key]))
        elif (stems_dir / "guitar_lead.mp3").exists() and (stems_dir / "guitar_rhythm.mp3").exists():
            sources_to_run.append(("guitar_lead", "guitar", "tab", g_tuning, stems_dir / "guitar_lead.mp3", FRIENDLY_TAB_LABELS["guitar_lead"]))
            sources_to_run.append(("guitar_rhythm", "guitar", "tab", g_tuning, stems_dir / "guitar_rhythm.mp3", FRIENDLY_TAB_LABELS["guitar_rhythm"]))
        elif (stems_dir / "guitar_left.mp3").exists() and (stems_dir / "guitar_right.mp3").exists():
            sources_to_run.append(("guitar_left", "guitar", "tab", g_tuning, stems_dir / "guitar_left.mp3", FRIENDLY_TAB_LABELS["guitar_left"]))
            sources_to_run.append(("guitar_right", "guitar", "tab", g_tuning, stems_dir / "guitar_right.mp3", FRIENDLY_TAB_LABELS["guitar_right"]))
        elif (stems_dir / "guitar.mp3").exists():
            sources_to_run.append(("guitar", "guitar", "tab", g_tuning, stems_dir / "guitar.mp3", FRIENDLY_TAB_LABELS["guitar"]))
        else:
            raise FileNotFoundError("Stem 'Chitarra' non presente in questa versione del brano (esporta 'Tutti (6)' negli stem per trascriverla dopo).")
    elif instrument == "piano":
        mp3 = stems_dir / "piano.mp3"
        if not mp3.exists():
            raise FileNotFoundError("Stem 'Piano' non presente in questa versione del brano.")
        sources_to_run.append(("piano", "piano", "score", None, mp3, FRIENDLY_TAB_LABELS["piano"]))
    elif instrument in ("trumpet", "sax"):
        mp3 = stems_dir / "other.mp3"
        if not mp3.exists():
            raise FileNotFoundError("Stem 'Altro / Fiati' non presente in questa versione del brano.")
        if instrument == "trumpet":
            tr_cfg = get_wind_transposition("trumpet", t_key_preset)
            sources_to_run.append(("trumpet", "trumpet", "score", t_key_preset, mp3, f"Tromba ({tr_cfg['short']})"))
        else:
            sx_cfg = get_wind_transposition("sax", s_key_preset)
            sources_to_run.append(("sax", "sax", "score", s_key_preset, mp3, f"Sax ({sx_cfg['short']})"))

    title = meta.get("title", slug)
    bpm = int(meta.get("bpm", 120))
    available_tabs = list(meta.get("tabs") or [])
    tab_labels = dict(meta.get("tab_labels") or {})
    tab_kinds = dict(meta.get("tab_kinds") or {})
    trans_engine_used = (meta.get("engines") or {}).get("transcriber", "FCPE + Onset")
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    with tempfile.TemporaryDirectory(prefix="stemtab_ondemand_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        n_jobs = len(sources_to_run)
        for idx, (tab_key, base_inst, kind, preset, mp3_src, label) in enumerate(sources_to_run):
            job_started=time.perf_counter()
            pct = 15 + int((idx / max(1, n_jobs)) * 75)
            report(pct, f"Preparazione audio per {label}...")
            wav_src = tmp_path / f"{tab_key}.wav"
            # Le nuove analisi conservano il WAV lossless; la libreria precedente resta compatibile.
            lossless = song_dir / "processed_stems" / f"{mp3_src.stem}.wav"
            if not lossless.exists():
                lossless = song_dir / "original_stems" / f"{mp3_src.stem}.wav"
            if lossless.exists():
                wav_src = lossless
            else:
                subprocess.run(["ffmpeg","-y","-loglevel","error","-i",str(mp3_src),str(wav_src)],
                               check=True,creationflags=creationflags)
            _check_cancel(cancel_event)
            def prep_report(_p,msg):
                report(pct+5,msg)
            tag=""
            prep_started=time.perf_counter()
            if base_inst=="guitar" and use_dereverb:
                wav_src,tag=apply_dereverb_to_wav(wav_src,tmp_path,prep_report,cancel_event=cancel_event)
                if not tag: audio_warnings.append(f"{label}: DeReverb non valido; usato originale.")
            elif base_inst in ("trumpet","sax") and use_winds:
                wav_src,tag=isolate_winds_from_other(wav_src,tmp_path,prep_report,cancel_event=cancel_event)
                if not tag: audio_warnings.append(f"{label}: filtro armonico non valido; usato originale.")
            preprocessing[tab_key]=tag or "Originale"
            timings[f"preprocess_{tab_key}"]=round(time.perf_counter()-prep_started,3)
            stats=inspect_audio(wav_src)
            if stats.rms_db < -65:
                raise ValueError(f"Stem {label} silenzioso: ripeti la separazione senza trattamenti prima di trascrivere.")

            from first_transcription import preserve_first
            preserve_first(song_dir)
            from first_transcription import preserve_history
            preserve_history(song_dir)
            midi_out = tabs_dir / f"{tab_key}.mid"
            midi_data = None
            if want_muscriptor:
                if not hf_token:
                    raise ValueError("Token HF necessario per MuScriptor. Scegli Ibrido Pro, Dettato o FCPE.")
                report(pct + 15, f"Trascrizione {label.upper()} con MuScriptor ({muscriptor_size}) su GPU...")
                midi_data, trans_engine_used = transcribe_with_muscriptor(
                    wav_src, midi_out, base_inst, muscriptor_size, hf_token, cancel_event=cancel_event
                )

            if midi_data is None:
                midi_data, trans_engine_used = transcribe_commercial_dispatch(
                    wav_src, midi_out, base_inst, preset, commercial_mode,
                    report_fn=lambda m: report(pct + 15, m),
                    cancel_event=cancel_event,
                )

            # Fresh MIDI: never reuse an offset from a previous transcription.
            midi_offsets.pop(tab_key,None)
            sync_results.pop(tab_key,None)
            slide_cache=tabs_dir / f"{tab_key}.slides.json"
            slide_cache.unlink(missing_ok=True)
            if auto_sync:
                report(pct + 40, f"Auto MIDI Sync ({label}) su CPU...")
                try:
                    from midi_sync import estimate_offset, decode_audio, save_slide_cache
                    grid=None
                    if beats and len(beats)>=4:
                        grid,_,_=build_sixteenth_timeline(beats,downbeats,bpm,midi_data.get_end_time()+2,
                            bpm_multiplier=eff_mult,downbeat_shift=eff_shift)
                    result=estimate_offset(decode_audio(wav_src),midi_data,base_inst,grid,
                        smart_cleanup=cleanup_opts.get("smart_cleanup",False),
                        detect_slides=False)
                    if tag:
                        result["auto_safe"]=False
                        result["confidence"]="da verificare"
                        result["reasons"].append("Audio trattato: verifica rispetto allo stem del mixer.")
                    save_slide_cache(slide_cache,midi_out,result)
                    if result["auto_safe"]:
                        midi_offsets[tab_key]=result["offset_ms"]
                    sync_results[tab_key]=result
                except JobCancelledError:
                    raise
                except Exception as exc:
                    sync_results[tab_key]={"auto_safe":False,"error":str(exc)}
                _check_cancel(cancel_event)
            report(pct + 45, f"Scrittura tablatura/spartito e MusicXML ({label})...")
            if kind == "tab":
                _write_tab_outputs(
                    tabs_dir=tabs_dir,
                    tab_key=tab_key,
                    display_label=label,
                    base_inst=base_inst,
                    midi_data=midi_data,
                    midi_instruments=None,
                    bpm=bpm,
                    tuning_preset=preset or "standard_6",
                    beats=beats,
                    downbeats=downbeats,
                    title=title,
                    cleanup_options=options_for_engine(dict(cleanup_opts,guitar_treated_audio=bool(tag) and base_inst=="guitar"), trans_engine_used),
                    sections=sections,
                    bpm_multiplier=eff_mult,
                    downbeat_shift=eff_shift,
                    midi_offset_ms=int(midi_offsets.get(tab_key,0)),
                )
            else:
                tr_cfg = get_wind_transposition(base_inst, preset) if base_inst in ("trumpet", "sax") else None
                _write_score_outputs(
                    tabs_dir=tabs_dir,
                    tab_key=tab_key,
                    display_label=label,
                    base_inst=base_inst,
                    midi_data=midi_data,
                    bpm=bpm,
                    beats=beats,
                    downbeats=downbeats,
                    title=title,
                    transpose_cfg=tr_cfg,
                    cleanup_options=cleanup_opts,
                    sections=sections,
                    bpm_multiplier=eff_mult,
                    downbeat_shift=eff_shift,
                    midi_offset_ms=int(midi_offsets.get(tab_key,0)),
                )

            meta.setdefault("transcriber_by_tab", {})[tab_key]=trans_engine_used
            if tab_key in ("guitar", "guitar_distorted"):
                meta.pop("guitar_riff_consent", None)
                meta.pop("guitar_riff_result", None)
            if not trans_engine_used.startswith("Dettato"):
                from dettato_engine import artifact_paths
                for artifact in artifact_paths(midi_out): artifact.unlink(missing_ok=True)
            timings[f"transcribe_{tab_key}"]=round(time.perf_counter()-job_started,3)
            if tab_key not in available_tabs:
                available_tabs.append(tab_key)
            tab_labels[tab_key] = label
            tab_kinds[tab_key] = kind

            if base_inst == "guitar" and tab_key == "guitar" and split_timbres and trans_engine_used.startswith("MuScriptor"):
                created_splits=_write_guitar_timbre_splits(
                    tabs_dir, midi_data, bpm, g_tuning, beats, downbeats, title,
                    dict(cleanup_opts,guitar_treated_audio=bool(tag)), sections, eff_mult, eff_shift, available_tabs, tab_labels, tab_kinds,
                    midi_offset_ms=int(midi_offsets.get(tab_key,0)),
                )
                for key in created_splits:
                    midi_offsets.pop(key,None)
                    sync_results.pop(key,None)
                    (tabs_dir / f"{key}.slides.json").unlink(missing_ok=True)
                    preprocessing[key]=preprocessing[tab_key]
                    meta.setdefault("transcriber_by_tab", {})[key]=trans_engine_used
                    if tab_key in midi_offsets: midi_offsets[key]=midi_offsets[tab_key]

    meta["tabs"] = available_tabs
    meta["tab_labels"] = tab_labels
    meta["tab_kinds"] = tab_kinds
    meta["cleanup_options"] = cleanup_opts
    meta["midi_offsets_ms"] = midi_offsets
    meta["auto_sync_results"] = sync_results
    meta["audio_warnings"] = list(dict.fromkeys(audio_warnings))
    meta["transcription_preprocessing"] = preprocessing
    meta["phase_timings_sec"] = timings
    meta["tunings"] = {
        "bass": b_tuning,
        "guitar": g_tuning,
        "trumpet": t_key_preset,
        "sax": s_key_preset,
    }
    if "engines" in meta and isinstance(meta["engines"], dict):
        meta["engines"]["transcriber"] = trans_engine_used
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if auto_sync:
        meta = regenerate_song_tabs(slug, auto_prepare=True, smart_cleanup=cleanup_opts.get("smart_cleanup",False))
    from first_transcription import preserve_first
    preserve_first(song_dir, meta)
    report(100, f"Trascrizione completata: {sources_to_run[0][5]} ({trans_engine_used})")
    return meta



def transcribe_instruments_for_song(
    slug: str,
    instruments: list[str],
    quality_profile: Optional[str] = None,
    transcriber_engine: Optional[str] = None,
    bass_tuning: Optional[str] = None,
    guitar_tuning: Optional[str] = None,
    trumpet_key: Optional[str] = None,
    sax_key: Optional[str] = None,
    split_guitar_timbres: Optional[bool] = None,
    filter_ghost_notes: Optional[bool] = None,
    suppress_octaves: Optional[bool] = None,
    merge_sustain: Optional[bool] = None,
    strum_grouping: Optional[bool] = None,
    detect_articulations: Optional[bool] = None,
    adaptive_quantization: Optional[bool] = None,
    dereverb_guitar: Optional[bool] = None,
    isolate_winds: Optional[bool] = None,
    auto_sync: bool = False,
    guitar_audio_source: str = "standard",
    smart_cleanup: Optional[bool] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict:
    """
    Trascrive on-demand una lista di strumenti selezionati dall'utente (es. ['bass', 'guitar', 'sax'])
    in un'unica coda sequenziale, scalando la barra di avanzamento dal 5% al 100%.
    """
    cleaned = []
    for inst in instruments:
        if inst in VALID_SELECTABLE_INSTRUMENTS and inst not in cleaned:
            cleaned.append(inst)
    if not cleaned:
        raise ValueError("Seleziona almeno uno strumento da trascrivere.")

    total = len(cleaned)
    last_meta = None
    for idx, inst in enumerate(cleaned):
        base_pct = int((idx / total) * 95)
        span_pct = max(1, int((1 / total) * 95))

        def scaled_cb(pct: int, msg: str, _b=base_pct, _s=span_pct, _i=idx, _t=total):
            overall = min(99, _b + int((pct / 100.0) * _s))
            prefix = f"({_i + 1}/{_t}) " if _t > 1 else ""
            if progress_cb:
                progress_cb(overall, f"{prefix}{msg}")

        last_meta = transcribe_instrument_for_song(
            slug=slug,
            instrument=inst,
            quality_profile=quality_profile,
            transcriber_engine=transcriber_engine,
            bass_tuning=bass_tuning,
            guitar_tuning=guitar_tuning,
            trumpet_key=trumpet_key,
            sax_key=sax_key,
            split_guitar_timbres=split_guitar_timbres,
            filter_ghost_notes=filter_ghost_notes,
            suppress_octaves=suppress_octaves,
            merge_sustain=merge_sustain,
            strum_grouping=strum_grouping,
            detect_articulations=detect_articulations,
            adaptive_quantization=adaptive_quantization,
            dereverb_guitar=dereverb_guitar,
            isolate_winds=isolate_winds,
            auto_sync=auto_sync,
            guitar_audio_source=guitar_audio_source,
            smart_cleanup=smart_cleanup,
            progress_cb=scaled_cb,
            cancel_event=cancel_event,
        )

    if progress_cb:
        progress_cb(100, f"Trascrizione completata ({total} {'strumento' if total == 1 else 'strumenti'})!")
    return last_meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Separa strumenti e genera tablature e spartiti Pro.")
    parser.add_argument("source", help="File audio locale oppure URL YouTube/Spotify")
    parser.add_argument("--bpm", type=int, default=None)
    parser.add_argument("--profile", default=None, choices=["ultra", "high", "no_token", "fast"])
    parser.add_argument("--instruments", default="bass,guitar", help="Lista separata da virgola: bass,guitar,piano,trumpet,sax")
    parser.add_argument("--guitar-split", default=None, choices=["none", "mid_side", "lr", "roformer_ai"])
    args = parser.parse_args()
    sel = [x.strip().lower() for x in args.instruments.split(",") if x.strip()]
    p = Path(args.source)
    if p.exists():
        process_song(
            p,
            manual_bpm=args.bpm,
            quality_profile=args.profile,
            selected_instruments=sel,
            guitar_split_mode=args.guitar_split,
        )
    else:
        with tempfile.TemporaryDirectory() as td:
            wav, title = download_audio_from_source(args.source, Path(td))
            process_song(
                wav,
                manual_bpm=args.bpm,
                custom_title=title,
                source_label=args.source,
                quality_profile=args.profile,
                selected_instruments=sel,
                guitar_split_mode=args.guitar_split,
            )
