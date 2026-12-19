import concurrent.futures
from functools import wraps
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Optional

import qrcode
import qrcode.image.svg
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analyze import (
    DEFAULT_CONFIG,
    check_commercial_engines,
    JobCancelledError,
    LIBRARY_DIR,
    download_audio_from_source,
    ensure_ffmpeg_in_path,
    load_config,
    process_song,
    regenerate_song_tabs,
    save_config,
    transcribe_instruments_for_song,
)
from tab_engine import TUNING_PRESETS, WIND_TRANSPOSITION_PRESETS

CORE_DIR = Path(__file__).resolve().parent
STATIC_DIR = CORE_DIR / "static"
WIN_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LIBRARY_DIR.mkdir(exist_ok=True)
ensure_ffmpeg_in_path()

app = FastAPI(title="Stem & Tab Studio v3.12.1 Pro")

executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}
job_cancel_events: dict[str, threading.Event] = {}
_song_operation_lock = threading.RLock()
shutdown_callback: Optional[Callable[[], None]] = None

PUBLIC_CONFIG_KEYS = (
    "quality_profile",
    "separator_engine",
    "transcriber_engine",
    "bass_tuning",
    "guitar_tuning",
    "trumpet_key",
    "sax_key",
    "selected_instruments",
    "guitar_split_mode",
    "split_guitar_timbres",
    "filter_ghost_notes",
    "suppress_octaves",
    "merge_sustain",
    "strum_grouping",
    "detect_articulations",
    "adaptive_quantization",
    "roformer_fp32",
    "roformer_overlap_4",
    "refine_bass_ensemble",
    "dereverb_guitar",
    "isolate_winds",
    "keep_versions",
    "selected_stems",
    "create_backing_track",
)


class UrlAnalyzeRequest(BaseModel):
    url: str
    bpm: Optional[int] = None
    quality_profile: Optional[str] = None
    separator_engine: Optional[str] = None
    transcriber_engine: Optional[str] = None
    bass_tuning: Optional[str] = None
    guitar_tuning: Optional[str] = None
    trumpet_key: Optional[str] = None
    sax_key: Optional[str] = None
    selected_instruments: Optional[list[str]] = None
    guitar_split_mode: Optional[str] = None
    split_guitar_timbres: Optional[bool] = None
    filter_ghost_notes: Optional[bool] = None
    suppress_octaves: Optional[bool] = None
    merge_sustain: Optional[bool] = None
    strum_grouping: Optional[bool] = None
    detect_articulations: Optional[bool] = None
    adaptive_quantization: Optional[bool] = None
    roformer_fp32: Optional[bool] = None
    roformer_overlap_4: Optional[bool] = None
    refine_bass_ensemble: Optional[bool] = None
    dereverb_guitar: Optional[bool] = None
    isolate_winds: Optional[bool] = None
    keep_versions: Optional[bool] = None
    selected_stems: Optional[list[str]] = None
    create_backing_track: Optional[bool] = None


class TranscribeInstrumentRequest(BaseModel):
    guitar_audio_source: str = "standard"
    instrument: Optional[str] = None
    auto_sync: bool = False
    smart_cleanup: Optional[bool] = None
    instruments: Optional[list[str]] = None
    quality_profile: Optional[str] = None
    transcriber_engine: Optional[str] = None
    bass_tuning: Optional[str] = None
    guitar_tuning: Optional[str] = None
    trumpet_key: Optional[str] = None
    sax_key: Optional[str] = None
    split_guitar_timbres: Optional[bool] = None
    filter_ghost_notes: Optional[bool] = None
    suppress_octaves: Optional[bool] = None
    merge_sustain: Optional[bool] = None
    strum_grouping: Optional[bool] = None
    detect_articulations: Optional[bool] = None
    adaptive_quantization: Optional[bool] = None
    dereverb_guitar: Optional[bool] = None
    isolate_winds: Optional[bool] = None


class RegenerateRequest(BaseModel):
    guitar_riff_refinement: Optional[bool] = None
    guitar_riff_confirm_offset_ms: Optional[int] = None
    auto_prepare: bool = False
    auto_sections: bool = False
    smart_cleanup: Optional[bool] = None
    filter_ghost_notes: Optional[bool] = None
    suppress_octaves: Optional[bool] = None
    merge_sustain: Optional[bool] = None
    strum_grouping: Optional[bool] = None
    detect_articulations: Optional[bool] = None
    adaptive_quantization: Optional[bool] = None
    bass_tuning: Optional[str] = None
    guitar_tuning: Optional[str] = None
    trumpet_key: Optional[str] = None
    sax_key: Optional[str] = None
    bpm_multiplier: Optional[float] = None
    downbeat_shift: Optional[int] = None
    sections: Optional[list[dict]] = None
    midi_offset_tab: Optional[str] = None
    midi_offset_ms: Optional[int] = None


class SettingsUpdate(BaseModel):
    hf_token: Optional[str] = None
    quality_profile: Optional[str] = None
    separator_engine: Optional[str] = None
    transcriber_engine: Optional[str] = None
    bass_tuning: Optional[str] = None
    guitar_tuning: Optional[str] = None
    trumpet_key: Optional[str] = None
    sax_key: Optional[str] = None
    selected_instruments: Optional[list[str]] = None
    guitar_split_mode: Optional[str] = None
    split_guitar_timbres: Optional[bool] = None
    filter_ghost_notes: Optional[bool] = None
    suppress_octaves: Optional[bool] = None
    merge_sustain: Optional[bool] = None
    strum_grouping: Optional[bool] = None
    detect_articulations: Optional[bool] = None
    adaptive_quantization: Optional[bool] = None
    roformer_fp32: Optional[bool] = None
    roformer_overlap_4: Optional[bool] = None
    refine_bass_ensemble: Optional[bool] = None
    dereverb_guitar: Optional[bool] = None
    isolate_winds: Optional[bool] = None
    keep_versions: Optional[bool] = None
    selected_stems: Optional[list[str]] = None
    create_backing_track: Optional[bool] = None


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def _make_qr_svg(url: str) -> str:
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=8, border=2)
    buf = io.BytesIO()
    img.save(buf)
    return buf.getvalue().decode("utf-8")


def _is_local(request: Request) -> bool:
    host = request.client.host if request.client else ""
    return host in ("127.0.0.1", "::1", "localhost")


def _require_local(request: Request):
    if not _is_local(request):
        raise HTTPException(status_code=403, detail="Solo dal PC.")


def _config_snapshot(cfg: dict) -> dict:
    return {k: cfg.get(k, DEFAULT_CONFIG[k]) for k in PUBLIC_CONFIG_KEYS}


def _parse_bool(val: Optional[str]) -> Optional[bool]:
    if val is None:
        return None
    return val.lower() in ("true", "1", "yes", "on")


def _parse_str_list(val: Optional[str]) -> Optional[list[str]]:
    if not val:
        return None
    try:
        parsed = json.loads(val)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return [x.strip() for x in val.split(",") if x.strip()]


def _serialized_song_operation(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with _song_operation_lock:
            return fn(*args, **kwargs)
    return wrapped


def _require_idle():
    if any(job["status"] in ("queued", "running") for job in jobs.copy().values()):
        raise HTTPException(409, "Attendi la conclusione delle elaborazioni in corso.")


@_serialized_song_operation
def _create_job(message: str, initial_progress: int = 2) -> str:
    # Mantieni pulito il dizionario in memoria rimuovendo i job completati più vecchi
    if len(jobs) > 40:
        finished = [jid for jid, j in jobs.items() if j["status"] in ("done", "error", "cancelled")]
        for old_id in finished[:-20]:
            jobs.pop(old_id, None)
            job_cancel_events.pop(old_id, None)

    job_id = uuid.uuid4().hex[:10]
    jobs[job_id] = {
        "id": job_id,
        "status": "queued",
        "progress": initial_progress,
        "message": message,
        "result": None,
    }
    return job_id


def _get_song_dir_or_404(slug: str) -> Path:
    song_dir = LIBRARY_DIR / slug
    if not song_dir.exists() or not (song_dir / "meta.json").exists():
        raise HTTPException(status_code=404, detail="Brano non trovato")
    return song_dir


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/system")
def system_info(request: Request):
    lan_ip = _get_lan_ip()
    port = int(os.environ.get("STEMTAB_PORT", "8000"))
    lan_url = f"http://{lan_ip}:{port}"
    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "Solo CPU (CUDA non attivo)"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
        if cuda_ok
        else 0.0
    )
    cfg = load_config()
    has_token = bool((cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip())
    comm_eng = check_commercial_engines()

    return {
        "cuda": cuda_ok,
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "cpu_threads": os.cpu_count() or 1,
        "lan_url": lan_url,
        "port": port,
        "is_local": _is_local(request),
        "has_hf_token": has_token,
        "has_fcpe": comm_eng["has_fcpe"],
        "has_yourmt3": comm_eng["has_yourmt3"],
        "has_dettato": __import__("dettato_engine").ready(),
        **_config_snapshot(cfg),
        "tunings": {
            inst: {k: v["label"] for k, v in presets.items()}
            for inst, presets in TUNING_PRESETS.items()
        },
        "wind_keys": {
            inst: {k: v["label"] for k, v in presets.items()}
            for inst, presets in WIND_TRANSPOSITION_PRESETS.items()
        },
        "qr_svg": _make_qr_svg(lan_url),
    }


@app.get("/api/settings")
def get_settings(request: Request):
    _require_local(request)
    cfg = load_config()
    tok = cfg.get("hf_token", "")
    masked = f"{tok[:6]}...{tok[-4:]}" if len(tok) > 12 else ("Impostato" if tok else "")
    return {
        "has_hf_token": bool(tok.strip()),
        "hf_token_masked": masked,
        **_config_snapshot(cfg),
    }


@app.post("/api/settings")
def update_settings(payload: SettingsUpdate, request: Request):
    _require_local(request)
    updates = payload.model_dump(exclude_none=True)
    if "hf_token" in updates:
        updates["hf_token"] = updates["hf_token"].strip()
    cfg = save_config(updates)
    return {"status": "saved", "has_hf_token": bool(cfg.get("hf_token", "").strip())}


@app.post("/api/update-ytdlp")
def update_ytdlp(request: Request):
    _require_local(request)
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-U", "yt-dlp[default]", "yt-dlp-ejs"],
        capture_output=True,
        text=True,
        creationflags=WIN_NO_WINDOW,
    )
    if res.returncode != 0:
        raise HTTPException(status_code=500, detail=res.stderr or res.stdout)
    return {"status": "updated"}


@app.post("/api/shutdown")
def shutdown_app(request: Request):
    _require_local(request)

    def _stop():
        for ev in list(job_cancel_events.values()):
            ev.set()
        try:
            (CORE_DIR.parent / ".shutdown_requested").write_text("1", encoding="utf-8")
        except Exception:
            pass
        if shutdown_callback:
            shutdown_callback()
        else:
            os._exit(0)

    threading.Timer(0.35, _stop).start()
    return {"status": "shutting_down"}


@app.get("/api/songs")
def list_songs():
    songs = []
    for meta_file in sorted(LIBRARY_DIR.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if meta_file.parent.name.startswith(".stemtab_"):
            continue
        try:
            songs.append(json.loads(meta_file.read_text(encoding="utf-8")))
        except Exception:
            continue
    return songs


@app.get("/api/songs/{slug}")
def get_song(slug: str):
    song_dir = _get_song_dir_or_404(slug)
    return json.loads((song_dir / "meta.json").read_text(encoding="utf-8"))


def _run_transcribe_job(job_id: str, slug: str, inst_list: list[str], payload: TranscribeInstrumentRequest):
    cancel_ev = job_cancel_events.setdefault(job_id, threading.Event())

    def on_progress(pct: int, msg: str):
        jobs[job_id]["progress"] = pct
        jobs[job_id]["message"] = msg

    try:
        jobs[job_id]["status"] = "running"
        meta = transcribe_instruments_for_song(
            slug=slug,
            instruments=inst_list,
            quality_profile=payload.quality_profile,
            transcriber_engine=payload.transcriber_engine,
            bass_tuning=payload.bass_tuning,
            guitar_tuning=payload.guitar_tuning,
            trumpet_key=payload.trumpet_key,
            sax_key=payload.sax_key,
            split_guitar_timbres=payload.split_guitar_timbres,
            filter_ghost_notes=payload.filter_ghost_notes,
            suppress_octaves=payload.suppress_octaves,
            merge_sustain=payload.merge_sustain,
            strum_grouping=payload.strum_grouping,
            detect_articulations=payload.detect_articulations,
            adaptive_quantization=payload.adaptive_quantization,
            dereverb_guitar=payload.dereverb_guitar,
            isolate_winds=payload.isolate_winds,
            auto_sync=payload.auto_sync,
            guitar_audio_source=payload.guitar_audio_source,
            smart_cleanup=payload.smart_cleanup,
            progress_cb=on_progress,
            cancel_event=cancel_ev,
        )
        jobs[job_id]["status"] = "done"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["result"] = meta
    except JobCancelledError:
        jobs[job_id]["status"] = "cancelled"
        jobs[job_id]["message"] = "Trascrizione interrotta dall'utente."
    except Exception as exc:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["message"] = str(exc)
    finally:
        job_cancel_events.pop(job_id, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_guitar_ai_job(job_id, song_dir):
    from guitar_roformer import split_song
    event=job_cancel_events.setdefault(job_id,threading.Event())
    def progress(pct,msg): jobs[job_id].update(progress=pct,message=msg)
    try:
        jobs[job_id]["status"]="running"
        meta=split_song(song_dir,progress,event)
        jobs[job_id].update(status="done",progress=100,message="STEM AI pronti: ascolta Lead e Rhythm prima di trascrivere.",result=meta)
    except JobCancelledError:
        jobs[job_id].update(status="cancelled",message="Separazione chitarra interrotta.")
    except Exception as exc:
        jobs[job_id].update(status="error",message=str(exc))
    finally:
        job_cancel_events.pop(job_id,None)


@app.post("/api/songs/{slug}/guitar-ai")
def guitar_ai_split(slug: str):
    from guitar_roformer import source_for
    song_dir=_get_song_dir_or_404(slug)
    try: source_for(song_dir)
    except ValueError as exc: raise HTTPException(400,str(exc))
    job_id=_create_job("Separazione AI chitarra in coda...",5)
    executor.submit(_run_guitar_ai_job,job_id,song_dir)
    return {"job_id":job_id}


@app.post("/api/songs/{slug}/transcribe")
def transcribe_song_instrument(slug: str, payload: TranscribeInstrumentRequest):
    _get_song_dir_or_404(slug)
    if payload.guitar_audio_source not in ("standard","ai","ai_lead","ai_rhythm"):
        raise HTTPException(400,"Sorgente chitarra non valida.")
    inst_list = list(payload.instruments or [])
    if not inst_list and payload.instrument:
        inst_list = [payload.instrument]
    if not inst_list:
        raise HTTPException(status_code=400, detail="Seleziona almeno uno strumento da trascrivere.")

    from dettato_engine import resolve_engine, ready
    mode=payload.transcriber_engine or load_config().get("transcriber_engine", "dettato")
    try:
        engines=[resolve_engine(mode,i) for i in inst_list]
        if "dettato" in engines and not ready(): raise ValueError("Dettato non installato: esegui INSTALLA_DETTATO.bat.")
    except ValueError as exc: raise HTTPException(400,str(exc))
    job_id = _create_job(f"In coda trascrizione ({', '.join(inst_list)})...", initial_progress=5)
    executor.submit(_run_transcribe_job, job_id, slug, inst_list, payload)
    return {"job_id": job_id}


@app.post("/api/songs/{slug}/auto-midi-sync/{tab}")
@_serialized_song_operation
def auto_midi_sync(slug: str, tab: str, smart_cleanup: bool = False, detect_slides: bool = False):
    from midi_sync import estimate_song_offset
    song_dir = _get_song_dir_or_404(slug)
    try:
        return estimate_song_offset(song_dir, tab, smart_cleanup=smart_cleanup, detect_slides=False)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Auto MIDI Sync: {exc}")


@app.post("/api/songs/{slug}/regenerate")
@_serialized_song_operation
def regenerate_song(slug: str, payload: RegenerateRequest):
    try:
        return regenerate_song_tabs(slug=slug, **payload.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/songs/{slug}/reset-transcriptions")
@_serialized_song_operation
def reset_song_transcriptions(slug: str, confirm: bool = False):
    from transcription_reset import reset_transcriptions
    if not confirm:
        raise HTTPException(400, "Conferma l'azzeramento delle trascrizioni.")
    _require_idle()
    song_dir = _get_song_dir_or_404(slug)
    try:
        return reset_transcriptions(song_dir)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, f"Azzeramento non completato: {exc}")


@app.delete("/api/songs/{slug}")
@_serialized_song_operation
def delete_song(slug: str):
    _require_idle()
    song_dir = _get_song_dir_or_404(slug)
    shutil.rmtree(song_dir, ignore_errors=True)
    return {"deleted": slug}


def _convert_mp3_to_wav_bytes(mp3_path: Path) -> bytes:
    """Converte uno stem MP3 in WAV PCM 16-bit in memoria tramite FFmpeg."""
    ensure_ffmpeg_in_path()
    res = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path), "-f", "wav", "-acodec", "pcm_s16le", "pipe:1"],
        capture_output=True,
        creationflags=WIN_NO_WINDOW,
    )
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"Errore conversione WAV: {res.stderr.decode('utf-8', errors='ignore')}")
    return res.stdout


@app.get("/api/songs/{slug}/stems/{stem}/download")
def download_single_stem(slug: str, stem: str, fmt: str = "mp3"):
    song_dir = _get_song_dir_or_404(slug)

    fmt_clean = (fmt or "mp3").strip().lower()
    if fmt_clean in ("wave", "wav"):
        fmt_clean = "wav"
    elif fmt_clean in ("midi", "mid"):
        fmt_clean = "mid"
    elif fmt_clean != "mp3":
        raise HTTPException(status_code=400, detail="Formato non valido (usa mp3, wav o mid).")

    safe_stem = Path(stem).name
    if fmt_clean == "mid":
        midi_path = song_dir / "tabs" / f"{safe_stem}.mid"
        if not midi_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"MIDI non ancora generato per '{safe_stem}'. Trascrivilo prima nel Passaggio 2.",
            )
        return FileResponse(midi_path, media_type="audio/midi", filename=f"{slug}_{safe_stem}.mid")

    mp3_path = song_dir / "stems" / f"{safe_stem}.mp3"
    if not mp3_path.exists():
        raise HTTPException(status_code=404, detail=f"Stem '{safe_stem}' non trovato.")

    if fmt_clean == "mp3":
        return FileResponse(mp3_path, media_type="audio/mpeg", filename=f"{slug}_{safe_stem}.mp3")

    for folder in ("processed_stems","original_stems"):
        lossless=song_dir/folder/f"{safe_stem}.wav"
        if lossless.is_file():
            return FileResponse(lossless,media_type="audio/wav",filename=f"{slug}_{safe_stem}.wav")
    try:
        wav_bytes = _convert_mp3_to_wav_bytes(mp3_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    headers = {"Content-Disposition": f'attachment; filename="{slug}_{safe_stem}.wav"'}
    return StreamingResponse(io.BytesIO(wav_bytes), media_type="audio/wav", headers=headers)


@app.get("/api/songs/{slug}/download-stems")
def download_stems_bundle(slug: str, formats: str = "mp3", stems: Optional[str] = None):
    song_dir = _get_song_dir_or_404(slug)

    req_fmts = set()
    for f in (formats or "mp3").split(","):
        fl = f.strip().lower()
        if fl == "mp3":
            req_fmts.add("mp3")
        elif fl in ("wav", "wave"):
            req_fmts.add("wav")
        elif fl in ("mid", "midi"):
            req_fmts.add("mid")
    if not req_fmts:
        raise HTTPException(status_code=400, detail="Seleziona almeno un formato (mp3, wav, mid).")

    stems_dir = song_dir / "stems"
    tabs_dir = song_dir / "tabs"
    req_stems = None
    if stems and stems.strip().lower() != "all":
        req_stems = {Path(s.strip()).name for s in stems.split(",") if s.strip()}

    buf = io.BytesIO()
    added_count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if "mp3" in req_fmts or "wav" in req_fmts:
            for mp3_file in sorted(stems_dir.glob("*.mp3")):
                s_name = mp3_file.stem
                if req_stems is not None and s_name not in req_stems:
                    continue
                if "mp3" in req_fmts:
                    zf.write(mp3_file, arcname=f"mp3/{slug}_{s_name}.mp3")
                    added_count += 1
                if "wav" in req_fmts:
                    lossless=next((song_dir/folder/f"{s_name}.wav" for folder in ("processed_stems","original_stems") if (song_dir/folder/f"{s_name}.wav").is_file()),None)
                    if lossless is not None:
                        zf.write(lossless,arcname=f"wav/{slug}_{s_name}.wav")
                    else:
                        zf.writestr(f"wav/{slug}_{s_name}.wav", _convert_mp3_to_wav_bytes(mp3_file))
                    added_count += 1

        if "mid" in req_fmts and tabs_dir.exists():
            for mid_file in sorted(tabs_dir.glob("*.mid")):
                t_name = mid_file.stem
                if req_stems is not None and t_name not in req_stems:
                    continue
                zf.write(mid_file, arcname=f"midi/{slug}_{t_name}.mid")
                added_count += 1

    if added_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Nessun file trovato per i formati selezionati (per il MIDI trascrivi prima lo strumento nel Passaggio 2).",
        )

    buf.seek(0)
    fmt_tag = "_".join(sorted(req_fmts))
    headers = {"Content-Disposition": f'attachment; filename="{slug}_stems_{fmt_tag}.zip"'}
    return StreamingResponse(buf, media_type="application/zip", headers=headers)


class BenchmarkRequest(BaseModel):
    tab: str
    engine: str


@app.get("/api/songs/{slug}/benchmarks")
@_serialized_song_operation
def list_benchmarks(slug: str):
    from midi_benchmark import list_runs, TABS, stem_for
    song_dir = _get_song_dir_or_404(slug)
    available=[]
    for tab in TABS:
        try: stem_for(song_dir,tab); available.append(tab)
        except ValueError: pass
    from first_transcription import preserve_first, preserve_history
    preserve_first(song_dir)
    preserve_history(song_dir)
    return {"runs":list_runs(song_dir),"available":available}


def _run_benchmark_job(job_id, song_dir, payload):
    from midi_benchmark import run_trial
    event=job_cancel_events.setdefault(job_id,threading.Event())
    def progress(pct,msg): jobs[job_id].update(progress=pct,message=msg)
    try:
        jobs[job_id]["status"]="running"
        result=run_trial(song_dir,payload.tab,payload.engine,progress,event)
        jobs[job_id].update(status="done",progress=100,message="Benchmark completato (MIDI attivo inalterato).",result=result)
    except JobCancelledError:
        jobs[job_id].update(status="cancelled",message="Benchmark interrotto.")
    except Exception as exc:
        jobs[job_id].update(status="error",message=str(exc))
    finally:
        job_cancel_events.pop(job_id,None)
        if torch.cuda.is_available(): torch.cuda.empty_cache()


@app.post("/api/songs/{slug}/benchmarks")
def start_benchmark(slug: str, payload: BenchmarkRequest):
    from midi_benchmark import ENGINES, stem_for
    song_dir=_get_song_dir_or_404(slug)
    if payload.engine not in ENGINES: raise HTTPException(400,"Motore non supportato.")
    try:
        stem_for(song_dir,payload.tab)
        from midi_player import base_instrument
        from dettato_engine import ready, resolve_engine
        if resolve_engine(payload.engine,base_instrument(payload.tab))=="dettato" and not ready():
            raise ValueError("Dettato non installato: esegui INSTALLA_DETTATO.bat.")
    except ValueError as exc: raise HTTPException(400,str(exc))
    job_id=_create_job("Benchmark in coda...",5)
    executor.submit(_run_benchmark_job,job_id,song_dir,payload)
    return {"job_id":job_id}


@app.post("/api/songs/{slug}/benchmarks/{run}/regenerate")
@_serialized_song_operation
def regenerate_benchmark(slug: str, run: str, refine: Optional[bool]=None, payload: Optional[RegenerateRequest]=None, debleed: Optional[bool]=None, confirm_debleed_offset_ms: Optional[int]=None):
    from benchmark_regenerate import rebuild
    if len(run)!=32 or any(c not in "0123456789abcdef" for c in run):
        raise HTTPException(400,"Identificativo prova non valido.")
    try: return rebuild(_get_song_dir_or_404(slug),run,refine=refine,settings=payload.model_dump() if payload else None,debleed=debleed,confirm_debleed_offset_ms=confirm_debleed_offset_ms)
    except (ValueError,FileNotFoundError,KeyError) as exc: raise HTTPException(400,str(exc))


@app.post("/api/songs/{slug}/benchmarks/{run}/auto-midi-sync")
@_serialized_song_operation
def sync_benchmark(slug: str, run: str, smart_cleanup: bool=True):
    from benchmark_regenerate import estimate_trial
    if len(run)!=32 or any(c not in "0123456789abcdef" for c in run): raise HTTPException(400,"Identificativo prova non valido.")
    try: return estimate_trial(_get_song_dir_or_404(slug),run,smart_cleanup)
    except (ValueError,FileNotFoundError,KeyError) as exc: raise HTTPException(400,str(exc))


@app.get("/api/songs/{slug}/midi-preview/{tab}/{variant}")
@_serialized_song_operation
def midi_preview(slug: str, tab: str, variant: str, run: Optional[str]=None):
    from midi_player import preview_wav_info
    song_dir=_get_song_dir_or_404(slug)
    if run:
        if len(run)!=32 or any(c not in "0123456789abcdef" for c in run):
            raise HTTPException(400,"Identificativo prova non valido.")
        song_dir=song_dir/"benchmarks"/run
        if not (song_dir/"result.json").is_file(): raise HTTPException(404,"Prova non trovata.")
    try:
        meta=json.loads((song_dir/"meta.json").read_text(encoding="utf-8"))
        data, backend=preview_wav_info(song_dir,tab,variant,meta)
        return Response(content=data,media_type="audio/wav",headers={"Cache-Control":"no-store","X-MIDI-Renderer":backend})
    except (ValueError,FileNotFoundError,KeyError) as exc:
        raise HTTPException(400,f"Preview MIDI: {exc}")


@app.get("/api/songs/{slug}/zip")
def download_song_zip(slug: str, diagnostic: bool=False):
    song_dir = _get_song_dir_or_404(slug)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in song_dir.rglob("*"):
            relative=file_path.relative_to(song_dir)
            if file_path.is_file() and relative.parts[0] not in ("original_stems","processed_stems") and ".midi_preview" not in relative.parts and not any(part.startswith(".") for part in relative.parts):
                if diagnostic and file_path.suffix.lower() not in (".mid",".json",".musicxml",".atex",".txt"): continue
                zf.write(file_path, arcname=str(relative))
    buf.seek(0)
    headers = {"Content-Disposition": f'attachment; filename="{slug}_stems_tabs.zip"'}
    return StreamingResponse(buf, media_type="application/zip", headers=headers)


def _run_analysis_job(job_id: str, tmp_dir: Path, audio_path: Optional[Path], source_url: Optional[str], kwargs: dict):
    cancel_ev = job_cancel_events.setdefault(job_id, threading.Event())

    def on_progress(pct: int, msg: str):
        jobs[job_id]["progress"] = pct
        jobs[job_id]["message"] = msg

    try:
        jobs[job_id]["status"] = "running"
        if source_url is not None:
            wav_path, title = download_audio_from_source(source_url, tmp_dir, progress_cb=on_progress, cancel_event=cancel_ev)
            kwargs["custom_title"] = title
            kwargs["source_label"] = source_url
            target_path = wav_path
        else:
            target_path = audio_path

        meta = process_song(target_path, progress_cb=on_progress, cancel_event=cancel_ev, **kwargs)
        jobs[job_id]["status"] = "done"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["result"] = meta
    except JobCancelledError:
        jobs[job_id]["status"] = "cancelled"
        jobs[job_id]["message"] = "Analisi interrotta dall'utente."
    except Exception as exc:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["message"] = str(exc)
    finally:
        job_cancel_events.pop(job_id, None)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@app.post("/api/analyze")
async def start_file_analysis(
    file: UploadFile = File(...),
    bpm: Optional[str] = Form(None),
    quality_profile: Optional[str] = Form(None),
    separator_engine: Optional[str] = Form(None),
    transcriber_engine: Optional[str] = Form(None),
    bass_tuning: Optional[str] = Form(None),
    guitar_tuning: Optional[str] = Form(None),
    trumpet_key: Optional[str] = Form(None),
    sax_key: Optional[str] = Form(None),
    selected_instruments: Optional[str] = Form(None),
    guitar_split_mode: Optional[str] = Form(None),
    split_guitar_timbres: Optional[str] = Form(None),
    filter_ghost_notes: Optional[str] = Form(None),
    suppress_octaves: Optional[str] = Form(None),
    merge_sustain: Optional[str] = Form(None),
    strum_grouping: Optional[str] = Form(None),
    detect_articulations: Optional[str] = Form(None),
    adaptive_quantization: Optional[str] = Form(None),
    roformer_fp32: Optional[str] = Form(None),
    roformer_overlap_4: Optional[str] = Form(None),
    refine_bass_ensemble: Optional[str] = Form(None),
    dereverb_guitar: Optional[str] = Form(None),
    isolate_winds: Optional[str] = Form(None),
    keep_versions: Optional[str] = Form(None),
    selected_stems: Optional[str] = Form(None),
    create_backing_track: Optional[str] = Form(None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Nome file mancante.")

    manual_bpm = None
    if bpm and bpm.strip():
        try:
            manual_bpm = int(bpm.strip())
        except ValueError:
            raise HTTPException(status_code=400, detail="BPM non valido.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="stemtab_file_"))
    safe_name = Path(file.filename).name
    audio_path = tmp_dir / safe_name
    with open(audio_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    kwargs = {
        "manual_bpm": manual_bpm,
        "quality_profile": quality_profile,
        "separator_engine": separator_engine,
        "transcriber_engine": transcriber_engine,
        "bass_tuning": bass_tuning,
        "guitar_tuning": guitar_tuning,
        "trumpet_key": trumpet_key,
        "sax_key": sax_key,
        "selected_instruments": _parse_str_list(selected_instruments) if selected_instruments is not None else [],
        "guitar_split_mode": guitar_split_mode,
        "split_guitar_timbres": _parse_bool(split_guitar_timbres),
        "filter_ghost_notes": _parse_bool(filter_ghost_notes),
        "suppress_octaves": _parse_bool(suppress_octaves),
        "merge_sustain": _parse_bool(merge_sustain),
        "strum_grouping": _parse_bool(strum_grouping),
        "detect_articulations": _parse_bool(detect_articulations),
        "adaptive_quantization": _parse_bool(adaptive_quantization),
        "roformer_fp32": _parse_bool(roformer_fp32),
        "roformer_overlap_4": _parse_bool(roformer_overlap_4),
        "refine_bass_ensemble": _parse_bool(refine_bass_ensemble),
        "dereverb_guitar": _parse_bool(dereverb_guitar),
        "isolate_winds": _parse_bool(isolate_winds),
        "keep_versions": _parse_bool(keep_versions),
        "selected_stems": _parse_str_list(selected_stems),
        "create_backing_track": _parse_bool(create_backing_track),
    }

    job_id = _create_job(f"In coda: {safe_name}")
    executor.submit(_run_analysis_job, job_id, tmp_dir, audio_path, None, kwargs)
    return {"job_id": job_id}


@app.post("/api/analyze-url")
async def start_url_analysis(payload: UrlAnalyzeRequest):
    src = payload.url.strip()
    if not src:
        raise HTTPException(status_code=400, detail="Inserisci un link o un titolo da cercare.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="stemtab_url_"))
    kwargs = payload.model_dump(exclude={"url", "bpm"})
    kwargs["manual_bpm"] = payload.bpm

    job_id = _create_job("Preparazione download da link...")
    executor.submit(_run_analysis_job, job_id, tmp_dir, None, src, kwargs)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job non trovato")
    return jobs[job_id]


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job non trovato")
    job_cancel_events.setdefault(job_id, threading.Event()).set()
    if jobs[job_id]["status"] in ("queued", "running"):
        jobs[job_id]["message"] = "Interruzione in corso..."
    return {"status": "cancelling", "job_id": job_id}


app.mount("/library", StaticFiles(directory=str(LIBRARY_DIR)), name="library")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("STEMTAB_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning", timeout_keep_alive=65)
