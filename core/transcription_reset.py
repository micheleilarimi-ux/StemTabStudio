"""Reset only derived transcription state, with a recoverable local archive."""
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path


BACKUP_DIR = ".transcription_backups"
TRANSCRIPTION_DIRS = ("tabs", "benchmarks", ".midi_preview")


def _without_transcription(meta):
    updated = dict(meta)
    updated["tabs"] = []
    updated.pop("guitar_riff_consent",None)
    updated.pop("guitar_riff_result",None)
    for key in ("tab_labels", "tab_kinds", "transcriber_by_tab", "midi_offsets_ms",
                "auto_sync_results", "transcription_preprocessing"):
        updated[key] = {}
    updated["engines"] = dict(meta.get("engines") or {}, transcriber="Non ancora trascritto")
    updated["phase_timings_sec"] = {
        key: value for key, value in (meta.get("phase_timings_sec") or {}).items()
        if not key.startswith(("transcribe_", "preprocess_")) and key != "total_before_commit"
    }
    updated["rhythm_diagnostics"] = dict(meta.get("rhythm_diagnostics") or {})
    updated["rhythm_diagnostics"].pop("midi_comparison", None)
    updated["audio_warnings"] = [
        message for message in (meta.get("audio_warnings") or [])
        if not any(marker in message for marker in (
            ": pretrattamento non valido/non disponibile;", ": DeReverb non valido;",
            ": filtro armonico non valido;"))
    ]
    updated["warning"] = None
    return updated


def reset_transcriptions(song_dir):
    """Archive MIDI/TAB/history and clear their metadata; never move source audio.

    Call only while no writer for the song is active. On an ordinary filesystem
    error, roll back completed moves. The backup also contains the old metadata.
    """
    root = Path(song_dir)
    meta_file = root / "meta.json"
    old_meta = meta_file.read_bytes()
    meta = json.loads(old_meta)
    updated = _without_transcription(meta)
    rhythm_file = root / "rhythm.json"
    old_rhythm = None
    new_rhythm = None
    if rhythm_file.is_file():
        raw_rhythm = rhythm_file.read_bytes()
        try:
            rhythm = json.loads(raw_rhythm)
        except (ValueError, UnicodeError):
            rhythm = None  # do not modify an unreadable legacy rhythm file
        if isinstance(rhythm, dict) and isinstance(rhythm.get("diagnostics"), dict):
            if "midi_comparison" in rhythm["diagnostics"]:
                rhythm["diagnostics"].pop("midi_comparison")
                old_rhythm = raw_rhythm
                new_rhythm = json.dumps(rhythm, separators=(",", ":"), ensure_ascii=False)

    paths = []
    for name in TRANSCRIPTION_DIRS:
        path = root / name
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f"Cartella trascrizioni non valida: {name}")
        if path.is_dir() and any(path.iterdir()):
            paths.append(path)
    if not paths and updated == meta and new_rhythm is None:
        return {"meta": meta, "backup": None}

    parent = root / BACKUP_DIR
    if parent.is_symlink():
        raise ValueError("Cartella di recupero non valida.")
    backup = parent / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    backup.mkdir(parents=True)
    moved = []
    replaced_rhythm = False
    try:
        (backup / "meta.json").write_bytes(old_meta)
        pending_meta = backup / ".new_meta.json"
        pending_meta.write_text(json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
        if new_rhythm is not None:
            (backup / "rhythm.json").write_bytes(old_rhythm)
            pending_rhythm = backup / ".new_rhythm.json"
            pending_rhythm.write_text(new_rhythm, encoding="utf-8")
        for path in paths:
            os.replace(path, backup / path.name)
            moved.append(path)
        # Keep the existing empty layout; on-demand transcription creates tabs as needed.
        if new_rhythm is not None:
            os.replace(pending_rhythm, rhythm_file)
            replaced_rhythm = True
        os.replace(pending_meta, meta_file)
    except Exception as exc:
        failed = []
        if replaced_rhythm:
            try:
                restore = backup / ".restore_rhythm.json"
                restore.write_bytes(old_rhythm)
                os.replace(restore, rhythm_file)
            except OSError as error:
                failed.append(f"{rhythm_file}: {error}")
        for path in reversed(moved):
            try:
                os.replace(backup / path.name, path)
            except OSError as error:
                failed.append(f"{path}: {error}")
        if failed:
            raise OSError(
                f"Rollback incompleto dopo: {exc}. Percorsi non ripristinati: "
                f"{'; '.join(failed)}. Backup conservato per recupero manuale: {backup}"
            ) from exc
        shutil.rmtree(backup)
        raise
    return {"meta": updated, "backup": backup.relative_to(root).as_posix()}
