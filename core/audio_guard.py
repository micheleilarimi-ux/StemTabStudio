"""Controlli conservativi per post-processing STEM; nessuna inferenza GPU."""
from dataclasses import dataclass
from pathlib import Path
import math
import os
import shutil
import tempfile
import uuid
from contextlib import contextmanager

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class AudioStats:
    frames: int
    samplerate: int
    channels: int
    rms_db: float
    peak: float


def inspect_audio(path):
    """Legge a blocchi per non duplicare centinaia di MB in RAM."""
    with sf.SoundFile(str(path)) as f:
        if f.frames <= 0 or f.samplerate <= 0 or f.channels <= 0:
            raise ValueError('Audio vuoto o formato non valido')
        sum_sq, peak, count = 0.0, 0.0, 0
        for block in f.blocks(blocksize=65536, dtype='float32', always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError('Audio con NaN/Inf')
            peak = max(peak, float(np.max(np.abs(block))))
            sum_sq += float(np.sum(np.square(block, dtype=np.float64)))
            count += block.size
        if not count or count != f.frames * f.channels:
            raise ValueError('Audio incompleto')
        rms_db = 10.0 * math.log10(max(sum_sq / count, 1e-24))
        return AudioStats(f.frames, f.samplerate, f.channels, rms_db, peak)


def validate_processed_audio(source, result, *, min_rms_db=-65.0, max_loss_db=18.0):
    """Fallisce in modo sicuro. Le soglie sono prudenziali, non metriche SDR."""
    try:
        src, dst = inspect_audio(source), inspect_audio(result)
        if src.samplerate != dst.samplerate:
            return False, 'Sample rate differente'
        if src.channels != dst.channels:
            return False, 'Numero di canali differente'
        if abs(src.frames - dst.frames) > max(1, round(0.10 * src.samplerate)):
            return False, 'Durata differente (>100 ms)'
        if src.rms_db < min_rms_db or src.peak < 1e-5:
            return False, 'Originale già silenzioso: trattamento inutile'
        if dst.rms_db < min_rms_db or dst.peak < 1e-5:
            return False, 'Output silenzioso'
        if dst.rms_db < src.rms_db - max_loss_db:
            return False, f'Perdita eccessiva di livello ({dst.rms_db-src.rms_db:.1f} dB)'
        if dst.rms_db > src.rms_db + 12:
            return False, 'Aumento anomalo di livello (>12 dB)'
        return True, f'RMS {src.rms_db:.1f} → {dst.rms_db:.1f} dBFS'
    except Exception as exc:
        return False, f'Audio non valido: {exc}'


def atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


@contextmanager
def staged_song_dir(final_dir):
    """Commit di una nuova analisi solo dopo il completamento. Ripristino se rename fallisce."""
    final_dir = Path(final_dir)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stemtab_pending_', dir=final_dir.parent) as tmp:
        stage = Path(tmp) / 'song'
        stage.mkdir()
        yield stage
        backup = None
        if final_dir.exists():
            backup = final_dir.with_name('.stemtab_backup_' + uuid.uuid4().hex)
            final_dir.rename(backup)
        try:
            stage.rename(final_dir)
        except BaseException:
            if backup is not None:
                # Non cancellare il backup se il ripristino fallisce.
                backup.rename(final_dir)
            raise
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
