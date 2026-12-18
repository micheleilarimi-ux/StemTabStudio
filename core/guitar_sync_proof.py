"""Offset-specific permission for Smart Guitar. Never edit MIDI or WAV.
A first attack is local evidence, not proof of global drift-free alignment.
User consent is separate from changing the offset and bound to the exact pair.
"""
import hashlib
from guitar_debleed import verify_first_attack, partner_path


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def pending(offset):
    return {'confirmed':False,'offset_ms':int(offset),'method':'unverified'}


def trial_proof(result, stem, tab, midi_path, midi, offset, *, enabled,
                confirm_offset=None, actual_stem=None):
    """Update only the caller's in-memory result. Existing offsets stay intact.
    Caller must commit the result together with successfully rebuilt notation.
    """
    offset=int(offset); evidence=pending(offset)
    consent=result.get('guitar_debleed_consent') or {}
    if not isinstance(consent,dict) or consent.get('offset_ms')!=offset:
        result.pop('guitar_debleed_consent',None)
    if confirm_offset is not None and (confirm_offset!=offset or not enabled):
        raise ValueError('Offset cambiato o Smart Guitar non attivo.')
    if stem and actual_stem is None:actual_stem=file_hash(stem)
    expected=result.get('stem_sha256')
    if not stem or (expected and actual_stem!=expected):
        result.pop('guitar_debleed_consent',None)
        if confirm_offset is not None:raise ValueError('STEM non disponibile o diverso dalla prova.')
        return evidence
    if not enabled:return evidence
    peer=partner_path(stem,tab)
    if peer is None or not peer.is_file():
        result.pop('guitar_debleed_consent',None)
        if confirm_offset is not None:raise ValueError('Coppia STEM RoFormer non disponibile.')
        return evidence
    identity={'offset_ms':offset,'midi_sha256':file_hash(midi_path),
              'stem_sha256':actual_stem,'peer_sha256':file_hash(peer)}
    if confirm_offset is not None:
        result['guitar_debleed_consent']=identity
    if result.get('guitar_debleed_consent')==identity:
        return dict(evidence,confirmed=True,method='user_confirmed')
    result.pop('guitar_debleed_consent',None)
    if (result.get('auto_safe') is True and result.get('suggested_offset_ms')==offset
            and expected==actual_stem and result.get('midi_sha256')==identity['midi_sha256']):
        return dict(evidence,confirmed=True,method='auto_safe')
    local=verify_first_attack(stem,midi,offset)
    return dict(local,method='first_attack')
