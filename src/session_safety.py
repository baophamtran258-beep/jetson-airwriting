"""Conservative authorization helpers; no hand-ownership source is available."""
import math

COMMAND_PACKETS = {
    'M': (0xAA, 0x6E, 0x2B, 0xFF),
    'N': (0xAA, 0x99, 0x53, 0xFF),
    '0': (0xAA, 0x3D, 0x12, 0xFF),
    'P': (0xAA, 0xA2, 0x1D, 0xFF),
}


def match_identity(embedding, database, distance):
    if embedding is None:
        return None
    try:
        matches = []
        for name, reference in database.items():
            d = float(distance(embedding, reference))
            if not math.isfinite(d):
                return None
            if d < 1.0:
                matches.append(name)
        # Multiple matching identities are ambiguous even if one is closest.
        return matches[0] if len(matches) == 1 else None
    except (ValueError, TypeError, ArithmeticError):
        return None


def select_unique_face(faces, candidates):
    # A second detected face is enough to refuse, even if not enrolled.
    if len(faces) != 1:
        return None, 'NO FACE' if not faces else 'MULTIPLE FACES'
    if len(candidates) != 1:
        return None, 'UNKNOWN OR AMBIGUOUS FACE'
    return candidates[0], 'OK'


def session_expired(last_activity, now, timeout=20.0):
    return now < last_activity or now - last_activity >= timeout


def authorize_command(session_valid, tracking_valid, face_count, hand_count,
                      ownership_verified, character, confidence):
    """Policy only: caller must obtain independent verified ownership evidence.

    The current MediaPipe Hands integration cannot supply such evidence and
    therefore must never pass ownership_verified=True in production.
    """
    try:
        return bool(session_valid and tracking_valid and face_count == 1 and
                    hand_count == 1 and ownership_verified is True and
                    character in COMMAND_PACKETS and math.isfinite(confidence) and
                    confidence >= 0.85)
    except (TypeError, ValueError):
        return False
