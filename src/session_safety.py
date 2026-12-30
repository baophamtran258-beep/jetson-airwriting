"""Session policy and gesture state, independent of native libraries."""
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
            if 0 <= d < 1.0:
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

    Hands alone cannot supply this evidence.
    """
    try:
        return bool(session_valid and tracking_valid and face_count == 1 and
                    hand_count == 1 and ownership_verified is True and
                    character in COMMAND_PACKETS and math.isfinite(confidence) and
                    not isinstance(confidence, bool) and 0.85 <= confidence <= 1.0)
    except (TypeError, ValueError):
        return False

# Experimental limits in face widths / seconds, to evaluate on the target.
MAX_GAP = 0.50
DEBOUNCE = 0.60


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def link_arm(box, pose, hands, width, height):
    """Pixel coordinates. Pose points carry visibility. Reject ambiguous chains."""
    if len(hands) != 1:
        return None, 'MULTIPLE HANDS' if hands else 'NO HAND'
    if len(pose) != 33 or len(hands[0]) != 21:
        return None, 'INCOMPLETE LANDMARKS'
    x, y, w, h = box
    hand = hands[0]

    def inside(p):
        return 0 < p[0] < width - 1 and 0 < p[1] < height - 1

    def visible(i):
        return inside(pose[i]) and 0.7 <= pose[i][2] <= 1

    if not all(inside(p) for p in hand):
        return None, 'HAND AT EDGE'
    if not all(visible(i) for i in (0, 2, 5, 11, 12)):
        return None, 'BODY OCCLUDED'
    if not all(x < pose[i][0] < x+w and y < pose[i][1] < y+h for i in (0, 2, 5)):
        return None, 'POSE FACE MISMATCH'
    if any(x <= a <= x+w and y <= b <= y+h for a, b in hand):
        return None, 'HAND OVER FACE'
    shoulders = pose[11:13]
    if (not min(p[0] for p in shoulders) < pose[0][0] < max(p[0] for p in shoulders)
            or not w <= distance(*shoulders) <= 4*w
            or min(p[1] for p in shoulders) <= y + h/2):
        return None, 'SHOULDERS MISMATCH'
    wrist = hand[0]
    if distance(wrist, (x+w/2, y+h/2)) > 3.5*w:
        return None, 'OUTSIDE ZONE'
    # Require both wrists to be observable so a competing match cannot be hidden.
    if not all(visible(i) for i in (15, 16)):
        return None, 'WRIST OCCLUDED'
    matches = [i for i in (0, 1) if distance(wrist, pose[15+i]) <= .35*w]
    if len(matches) != 1:
        return None, 'AMBIGUOUS WRIST'
    side = matches[0]
    if not all(visible(i+side) for i in (13, 17, 19, 21)):
        return None, 'ARM OCCLUDED'
    elbow = pose[13+side]
    if not all(.25*w <= distance(elbow, p) <= 3*w for p in (shoulders[side], wrist)):
        return None, 'ARM MISMATCH'
    if any(distance(pose[i+side], hand[j]) > .55*w
           for i, j in ((17, 20), (19, 8), (21, 4))):
        return None, 'FINGER MISMATCH'
    return (side, wrist, hand[8], distance(hand[4], hand[12]) < 40), 'OK'


class Session:
    def __init__(self):
        self.lock('SCAN FACE')

    def clear(self, reason):
        self.reason = reason
        self.points = []
        self.smooth = []
        self.release = self.arm = self.ready = None
        self.hand_count = 0
        self.samples = 0

    def lock(self, reason):
        self.face_count = 0
        self.owner = self.box = self.activity = self.checked = self.frame = None
        self.clear(reason)

    def key(self, key):
        if key == ord('r'):
            self.lock('MANUAL LOCK')
        elif key == ord('c'):
            self.clear('CLEARED')

    def face(self, stamp, boxes, identity, live, verified):
        if len(boxes) != 1:
            self.lock('MULTIPLE FACES' if boxes else 'FACE LOST')
            return False
        self.face_count = len(boxes)
        box = boxes[0]
        if self.owner is not None:
            if session_expired(self.activity, stamp):
                self.lock('TIMEOUT')
                return False
            if (not 0 < stamp - self.frame <= MAX_GAP
                    or distance(box, self.box) > .5*self.box[2]
                    or any(not .7 <= box[i]/self.box[i] <= 1.4 for i in (2, 3))):
                self.lock('TRACK LOST')
                return False
        if verified:
            if not identity or self.owner not in (None, identity) or live is not True:
                self.lock('SPOOF / UNCERTAIN' if identity and not live else 'IDENTITY FAILED')
                return False
            if self.owner is None:
                self.activity = stamp
            self.owner, self.checked = identity, stamp
        elif self.owner is None or stamp - self.checked >= .5:
            self.lock('VERIFY REQUIRED')
            return False
        self.box, self.frame = box, stamp
        return True

    def observe(self, pose, hands, width=640, height=480):
        if self.owner is None:
            return False
        arm, reason = link_arm(self.box, pose, hands, width, height)
        if not arm:
            self.clear(reason)
            return False
        side, wrist, point, pinch = arm
        if self.arm and (side != self.arm[0] or distance(wrist, self.arm[1]) > .65*self.box[2]):
            self.clear('HAND SWITCH')
            return False
        self.hand_count = len(hands)
        self.arm = arm
        self.samples += 1
        if self.samples < 3:
            self.reason = 'HOLD HAND STEADY'
            return False
        if pinch:
            if len(self.points) >= 1024:
                self.clear('STROKE TOO LONG')
                return False
            self.activity = self.frame
            self.release = None
            self.smooth = (self.smooth + [point])[-4:]
            self.points.append(tuple(int(sum(axis)/len(axis)) for axis in zip(*self.smooth)))
            self.reason = 'DRAWING'
        elif self.points:
            if self.release is None:
                self.release = self.frame
            self.reason = 'CONFIRMING'
            if self.frame - self.release >= DEBOUNCE:
                self.ready = self.frame
                return True
        else:
            self.reason = 'READY'
        return False

    def finish(self, now, char, confidence, packet, bus=None):
        """Only consume a release verified on this frame. Never retry a write."""
        if self.owner is None:
            return
        if session_expired(self.activity, now) or not 0 <= now-self.frame <= MAX_GAP:
            self.lock('STALE / TIMEOUT')
            return
        if (self.ready != self.frame or self.checked != self.frame or not self.points
                or not self.arm or self.arm[3] or not authorize_command(
                    self.owner is not None, self.checked == self.frame, self.face_count,
                    self.hand_count, self.samples >= 3, char, confidence)
                or not isinstance(packet, (bytes, bytearray, list, tuple))
                or tuple(packet) != COMMAND_PACKETS[char]):
            self.clear('COMMAND REJECTED')
            return
        data = list(COMMAND_PACKETS[char])
        self.clear('READY')
        if bus is not None:
            try:
                bus.xfer2(data)
            except Exception:
                self.lock('SPI ERROR')
                return
        return data
