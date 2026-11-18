"""The failure taxonomy and its one adapter: the routine's own failure text -> a typed Failure.

This module is the only place in the library that reads failure text. Everything after it works on the enums.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass


class Stage(enum.Enum):
    """Where in a pick-and-place sequence an attempt failed (jl-core FailureStage)."""
    APPROACH = "approach"
    GRASP = "grasp"
    LIFT = "lift"
    TRANSPORT = "transport"
    PLACE = "place"
    VERIFY = "verify"
    PERCEPTION_MISS = "perception_miss"
    REACH = "reach"
    COLLISION = "collision"


class Cause(enum.Enum):
    """Why it failed."""
    NOT_SEEN = "not_seen"
    PARTLY_SEEN = "partly_seen"
    NO_PATH = "no_path"
    NO_STRAIGHT_LINE = "no_straight_line"
    NO_IK = "no_ik"
    START_IN_COLLISION = "start_in_collision"
    CAPACITY = "capacity"
    STOPPED = "stopped"
    MISSED = "missed"
    SLIPPED = "slipped"
    OFF_AIM = "off_aim"
    FIXTURE_BLOCKED = "fixture_blocked"
    OCCUPIED = "occupied"
    NOT_VERIFIED = "not_verified"
    ROUTINE_ERROR = "routine_error"
    UNKNOWN = "unknown"


class Occupancy(enum.Enum):
    """What took the place, for Cause.OCCUPIED."""
    LEFTOVER = "leftover"            # something left in the place (to the task's clear region)
    OTHER_PART = "other_part"        # another step's part (to its own place)
    POSITION_TAKEN = "position_taken"  # the first of several positions is taken
    NO_POSITION = "no_position"      # every position is taken
    NO_SPOT = "no_spot"              # no free spot in the place fixture


@dataclass(frozen=True)
class Failure:
    stage: Stage
    cause: Cause
    occupancy: Occupancy | None = None
    label: str = ""          # the motion's label, when the text names one
    branch: str = ""         # the id of a routine branch that was skipped, when the text carries one
    instant: bool = False    # the attempt ended before any motion

    def key(self) -> str:
        """The class key of the reflex id (stage/cause)."""
        return f"{self.stage.value}/{self.cause.value}"

    def class_key(self) -> tuple:
        """The class the memory is indexed by: stage, cause and, for an occupied place, what took it."""
        return (self.stage, self.cause, self.occupancy)


_HEADS = (  # (head, cause): the motion's label follows the head, up to ':' or ')'
    ("no collision-free path (", Cause.NO_PATH),
    ("no straight-line path (", Cause.NO_STRAIGHT_LINE),
    ("no collision-free ik (", Cause.NO_IK),
    ("capacity check failed (", Cause.CAPACITY),
)
_PLAIN = (  # (substring, stage, cause, occupancy)
    ("only partly seen", Stage.PERCEPTION_MISS, Cause.PARTLY_SEEN, None),
    ("found at the pick", Stage.PERCEPTION_MISS, Cause.NOT_SEEN, None),
    ("not seen at the pick", Stage.PERCEPTION_MISS, Cause.NOT_SEEN, None),
    ("not found at the pick", Stage.PERCEPTION_MISS, Cause.NOT_SEEN, None),
    ("fixture walls", Stage.GRASP, Cause.FIXTURE_BLOCKED, None),
    ("no arm reaches", Stage.REACH, Cause.NO_IK, None),
    ("pre-grasp unreachable", Stage.APPROACH, Cause.NO_IK, None),
    ("grasp missed", Stage.GRASP, Cause.MISSED, None),
    ("off the aim", Stage.GRASP, Cause.OFF_AIM, None),
    ("nothing between the fingers", Stage.LIFT, Cause.SLIPPED, None),
    ("slipped out", Stage.LIFT, Cause.SLIPPED, None),
    ("no free spot", Stage.PLACE, Cause.OCCUPIED, Occupancy.NO_SPOT),
    ("no free position", Stage.PLACE, Cause.OCCUPIED, Occupancy.NO_POSITION),
    ("first position is taken", Stage.PLACE, Cause.OCCUPIED, Occupancy.POSITION_TAKEN),
    ("place is not empty", Stage.PLACE, Cause.OCCUPIED, Occupancy.LEFTOVER),
    ("taken by another part", Stage.PLACE, Cause.OCCUPIED, Occupancy.OTHER_PART),
    ("no collision-free release", Stage.PLACE, Cause.NO_IK, None),
    ("placement not verified", Stage.VERIFY, Cause.NOT_VERIFIED, None),
    ("cannot be slid aside", Stage.REACH, Cause.NO_PATH, None),
    ("push failed", Stage.REACH, Cause.NO_PATH, None),
    ("nowhere to set the front item down", Stage.REACH, Cause.NO_PATH, None),
    ("cannot be moved", Stage.REACH, Cause.NO_PATH, None),
    ("trajectory timeout", Stage.COLLISION, Cause.STOPPED, None),
    (" trip", Stage.COLLISION, Cause.STOPPED, None),
    ("raised", Stage.COLLISION, Cause.ROUTINE_ERROR, None),
)
_LABEL_STAGE = (  # (label word, stage), first match wins
    ("look", Stage.PERCEPTION_MISS),
    ("push", Stage.REACH),
    ("down beside", Stage.REACH),
    ("pre-grasp", Stage.APPROACH),
    ("hover", Stage.APPROACH),
    ("centre", Stage.APPROACH),
    ("release", Stage.PLACE),
    ("pre-place", Stage.PLACE),
    ("retreat", Stage.PLACE),
    ("back to pick", Stage.PLACE),
    ("set down", Stage.PLACE),
    ("transport", Stage.TRANSPORT),
    ("lift", Stage.LIFT),
    ("descend", Stage.APPROACH),
    ("park", Stage.COLLISION),
)
_CAPTION_STAGE = (
    ("look", Stage.PERCEPTION_MISS),
    ("observe", Stage.PERCEPTION_MISS),
    ("grasp", Stage.GRASP),
    ("lift", Stage.LIFT),
    ("transport", Stage.TRANSPORT),
    ("release", Stage.PLACE),
    ("place", Stage.PLACE),
    ("clear", Stage.REACH),
)


def _label_stage(label: str, caption: str) -> Stage:
    lab = _ascii_lower(label)
    for word, st in _LABEL_STAGE:
        if word in lab:
            return st
    return _caption_stage(caption, Stage.COLLISION)


def _caption_stage(caption: str, default: Stage) -> Stage:
    cap = _ascii_lower(caption)
    for word, st in _CAPTION_STAGE:
        if word in cap:
            return st
    return default


def _ascii_lower(text: str) -> str:
    return "".join(c.lower() if c.isascii() else c for c in text)


def _word(c: str) -> bool:
    return c.isalnum() or c == "_"


def strip_branch(text: str) -> tuple[str, str]:
    """`<word>:<id>: rest` (a skipped routine branch's id before the routine's text) -> (id, rest); else ("", text)."""
    i = text.find(":")
    if i <= 0 or not all(_word(c) for c in text[:i]):
        return "", text
    j = text.find(": ", i + 1)
    if j <= i + 1 or not all(_word(c) or c in ".:" for c in text[i + 1:j]):
        return "", text
    return text[i + 1:j], text[j + 2:]


def _labelled(text: str, low: str):
    """The first head found -> (label, the rest up to the closing parenthesis, lowercased, cause)."""
    for head, cause in _HEADS:
        i = low.find(head)
        if i < 0:
            continue
        j = i + len(head)
        k = j
        while k < len(text) and text[k] not in ":)":
            k += 1
        if k == j:
            continue
        rest = low[k:]
        e = rest.find(")")
        return text[j:k].strip(), rest if e < 0 else rest[:e], cause
    return None


def classify(reason: str, caption: str = "", instant: bool = False) -> Failure:
    """The routine's failure text (and its caption when the text names no stage) -> a Failure. Total: every text
    gets a stage and a cause."""
    branch, text = strip_branch(str(reason or "").strip())
    low = _ascii_lower(text)
    hit = _labelled(text, low)
    if hit is not None:
        label, rest, cause = hit
        if cause is Cause.NO_PATH and rest.startswith(": start in collision"):
            cause = Cause.START_IN_COLLISION
        elif cause is Cause.NO_PATH and "ik failed" in rest:
            cause = Cause.NO_IK
        return Failure(_label_stage(label, caption), cause, None, label, branch, instant)
    for sub, st, cause, occ in _PLAIN:
        if sub in low:
            if cause is Cause.ROUTINE_ERROR or cause is Cause.STOPPED:
                st = _caption_stage(caption, st)
            return Failure(st, cause, occ, "", branch, instant)
    default = Stage.PERCEPTION_MISS if instant else Stage.COLLISION
    return Failure(_caption_stage(caption, default), Cause.UNKNOWN, None, "", branch, instant)
