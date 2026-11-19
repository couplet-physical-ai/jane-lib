"""Recovery strategies, the per-class ladders, the bounded memory of one step, and the planner that picks the next
strategy. Pure: no routine, no camera; the recovery code that carries a plan out is in recover.py. The library starts a
fresh memory when the routine's step changes (one-step routines keep one memory for the run)."""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

from .failures import Cause, Failure, Occupancy, Stage

MAX_DECISIONS = 8            # decisions per step; the next one gives up
MAX_RUN_DECISIONS = 24       # decisions per run (every step together); the next one gives up
MAX_YAW_WINDOWS = 2          # yaw windows per arm
MAX_SKIPS = 4                # fixed place positions skipped at most (the filter set's bound on the wire)
HAND_RECENT_TICKS = 9        # monitor ticks (about 3 s) after a hand was seen
GRIP_STEP = 0.01             # m of grip depth added per deeper regrasp
GRIP_EXTRA_MAX = 0.02        # m: its cap
YAW_BUCKET_DEG = 30.0        # yaw buckets that tell one yaw window from another


class Family(enum.Enum):
    """The routine family, from what the routine exposes."""
    SPHERE = "sphere"   # one sphere, pick and place stations
    BOX = "box"         # box items in taught regions, one or more steps
    OTHER = "other"     # anything else: supervisor actions only


class Strategy(enum.Enum):
    WAIT_CLEAR = "wait_clear"
    CHECK_PLACE = "check_place"
    LOOK_AGAIN = "look_again"
    WRIST_LOOK = "wrist_look"
    YAW_WINDOW = "yaw_window"
    OTHER_ARM = "other_arm"
    REGRASP = "regrasp"
    REGRASP_DEEPER = "regrasp_deeper"
    OTHER_SPOT = "other_spot"
    CLEAR_SPOT = "clear_spot"
    CLEAR_WAY = "clear_way"
    SETTLE = "settle"
    GIVE_UP = "give_up"


ACTION = {
    Strategy.WAIT_CLEAR: "WAIT_CLEAR",
    Strategy.CHECK_PLACE: "RETRY_STAGE",
    Strategy.LOOK_AGAIN: "REPLAN_TO_OBSERVED",
    Strategy.WRIST_LOOK: "REPLAN_TO_OBSERVED",
    Strategy.YAW_WINDOW: "RETRY_STAGE",
    Strategy.OTHER_ARM: "RETRY_STAGE",
    Strategy.REGRASP: "REGRASP",
    Strategy.REGRASP_DEEPER: "REGRASP",
    Strategy.OTHER_SPOT: "RETRY_STAGE",
    Strategy.CLEAR_SPOT: "RETRY_STAGE",
    Strategy.CLEAR_WAY: "RETRY_STAGE",
    Strategy.SETTLE: "RETRY_STAGE",
    Strategy.GIVE_UP: "GIVE_UP",
}

S = Strategy
_MOTION_LADDERS = {  # a planning or motion failure (no path / straight line / IK / collision at start), by stage
    Stage.APPROACH: (S.YAW_WINDOW, S.OTHER_ARM, S.REGRASP, S.GIVE_UP),
    Stage.GRASP: (S.YAW_WINDOW, S.OTHER_ARM, S.GIVE_UP),
    Stage.LIFT: (S.OTHER_ARM, S.REGRASP, S.GIVE_UP),
    Stage.TRANSPORT: (S.OTHER_SPOT, S.OTHER_ARM, S.GIVE_UP),
    Stage.PLACE: (S.OTHER_SPOT, S.OTHER_ARM, S.GIVE_UP),
    Stage.VERIFY: (S.CHECK_PLACE, S.GIVE_UP),
    Stage.PERCEPTION_MISS: (S.LOOK_AGAIN, S.GIVE_UP),
    Stage.REACH: (S.REGRASP, S.CLEAR_WAY, S.LOOK_AGAIN, S.GIVE_UP),
    Stage.COLLISION: (S.SETTLE, S.GIVE_UP),
}


def ladder(f: Failure) -> tuple[Strategy, ...]:
    """The ordered strategies for a failure class (exhaustive over causes)."""
    c = f.cause
    if c is Cause.NOT_SEEN:
        return (S.CHECK_PLACE, S.LOOK_AGAIN, S.WRIST_LOOK, S.GIVE_UP)
    if c is Cause.PARTLY_SEEN:
        return (S.WRIST_LOOK, S.CLEAR_WAY, S.LOOK_AGAIN, S.GIVE_UP)
    if c in (Cause.NO_PATH, Cause.NO_STRAIGHT_LINE, Cause.NO_IK, Cause.START_IN_COLLISION):
        return _MOTION_LADDERS[f.stage]
    if c is Cause.CAPACITY:
        return (S.OTHER_ARM, S.YAW_WINDOW, S.GIVE_UP)
    if c is Cause.STOPPED:
        return (S.LOOK_AGAIN, S.OTHER_ARM, S.GIVE_UP)
    if c in (Cause.MISSED, Cause.OFF_AIM):
        return (S.REGRASP, S.LOOK_AGAIN, S.REGRASP_DEEPER, S.GIVE_UP)
    if c is Cause.SLIPPED:
        return (S.REGRASP_DEEPER, S.LOOK_AGAIN, S.GIVE_UP)
    if c is Cause.FIXTURE_BLOCKED:
        return (S.LOOK_AGAIN, S.GIVE_UP)
    if c is Cause.OCCUPIED:
        return (S.CLEAR_SPOT, S.OTHER_SPOT, S.GIVE_UP)
    if c is Cause.NOT_VERIFIED:
        return (S.CHECK_PLACE, S.LOOK_AGAIN, S.GIVE_UP)
    if c in (Cause.ROUTINE_ERROR, Cause.UNKNOWN):
        return (S.SETTLE, S.LOOK_AGAIN, S.GIVE_UP)
    raise AssertionError(c)


@dataclass(frozen=True)
class Facts:
    """What the decision point and the routine say, beyond the failure text."""
    family: Family
    arm: str | None = None            # the arm the failed attempt used
    arm_yaw: float | None = None      # its tool yaw now (rad), when the attempt reached a pre-grasp
    approached: bool = False          # the attempt planned or reached a pre-grasp
    hand_recent: bool = False         # the hand checker saw a hand in the last few seconds
    has_clear_region: bool = False    # the place has a region to clear leftovers to
    has_positions: bool = False       # the place has several positions
    has_aside_region: bool = False    # the task has a region to set a blocking item aside


@dataclass
class Memory:
    """What one step has tried. Every counter is bounded; nothing is tried twice for the same class."""
    decisions: int = 0
    tried: set = field(default_factory=set)            # (class key, strategy)
    waited: bool = False
    place_checked: bool = False
    place_seen: bool = False                           # a second view saw the item in its place
    last_stage: Stage | None = None
    yaw_windows: list = field(default_factory=list)    # [(arm, yaw rad)]
    skip_positions: list = field(default_factory=list)
    grip_extra: float = 0.0


@dataclass(frozen=True)
class Plan:
    strategy: Strategy
    action: str
    key: str                   # the failure class
    confident: bool
    reason: str = ""           # why a give-up gives up

    @property
    def reflex(self) -> str:
        return f"generic:{self.key}:{self.strategy.value}"


def _applicable(s: Strategy, f: Failure, x: Facts, m: Memory) -> bool:
    box, sphere = x.family is Family.BOX, x.family is Family.SPHERE
    if s is S.WAIT_CLEAR:
        return x.hand_recent and not m.waited
    if s is S.CHECK_PLACE:
        after_place = f.cause is Cause.NOT_VERIFIED or m.last_stage in (Stage.PLACE, Stage.VERIFY, Stage.TRANSPORT)
        return (box or sphere) and after_place and not m.place_checked
    if s in (S.LOOK_AGAIN, S.SETTLE, S.REGRASP, S.GIVE_UP):
        return True
    if s is S.WRIST_LOOK:
        return box or (sphere and x.arm is not None)
    if s is S.YAW_WINDOW:
        n_arm = sum(1 for a, _ in m.yaw_windows if a == x.arm)
        return (box or sphere) and x.approached and x.arm is not None and x.arm_yaw is not None \
            and n_arm < MAX_YAW_WINDOWS
    if s is S.OTHER_ARM:
        return (box or sphere) and x.arm is not None
    if s is S.REGRASP_DEEPER:
        return box
    if s is S.OTHER_SPOT:
        return (box and not x.has_positions) or sphere
    if s is S.CLEAR_SPOT:
        occ = f.occupancy
        return box and (occ is Occupancy.OTHER_PART or occ is Occupancy.POSITION_TAKEN
                        or (occ is Occupancy.LEFTOVER and x.has_clear_region))
    if s is S.CLEAR_WAY:
        return box
    raise AssertionError(s)


def _key(s: Strategy, f: Failure, x: Facts) -> tuple:
    if s is S.YAW_WINDOW:   # another window is a different retry
        return (f.class_key(), s, x.arm, round(math.degrees(x.arm_yaw or 0.0) / YAW_BUCKET_DEG))
    if s is S.CLEAR_SPOT and f.occupancy is Occupancy.POSITION_TAKEN:
        return (f.class_key(), s)  # skipping a position may repeat for the next position (bounded below)
    return (f.class_key(), s)


def budget(f: Failure) -> Plan:
    """A give-up because a decision budget is used."""
    return Plan(S.GIVE_UP, "GIVE_UP", f.key(), False, "decision budget used")


def plan(f: Failure, x: Facts, m: Memory) -> Plan:
    """The next strategy for a failure; updates the memory. Always answers; reaches GIVE_UP in a bounded number of
    calls (MAX_DECISIONS) whatever the failures."""
    m.decisions += 1
    key = f.key()
    if m.decisions > MAX_DECISIONS:
        return budget(f)
    if m.place_seen:
        m.last_stage = f.stage
        return Plan(S.GIVE_UP, "GIVE_UP", key, True, "the item was seen in its place")
    steps = ladder(f)
    if x.hand_recent:
        steps = (S.WAIT_CLEAR, *steps)
    out = None
    for s in steps:
        if not _applicable(s, f, x, m):
            continue
        k = _key(s, f, x)
        if s is not S.GIVE_UP and k in m.tried:
            if not (s is S.CLEAR_SPOT and f.occupancy is Occupancy.POSITION_TAKEN and len(m.skip_positions) < MAX_SKIPS):
                continue
        m.tried.add(k)
        out = s
        break
    m.last_stage = f.stage
    if out is None or out is S.GIVE_UP:
        return Plan(S.GIVE_UP, "GIVE_UP", key, False, "nothing left to try for this failure")
    if out is S.WAIT_CLEAR:
        m.waited = True
    elif out is S.CHECK_PLACE:
        m.place_checked = True
    elif out is S.YAW_WINDOW:
        m.yaw_windows.append((x.arm, float(x.arm_yaw)))
    elif out is S.REGRASP_DEEPER:
        m.grip_extra = min(m.grip_extra + GRIP_STEP, GRIP_EXTRA_MAX)
    elif out is S.CLEAR_SPOT and f.occupancy is Occupancy.POSITION_TAKEN:
        m.skip_positions.append(len(m.skip_positions))
    return Plan(out, ACTION[out], key, True)
