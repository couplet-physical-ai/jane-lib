# The generic skill library (jl v1): design

Status: design, written before the code; the code follows it (`jl-skills`, `jl-tasks/*`, and the Python build of
the same design, `python/generic/`).

## 1. What it is for

The round-1 library answers only for the P4a procedure: its `decide` returns nothing for any other task, so a task
the bench has never run gets the routine's bare default (always retry). The generic library gives every
pick-and-place task the full skill set, from what any routine and any work order expose:

- a **failure taxonomy** by generic stage, filled by one adapter from the routine's own failure text and notes;
- **recovery strategies** that work on any task (look again, other arm, regrasp, yaw-window exclusion, re-plan to
  what is observed, clear the spot, another spot, check the place first, wait for a clear work area);
- **geometry** (plane and sphere fits, box items from a height map, a free-spot search);
- a **learned hand checker** (frozen ResNet-18 features and a logistic head, run in candle from safetensors);
- **task modules** that declare only what is specific to a task. A task with no module gets everything generic.

It is built from the training shift logs, the lab's frozen routine code, the routine kit's API and general robotics
practice. Nothing in it is tuned on a task it has not trained on.

## 2. What a library sees

At a decision point (`decide`): the task id, the routine's verdict (its failure text, the arm it used), the attempt
record and the history of earlier attempts, the cameras (`top`, `wrist_l`, `wrist_r`) and the sensor block (gripper
opening, effort, closed-on-object and moving flags per arm), and the routine's caption. Through the routine bridge
(section 9) it can read the routine's notes, its object model, its taught regions, points from a camera, and the
routine's own looks; it can change the routine's parameters for the next attempt and run the routine's own looking
and clearing moves.

Two routine families exist today, and both are served:

| family | routines | object | regions | own recovery building blocks |
|---|---|---|---|---|
| sphere | the lab's `Transfer` (P4a) | a sphere of radius `r` | `stations` (pick, place: square, surface z) | `observe_top`, `look_with_wrist`, `grasp_candidates`, `choose_arm` |
| box | the routine kit's `PickPlace` and its subclasses | a box item from the item master (`size`, `faces`) | `routine_cfg` regions (pick, place, place_check, aside, grey_card), per step | `look`, `wrist_look`, `look_behind`, `push_aside`, `move_aside`, `relocate`, `place_leftover`, `place_occupant`, `verify_place`, `grasp_poses`, `release_poses`, `choose_arm(it, flip)` |

A routine of neither family still gets the taxonomy, the ladders and the actions; only the parameter changes are
skipped (the bridge answers "unsupported" and the library goes on).

### 2.1 A fact about the box routine that shapes everything

`PickPlace.run()` starts with `action, self.next_action = self.next_action, None`, and its challenge branches ask
`_allowed()`, which compares against `self.next_action`. So in the supervised mainline the decision taken after a
failed attempt never re-enables the routine's own look-again or regrasp branch: by the time a branch asks, the action
has been cleared. Only `REGRASP`'s flip survives (it is read into a local before the reset). The consequence: a
library that only picks supervisor actions changes almost nothing on a box task. The generic library therefore does
the re-perception, the spot changes and the clearing itself, through the routine's own primitives (section 6).

## 3. The failure taxonomy

Every failure becomes a `Failure { stage, cause, arm, label, numbers }`.

`stage` (exhaustive, nine values, the jl-core `FailureStage`): **approach, grasp, lift, transport, place, verify,
perception-miss, reach, collision**.

`cause` (exhaustive): `NotSeen`, `PartlySeen`, `NoPath` (no collision-free plan), `NoStraightLine`, `NoIk`,
`StartInCollision`, `Capacity` (the routine's torque/capacity check), `Stopped` (the motion was stopped: timeout,
trip, an abort from the monitor), `Missed` (fingers closed past the item), `Slipped`, `OffAim` (centring not
converged), `FixtureBlocked` (no grasp with the fingers clear of the fixture), `Occupied` (place taken, not empty, no
free spot or position), `NotVerified`, `RoutineError` (the routine raised), `Unknown`.

The adapter (`failures.rs` / `failures.py`, the only place that reads failure text) works in three steps:

1. Strip a leading `<tag>:<branch id>: ` prefix that the supervised mainline adds to a skipped branch's reason, and
   remember the branch id.
2. Match the routine's text. The phrases are the routine's own vocabulary and are generic (`no <object> found at the
   pick station` matches any object name):

   | routine text (either family) | stage | cause |
   |---|---|---|
   | `no … found at the pick station`; `item not seen at the pick spot`; `item not found at the pick spot` | perception-miss | NotSeen |
   | `item only partly seen at the pick spot` | perception-miss | PartlySeen |
   | `no arm reaches both …` | reach | NoIk |
   | `no collision-free grasp with both fingers clear of the fixture walls` | grasp | FixtureBlocked |
   | `pre-grasp unreachable` | approach | NoIk |
   | `grasp missed: fingers closed to …` | grasp | Missed |
   | `… still N mm off the aim …` | grasp | OffAim |
   | `nothing between the fingers after the lift`; `item slipped out on the lift` | lift | Slipped |
   | `no collision-free release …`; `no collision-free release / pre-place pose` | place | NoIk |
   | `no free spot …`; `no free position`; `the first position is taken`; `the place is not empty`; `the place for this part is taken by another part` | place | Occupied |
   | `placement not verified …` | verify | NotVerified |
   | `no collision-free path (<label>: <status>)` | by label | `start in collision` → StartInCollision, `IK failed` → NoIk, else NoPath |
   | `no straight-line path (<label>)` | by label | NoStraightLine |
   | `no collision-free IK (<label>)` | by label | NoIk |
   | `capacity check failed (<label>)`, `capacity trip`, `thermal trip` | by label | Capacity |
   | `trajectory timeout`, a monitor abort text | by the caption | Stopped |
   | `the front item cannot be slid aside …`, `push failed …`, `nowhere to set the front item down`, `the part in the way cannot be moved …` | reach | NoPath |
   | `mainline raised …` | by the caption | RoutineError |

   The **label** of a motion (`pre-grasp`, `descend to hover`, `descend`, `centre on the ball`, `lift`, `lift
   (back)`, `transport`, `descend to release`, `retreat`, `look again`, `pre-push`, `push`, `park …`) gives the
   stage: pre-grasp / descend / hover / centre → approach; lift → lift; transport → transport; release / retreat →
   place; look → perception-miss; push → reach; park → collision.
3. Anything not matched takes its stage from the caption (`grasp: …` → grasp, `lift` → lift, `transport` →
   transport, `place: …`/`release` → place, `observe`/`look` → perception-miss) and cause `Unknown`. An attempt that
   ended before any motion (`instant`) with no match is a perception-miss.

Evidence from the training shift logs (396 runs of P4a on the training pool, 21 conditions; 329 failed attempts):

| class | failed attempts | decided | next attempt ok | run ok |
|---|---|---|---|---|
| perception-miss / NotSeen | 112 | 93 | 27 | 32 |
| approach / NoPath, NoStraightLine, NoIk | 62 | 52 | 14 | 20 |
| grasp / FixtureBlocked | 52 | 31 | 0 | 0 |
| reach / NoIk | 42 | 31 | 0 | 0 |
| verify / NotVerified | 22 | 20 | 4 | 5 |
| transport / NoPath, StartInCollision | 10 | 10 | 2 | 2 |
| unclassified / RoutineError | 10 | 7 | 0 | 0 |
| lift / Slipped | 7 | 7 | 3 | 4 |
| grasp / OffAim | 6 | 6 | 3 | 3 |
| place / NoPath | 5 | 5 | 0 | 0 |
| place / Occupied | 1 | 1 | 1 | 1 |

Two patterns matter beyond the counts. (a) In about half of the runs whose verify failed, the object was in fact in
its place: the self-check missed it from the pole camera, the next attempt then found nothing at the pick and the
run ended as a failure. A second view of the place before redoing the work is the cheapest recovery in the table.
(b) Fixture-blocked grasps and unreachable arm choices never recovered by retrying: after one look-again the ladder
should end quickly instead of spending the attempt budget.

## 4. Recovery strategies

| strategy | supervisor action | what it changes for the next attempt | families |
|---|---|---|---|
| `LookAgain{widen}` | REPLAN_TO_OBSERVED | settle, look with the pole camera over the region widened by `widen`, find the object by shape (free-radius sphere fit, or box blobs matched to the item master with a relaxed tolerance), widen the routine's region to cover it, give the routine a target hint; adopt a measured sphere radius when it differs | sphere, box |
| `WristLook` | REPLAN_TO_OBSERVED | the routine's own wrist-camera look over the region, then behind tall items; the item found becomes the target hint | box (sphere: `look_with_wrist`) |
| `OtherArm` | RETRY_STAGE | the failed arm is tried second | both |
| `YawWindow{half}` | RETRY_STAGE | grasp candidates within ±`half` of the yaw at which the approach failed are dropped for that arm | both |
| `Regrasp{deeper}` | REGRASP | approach from the other side (box: the routine's flip), optionally a deeper grip | both |
| `OtherSpot` | RETRY_STAGE | the failed place spot is excluded; free spots from the library's own search of the place region are offered as extra release spots | both |
| `ClearSpot` | RETRY_STAGE | the routine's own clearing move: a leftover goes to the task's clear region, another step's part goes to its own place, a taken first position is skipped | box |
| `ClearWay` | RETRY_STAGE | the routine's own push of a taller front item aside | box |
| `CheckPlace` | RETRY_STAGE or GIVE_UP | a second view of the place (wrist camera); if the object is there, the next attempt reports the step done instead of redoing it (box), or the run stops early (sphere: the routine has no way to report it) | both |
| `WaitClear` | WAIT_CLEAR | none (the supervisor holds until no hand is seen) | both |
| `Settle` | RETRY_STAGE | none; a transient sensing fault or a routine error gets one plain retry | both |
| `GiveUp` | GIVE_UP | none | both |

Every recovery runs after the supervisor's back-off and before the next attempt. It only plans, looks, adjusts the
routine's parameters or runs the routine's own looking and clearing primitives (through the routine's own planner and
checks); it never commands a joint.

## 5. Ladders and bounded memory

Each failure class has an ordered ladder. At a decision point the library takes the first strategy of the class's
ladder that (1) the routine family supports, (2) has not already been tried for this class, and (3) is not an
identical retry of a strategy that already failed (same strategy, same arm, same yaw window, same spot). When nothing
is left, it gives up. Counters are bounded by construction (jl-core `bounded::Limit`, `NoRepeat`), so every ladder
reaches GIVE_UP in a bounded number of decisions; the supervisor's own budget (three attempts with motion, three
looks) bounds the rest.

| class | ladder |
|---|---|
| perception-miss / NotSeen | CheckPlace (only after a verify or place failure) → LookAgain(0.13 m) → WristLook → GiveUp |
| perception-miss / PartlySeen | WristLook → ClearWay → GiveUp |
| reach / NoIk, NoPath | Regrasp → OtherSpot → ClearWay → LookAgain → GiveUp (at most 2 decisions: 0 of 31 recovered in the logs) |
| approach / any | YawWindow(50°) → OtherArm → Regrasp → GiveUp |
| grasp / FixtureBlocked | LookAgain → GiveUp |
| grasp / Missed, OffAim | Regrasp → LookAgain → Regrasp{deeper} → GiveUp |
| lift / Slipped | Regrasp{deeper} + LookAgain → GiveUp |
| transport / any | OtherSpot → OtherArm → GiveUp |
| place / NoIk, NoPath, NoStraightLine | OtherSpot → OtherArm → GiveUp |
| place / Occupied | ClearSpot → OtherSpot → GiveUp |
| verify / NotVerified | CheckPlace → LookAgain → GiveUp |
| collision / Stopped | WaitClear (a hand was seen in the last 3 s) → LookAgain → OtherArm → GiveUp |
| any / Capacity | OtherArm → YawWindow → GiveUp |
| any / RoutineError, Unknown | Settle → LookAgain → GiveUp |

`default_decide` (no answer at all) is one plain retry, then give up.

## 6. How a never-seen task is served

1. `make(sup)` builds the library; the task id selects a task module if one exists, else the generic profile.
2. On the first hook call the library asks the bridge to `Describe` the routine: its family, object model, regions,
   steps and the work order's text. The generic profile is built from that (object kind and size, which regions exist,
   whether the place has positions, a clear region or a check region).
3. The monitor and hold questions go to the hand checker (section 8) on the top frame.
4. At a decision point the adapter classifies the failure, the ladder picks a strategy, and the recovery code is
   built for the routine's family. The box family's recoveries are the substance for a new task: look again with
   the wrist camera, push a front item aside, clear an occupied place, choose free spots, check the place a second
   time, regrasp from the other side.

## 7. Geometry

- **Plane fit:** RANSAC on three-point hypotheses with a fixed generator, inliers within 3 mm, then a least-squares
  refit of the inliers (normal and offset).
- **Sphere fit:** algebraic initial fit, then Gauss-Newton on centre and radius (free radius), with the radius kept
  inside the plausible band of the object class; reports RMS.
- **Sphere search:** proposals from a multi-radius search, kept when the free-radius fit agrees with the proposal's
  radius and rests on the support plane; votes merged by centre (as the round-1 search, generalised to any radius
  band).
- **Box items:** a height map of the region above the support, cells split at height steps, connected components,
  the top face's minimum-area box (yaw by 2° steps), matched to the item master on any allowed face with a relaxed
  tolerance (a partial top face is allowed when it is the only candidate at the item's height).
- **Free-spot search:** an occupancy grid of the place region (cells more than 8 mm above the support), a distance
  transform, and the free cells whose clearance exceeds the item's footprint radius plus a margin, ordered by distance
  to the region centre and thinned to one spot per footprint.

## 8. The learned hand checker

- Model: the torchvision ResNet-18 ImageNet weights (frozen, converted once to safetensors) and the round-1 logistic
  head trained on the training pool's hand labels (`hand.json`: 512 weights, intercept, band). Input: the top frame,
  short side 224, ImageNet normalisation, no crop.
- Rust runs it in candle; Python runs it in torch. A parity test runs both on the same frames.
- **Scene-relative gate.** A head trained on one bench can read a new bench's background as "hand". The checker
  therefore keeps a running minimum `b` of its raw probability over the last 30 ticks (about 10 s), capped at 0.6, and
  reports `hand = (p - b) / (1 - b)`. On the training logs `b` stays near 0, so the answers are the round-1 answers
  (1 false tick in 14,778 on runs without a hand); on an unfamiliar bench a constant bias is removed, while a hand
  entering the view still rises above it.
- Answers: a sure answer or none. Below the band's low edge (0.05): no hand (CONTINUE). At or above 0.65 (the
  supervisor's hand gate): a hand (PAUSE, P(PAUSE) = hand). In between: no answer. The reason is the supervisor's
  semantics: with no slower layer it applies an unsure answer like a sure one, and an unsure hand of 0.3-0.65 during a
  hold keeps the arm waiting (up to 8 s, re-armed every cycle); no answer there counts as clear, and with a slower
  layer it is asked instead. ABORT_STAGE is never answered (the logs hold too few aborts to learn from).
- On the training logs (P4a, 366 runs without a person's hand, 14,778 ticks): r1's raw answers and the gated ones
  both put 0.05 % of ticks in 0.3-0.65 and 1 tick at a sure hand; hold ticks that keep the arm waiting: 0 of 721 for
  both. On the 37 runs with a hand: 6 runs reach a sure hand for both; hold ticks that keep waiting: r1 15 of 175,
  generic 6 of 175 (unsure ones no longer hold).
- No other learned checker: the object checks are geometric (section 7).

## 9. The routine bridge

`bridge.py` (shipped in the library dir) is a pure adapter: it turns a typed request into calls on the routine
instance and returns what the routine reports. It holds no decisions, thresholds or retries, and it is the only place
where routine API names appear. Requests and replies are exhaustive enums in jl-core (`RoutineRequest`,
`RoutineReply`); JSON exists only on the wire inside the shim.

Requests: `Describe`, `Notes`, `ArmPose`, `Points` (a camera's points inside a region box, thinned), `LookItems`,
`WristLook`, `LookBehind`, `VerifyPlace`, `PlaceLeftover`, `PlaceOccupant`, `SetRegionHalf`, `SetObject`,
`SetGripDepth`, `SetFilters` (data the routine's candidate choices are filtered by: yaw windows, arm order, excluded
and extra place spots, a target hint, skipped positions, step already done), `PushAside`, `MoveAside`, `Relocate`.

`AskLook` (wire op `ask_look`, D61) asks the look skill a typed question (`LookQuestion`, the names of the skill's
question enum) and gets a `LookAnswer`: a `LookChoice` from that question's closed set (or `Text` for `label`), its
probability and age, or no answer where the cell has no skill. `bridge.py` answers it from the supervisor's `look`;
`jl_skills::look::ask` is the one-line helper. No skill asks yet.

## 10. Task modules

A task module declares, and decides nothing:

- the task id and the routine family it expects;
- object facts the routine does not carry (P4a: the sphere-radius band the free fit may adopt, 7-17 mm);
- inline-check rules for check ids that only that task has (P4a: the wrist-camera centring check: go on at or below
  4 mm, stop at or above 6 mm, unsure between);
- ladder overrides when its logs justify them (P4a: none beyond the generic ladders).

`jl-tasks/p4a` is the only module. Every other task gets the generic profile.

## 11. One design, two builds

- **generic-rs:** `jl-skills` (`failures`, `memory`, `ladder`, `recover`, `geometry`, `checker`, `library`) and
  `jl-tasks/p4a`, linked by the shim's `make_generic(sup, bridge, models_dir)`.
- **generic-py:** the same modules in Python (`python/generic/`), loaded by `rK.py` exactly like the round-1 library.
- Both use the same `bridge.py` and the same `models/`. The replay check requires both builds to give the same
  decision (action, strategy, parameters) on every recorded decision point.

## 12. Checks

- **Decision replay** on the training shift logs: every recorded decision point (failure text, notes, history) goes
  through the adapter and the ladder of both builds; they must agree, every point must classify, and every ladder
  must reach GIVE_UP within its bound when the same failure repeats.
- **One live run** of the P4a procedure through the shim, the Rust build loaded by `rK.py`.
- **Speed:** p95 per decision under 5 ms excluding the hand checker's network; measured and reported.
