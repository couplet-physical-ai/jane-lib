# The generic skill library (jl v1): design

Status: design, written before the code and kept in line with it (`jl-skills`, `jl-tasks/*`, and the Python build of
the same design, `python/jl_generic/` with its task modules in `python/jl_tasks/`). Updated after review pass 1.

## 1. What it is for

The round-1 library answers only for the P4a procedure: its `decide` returns nothing for any other task, so a task
the bench has never run gets the routine's bare default (always retry). The generic library gives every
pick-and-place task the full skill set, from what any routine and any work order expose:

- a **failure taxonomy** by generic stage, filled by one adapter from the routine's own failure text and notes;
- **recovery strategies** that work on any task (look again, other arm, regrasp, yaw-window exclusion, re-plan to
  what is observed, clear the spot, another spot, check the place first, wait for a clear work area);
- **geometry** (plane and sphere fits, box items from a height map, a free-spot search);
- a **learned hand checker** (frozen ResNet-18 features and a logistic head, read from safetensors);
- **task modules** that declare only what is specific to a task. A task with no module gets everything generic.

It is built from the training shift logs, the lab's frozen routine code, the routine kit's API and general robotics
practice. Nothing in it is tuned on a task it has not trained on.

## 2. What a library sees

At a decision point (`decide`): the task id, the routine's verdict (its failure text, the arm it used), the attempt
record and the history of earlier attempts, the cameras (`top`, `wrist_l`, `wrist_r`) and the sensor block (gripper
opening, effort, closed-on-object and moving flags per arm), and the routine's caption. Through the routine bridge
(section 9) it can read what the routine's notes say of the last attempt, its object model, its taught regions, points from a camera, and the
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
| `LookAgain{widen}` | REPLAN_TO_OBSERVED | settle, look with the pole camera over the region widened by `widen`, find the object by shape (free-radius sphere fit; box: the routine's own target, else a blob matched to the item master with a relaxed tolerance, the stand-in, only after a not-seen or partly-seen failure), widen the routine's region to cover it, give the routine a target hint; with no target and no stand-in allowed, clear any hint (the routine looks again on its own terms); adopt a measured sphere radius when it differs | sphere, box |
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

After the last strategy of a ladder the planner gives up (GIVE_UP; a give-up is not a strategy and carries no
recovery code).

Every recovery runs after the supervisor's back-off and before the next attempt. It only plans, looks, adjusts the
routine's parameters or runs the routine's own looking and clearing primitives (through the routine's own planner and
checks); it never commands a joint.

## 5. Ladders and bounded memory

Each failure class (stage and cause; for an occupied place, also what took it) has an ordered ladder. At a decision
point the library takes the first strategy of the class's ladder that (1) the routine family supports, (2) has not
already been tried for this class, and (3) is not an identical retry of a strategy that already failed (same strategy,
same arm, same yaw window). When nothing is left, it gives up. Counters and lists are bounded by construction (jl-core
`bounded::Limit`, `NoRepeat`, and a bounded list for yaw windows and skipped positions), so every ladder gives up in
a bounded number of decisions; the supervisor's own budget (three attempts with motion, three looks) bounds the rest.

**The memory belongs to a step.** A multi-step order (box routines) gets a fresh memory, a fresh candidate filter set
and a fresh grip-depth note whenever the routine's step changes (the step index of `Describe`); what step 1 tried does
not starve step 2's ladders, and step 1's spots, yaw windows or skipped positions never reach step 2. A filter set
carries its step, and the bridge applies it only while the routine is at that step. Per step: 8 decisions, the ninth
gives up; per run: 24.

| class | ladder (then give up) |
|---|---|
| perception-miss / NotSeen | CheckPlace (only after a verify, place or transport failure) → LookAgain(0.13 m) → WristLook |
| perception-miss / PartlySeen | WristLook → ClearWay → LookAgain |
| approach / NoPath, NoStraightLine, NoIk, StartInCollision | YawWindow(50°) → OtherArm → Regrasp |
| grasp / same | YawWindow → OtherArm |
| lift / same | OtherArm → Regrasp |
| transport, place / same | OtherSpot → OtherArm |
| verify / same | CheckPlace |
| perception-miss / same | LookAgain |
| reach / same | Regrasp → ClearWay → LookAgain |
| collision / same | Settle |
| any / Capacity | OtherArm → YawWindow |
| any / Stopped | LookAgain → OtherArm |
| any / Missed, OffAim | Regrasp → LookAgain → Regrasp{deeper} |
| any / Slipped | Regrasp{deeper} → LookAgain |
| any / FixtureBlocked | LookAgain |
| any / Occupied | ClearSpot → OtherSpot |
| any / NotVerified | CheckPlace → LookAgain |
| any / RoutineError, Unknown | Settle → LookAgain |

A hand seen in the last 3 s (9 monitor ticks) puts WaitClear first, once per step. `default_decide` (no answer at
all) is one plain retry, then give up.

**Errors.** A routine that cannot describe itself gets no decision (the hook returns the error: no answer, logged
and counted), never a decision for "a routine of no known family". A failed or mismatched request for the last
attempt or the arm's pose leaves that fact unknown. A recovery whose request fails ends there with a report
`{"strategy", "error": kind, "text"}`, never as "nothing found". Every error is counted once by kind (`checker`,
`non_finite`, `panic`, `bridge`, `wire`, `unexpected_reply`, `input`, `busy`; `take_errors`): in the compiled build
the shim counts what passes through it (a failed routine call, a hook's error, a panic) and the library what only it
sees (a checker failure it answered past, a reply of another kind, a measurement that is not finite); the Python
build counts all of it itself.

## 6. How a never-seen task is served

1. `make(sup)` builds the library; the task id selects a task module if one exists, else the generic profile.
2. At every decision point the library asks the bridge to `Describe` the routine: its family, object model, regions,
   current step and the work order's text. The generic profile is built from that (object kind and size, which regions exist,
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
- **Stand-ins (box, the relaxed match).** A look plants a blob matched to the item master's size in place of the
  routine's own target only after a not-seen or partly-seen failure (`recover::stand_in_allowed`). After any other
  failure, an `Unknown` one included, the routine explained what it saw in its own words (e.g. the item lies in a pose
  it does not pick from), and a stand-in would answer for its own look and skip its checks on a missing target: the
  hint is cleared and the routine looks again itself. The relaxed match (`geometry::size_distance`) bounds each
  top-face extent from both sides: at most 3 cm above and at least half (`SIZE_FACE_MIN_FRAC`) of the master's on the
  same face (a wall or rim seen edge-on is a sliver, not the item), height within 30 %. Only blobs whose centre lies
  in the routine's own pick region grown by half the master's largest top-face extent (`geometry::footprint_reach`: an
  item of the master's size centred there still reaches into the region) are candidates; a blob farther out is left to
  the routine's own matcher, which the widened look still asks.
- **Free-spot search:** an occupancy grid of the place region (cells more than 8 mm above or below the support, and
  cells no camera point fell in), and the free cells farther than the item's footprint radius plus a margin from every
  occupied cell and from the region's border (only the cells within the footprint's reach are checked), ordered by
  distance to the region centre and thinned to one spot per footprint.
- **Blocking items:** the items between the target and the robot (the direction from the target to the midpoint of
  the arm bases, from `Describe`; without it the bench's own layout, robot at -x), up to 15 cm ahead and 7 cm aside.

## 8. The learned hand checker

- Model: the torchvision ResNet-18 ImageNet weights (frozen, converted once to safetensors) and the round-1 logistic
  head trained on the training pool's hand labels (`hand.json`: 512 weights, intercept, band). Input: the top frame,
  short side 224, ImageNet normalisation, no crop.
- Rust runs it from safetensors directly (jl-skills `checker`, on the GPU through jl-gpu when one is usable); Python
  runs it in torch, in full fp32 (TF32 off for the forward pass only, `checker.fp32_forward`). Both choose the device the same way (`JL_CHECKER_DEVICE`: `auto` = the GPU when usable, else the
  CPU; `cpu`; `gpu`), so on one machine the two builds differ in language only, and both record it in their version
  (`generic-rs-3+gpu+threads=2+reuse=exact`, `generic-py-3+gpu`). A parity test runs both on the same frames.
- A checker that cannot answer (a malformed frame, a model error, a value that is not finite) gives no answer, never a
  clear one, and the error is counted.
- **Scene-relative gate.** A head trained on one bench can read a new bench's background as "hand". The checker
  therefore keeps a running minimum `b` of its raw probability over the last 30 ticks it learned from (capped at 0.3,
  once 5 are in) and reports `hand = (p - b) / (1 - b)`. It learns only from monitor ticks (never from a hold) whose
  gated answer is below 0.65 and that come more than 9 ticks after a hand was seen: a hand that stays in view, or is
  there from the start, is never learned as background. On the training logs `b` stays near 0, so the answers are the
  round-1 answers (1 false tick in 14,778 on runs without a hand); on an unfamiliar bench a constant bias up to 0.3 is
  removed, while a hand entering the view still rises above it.
- **monitor answers sure or not at all.** Below the band's low edge (0.05) it answers no hand (CONTINUE). At or above
  0.65 (the supervisor's hand gate) it answers a hand (PAUSE, P(PAUSE) = hand). In between it gives no answer. The
  reason is the supervisor's semantics: with no slower layer it applies an unsure answer like a sure one. With a
  slower layer, that layer is asked instead. ABORT_STAGE is never answered (the logs hold too few aborts to learn from).
- **hold answers an unsure hand as it reads, not confident: a deliberate exception** (the overseer's ruling, review pass 1).
  - A hold starts only after a sure hand.
  - With no slower layer, the supervisor keeps the arm waiting while the answered hand is at or above its clear gate
    (0.3; up to 8 s), which is round-1's rule. With a slower layer, that layer is asked.
  - Keeping the wait while the hand reads unsure is the conservative side for a real hand leaving the work area.
  - Not an error path: a reading that fails (no top frame, a checker error, a value that is not finite) is no answer,
    and a checker failure is counted. The two are separate in the code (`HandReading::{Sure, Unsure}` in Rust,
    `HandReading(hand, sure)` in Python).
- **On the training logs** (`python/make_hand_replay.py` → `jl-skills/tests/fixtures/hand-replay.json`; checked by
  `tests/hand_replay.rs` and `python/tests`: both builds' answers equal tick for tick):
  - 418 shifts, 40 of them with a person's hand.
  - Hold ticks that keep the arm waiting:
    - shifts with a hand: 15 of 195 (round-1's rule: 15);
    - after the hand has left (the scene's own hand timeline): 0 of 98;
    - shifts without a hand: 0 of 733.
  - Before this exception, generic kept the arm waiting on 8 of those hold ticks. All 7 it gave up were frames with the
    hand still in the scene (raw 0.40-0.56, gate baseline 0): 1 while the hand carried the item, 6 while it moved away.
  - Monitor ticks on shifts without a hand: 1 sure-hand tick in 14,778 and 0.05 % in 0.3-0.65, for round-1 and generic
    alike.
- No other learned checker: the object checks are geometric (section 7).

## 9. The routine bridge

`bridge.py` (shipped in the library dir) is a pure adapter: it turns a typed request into calls on the routine
instance and returns what the routine reports. It holds no decisions, thresholds or retries, and it is the only place
where routine API names (and the routine's note vocabulary) appear. Each request is a jl-core type paired with its
reply type (`Request`, `Routine::ask`); a reply of another kind is one `unexpected_reply` error. JSON exists only on
the wire inside the shim.

Requests: `Describe` (family, object model, regions, current step, cameras, work order, where the robot stands),
`LastAttempt` (the arm moved last and whether a pre-grasp was planned), `ArmPose`, `Points` (a camera's points inside
a region box, thinned), `Look`, `WristLook`, `LookBehind`, `VerifyPlace`, `PlaceLeftover`, `PlaceOccupant`,
`SetRegionHalf`, `SetObject`, `SetGripDepth`, `SetFilters` (data the routine's candidate choices are filtered by: the
step it was made for, yaw windows, arm order, excluded and preferred place spots, a target hint, pick and drop zones,
skipped positions), `MarkSearchRegion`, `MarkStepDone` (a second view saw the step done: the routine reports it done
on its next attempt there, with a note), `PushAside`, `MoveAside`, `Relocate`.

The filters are laid over the routine's own candidate lists, each falling back to the routine's own result when a
filter would leave nothing or applying it fails; the bridge never raises into the routine. "Arm first" runs the
routine's own arm choice with only that arm, then as it is. A box step's fixed positions are kept per step: a step
that had none is never given any.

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

- **generic-rs:** `jl-skills` (`failures`, `ladder` with the memory, `recover`, `geometry`, `checker`, `library`,
  `tasks`) and the task modules (`jl-tasks/*`, gathered by `jl-tasks/registry`), linked by the shim's
  `make_generic(sup, bridge, models_dir)`. Package entry: `python/package/generic_rs.py`.
- **generic-py:** the same modules in Python (`python/jl_generic/`, task modules in `python/jl_tasks/`). Package entry:
  `python/package/generic_py.py`.
- Both packages install their entry as `library/r1.py` (the slot the supervisor loads a bench library from) and use
  the same `bridge.py` and the same `models/`. The checks require both builds to give the same decision (action,
  strategy, confidence), the same requests and the same recovery report on every case.

## 12. Checks

- **Decision replay** on the training shift logs: every recorded decision point (failure text, notes, history) goes
  through the adapter and the ladder of both builds; they must agree, every point must classify, and every ladder
  must give up within its bound when the same failure repeats (`jl-skills/tests/replay.rs`, `python/replay.py`).
- **Scripted cases** (`python/make_recovery_cases.py` -> `jl-skills/tests/decide.rs`): both families, a multi-step
  order, failing and mismatched requests; the decisions, the requests sent, the recovery reports and the error counts
  of both builds must be identical.
- **Hooks on stand-ins** (`jl-skills/tests/decide.rs`, `python/tests/`): monitor and hold on frame sequences (a hand
  that stays, a hand at the start, an unfamiliar bench, a failing checker), each step starting fresh, errors counted;
  the bridge's per-step positions and filters and its fallbacks.
- **Through the shim** (`python/tests/test_shim_parity.py`, with the built extension): the compiled build loaded by
  `jane_lib.make_generic` gives the Python build's decisions, requests, recovery reports and error counts on the same
  scripted cases.
- **One live run** of the P4a procedure through the shim, the Rust build loaded by `rK.py`.
- **Speed:** p95 per decision under 5 ms excluding the hand checker's network; measured and reported.
