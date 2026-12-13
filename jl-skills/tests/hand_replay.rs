//! The hand gate on the recorded training shifts (`tests/fixtures/hand-replay.json`, written by
//! `python/make_hand_replay.py`): every monitor and hold answer of this build equals the Python build's (to 1e-9), and
//! the hold ticks that keep the arm waiting (an answer at or above the supervisor's clear gate) match its counts:
//! with a hand present the round-1 rule's 15, and none after the hand left or on shifts without a hand.

use std::collections::BTreeMap;
use std::path::Path;

use jl_core::{CameraId, Channels, Frame, Frames, Library, Observation};
use jl_skills::library::Generic;
use serde::Deserialize;

mod common;

use common::{BridgeOnly, ScriptedHand};

type Lib = Generic<ScriptedHand>;

#[derive(Debug, Deserialize)]
struct Shift {
    hand: bool,
    /// (`m` monitor or `h` hold, the raw P(hand), where the hand was at a hold).
    ticks: Vec<(String, f64, String)>,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    clear_gate: f64,
    counts: BTreeMap<String, [u32; 2]>,
    shifts: Vec<Shift>,
    answers: Vec<Vec<Option<(f64, bool)>>>,
}

fn bump(c: &mut BTreeMap<String, [u32; 2]>, key: &str, waits: bool) {
    let e = c.entry(key.to_owned()).or_insert([0, 0]);
    e[0] = e[0].saturating_add(u32::from(waits));
    e[1] = e[1].saturating_add(1);
}

#[test]
fn hold_and_monitor_answers_on_the_training_shifts() -> Result<(), String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hand-replay.json");
    let fx: Fixture =
        serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let px = [0_u8; 3];
    let frame = Frame::new(1, 1, Channels::Rgb, &px).map_err(|e| e.to_string())?;
    let mut frames = Frames::new();
    frames.insert(CameraId::new("top"), frame);
    let obs = Observation {
        frames,
        ..Observation::default()
    };
    let mut counts = BTreeMap::new();
    for (n, (s, want)) in fx.shifts.iter().zip(&fx.answers).enumerate() {
        let mut lib: Lib = Generic::new(None, ScriptedHand::new(s.ticks.iter().map(|t| Some(t.1)).collect())?);
        for (k, ((kind, _, place), w)) in s.ticks.iter().zip(want).enumerate() {
            let got = if kind == "m" {
                <Lib as Library<BridgeOnly>>::monitor(&mut lib, &obs)
                    .map_err(|e| e.to_string())?
                    .and_then(|a| a.hand.map(|h| (h.get(), a.confidence.is_confident())))
            } else {
                <Lib as Library<BridgeOnly>>::hold(&mut lib, &obs)
                    .map_err(|e| e.to_string())?
                    .and_then(|a| a.hand.map(|h| (h.get(), a.confidence.is_confident())))
            };
            let same = match (got, *w) {
                (None, None) => true,
                (Some((a, ca)), Some((b, cb))) => (a - b).abs() <= 1e-9 && ca == cb,
                (Some(_), None) | (None, Some(_)) => false,
            };
            if !same {
                return Err(format!("shift {n} tick {k} ({kind}): rust {got:?}, python {w:?}"));
            }
            if kind == "h" {
                let waits = got.is_some_and(|(h, _)| h >= fx.clear_gate);
                if s.hand {
                    bump(&mut counts, "hand_hold", waits);
                    if place == "after" {
                        bump(&mut counts, "hand_hold_after", waits);
                    }
                } else {
                    bump(&mut counts, "no_hand_hold", waits);
                }
            }
        }
    }
    let waits = |k: &str| counts.get(k).map_or(0, |c| c[0]);
    if counts != fx.counts || waits("hand_hold_after") != 0 || waits("no_hand_hold") != 0 || waits("hand_hold") == 0 {
        return Err(format!(
            "hold ticks that keep waiting: rust {counts:?}, python {:?}",
            fx.counts
        ));
    }
    Ok(())
}
