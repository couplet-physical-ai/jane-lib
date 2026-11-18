//! The look skill from a skill or a task module: one typed question about the frames, one line.
//!
//! The look skill is a fine-tuned vision-language model the supervisor runs in some cells (key `vlm`). A library
//! asks it through the routine bridge ([`jl_core::AskLook`]); where the cell has no skill, or the skill abstained, the
//! answer is None and the caller does what it would do without it. No skill calls this yet.

use jl_core::{AskError, AskLook, LookAnswer, LookChoice, LookQuestion, Prob, Routine};

/// The look skill's answer to `question` and its probability, or None.
///
/// None: no skill in this cell, no answer, or the routine could not be asked. `fresh`: asked now, inside the caller's
/// timed call; otherwise the cached answer.
pub fn ask<R: Routine>(routine: &mut R, question: LookQuestion, fresh: bool) -> Option<(LookChoice, Option<Prob>)> {
    answer(routine, question, fresh).ok().flatten()
}

/// As [`ask`], with the request's error for a caller that counts it ([`AskError::kind`]; a library counts only
/// [`jl_core::ErrorKind::UnexpectedReply`], the shim counts the rest).
///
/// # Errors
/// [`AskError::Routine`]: the routine raised; [`AskError::UnexpectedReply`]: it answered with another kind, an answer
/// to another question, or an answer that does not belong to the question.
pub fn answer<R: Routine>(
    routine: &mut R,
    question: LookQuestion,
    fresh: bool,
) -> Result<Option<(LookChoice, Option<Prob>)>, AskError> {
    read(question, routine.ask(AskLook { question, fresh })?)
}

/// The typed answer of a reply to `question`.
fn read(question: LookQuestion, a: LookAnswer) -> Result<Option<(LookChoice, Option<Prob>)>, AskError> {
    let wrong = AskError::UnexpectedReply {
        op: "ask_look",
        got: "look_answer",
    };
    if a.question != question {
        return Err(wrong);
    }
    let a = a.checked().map_err(|_| wrong)?;
    Ok(a.answer.map(|c| (c, a.p)))
}

#[cfg(test)]
mod tests {
    use jl_core::{AskError, Detached, ErrorKind, LookAnswer, LookChoice, LookQuestion, LookText, Prob};

    use super::{answer, ask, read};

    #[test]
    fn answers_none_and_errors() {
        let p = Prob::new(0.9).ok();
        let a = LookAnswer {
            question: LookQuestion::Hand,
            answer: Some(LookChoice::Yes),
            p,
            age_s: 0.0,
        };
        assert_eq!(read(LookQuestion::Hand, a.clone()), Ok(Some((LookChoice::Yes, p))));
        assert_eq!(read(LookQuestion::Hand, LookAnswer::none(LookQuestion::Hand)), Ok(None));
        let e = read(LookQuestion::Placed, a);
        assert_eq!(e.err().map(|e| e.kind()), Some(ErrorKind::UnexpectedReply));
        let bad = LookAnswer {
            question: LookQuestion::Hand,
            answer: Some(LookChoice::Continue),
            p: None,
            age_s: 0.0,
        };
        assert!(read(LookQuestion::Hand, bad).is_err());
        let label = LookAnswer {
            question: LookQuestion::Label,
            answer: LookText::new("B-12").ok().map(LookChoice::Text),
            p: None,
            age_s: 1.5,
        };
        assert!(matches!(
            read(LookQuestion::Label, label),
            Ok(Some((LookChoice::Text(_), None)))
        ));
        // a routine that cannot be asked: no answer, and the routine's error for a caller that counts
        assert_eq!(ask(&mut Detached, LookQuestion::Monitor, true), None);
        assert!(matches!(
            answer(&mut Detached, LookQuestion::Monitor, false),
            Err(AskError::Routine { op: "ask_look", .. })
        ));
    }
}
