//! Which of the two Windows routes a print job takes, chosen before its
//! first page renders: the PDF of page images passed through to the queue
//! untouched, or page bitmaps drawn through GDI.
//!
//! A queue takes the PDF when it is an IPP queue that accepts
//! `application/pdf`, the session may pass documents through, and the queue
//! reports that it makes the copies and prints the sides the job asks for.
//! Every other job takes GDI, whose own rules then send the copies again or
//! refuse the two-sided printing.  A printer that prints to a file is never
//! asked: its file is written through GDI.
//!
//! The choice is not revisited once made: the pages of the PDF route are
//! rendered for a document, those of the GDI route for the printer's sheet.

use super::Duplex;

/// The environment variable that overrides the choice (see [`forced`]).
pub(crate) const ROUTE_VAR: &str = "RR_PRINT_ROUTE";

/// What the queue answered, as the probe read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Queue {
    /// Not an IPP queue, or one that does not take PDF.
    NotPdf,
    /// The session may not pass documents through (non-interactive).
    SessionRefused,
    /// An IPP queue that takes PDF.
    Pdf {
        /// The upper bound of IPP `copies-supported`, when reported.
        max_copies: Option<u32>,
        /// The keywords of IPP `sides-supported`; empty when not reported.
        sides: Vec<String>,
    },
}

/// What [`ROUTE_VAR`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Forced {
    /// The rule of this module.
    Auto,
    /// GDI, the queue not asked.
    Gdi,
    /// The PDF route, or an error saying why the queue cannot take it.
    Pdf,
}

/// The route of a print job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// Page bitmaps through GDI; `why` when the queue takes PDF and this
    /// job still could not be passed through.
    Gdi { why: Option<&'static str> },
    /// The PDF of page images, passed through.
    Pdf,
}

/// Why a queue that is not an IPP queue taking PDF is not passed a PDF.
const NOT_PDF: &str = "the queue is not an IPP queue that accepts application/pdf";

/// Why a non-interactive session takes GDI.
const SESSION: &str = "Windows passes a document through to a printer from an interactive \
                       session only, and this session is not one";

/// Why a job of more copies than the queue reports takes GDI.
const COPIES: &str = "the queue does not report making that many copies of a document passed \
                      through";

/// Why a job of a two-sided mode the queue does not report takes GDI.
const SIDES: &str = "the queue does not report printing a document passed through on both \
                     sides turning on that edge";

/// The IPP `sides` keyword of `duplex`.
const fn sides_keyword(duplex: Duplex) -> &'static str {
    match duplex {
        Duplex::Long => "two-sided-long-edge",
        Duplex::Short => "two-sided-short-edge",
    }
}

/// What the value of [`ROUTE_VAR`] asks for: `auto` or no value for the
/// rule of this module, `gdi`, or `pdf`.
///
/// # Errors
///
/// Any other value, the message naming the variable and its values.
pub(crate) fn forced(value: Option<&str>) -> Result<Forced, String> {
    match value {
        None | Some("auto") => Ok(Forced::Auto),
        Some("gdi") => Ok(Forced::Gdi),
        Some("pdf") => Ok(Forced::Pdf),
        Some(other) => Err(format!(
            "{ROUTE_VAR}={other:?} is not a print route: it takes auto, gdi or pdf"
        )),
    }
}

/// Why a job of `copies` copies, two-sided as `duplex` says, cannot be
/// passed through to the queue that answered `queue`; `None` when it can.
/// A job that asks for copies or for two-sided printing needs the queue to
/// have reported the attribute that allows it.
fn refusal(queue: &Queue, copies: Option<u32>, duplex: Option<Duplex>) -> Option<&'static str> {
    let (max_copies, sides) = match queue {
        Queue::NotPdf => return Some(NOT_PDF),
        Queue::SessionRefused => return Some(SESSION),
        Queue::Pdf { max_copies, sides } => (*max_copies, sides),
    };
    if copies.is_some_and(|n| max_copies.is_none_or(|max| n > max)) {
        return Some(COPIES);
    }
    if duplex.is_some_and(|d| !sides.iter().any(|s| s == sides_keyword(d))) {
        return Some(SIDES);
    }
    None
}

/// The route of a job of `copies` copies, two-sided as `duplex` says, on
/// the queue `probe` asks, under `forced`; `print_file` is whether the job
/// names the file of a printer that prints to one.  `probe` is not called
/// under [`Forced::Gdi`] or with `print_file`.
///
/// # Errors
///
/// Under [`Forced::Pdf`], a job that cannot be passed through, the message
/// saying why.
pub(crate) fn choose(
    forced: Forced,
    print_file: bool,
    copies: Option<u32>,
    duplex: Option<Duplex>,
    probe: impl FnOnce() -> Queue,
) -> Result<Route, String> {
    let must = forced == Forced::Pdf;
    if print_file {
        return if must {
            Err(format!(
                "{ROUTE_VAR}=pdf cannot be used with --print-file: a printer that prints to \
                 a file takes its pages through GDI"
            ))
        } else {
            Ok(Route::Gdi { why: None })
        };
    }
    if forced == Forced::Gdi {
        return Ok(Route::Gdi { why: None });
    }
    let queue = probe();
    match refusal(&queue, copies, duplex) {
        None => Ok(Route::Pdf),
        Some(why) if must => Err(format!("{ROUTE_VAR}=pdf: {why}")),
        Some(why) => Ok(Route::Gdi {
            why: (queue != Queue::NotPdf).then_some(why),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::{Forced, Queue, Route, choose, forced};
    use crate::print::Duplex;

    /// An IPP queue that takes PDF, reporting `max_copies` and `sides`.
    fn pdf(max_copies: Option<u32>, sides: &[&str]) -> Queue {
        Queue::Pdf {
            max_copies,
            sides: sides.iter().map(|&s| s.to_owned()).collect(),
        }
    }

    const ALL_SIDES: [&str; 3] = ["one-sided", "two-sided-long-edge", "two-sided-short-edge"];

    /// The route of a job without `--print-file` under `Forced::Auto`.
    fn auto(copies: Option<u32>, duplex: Option<Duplex>, queue: Queue) -> Route {
        choose(Forced::Auto, false, copies, duplex, || queue).unwrap()
    }

    #[test]
    fn the_route_variable_takes_three_values() {
        assert_eq!(forced(None), Ok(Forced::Auto));
        assert_eq!(forced(Some("auto")), Ok(Forced::Auto));
        assert_eq!(forced(Some("gdi")), Ok(Forced::Gdi));
        assert_eq!(forced(Some("pdf")), Ok(Forced::Pdf));
        for bad in ["xps", "", "PDF", " gdi"] {
            let error = forced(Some(bad)).unwrap_err();
            for part in ["RR_PRINT_ROUTE", "auto", "gdi", "pdf"] {
                assert!(error.contains(part), "{part} in {error}");
            }
        }
    }

    #[test]
    fn a_pdf_queue_passes_through() {
        assert_eq!(auto(None, None, pdf(Some(99), &ALL_SIDES)), Route::Pdf);
        assert_eq!(
            auto(Some(99), Some(Duplex::Short), pdf(Some(99), &ALL_SIDES)),
            Route::Pdf
        );
    }

    #[test]
    fn copies_past_the_queue_take_gdi() {
        let route = auto(Some(3), None, pdf(Some(1), &ALL_SIDES));
        assert!(matches!(route, Route::Gdi { why: Some(_) }), "{route:?}");
        assert_eq!(auto(Some(1), None, pdf(Some(1), &ALL_SIDES)), Route::Pdf);
    }

    #[test]
    fn an_unsupported_side_takes_gdi() {
        let sides = ["one-sided", "two-sided-long-edge"];
        let route = auto(None, Some(Duplex::Short), pdf(Some(99), &sides));
        assert!(matches!(route, Route::Gdi { why: Some(_) }), "{route:?}");
        assert_eq!(
            auto(None, Some(Duplex::Long), pdf(Some(99), &sides)),
            Route::Pdf
        );
    }

    #[test]
    fn unreported_attributes_pass_only_plain_jobs() {
        assert_eq!(auto(None, None, pdf(None, &[])), Route::Pdf);
        let copies = auto(Some(2), None, pdf(None, &[]));
        assert!(matches!(copies, Route::Gdi { why: Some(_) }), "{copies:?}");
        let duplex = auto(None, Some(Duplex::Long), pdf(None, &[]));
        assert!(matches!(duplex, Route::Gdi { why: Some(_) }), "{duplex:?}");
    }

    #[test]
    fn a_refused_session_takes_gdi_with_a_reason() {
        let Route::Gdi { why: Some(why) } = auto(None, None, Queue::SessionRefused) else {
            panic!("a refused session passed through");
        };
        assert!(why.contains("interactive"), "{why}");
    }

    /// A queue that does not take PDF prints through GDI without a word:
    /// there was nothing to pass through.
    #[test]
    fn a_queue_that_does_not_take_pdf_takes_gdi_without_a_reason() {
        assert_eq!(
            auto(Some(2), Some(Duplex::Long), Queue::NotPdf),
            Route::Gdi { why: None }
        );
    }

    #[test]
    fn a_print_file_never_probes() {
        let unasked = || -> Queue { panic!("the queue was asked") };
        assert_eq!(
            choose(Forced::Auto, true, None, None, unasked),
            Ok(Route::Gdi { why: None })
        );
        assert_eq!(
            choose(Forced::Gdi, false, None, None, unasked),
            Ok(Route::Gdi { why: None })
        );
        assert_eq!(
            choose(Forced::Gdi, true, None, None, unasked),
            Ok(Route::Gdi { why: None })
        );
    }

    #[test]
    fn forced_pdf_is_an_error_when_the_queue_says_no() {
        let must = |copies, queue: Queue| choose(Forced::Pdf, false, copies, None, || queue);
        let not_pdf = must(None, Queue::NotPdf).unwrap_err();
        assert!(
            not_pdf.contains("RR_PRINT_ROUTE=pdf") && not_pdf.contains("application/pdf"),
            "{not_pdf}"
        );
        let session = must(None, Queue::SessionRefused).unwrap_err();
        assert!(session.contains("interactive"), "{session}");
        let copies = must(Some(3), pdf(Some(1), &ALL_SIDES)).unwrap_err();
        assert!(copies.contains("copies"), "{copies}");
        let file = choose(Forced::Pdf, true, None, None, || -> Queue {
            panic!("the queue was asked")
        })
        .unwrap_err();
        assert!(file.contains("--print-file"), "{file}");
        assert_eq!(must(Some(1), pdf(Some(1), &ALL_SIDES)), Ok(Route::Pdf));
    }
}
