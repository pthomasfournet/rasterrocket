//! The Windows route for an IPP queue that accepts PDF: the pages as one
//! PDF, each page a single image at its own size (see [`pdf_doc`]), passed
//! through to the queue untouched, as the CUPS route hands it to `lp`.  The
//! printer fits the pages to its media; rrocket fits nothing, and the job
//! has no sheet.  A print ticket ([`print_ticket`]) carries the copies and
//! the two-sided printing.
//!
//! The document is written to an anonymous temporary file while the pages
//! render, and the queue's job is started only once it is complete
//! ([`Job::finish`]): a run that fails or is interrupted before then leaves
//! no job in the queue, and the file is freed however the process ends.
//! Once the job is started nothing falls back to GDI: a failure is an error
//! naming the queue and the system's code.
//!
//! Whether a queue takes this route is asked by [`probe`], which starts no
//! job.

use std::fs::File;
use std::io::{Read as _, Seek as _};

use ::windows::Devices::Printers::{
    IppAttributeValue, IppAttributeValueKind, IppPrintDevice, PageConfigurationSettings,
    PdlPassthroughTarget,
};
use ::windows::Foundation::Collections::IIterable;
use ::windows::Storage::Streams::{DataWriter, IInputStream, InMemoryRandomAccessStream};
use ::windows::core::{Error, HRESULT, HSTRING};
use color::SampleDepth;
use encode::PdfPage;
use windows_sys::Win32::Foundation::{ERROR_NOT_SUPPORTED, ERROR_WRITE_FAULT};

use super::pdf_doc::{self, Document};
use super::route::Queue;
use super::ticket::print_ticket;
use super::windows::Settings;
use super::{Duplex, PageOut};
use crate::render::RenderError;

/// The document format passed through.
const PDF: &str = "application/pdf";

/// The IPP attribute whose upper bound is the most copies of a job.
const COPIES_SUPPORTED: &str = "copies-supported";

/// The IPP attribute listing the `sides` keywords a job may ask for.
const SIDES_SUPPORTED: &str = "sides-supported";

/// The bytes of the document handed to the queue's stream at a time.
const CHUNK_BYTES: usize = 1 << 20;

/// The facility of an `HRESULT` that wraps a system error code
/// (`FACILITY_WIN32`).
const FACILITY_WIN32: u32 = 7;

/// The `HRESULT` of the system error `code`.
const fn system_error(code: u32) -> HRESULT {
    HRESULT::from_components(1, FACILITY_WIN32, code)
}

/// What the printer interfaces answer in a session that may not pass
/// documents through: a session without an interactive logon.
const SESSION_REFUSED: HRESULT = system_error(ERROR_NOT_SUPPORTED);

/// A result of the printer interfaces.
type WinResult<T> = ::windows::core::Result<T>;

/// The message for the job of `queue` whose step `step` failed with the
/// system's `code` and `message`.
pub(crate) fn failure(queue: &str, step: &str, code: i32, message: &str) -> String {
    format!("the print job was not accepted by {queue:?}: {step} failed ({code:#010X}: {message})")
}

/// The upper bound of the ranges of `value`, an IPP `rangeOfInteger`
/// attribute; `None` for an attribute of another kind or without a range.
fn upper_bound(value: &IppAttributeValue) -> WinResult<Option<u32>> {
    if value.Kind()? != IppAttributeValueKind::RangeOfInteger {
        return Ok(None);
    }
    let ranges = value.GetRangeOfIntegerArray()?;
    let mut bound = None;
    for index in 0..ranges.Size()? {
        let end = u32::try_from(ranges.GetAt(index)?.End()?).unwrap_or(0);
        bound = bound.max(Some(end));
    }
    Ok(bound)
}

/// The keywords of `value`, an IPP `keyword` attribute; none for an
/// attribute of another kind.
fn keywords(value: &IppAttributeValue) -> WinResult<Vec<String>> {
    if value.Kind()? != IppAttributeValueKind::Keyword {
        return Ok(Vec::new());
    }
    let list = value.GetKeywordArray()?;
    (0..list.Size()?)
        .map(|index| list.GetAt(index).map(|keyword| keyword.to_string_lossy()))
        .collect()
}

/// The most copies `device` makes of a job and the `sides` keywords it
/// takes, each absent when the printer does not report the attribute.
fn capabilities(device: &IppPrintDevice) -> WinResult<(Option<u32>, Vec<String>)> {
    let names: Vec<HSTRING> = vec![COPIES_SUPPORTED.into(), SIDES_SUPPORTED.into()];
    let attributes = device.GetPrinterAttributes(&IIterable::<HSTRING>::from(names))?;
    let max_copies = match attributes.Lookup(&HSTRING::from(COPIES_SUPPORTED)) {
        Ok(value) => upper_bound(&value)?,
        Err(_) => None,
    };
    let sides = match attributes.Lookup(&HSTRING::from(SIDES_SUPPORTED)) {
        Ok(value) => keywords(&value)?,
        Err(_) => Vec::new(),
    };
    Ok((max_copies, sides))
}

/// Ask the queue `printer` whether a PDF can be passed through to it from
/// this session, and what copies and sides it then takes.  No job is
/// started: the session is tested by reading the user's default print
/// ticket, which a session that may not pass documents through is refused.
pub(crate) fn probe(printer: &str) -> Queue {
    let device = match IppPrintDevice::FromPrinterName(&HSTRING::from(printer)) {
        Ok(device) => device,
        Err(e) => {
            log::debug!("{printer:?} is not an IPP queue ({:#010X})", e.code().0);
            return Queue::NotPdf;
        }
    };
    match device.IsPdlPassthroughSupported(&HSTRING::from(PDF)) {
        Ok(true) => {}
        Ok(false) => {
            log::debug!("{printer:?} does not accept {PDF}");
            return Queue::NotPdf;
        }
        Err(e) => {
            log::debug!(
                "{printer:?} did not say whether it accepts {PDF} ({:#010X})",
                e.code().0
            );
            return Queue::NotPdf;
        }
    }
    if let Err(e) = device.UserDefaultPrintTicket() {
        if e.code() == SESSION_REFUSED {
            return Queue::SessionRefused;
        }
        log::debug!(
            "the print ticket of {printer:?} cannot be read ({:#010X})",
            e.code().0
        );
        return Queue::NotPdf;
    }
    let (max_copies, sides) = capabilities(&device).unwrap_or_else(|e| {
        log::debug!(
            "{printer:?} did not report its copies and sides ({:#010X})",
            e.code().0
        );
        (None, Vec::new())
    });
    log::debug!("{printer:?} accepts {PDF}: copies up to {max_copies:?}, sides {sides:?}");
    Queue::Pdf { max_copies, sides }
}

/// A print job being written as a PDF for the queue.
pub(crate) struct Job {
    /// The document, in an anonymous temporary file.
    document: Document,
    /// The queue's name.
    queue: String,
    /// The job's name (see [`super::job_title`]).
    title: String,
    copies: Option<u32>,
    duplex: Option<Duplex>,
}

/// Begin the document of the job `settings` describes for the queue
/// `printer`.  Its page images hold 8-bit samples and no profile: a
/// Windows print job is refused a deeper canvas and an output profile
/// before it begins.
///
/// # Errors
///
/// The temporary file could not be created or its first bytes written.
pub(crate) fn begin(printer: &str, settings: &Settings) -> Result<Job, String> {
    let document = pdf_doc::begin_temporary(SampleDepth::Eight, None).map_err(|e| e.to_string())?;
    Ok(Job {
        document,
        queue: printer.to_owned(),
        title: settings.title.clone(),
        copies: settings.copies,
        duplex: settings.duplex,
    })
}

impl PageOut for Job {
    fn write_page(&mut self, page: &PdfPage) -> Result<(), RenderError> {
        PageOut::write_page(&mut self.document, page)
    }
}

/// A failed step of a submission: its name and the system's error.
type StepError = (&'static str, Error);

/// `result`, its error named as that of `step`.
fn step<T>(step: &'static str, result: WinResult<T>) -> Result<T, StepError> {
    result.map_err(|e| (step, e))
}

/// A stream that reads `ticket`, which is not empty: the interface that
/// starts a job reads its ticket from a stream, and does not survive an
/// empty one.
fn ticket_stream(ticket: &str) -> WinResult<IInputStream> {
    debug_assert!(!ticket.is_empty(), "a print ticket is never empty");
    let memory = InMemoryRandomAccessStream::new()?;
    let writer = DataWriter::CreateDataWriter(&memory)?;
    writer.WriteBytes(ticket.as_bytes())?;
    let _ = writer.StoreAsync()?.join()?;
    let _ = writer.FlushAsync()?.join()?;
    let _ = writer.DetachStream()?;
    memory.GetInputStreamAt(0)
}

/// Copy `document`, from its current position to its end, into the output
/// stream of `target` in chunks of [`CHUNK_BYTES`], close the stream and
/// submit the job.
fn send(target: &PdlPassthroughTarget, document: &mut File) -> Result<(), StepError> {
    let output = step("GetOutputStream", target.GetOutputStream())?;
    let writer = step("CreateDataWriter", DataWriter::CreateDataWriter(&output))?;
    let mut chunk = vec![0; CHUNK_BYTES];
    loop {
        let read = step(
            "reading the print document",
            document.read(&mut chunk).map_err(Error::from),
        )?;
        if read == 0 {
            break;
        }
        step("WriteBytes", writer.WriteBytes(&chunk[..read]))?;
        let stored = step("StoreAsync", writer.StoreAsync().and_then(|op| op.join()))?;
        if usize::try_from(stored).ok() != Some(read) {
            return Err((
                "StoreAsync",
                Error::new(
                    system_error(ERROR_WRITE_FAULT),
                    format!("the queue's stream took {stored} of {read} bytes"),
                ),
            ));
        }
    }
    let _ = step("FlushAsync", writer.FlushAsync().and_then(|op| op.join()))?;
    let _ = step("DetachStream", writer.DetachStream())?;
    step("closing the output stream", output.Close())?;
    step("Submit", target.Submit())
}

/// Start the job `title` on `queue` with the print ticket `ticket`, send
/// it `document` and submit it.  A job started and not submitted is closed.
fn submit(queue: &str, title: &str, ticket: &str, document: &mut File) -> Result<(), StepError> {
    let device = step(
        "FromPrinterName",
        IppPrintDevice::FromPrinterName(&HSTRING::from(queue)),
    )?;
    let provider = step(
        "GetPdlPassthroughProvider",
        device.GetPdlPassthroughProvider(),
    )?;
    let ticket = step("writing the print ticket", ticket_stream(ticket))?;
    let page_settings = step(
        "PageConfigurationSettings",
        PageConfigurationSettings::new(),
    )?;
    let target = step(
        "StartPrintJobWithPrintTicket",
        provider.StartPrintJobWithPrintTicket(
            &HSTRING::from(title),
            &HSTRING::from(PDF),
            &ticket,
            &page_settings,
        ),
    )?;
    let sent = send(&target, document);
    if sent.is_err() {
        let _ = target.Close();
    }
    sent
}

impl Job {
    /// Complete the document and submit it to the queue as one job, with
    /// the print ticket of its copies and sides.
    ///
    /// # Errors
    ///
    /// No page was written, the document could not be completed, the run
    /// was interrupted before the job was started, or the queue did not
    /// take the job: that message names the queue, the step that failed
    /// and the system's code ([`failure`]).
    pub(crate) fn finish(self) -> Result<(), String> {
        let not_written =
            |e: &dyn std::fmt::Display| format!("the print document was not written: {e}");
        let mut file = pdf_doc::finish(self.document).map_err(|e| not_written(&e))?;
        file.rewind().map_err(|e| not_written(&e))?;
        // An interrupt either precedes the commit, and no job is started,
        // or follows it and leaves the job to the spooler.
        let Some(_committed) = crate::interrupt::commit() else {
            return Err("interrupted; no print job was started".to_owned());
        };
        let ticket = print_ticket(self.copies, self.duplex);
        submit(&self.queue, &self.title, &ticket, &mut file)
            .map_err(|(step, e)| failure(&self.queue, step, e.code().0, &e.message()))
    }
}

#[cfg(test)]
mod tests {
    use color::Gray8;
    use raster::Bitmap;

    use super::{Job, SESSION_REFUSED, begin, failure, probe};
    use crate::cleanup::Page;
    use crate::print::route::Queue;
    use crate::print::windows::{PRINT_TO_PDF, Settings, print_to_pdf};
    use crate::print::{PageSink, Spool};

    /// A job named `rrocket test`, without options.
    fn job(printer: &str) -> Job {
        let settings = Settings {
            printer: Some(printer.to_owned()),
            copies: None,
            duplex: None,
            gray: false,
            mono: false,
            title: "rrocket test".to_owned(),
            print_file: None,
            paper: None,
        };
        begin(printer, &settings).unwrap()
    }

    #[test]
    fn a_failed_submission_names_the_queue() {
        assert_eq!(SESSION_REFUSED.0.cast_unsigned(), 0x8007_0032);
        assert_eq!(
            failure(
                "Front desk",
                "StartPrintJobWithPrintTicket",
                0x8007_0032_u32.cast_signed(),
                "The request is not supported."
            ),
            "the print job was not accepted by \"Front desk\": StartPrintJobWithPrintTicket \
             failed (0x80070032: The request is not supported.)"
        );
    }

    #[test]
    fn a_queue_that_is_not_ipp_probes_as_not_pdf() {
        if !print_to_pdf("a_queue_that_is_not_ipp_probes_as_not_pdf") {
            return;
        }
        assert_eq!(probe(PRINT_TO_PDF), Queue::NotPdf);
    }

    /// A job for a queue that cannot be passed a document fails at
    /// submission with one message naming the queue, the step and the
    /// system's code, and starts no job there; a job of no page fails
    /// before the queue is asked.
    #[test]
    fn a_job_the_queue_does_not_take_fails_naming_it() {
        if !print_to_pdf("a_job_the_queue_does_not_take_fails_naming_it") {
            return;
        }
        let empty = job(PRINT_TO_PDF).finish().unwrap_err();
        assert_eq!(
            empty,
            "the print document was not written: cannot encode: a PDF needs at least one page"
        );
        let sink = PageSink::new();
        let page = Page::Gray(Bitmap::<Gray8>::new(4, 6, 1, false));
        sink.add((1, None), &page, (72.0, 72.0), None).unwrap();
        let mut spool = Spool::new(job(PRINT_TO_PDF));
        spool.write_through(&sink, 1).unwrap();
        let (job, appended) = spool.into_parts();
        assert_eq!(appended, [1]);
        let error = job.finish().unwrap_err();
        let head = format!(
            "the print job was not accepted by {PRINT_TO_PDF:?}: FromPrinterName failed (0x8"
        );
        assert!(error.starts_with(&head), "{error}");
        note!("a_job_the_queue_does_not_take_fails_naming_it: {error}");
    }
}
