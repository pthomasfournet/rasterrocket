//! The [`RasterOptions`]-driven entry points: the sequential page iterator
//! and the channel-fed background render, which renders ahead of its
//! consumer.

use std::ops::ControlFlow;

use crate::{
    CancelToken, PageSet, RasterError, RasterOptions, RasterSession, RenderedPage, SessionConfig,
    open_session, open_session_from_bytes, render_page_gray, render_page_rgba,
};

// ── Sequential iterator ───────────────────────────────────────────────────────

struct RenderState {
    session: RasterSession,
    opts: RasterOptions,
    cursor: PageCursor,
}

impl RenderState {
    /// Advance the cursor and return the next page number to render, or
    /// `None` once the cursor is exhausted *or* the next page would fall past
    /// the document's `total_pages`.  Mirrors the documented clamp on
    /// `RasterOptions::last_page` (rendering stops at the last page in the
    /// document rather than erroring).
    fn next_in_range(&mut self) -> Option<u32> {
        let p = self.cursor.next_page()?;
        (p <= self.session.total_pages).then_some(p)
    }
}

/// Cursor over the pages to render.
///
/// `Range` walks every integer in `first..=last` (used when `RasterOptions::pages`
/// is `None`).  `Set` walks the explicit page numbers stored in a `PageSet` —
/// O(set length), not O(last − first), which matters when the set is sparse
/// across a wide range (e.g. `[1, u32::MAX]`).
enum PageCursor {
    Range(std::ops::RangeInclusive<u32>),
    Set { set: PageSet, idx: usize },
}

impl PageCursor {
    fn new(opts: &RasterOptions) -> Self {
        opts.pages
            .as_ref()
            .map_or(Self::Range(opts.first_page..=opts.last_page), |ps| {
                Self::Set {
                    set: ps.clone(),
                    idx: 0,
                }
            })
    }

    fn next_page(&mut self) -> Option<u32> {
        match self {
            Self::Range(r) => r.next(),
            Self::Set { set, idx } => {
                let p = *set.as_slice().get(*idx)?;
                *idx += 1;
                Some(p)
            }
        }
    }
}

fn validate_opts(opts: &RasterOptions) -> Option<RasterError> {
    if opts.dpi <= 0.0 || !opts.dpi.is_finite() {
        return Some(RasterError::InvalidOptions(format!(
            "dpi must be a positive finite number, got {}",
            opts.dpi
        )));
    }
    if opts.gray_alpha && !opts.transparent_background {
        return Some(RasterError::InvalidOptions(
            "gray_alpha selects the gray pages of a transparent backdrop: set \
             transparent_background too"
                .to_owned(),
        ));
    }
    if opts.deskew && opts.transparent_background {
        return Some(RasterError::deskew_needs_gray());
    }
    if opts.color == crate::ColorModel::Cmyk && opts.deskew {
        return Some(RasterError::deskew_needs_gray());
    }
    if opts.color == crate::ColorModel::Cmyk && opts.transparent_background {
        return Some(RasterError::cmyk_is_opaque());
    }
    if let Some(error) = profile_conflict(opts) {
        return Some(error);
    }
    if opts.pages.is_none() {
        if opts.first_page == 0 {
            return Some(RasterError::InvalidOptions(
                "first_page must be ≥ 1 (pages are 1-based)".to_owned(),
            ));
        }
        if opts.first_page > opts.last_page {
            return Some(RasterError::InvalidOptions(format!(
                "first_page ({}) > last_page ({})",
                opts.first_page, opts.last_page
            )));
        }
    }
    None
}

/// The refusal of a page kind the output profile of `opts` cannot give,
/// checked once before any page is rendered: a gray page (opaque, or with
/// [`gray_alpha`](RasterOptions::gray_alpha)) of an RGB profile, and an
/// RGBA page of a gray profile.
fn profile_conflict(opts: &RasterOptions) -> Option<RasterError> {
    use pdf_interp::OutputSpace;
    if opts.color == crate::ColorModel::Cmyk {
        return None;
    }
    let rgba = opts.transparent_background && !opts.gray_alpha;
    match opts.output_profile.as_ref()?.space() {
        OutputSpace::Rgb if !rgba => Some(RasterError::gray_page_of_rgb_profile()),
        OutputSpace::Gray if rgba => Some(RasterError::InvalidOptions(
            "the output profile is gray, so a page over a transparent backdrop is gray and \
             alpha: set gray_alpha too"
                .to_owned(),
        )),
        _ => None,
    }
}

/// The [`SessionConfig`] behind the [`RasterOptions`]-driven entry points:
/// the default config with the per-call options that live on the session.
/// The options' font directories come before those of the default config.
fn session_config_for(opts: &RasterOptions) -> SessionConfig {
    // Every field is named, so a field added to `RasterOptions` does not
    // compile here until it is placed on the session or listed as one the
    // page iterator applies.
    let RasterOptions {
        // Applied per page by the page iterator.
        dpi: _,
        first_page: _,
        last_page: _,
        deskew: _,
        pages: _,
        transparent_background: _,
        gray_alpha: _,
        depth: _,
        intent: _,
        black_point_compensation: _,
        preserve_black: _,
        color: _,
        cancel: _,
        draft_jpeg: _,
        // Applied by the channel's driver.
        lookahead: _,
        // Settings of the session.
        strict,
        purpose,
        annotations,
        text_antialias,
        vector_antialias,
        text_layers_only,
        overprint,
        decrypt_authorized,
        password,
        read_into_memory,
        font_dirs,
        system_fonts,
        image_budget,
        max_page_bytes,
        page_box,
        rotation,
        output_profile,
        proof,
    } = opts;
    let mut defaults = SessionConfig::default();
    let env_font_dirs = std::mem::take(&mut defaults.font_dirs);
    SessionConfig {
        strict: *strict,
        purpose: *purpose,
        annotations: *annotations,
        text_antialias: *text_antialias,
        vector_antialias: *vector_antialias,
        text_layers_only: *text_layers_only,
        overprint: *overprint,
        decrypt_authorized: *decrypt_authorized,
        password: password.clone(),
        read_into_memory: *read_into_memory,
        font_dirs: font_dirs.iter().cloned().chain(env_font_dirs).collect(),
        system_fonts: *system_fonts,
        image_budget: *image_budget,
        max_page_bytes: *max_page_bytes,
        page_box: *page_box,
        rotation: *rotation,
        output_profile: output_profile.clone(),
        proof: *proof,
        ..defaults
    }
}

pub(crate) fn render_pages(
    path: &std::path::Path,
    opts: &RasterOptions,
) -> impl Iterator<Item = (u32, Result<RenderedPage, RasterError>)> + use<> {
    if let Some(e) = validate_opts(opts) {
        return PageIter {
            state: Some(Err(e)),
        };
    }

    let session = open_session(path, &session_config_for(opts));
    page_iter_from_session(session, opts)
}

/// Render a range of pages from a PDF held entirely in memory (no file path).
///
/// Identical to [`render_pages`] but opens the session from owned bytes via
/// [`open_session_from_bytes`] — for callers that already hold the document
/// (e.g. a PDF extracted from an archive) and want to avoid a temp file.
pub(crate) fn render_pages_from_bytes(
    bytes: Vec<u8>,
    opts: &RasterOptions,
) -> impl Iterator<Item = (u32, Result<RenderedPage, RasterError>)> + use<> {
    if let Some(e) = validate_opts(opts) {
        return PageIter {
            state: Some(Err(e)),
        };
    }

    let session = open_session_from_bytes(bytes, &session_config_for(opts));
    page_iter_from_session(session, opts)
}

/// Build the page iterator shared by [`render_pages`] and
/// [`render_pages_from_bytes`]: wrap an opened session (or its open error) and
/// the render options into the deferred [`PageIter`] state.
fn page_iter_from_session(
    session: Result<RasterSession, RasterError>,
    opts: &RasterOptions,
) -> PageIter {
    let state = session.map(|session| RenderState {
        cursor: PageCursor::new(opts),
        session,
        opts: opts.clone(),
    });

    PageIter { state: Some(state) }
}

struct PageIter {
    state: Option<Result<RenderState, RasterError>>,
}

impl Iterator for PageIter {
    type Item = (u32, Result<RenderedPage, RasterError>);

    fn next(&mut self) -> Option<Self::Item> {
        // Surface a deferred validation/open error exactly once, then close.
        if self.state.as_ref()?.is_err() {
            let err = self.state.take()?.err()?;
            return Some((1, Err(err)));
        }

        let state = self.state.as_mut()?.as_mut().ok()?;
        let Some(page_num) = state.next_in_range() else {
            // Drop the session early so callers that peek past the end don't
            // hold the document open longer than needed.
            self.state = None;
            return None;
        };
        let rendered = render_one(&state.session, &state.opts, page_num);
        if matches!(rendered, Err(RasterError::Cancelled)) {
            // A cancelled run ends with the page that observed it.
            self.state = None;
        }
        Some((page_num, rendered))
    }
}

impl std::iter::FusedIterator for PageIter {}

// ── Channel-based render ──────────────────────────────────────────────────────

/// Catch a panic from a render closure and convert it to `RasterError::RenderPanic`.
///
/// Under `panic = "abort"` (the default release profile) `catch_unwind` is a
/// no-op: a panicking page still aborts the process.  Under `panic = "unwind"`
/// (test builds, and any embedder that opts in) the panic is caught and
/// returned as a per-page error so the render loop can continue.
///
/// Extracted as a generic helper so the panic-catch logic can be unit-tested
/// by injecting an arbitrary render function.
fn catch_page_panic<F>(page_num: u32, f: F) -> (u32, Result<RenderedPage, RasterError>)
where
    F: FnOnce() -> Result<RenderedPage, RasterError> + std::panic::UnwindSafe,
{
    let result = std::panic::catch_unwind(f);
    let outcome = match result {
        Ok(r) => r,
        Err(payload) => Err(panic_payload_to_render_panic(page_num, payload.as_ref())),
    };
    (page_num, outcome)
}

/// Render one page, mapping any panic to `Err(RasterError::RenderPanic)`.
///
/// # `AssertUnwindSafe` justification
///
/// `render_one` receives a shared `&RasterSession` and `&RasterOptions` and
/// mutates neither.  The only interior mutation is in
/// `lend_decoders`/`reclaim_decoders`, which move GPU decoder handles out of
/// thread-local storage into a locally-owned `PageRenderer` and back.  An
/// unwind between those two calls drops the drop guard that wraps the
/// renderer, which returns the handles to TLS, so a panicking page does
/// not even degrade the next page's decoder backend.  No state shared with
/// other pages is mutated, and the panicking page's local `PageRenderer` is
/// discarded rather than reused — we resume from the next page number.
/// `AssertUnwindSafe` is therefore sound: a caught panic cannot leave the
/// session, the options or thread-local decoder slots in an inconsistent
/// state that would corrupt subsequent pages.
fn render_one_caught(
    session: &RasterSession,
    opts: &RasterOptions,
    page_num: u32,
) -> (u32, Result<RenderedPage, RasterError>) {
    catch_page_panic(
        page_num,
        std::panic::AssertUnwindSafe(|| render_one(session, opts, page_num)),
    )
}

/// The body of the [`render_channel`] thread, with every panic site —
/// including session setup — inside a single `catch_unwind`.
///
/// `open_session` is a deep parser entry point (decryption, xref repair,
/// page-tree walks over adversarial input).  If it — or the page cursor —
/// panicked *outside* the catch, the thread would unwind, `tx` would
/// drop, and the consumer would observe a silently closed channel with no
/// `(page_num, Err)` ever delivered: total, undiagnosable page loss.  Catching
/// here guarantees the contract documented on [`render_channel`]: a setup
/// panic is delivered as `(1, Err(RasterError::RenderPanic { .. }))` before the
/// channel closes, exactly as a per-page panic is.  Under `panic = "abort"`
/// (the default release profile) this is a no-op; the guarantee holds for
/// `panic = "unwind"` builds and embedders that opt in.
///
/// `AssertUnwindSafe` is sound here: every value the closure touches is either
/// freshly created inside it (`session`, `cursor`) or owned by the
/// calling thread and read only (`path`, `opts`).  `tx` is a `SyncSender`, which carries no
/// unwind-observable invariant — a partially-sent item cannot exist because
/// `send` is atomic per message.  Nothing observable by a *later* call is
/// mutated through a shared reference.
///
/// The pages render through [`crate::ordered::run_in_order`]: up to
/// [`RasterOptions::lookahead`] pages past the first one not yet sent
/// render at once on the render pool, and this thread sends them in page
/// order.  A send that fails (the receiver is gone) or a cancellation
/// through [`RasterOptions::cancel`] ends the run: once the token is
/// raised, the next page to be sent is sent as [`RasterError::Cancelled`],
/// pages not yet begun are skipped, and those rendering finish and are
/// dropped.
fn render_channel_worker(
    tx: &std::sync::mpsc::SyncSender<(u32, Result<RenderedPage, RasterError>)>,
    pool: &rayon::ThreadPool,
    path: &std::path::Path,
    opts: &RasterOptions,
) {
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let session = match open_session(path, &session_config_for(opts)) {
            Ok(s) => s,
            Err(e) => {
                let _sent = tx.send((1, Err(e)));
                return;
            }
        };

        let window = opts
            .lookahead
            .unwrap_or_else(|| crate::ordered::default_window(pool));
        let total = session.total_pages;
        let mut cursor = PageCursor::new(opts);
        let pages = std::iter::from_fn(move || cursor.next_page()).take_while(move |&p| p <= total);
        let session = &session;
        // The pages render on the render pool, which runs nothing else:
        // their parallel work (the deskew sweep) never waits on a worker
        // held by a consumer, and no worker ever waits on a channel; only
        // this thread does, in `report`.
        let unsent = crate::ordered::run_in_order(
            pool,
            window,
            pages,
            |page_num| render_one_caught(session, opts, page_num),
            |_, (page_num, rendered)| {
                // A page rendered ahead is not sent once the token is
                // raised: the next page sent is the cancelled one.
                let rendered = match rendered {
                    Ok(_) if opts.cancel.as_ref().is_some_and(CancelToken::is_cancelled) => {
                        Err(RasterError::Cancelled)
                    }
                    other => other,
                };
                let cancelled = matches!(rendered, Err(RasterError::Cancelled));
                if tx.send((page_num, rendered)).is_err() || cancelled {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        );
        drop(unsent);
    }));

    if let Err(payload) = caught {
        // A panic escaped session setup or the page cursor.  Deliver it as a
        // page-1 RenderPanic so the consumer sees a loud per-page error rather
        // than an empty, silently closed channel.
        let _sent = tx.send((1, Err(panic_payload_to_render_panic(1, payload.as_ref()))));
    }
}

/// Extract a human-readable message from a caught panic payload and wrap it in
/// [`RasterError::RenderPanic`].  Shared by the per-page and worker-level
/// catch sites so payload handling stays identical.
fn panic_payload_to_render_panic(page: u32, payload: &(dyn std::any::Any + Send)) -> RasterError {
    let message = payload.downcast_ref::<&str>().map_or_else(
        || {
            payload
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_else(|| "panicked".to_owned())
        },
        |s| (*s).to_owned(),
    );
    RasterError::RenderPanic { page, message }
}

#[must_use]
pub(crate) fn render_channel(
    path: &std::path::Path,
    opts: &RasterOptions,
    capacity: usize,
) -> std::sync::mpsc::Receiver<(u32, Result<RenderedPage, RasterError>)> {
    use std::sync::mpsc;

    let capacity = capacity.max(1);
    let (tx, rx) = mpsc::sync_channel(capacity);

    if let Some(e) = validate_opts(opts) {
        let _sent = tx.send((1, Err(e)));
        return rx;
    }

    let pool = match render_pool() {
        Ok(pool) => pool,
        Err(e) => {
            let _sent = tx.send((1, Err(RasterError::BackendUnavailable(e.clone()))));
            return rx;
        }
    };

    let path_owned = path.to_owned();
    let opts_owned = opts.clone();
    let spawn_failure_tx = tx.clone();

    // The driver runs on a thread of its own, never on a rayon worker: it
    // blocks in `send` while the channel is full, and a blocked worker can
    // neither run the jobs queued behind it nor resume a render buried under
    // a job it stole.  It submits each page to the render pool and waits
    // for it there without stealing, since it is no worker of that pool.
    let spawned = std::thread::Builder::new()
        .name(CHANNEL_DRIVER_THREAD.to_owned())
        .spawn(move || render_channel_worker(&tx, pool, &path_owned, &opts_owned));
    if let Err(e) = spawned {
        let _sent = spawn_failure_tx.send((
            1,
            Err(RasterError::BackendUnavailable(format!(
                "the render thread did not start: {e}"
            ))),
        ));
    }

    rx
}

/// Name of the thread that drives one [`render_channel`] document.
const CHANNEL_DRIVER_THREAD: &str = "rasterrocket-channel";

/// The process-wide pool every [`render_channel`] page renders on, built
/// on first use and never dropped, or why it could not be built.
///
/// Its workers run page renders and the parallel work inside them, nothing
/// else: no caller's closure, so no worker is ever held by a consumer
/// blocked on a channel, and a page render never waits on a channel.  It
/// has as many threads as rayon's global pool has at its first use (read
/// from a thread outside every pool, so it follows `RAYON_NUM_THREADS` or
/// an embedder's `build_global`), fixed from then on, and is shared by
/// every open channel.  The workers keep their thread-local GPU decoders
/// across pages and documents for the life of the process; as the pool is
/// never dropped, its threads never exit during process teardown.
fn render_pool() -> Result<&'static rayon::ThreadPool, &'static String> {
    static POOL: std::sync::OnceLock<Result<rayon::ThreadPool, String>> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::scope(|scope| {
            scope
                .spawn(rayon::current_num_threads)
                .join()
                .unwrap_or_else(|_| rayon::current_num_threads())
        });
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("rasterrocket-render-{i}"))
            .stack_size(crate::RENDER_STACK_BYTES)
            .build()
            .map_err(|e| format!("the render thread pool did not start: {e}"))
    })
    .as_ref()
}

// ── Single-page render (gray + deskew, RGBA or CMYK) ──────────────────────────────────

fn render_one(
    session: &RasterSession,
    opts: &RasterOptions,
    page_num: u32,
) -> Result<RenderedPage, RasterError> {
    if opts.color == crate::ColorModel::Cmyk {
        crate::render_page_cmyk(session, page_num, opts)
    } else if opts.gray_alpha {
        crate::render_page_gray_alpha(session, page_num, opts)
    } else if opts.transparent_background {
        render_page_rgba(session, page_num, opts)
    } else {
        render_page_gray(session, page_num, opts)
    }
}

#[cfg(test)]
mod channel_tests {
    use std::path::Path;

    use super::*;

    fn valid_opts() -> RasterOptions {
        RasterOptions {
            dpi: 150.0,
            last_page: 1,
            ..RasterOptions::default()
        }
    }

    /// The render pool has as many threads as the global pool, however
    /// deep in another pool it is first asked for.
    #[test]
    fn the_render_pool_is_the_global_pools_size() {
        let global = std::thread::spawn(rayon::current_num_threads)
            .join()
            .expect("global pool size");
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("one-thread pool");
        let pool = one.install(|| render_pool().expect("render pool").current_num_threads());
        assert_eq!(pool, global);
    }

    #[test]
    fn validation_error_delivered_and_channel_closes() {
        let bad = RasterOptions {
            dpi: 0.0,
            ..valid_opts()
        };
        let rx = render_channel(Path::new("/irrelevant"), &bad, 4);
        let (page, res) = rx.recv().expect("first item must arrive");
        assert_eq!(page, 1);
        assert!(
            matches!(res, Err(RasterError::InvalidOptions(_))),
            "expected InvalidOptions, got {res:?}"
        );
        assert!(
            rx.recv().is_err(),
            "channel must be closed after validation error"
        );
    }

    #[test]
    fn session_open_failure_delivered_and_channel_closes() {
        let rx = render_channel(Path::new("/no_such_file_xyz.pdf"), &valid_opts(), 4);
        let (page, res) = rx.recv().expect("first item must arrive");
        assert_eq!(page, 1);
        assert!(res.is_err(), "expected Err from session open, got Ok");
        assert!(
            rx.recv().is_err(),
            "channel must be closed after session error"
        );
    }

    #[test]
    fn receiver_drop_does_not_panic() {
        let rx = render_channel(Path::new("/no_such_file_xyz.pdf"), &valid_opts(), 1);
        drop(rx);
    }

    #[test]
    fn capacity_zero_raised_to_one_no_deadlock() {
        let bad = RasterOptions {
            dpi: 0.0,
            ..valid_opts()
        };
        let rx = render_channel(Path::new("/irrelevant"), &bad, 0);
        assert!(
            rx.recv().is_ok(),
            "error item must be delivered even with capacity=0"
        );
        assert!(rx.recv().is_err(), "channel must be closed after error");
    }

    #[test]
    #[ignore = "requires tests/fixtures/corpus-01-native-text-small.pdf (not in repo)"]
    fn sparse_pages_only_yields_requested_pages() {
        // corpus-01 is a small native-text PDF — use pages 1 and 3 from it.
        // If the doc has fewer than 3 pages, the test still passes (page 3 won't arrive).
        let ps = crate::PageSet::new(vec![1, 3]).unwrap();
        let opts = RasterOptions {
            dpi: 72.0,
            first_page: 1,  // ignored when pages is Some
            last_page: 100, // ignored when pages is Some
            pages: Some(ps),
            ..RasterOptions::default()
        };
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
        let path = std::path::Path::new(&manifest_dir)
            .parent()
            .expect("parent dir should exist")
            .parent()
            .expect("grandparent dir should exist")
            .join("tests/fixtures/corpus-01-native-text-small.pdf");
        // Collect all yielded page numbers from the iterator
        let yielded: Vec<u32> = render_pages(path.as_path(), &opts)
            .filter_map(|(pn, r)| r.ok().map(|_| pn))
            .collect();
        assert!(
            !yielded.is_empty(),
            "expected at least one page to render successfully"
        );
        // Must only contain pages 1 and/or 3 — no 2, no 4+
        for pn in &yielded {
            assert!(
                *pn == 1 || *pn == 3,
                "unexpected page {pn} in sparse render output"
            );
        }
    }

    #[test]
    #[ignore = "requires tests/fixtures/corpus-01-native-text-small.pdf (not in repo)"]
    fn sparse_pages_channel_only_yields_requested_pages() {
        let ps = crate::PageSet::new(vec![1, 3]).unwrap();
        let opts = RasterOptions {
            dpi: 72.0,
            last_page: 100,
            pages: Some(ps),
            ..RasterOptions::default()
        };
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
        let path = std::path::Path::new(&manifest_dir)
            .parent()
            .expect("parent dir should exist")
            .parent()
            .expect("grandparent dir should exist")
            .join("tests/fixtures/corpus-01-native-text-small.pdf");
        let rx = render_channel(path.as_path(), &opts, 4);
        let mut yielded = Vec::new();
        while let Ok((pn, r)) = rx.recv() {
            if r.is_ok() {
                yielded.push(pn);
            }
        }
        assert!(
            !yielded.is_empty(),
            "expected at least one page to render successfully"
        );
        for pn in &yielded {
            assert!(
                *pn == 1 || *pn == 3,
                "unexpected page {pn} in sparse channel output"
            );
        }
    }

    #[test]
    fn validation_errors_match_between_iterator_and_channel() {
        let bad = RasterOptions {
            dpi: -1.0,
            ..valid_opts()
        };
        let (_, iter_err) = render_pages(Path::new("/irrelevant"), &bad)
            .next()
            .expect("iterator must yield one item");
        let rx = render_channel(Path::new("/irrelevant"), &bad, 1);
        let (_, chan_err) = rx.recv().expect("channel must yield one item");
        let Err(RasterError::InvalidOptions(i)) = iter_err else {
            panic!("iterator returned wrong variant: {iter_err:?}")
        };
        let Err(RasterError::InvalidOptions(c)) = chan_err else {
            panic!("channel returned wrong variant: {chan_err:?}")
        };
        assert_eq!(i, c, "validation error messages must be identical");
    }

    /// A page kind the output profile cannot give is refused before any
    /// page renders; the kinds it gives pass.
    #[test]
    fn profile_conflicts_are_refused_up_front() {
        let profile = |name: &str| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/icc")
                .join(name);
            let bytes = std::fs::read(path).unwrap();
            Some(std::sync::Arc::new(
                pdf_interp::OutputProfile::from_bytes(bytes).unwrap(),
            ))
        };
        let opts = |name: &str, transparent: bool, gray_alpha: bool| RasterOptions {
            output_profile: profile(name),
            transparent_background: transparent,
            gray_alpha,
            ..RasterOptions::new(72.0)
        };
        let refused =
            |o: &RasterOptions| matches!(validate_opts(o), Some(RasterError::InvalidOptions(_)));
        assert!(refused(&opts("printer-rgb-v4.icc", false, false)));
        assert!(refused(&opts("printer-rgb-v4.icc", true, true)));
        assert!(refused(&opts("printer-gray-v4.icc", true, false)));
        assert!(validate_opts(&opts("printer-rgb-v4.icc", true, false)).is_none());
        assert!(validate_opts(&opts("printer-gray-v4.icc", false, false)).is_none());
        assert!(validate_opts(&opts("printer-gray-v4.icc", true, true)).is_none());
    }

    #[test]
    fn pages_some_bypasses_first_last_page_validation() {
        // When pages=Some, first_page/last_page are documented as ignored —
        // validate_opts must not reject zero-value or inverted defaults.
        let ps = crate::PageSet::new(vec![3u32]).unwrap();
        let opts = RasterOptions {
            dpi: 72.0,
            first_page: 0, // would normally be rejected
            last_page: 0,  // would normally be rejected (< first_page after clamping)
            pages: Some(ps),
            ..RasterOptions::default()
        };
        assert!(
            validate_opts(&opts).is_none(),
            "zero first/last_page must be accepted when pages=Some"
        );
    }

    // ── panic-contract tests ──────────────────────────────────────────────
    //
    // These tests exercise `catch_page_panic` directly by injecting a
    // panicking (or ok-returning) closure.  Test builds use panic=unwind, so
    // catch_unwind is effective here even though the release profile uses
    // panic=abort.  This proves the catch→(page,Err)→continue semantics
    // that render_one_caught relies on.

    #[test]
    fn catch_page_panic_maps_panic_to_render_panic_variant() {
        // A closure that panics with a known message must arrive as
        // (page_num, Err(RasterError::RenderPanic { page, message })).
        let (pn, res) = catch_page_panic(7u32, || -> Result<RenderedPage, RasterError> {
            panic!("boom from page 7");
        });
        assert_eq!(pn, 7, "page number must be preserved through the catch");
        match res {
            Err(RasterError::RenderPanic { page, message }) => {
                assert_eq!(page, 7);
                assert!(
                    message.contains("boom from page 7"),
                    "panic message should be forwarded; got: {message:?}"
                );
            }
            other => panic!("expected RenderPanic, got {other:?}"),
        }
    }

    #[test]
    fn catch_page_panic_ok_path_is_transparent() {
        // A non-panicking closure must pass through unchanged.
        let dummy = RenderedPage {
            page_num: 3,
            width: 1,
            height: 1,
            pixels: crate::Pixels::U8(vec![128u8]),
            format: crate::PixelFormat::Gray8,
            dpi: 72.0,
            diagnostics: crate::PageDiagnostics::default(),
            skew: None,
        };
        let (pn, res) = catch_page_panic(3u32, move || -> Result<RenderedPage, RasterError> {
            Ok(dummy)
        });
        assert_eq!(pn, 3);
        assert!(res.is_ok(), "ok path must not be disturbed; got {res:?}");
    }

    #[test]
    fn catch_page_panic_loop_continues_after_panic() {
        // Simulate the render loop: two pages where page 1 panics, page 2
        // succeeds.  The consumer must receive (1, Err) then (2, Ok).
        let pages: &[(u32, bool)] = &[(1, true), (2, false)]; // (page_num, should_panic)
        let mut results = Vec::new();
        for &(page_num, should_panic) in pages {
            let item = catch_page_panic(page_num, move || -> Result<RenderedPage, RasterError> {
                assert!(!should_panic, "synthetic panic on page {page_num}");
                Ok(RenderedPage {
                    page_num,
                    width: 1,
                    height: 1,
                    pixels: crate::Pixels::U8(vec![0u8]),
                    format: crate::PixelFormat::Gray8,
                    dpi: 72.0,
                    diagnostics: crate::PageDiagnostics::default(),
                    skew: None,
                })
            });
            results.push(item);
        }
        // Page 1 must be (1, Err(RenderPanic))
        assert_eq!(results[0].0, 1);
        assert!(
            matches!(results[0].1, Err(RasterError::RenderPanic { page: 1, .. })),
            "page 1 must be RenderPanic; got {:?}",
            results[0].1
        );
        // Page 2 must be (2, Ok(_)) — loop continued past the panic
        assert_eq!(results[1].0, 2);
        assert!(
            results[1].1.is_ok(),
            "page 2 must succeed; got {:?}",
            results[1].1
        );
    }

    #[test]
    fn panic_payload_helper_extracts_str_string_and_fallback() {
        // &str payload (the common `panic!("literal")` shape).
        let from_str = std::panic::catch_unwind(|| panic!("str payload"))
            .map(|()| unreachable!())
            .unwrap_err();
        assert!(
            matches!(
                panic_payload_to_render_panic(2, from_str.as_ref()),
                RasterError::RenderPanic { page: 2, ref message } if message.contains("str payload")
            ),
            "str payload must carry through as a page-2 RenderPanic"
        );
        // String payload (formatted panic).
        let n = 9;
        let from_string = std::panic::catch_unwind(|| panic!("string {n}"))
            .map(|()| unreachable!())
            .unwrap_err();
        assert!(
            matches!(
                panic_payload_to_render_panic(3, from_string.as_ref()),
                RasterError::RenderPanic { page: 3, ref message } if message.contains("string 9")
            ),
            "String payload must carry through as a page-3 RenderPanic"
        );
        // Non-string payload → stable fallback, never re-panics.
        let from_other = std::panic::catch_unwind(|| std::panic::panic_any(123u32))
            .map(|()| unreachable!())
            .unwrap_err();
        assert!(
            matches!(
                panic_payload_to_render_panic(4, from_other.as_ref()),
                RasterError::RenderPanic { page: 4, ref message } if message == "panicked"
            ),
            "non-string payload must fall back to the stable \"panicked\" message"
        );
    }

    #[test]
    fn render_channel_worker_delivers_setup_panic_not_silent_close() {
        // The v1-class silent-total-loss guard: a panic in session setup must
        // arrive as (1, Err(RenderPanic)) on the channel, NOT a closed,
        // empty channel.  We can't make `open_session` panic from here, so we
        // drive the worker's catch boundary with a closure-shaped stand-in
        // that mirrors render_channel_worker's structure: a panic before the
        // first send must still be delivered to the consumer.
        use std::sync::mpsc;
        let (tx, rx) = mpsc::sync_channel::<(u32, Result<RenderedPage, RasterError>)>(4);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // Stand-in for `open_session` panicking before any page is sent.
            panic!("synthetic open_session panic");
        }));
        let payload = caught.expect_err("synthetic closure always panics");
        let _sent = tx.send((1, Err(panic_payload_to_render_panic(1, payload.as_ref()))));
        drop(tx);
        let received: Vec<_> = rx.iter().collect();
        assert_eq!(
            received.len(),
            1,
            "consumer must see exactly one delivered error, not an empty closed channel"
        );
        assert_eq!(received[0].0, 1);
        assert!(
            matches!(received[0].1, Err(RasterError::RenderPanic { page: 1, .. })),
            "setup panic must be a page-1 RenderPanic; got {:?}",
            received[0].1
        );
    }

    fn opts_with_pages(set: crate::PageSet) -> RasterOptions {
        RasterOptions {
            dpi: 72.0,
            first_page: 0,
            last_page: 0,
            pages: Some(set),
            ..RasterOptions::default()
        }
    }

    #[test]
    fn cursor_range_yields_inclusive_window() {
        let opts = RasterOptions {
            dpi: 72.0,
            first_page: 3,
            last_page: 5,
            ..RasterOptions::default()
        };
        let mut c = PageCursor::new(&opts);
        assert_eq!(c.next_page(), Some(3));
        assert_eq!(c.next_page(), Some(4));
        assert_eq!(c.next_page(), Some(5));
        assert_eq!(c.next_page(), None);
        assert_eq!(c.next_page(), None);
    }

    #[test]
    fn cursor_range_saturates_at_u32_max() {
        // last_page=u32::MAX is the documented "render to end of document" idiom.
        // next.saturating_add(1) must keep `next > end` once we've yielded u32::MAX.
        let opts = RasterOptions {
            dpi: 72.0,
            first_page: u32::MAX - 1,
            last_page: u32::MAX,
            ..RasterOptions::default()
        };
        let mut c = PageCursor::new(&opts);
        assert_eq!(c.next_page(), Some(u32::MAX - 1));
        assert_eq!(c.next_page(), Some(u32::MAX));
        assert_eq!(c.next_page(), None);
    }

    #[test]
    fn cursor_set_yields_exactly_set_members() {
        let ps = crate::PageSet::new(vec![5, 1, 10, 1]).unwrap();
        let opts = opts_with_pages(ps);
        let mut c = PageCursor::new(&opts);
        assert_eq!(c.next_page(), Some(1));
        assert_eq!(c.next_page(), Some(5));
        assert_eq!(c.next_page(), Some(10));
        assert_eq!(c.next_page(), None);
    }

    #[test]
    fn cursor_set_walks_only_set_length_for_sparse_input() {
        // Regression: previously `PageIter` walked every integer in
        // first()..=last() and probed `PageSet::contains` on each — for
        // [1, u32::MAX] that meant ~4.3 billion iterations.  The cursor must
        // yield exactly two pages and terminate.
        let ps = crate::PageSet::new(vec![1, u32::MAX]).unwrap();
        let opts = opts_with_pages(ps);
        let mut c = PageCursor::new(&opts);
        let mut yielded = Vec::new();
        while let Some(p) = c.next_page() {
            yielded.push(p);
            assert!(
                yielded.len() <= 2,
                "cursor yielded a third page on a 2-element PageSet"
            );
        }
        assert_eq!(yielded, vec![1, u32::MAX]);
    }
}

#[cfg(test)]
mod from_bytes_tests {
    use super::*;
    use crate::{BackendPolicy, DOCUMENT_IMAGE_BUDGET_BYTES};

    /// Two empty 100 × 100 pt pages.
    fn two_page_pdf() -> Vec<u8> {
        crate::test_pdf::assemble(&[
            "<</Type /Catalog /Pages 2 0 R>>",
            "<</Type /Pages /Kids [3 0 R 4 0 R] /Count 2>>",
            "<</Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]>>",
            "<</Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]>>",
        ])
    }

    /// The image budget reaches the session's document image store, from
    /// `RasterOptions` as from `SessionConfig`.
    #[test]
    fn image_budget_sizes_the_session_image_store() {
        let opts = RasterOptions::default();
        assert_eq!(opts.image_budget, DOCUMENT_IMAGE_BUDGET_BYTES);
        let session = open_session_from_bytes(two_page_pdf(), &session_config_for(&opts)).unwrap();
        assert_eq!(session.images.budget(), DOCUMENT_IMAGE_BUDGET_BYTES);

        let opts = RasterOptions {
            image_budget: 0,
            ..RasterOptions::default()
        };
        let config = session_config_for(&opts);
        assert_eq!(config.image_budget, 0);
        let session = open_session_from_bytes(two_page_pdf(), &config).unwrap();
        assert_eq!(session.images.budget(), 0);
        assert_eq!(
            SessionConfig::with_policy(BackendPolicy::CpuOnly).image_budget,
            DOCUMENT_IMAGE_BUDGET_BYTES
        );
    }

    /// The page byte budget reaches the session from `RasterOptions`: a
    /// 100 × 100 px RGB page is 30 000 bytes.
    #[test]
    fn the_page_budget_reaches_the_session() {
        for (budget, fits) in [(30_000, true), (29_999, false)] {
            let opts = RasterOptions {
                max_page_bytes: budget,
                ..RasterOptions::default()
            };
            let session =
                open_session_from_bytes(two_page_pdf(), &session_config_for(&opts)).unwrap();
            let size = session.page_size_px(1, 72.0);
            assert_eq!(size.is_ok(), fits, "budget {budget}: {size:?}");
        }
    }

    /// A minimal valid single-page PDF (one empty 612×792-pt page).
    fn minimal_pdf() -> Vec<u8> {
        b"%PDF-1.4\n\
1 0 obj\n<</Type /Catalog /Pages 2 0 R>>\nendobj\n\
2 0 obj\n<</Type /Pages /Kids [3 0 R] /Count 1>>\nendobj\n\
3 0 obj\n<</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]>>\nendobj\n\
xref\n0 4\n\
0000000000 65535 f\r\n\
0000000009 00000 n\r\n\
0000000056 00000 n\r\n\
0000000111 00000 n\r\n\
trailer\n<</Size 4 /Root 1 0 R>>\n\
startxref\n180\n%%EOF"
            .to_vec()
    }

    #[test]
    fn cancelled_options_end_the_iteration_after_one_page() {
        let mut opts = RasterOptions::new(72.0);
        let token = crate::CancelToken::new();
        token.cancel();
        opts.cancel = Some(token);
        let pages: Vec<_> = render_pages_from_bytes(two_page_pdf(), &opts).collect();
        assert_eq!(pages.len(), 1, "no page is rendered after cancellation");
        assert!(matches!(pages[0], (1, Err(RasterError::Cancelled))));
    }

    #[test]
    fn render_pages_from_bytes_renders_a_page() {
        let opts = RasterOptions::default();
        let pages: Vec<_> = render_pages_from_bytes(minimal_pdf(), &opts).collect();
        assert_eq!(
            pages.len(),
            1,
            "the one-page in-memory PDF must yield exactly one page"
        );
        let (n, res) = &pages[0];
        assert_eq!(*n, 1, "the single page is 1-based page 1");
        let page = res.as_ref().expect("first page renders");
        assert!(
            page.width > 0 && page.height > 0,
            "rendered page must have positive dimensions, got {}×{}",
            page.width,
            page.height
        );
        assert_eq!(
            page.pixels.as_u8().map(<[u8]>::len),
            usize::try_from(u64::from(page.width) * u64::from(page.height)).ok(),
            "grayscale buffer must be exactly width × height bytes"
        );
    }
}
