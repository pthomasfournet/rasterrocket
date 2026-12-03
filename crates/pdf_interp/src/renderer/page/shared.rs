//! The page-wide state of a renderer: what every renderer of one page
//! shares, adopts or folds back.
//!
//! A page is drawn by more than one renderer: the renderers of its tiling
//! cells and Type 3 glyphs, those of its band windows, and the renderer of
//! its CPU pass after a refused device recording.  Each holds a
//! [`PageShared`]: the memos are shared by reference, the work watchdog is
//! adopted from the previous renderer and its consumption folded back, and
//! the diagnostics are folded into the parent's or carried to the next
//! window.  The units move whole ([`PageShared::for_child`],
//! [`PageShared::fold_child`], [`PageMemos`]), so a renderer of the page
//! cannot be built with a part of the page's state missing.

use std::cell::OnceCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use pdf::ObjectId;

use super::diagnostics::{PageDiagnostics, RenderAbort};
use super::{
    MAX_PAGE_OPS, PAGE_RENDER_DEADLINE_SECS, form_memo, image_memo, pattern_memo, text_census,
    trace,
};
use crate::resources::IMAGE_FILTER_COUNT;
use crate::resources::image::colorspace::TintBudget;

/// The page's decoded, parsed and resolved resources and its
/// tint-transform budget, shared by every renderer of the page.
#[derive(Clone)]
pub(super) struct PageMemos {
    /// Image `XObjects` already decoded on this page, and the document's
    /// shared decodes.
    pub(super) image: image_memo::SharedImageMemo,
    /// The tint-transform work left to the images of the page.
    pub(super) tint: Rc<TintBudget>,
    /// Shadings and tiling cells already resolved on this page.
    pub(super) pattern: pattern_memo::SharedPatternMemo,
    /// Form `XObjects` already parsed on this page.
    pub(super) form: form_memo::SharedFormMemo,
}

impl PageMemos {
    /// Empty memos of the page `page_id`, with the page's whole
    /// tint-transform budget.
    fn page(page_id: ObjectId) -> Self {
        Self {
            image: image_memo::ImageMemo::shared(page_id, Arc::default()),
            tint: Rc::new(TintBudget::page()),
            pattern: pattern_memo::PatternMemo::shared(),
            form: form_memo::FormMemo::shared(),
        }
    }
}

/// The work watchdog of a renderer: the operators it may execute, the
/// page's deadline and cancellation flag, and why it stopped, if it did.
pub(super) struct Watchdog {
    /// Maximum operators this renderer may execute before the render is
    /// aborted.
    pub(super) op_budget: u64,
    /// Absolute wall-clock deadline for this page render.
    pub(super) deadline: Option<std::time::Instant>,
    /// Number of operators executed so far by this renderer.
    pub(super) ops_executed: u64,
    /// Set to `Some(reason)` when the render stops early; `None` means ok.
    /// Checked after `execute`; surfaces as `Err` in the per-page result.
    pub(super) budget_exceeded: Option<RenderAbort>,
    /// Caller-owned cancellation flag, polled before every operator; `true`
    /// stops the render with [`RenderAbort::Cancelled`].
    pub(super) cancel: Option<Arc<AtomicBool>>,
}

impl Watchdog {
    /// The watchdog of a page render starting now: `MAX_PAGE_OPS`
    /// operators within `PAGE_RENDER_DEADLINE_SECS`.
    fn page() -> Self {
        Self {
            op_budget: MAX_PAGE_OPS,
            deadline: Some(
                std::time::Instant::now()
                    + std::time::Duration::from_secs(PAGE_RENDER_DEADLINE_SECS),
            ),
            ops_executed: 0,
            budget_exceeded: None,
            cancel: None,
        }
    }

    /// The work this watchdog may still allow: its operator budget less
    /// the operators executed (zero once spent, so a renderer adopting it
    /// trips on its first operator), its deadline, its cancellation flag
    /// and why it stopped, if it did.
    pub(super) fn remaining(&self) -> WorkBudget {
        WorkBudget {
            ops: self.op_budget.saturating_sub(self.ops_executed),
            deadline: self.deadline,
            cancel: self.cancel.clone(),
            exceeded: self.budget_exceeded.clone(),
        }
    }

    /// The watchdog continuing the page's from `budget`, a
    /// [`Self::remaining`] of an earlier renderer of the page.
    pub(super) fn continuing(budget: WorkBudget) -> Self {
        Self {
            op_budget: budget.ops,
            deadline: budget.deadline,
            ops_executed: 0,
            budget_exceeded: budget.exceeded,
            cancel: budget.cancel,
        }
    }

    /// Fold the operations a finished child renderer's watchdog counted,
    /// and a breach it met, into this one.
    pub(super) fn fold(&mut self, child: &Self) {
        self.ops_executed = self.ops_executed.saturating_add(child.ops_executed);
        if self.budget_exceeded.is_none() && child.budget_exceeded.is_some() {
            self.budget_exceeded.clone_from(&child.budget_exceeded);
        }
    }
}

/// The work watchdog of a page render, as one renderer hands it to the
/// next ([`Watchdog::remaining`]).
pub(super) struct WorkBudget {
    /// Operators the render may still execute.
    pub(super) ops: u64,
    /// Absolute wall-clock deadline.
    pub(super) deadline: Option<std::time::Instant>,
    /// Caller-owned cancellation flag.
    pub(super) cancel: Option<Arc<AtomicBool>>,
    /// Why the render stopped, if it did.
    pub(super) exceeded: Option<RenderAbort>,
}

/// The unknown operator keywords a page has warned about.
#[derive(Default)]
pub(super) struct WarnedOps {
    /// Distinct unknown operator keywords already warned about, so a
    /// content stream that repeats an unsupported op doesn't flood the
    /// log.  Bounded at `MAX_WARNED_UNKNOWN_OPS` entries.
    pub(super) keywords: HashSet<Vec<u8>>,
    /// Set once the distinct-keyword cap is reached, so the "no longer
    /// individually reporting" summary warning is emitted exactly once.
    pub(super) capped: bool,
}

/// The state of the page as a whole that a renderer carries.
pub(super) struct PageShared {
    /// The page's memos and tint-transform budget.
    pub(super) memos: PageMemos,
    /// The work watchdog.
    pub(super) watchdog: Watchdog,
    /// Accumulated page diagnostics, populated during rendering.
    pub(super) diag: PageDiagnostics,
    /// Per-filter blit counts used to compute `diag.dominant_filter`.
    pub(super) filter_counts: [u32; IMAGE_FILTER_COUNT],
    /// Whether shown glyphs are added to [`PageDiagnostics::glyphs`]:
    /// not in the renderer of a pattern cell or Type 3 glyph, nor in a
    /// window after a page's first (each window executes the whole
    /// content, which the first has counted), nor while a soft mask's
    /// group or a Type 3 glyph's description executes.
    pub(super) census: text_census::Census,
    /// The page's paint trace while it is recorded (see the `trace`
    /// module): only in the renderer of a page's first window, never in
    /// the renderer of a pattern cell or Type 3 glyph.
    pub(super) trace: Option<Box<trace::PaintTrace>>,
    /// The unknown operator keywords warned about.
    pub(super) warned: WarnedOps,
    /// The document's optional-content configuration, resolved for the
    /// [`RenderPurpose::View`](crate::RenderPurpose::View) purpose on first
    /// use unless `PageRenderer::set_optional_content` supplied one.
    pub(super) optional_content: OnceCell<Arc<crate::OptionalContent>>,
}

impl PageShared {
    /// The state of a page `page_id` whose render starts now.
    pub(super) fn page(page_id: ObjectId) -> Self {
        Self {
            memos: PageMemos::page(page_id),
            watchdog: Watchdog::page(),
            diag: PageDiagnostics::default(),
            filter_counts: [0u32; IMAGE_FILTER_COUNT],
            census: text_census::Census::Counted,
            trace: None,
            warned: WarnedOps::default(),
            optional_content: OnceCell::new(),
        }
    }

    /// The state a child renderer (a tiling cell, a Type 3 glyph) of this
    /// page starts from: this page's memos, its remaining work and the
    /// optional-content configuration `optional_content`; diagnostics of
    /// its own, folded back by [`Self::fold_child`]; no glyph census and
    /// no trace.
    pub(super) fn for_child(&self, optional_content: Arc<crate::OptionalContent>) -> Self {
        Self {
            memos: self.memos.clone(),
            watchdog: Watchdog::continuing(self.watchdog.remaining()),
            diag: PageDiagnostics::default(),
            filter_counts: [0u32; IMAGE_FILTER_COUNT],
            census: text_census::Census::Uncounted,
            trace: None,
            warned: WarnedOps::default(),
            optional_content: OnceCell::from(optional_content),
        }
    }

    /// Fold the state of a finished child renderer into this one: its
    /// watchdog consumption and breach, its image filter counts, and its
    /// diagnostics, each image failure, deep form, shading failure and
    /// missing font once.
    ///
    /// The diagnostics a child does not produce are not folded: its
    /// source-resolution hint is measured against the child's own view,
    /// one point per pixel of its canvas, not the page's box; its glyphs are not counted (its census is
    /// [`Census::Uncounted`](text_census::Census::Uncounted)); the abort
    /// reason travels through the watchdog; the dominant filter is derived
    /// from the folded counts when the page finishes; the unslotted spots
    /// come from the ink map the child shares; and the content failures,
    /// form type, unsupported features, device page and output intent
    /// describe the page's own content streams, document and paint
    /// recording, and are set on the page's renderer alone.
    pub(super) fn fold_child(&mut self, child: &Self) {
        self.watchdog.fold(&child.watchdog);
        for (count, &child_count) in self.filter_counts.iter_mut().zip(&child.filter_counts) {
            *count = count.saturating_add(child_count);
        }
        let PageDiagnostics {
            aborted: _,
            has_images,
            has_vector_text,
            dominant_filter: _,
            source_ppi_hint: _,
            image_failures,
            content_failures: _,
            forms_too_deep,
            shading_failures,
            missing_fonts,
            unslotted_spots: _,
            approximated_group_spaces,
            form_type: _,
            unsupported_features: _,
            device_image_blits,
            device_icc_conversions,
            device_icc_failures,
            device_page: _,
            content_intents,
            output_intent: _,
            glyphs: _,
        } = &child.diag;
        let diag = &mut self.diag;
        diag.content_intents = diag.content_intents.union(*content_intents);
        diag.approximated_group_spaces = diag
            .approximated_group_spaces
            .union(*approximated_group_spaces);
        for failure in image_failures {
            if !diag.image_failures.contains(failure) {
                diag.image_failures.push(failure.clone());
            }
        }
        for &id in forms_too_deep {
            if !diag.forms_too_deep.contains(&id) {
                diag.forms_too_deep.push(id);
            }
        }
        for failure in shading_failures {
            if !diag.shading_failures.contains(failure) {
                diag.shading_failures.push(failure.clone());
            }
        }
        for font in missing_fonts {
            if !diag.missing_fonts.contains(font) {
                diag.missing_fonts.push(font.clone());
            }
        }
        diag.has_images |= *has_images;
        diag.has_vector_text |= *has_vector_text;
        diag.device_image_blits = diag.device_image_blits.saturating_add(*device_image_blits);
        diag.device_icc_conversions = diag
            .device_icc_conversions
            .saturating_add(*device_icc_conversions);
        diag.device_icc_failures = diag
            .device_icc_failures
            .saturating_add(*device_icc_failures);
    }
}
