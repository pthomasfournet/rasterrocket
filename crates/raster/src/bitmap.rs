//! Pixel buffers.
//!
//! [`Bitmap<P>`] is a top-down pixel buffer, generic over the pixel type:
//! - Rows are stored top to bottom with a positive stride.
//! - Typed row access via [`bytemuck::cast_slice`] — zero-copy, no mode switch.
//! - Colour and alpha are held as samples of the pixel type's
//!   [`color::Sample`]: bytes for the 8-bit types, `u16` for the
//!   16-bit ones.
//! - Alpha is an optional separate plane, one sample per pixel.

use std::marker::PhantomData;

use color::Sample;

use crate::types::Pixel;

// ── internal helper ───────────────────────────────────────────────────────────

/// Convert a `u32` to `usize`.
///
/// On every platform where Rust runs, `usize` is at least 32 bits wide, so
/// this conversion is always exact. The compile-time `const` assertion below
/// enforces that invariant; any platform that violates it will fail to
/// compile rather than producing silently truncated values.
#[inline]
const fn u32_to_usize(v: u32) -> usize {
    const {
        assert!(
            u32::BITS <= usize::BITS,
            "platform has a narrower usize than u32"
        );
    }
    v as usize
}

/// A bitmap whose buffers cannot be allocated: their size overflows
/// `usize`, or the allocator refuses them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitmapAllocError {
    /// Width of the requested bitmap in pixels.
    pub width: u32,
    /// Height of the requested bitmap in pixels.
    pub height: u32,
}

impl std::fmt::Display for BitmapAllocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot allocate a {}×{} bitmap", self.width, self.height)
    }
}

impl std::error::Error for BitmapAllocError {}

// ── BitmapBuffers ─────────────────────────────────────────────────────────────

/// The storage of a [`Bitmap`], detached from it.
///
/// A later bitmap can be built in the same allocations: see
/// [`Bitmap::try_new_filled_in`] and [`Bitmap::into_buffers`].  The
/// contents are unspecified; only the capacities carry over.
#[derive(Debug, Default)]
pub struct BitmapBuffers<S: Sample = u8> {
    /// Colour buffer.
    pub data: Vec<S>,
    /// Alpha plane buffer.
    pub alpha: Vec<S>,
}

impl<S: Sample> BitmapBuffers<S> {
    /// The buffers a bitmap built by [`Bitmap::try_new_filled_in`] uses:
    /// the colour buffer, and the alpha buffer when `with_alpha`.  An alpha
    /// buffer the bitmap does not use stays in `self`.
    #[must_use]
    pub fn take_for(&mut self, with_alpha: bool) -> Self {
        Self {
            data: std::mem::take(&mut self.data),
            alpha: if with_alpha {
                std::mem::take(&mut self.alpha)
            } else {
                Vec::new()
            },
        }
    }

    /// Take the storage of `bitmap`: its colour buffer, and its alpha plane
    /// when it has one.  The alpha buffer held is kept when `bitmap` has
    /// no alpha plane, so a plane removed during a render
    /// ([`Bitmap::take_alpha_plane`]) and stored here survives.
    pub fn reclaim<P: Pixel<Sample = S>>(&mut self, bitmap: Bitmap<P>) {
        self.data = bitmap.data;
        if let Some(alpha) = bitmap.alpha {
            self.alpha = alpha;
        }
    }
}

/// `buf` holding `len` copies of `value`, in its own allocation when its
/// capacity is at least `len` and in a new one otherwise, the old one freed
/// before the new one is made.
fn refill<S: Sample>(mut buf: Vec<S>, len: usize, value: S) -> Option<Vec<S>> {
    if buf.capacity() < len {
        drop(buf);
        let mut new = Vec::new();
        new.try_reserve_exact(len).ok()?;
        new.resize(len, value);
        return Some(new);
    }
    buf.clear();
    buf.resize(len, value);
    Some(buf)
}

/// The mutable rows of one pixel row of a [`Bitmap`]: its samples, its
/// alpha when the bitmap has an alpha plane, and its painted channels when
/// the bitmap tracks them.
pub type RowPlanes<'a, S> = (&'a mut [S], Option<&'a mut [S]>, Option<&'a mut [u8]>);

// ── Bitmap ────────────────────────────────────────────────────────────────────

/// A typed, top-down pixel buffer.
///
/// `P` determines the in-memory layout. The row stride is `width * P::NCOMPS`
/// samples rounded up to the next multiple of `row_pad` (default 4).
///
/// The optional alpha plane is always `width * height` samples, one per
/// pixel, top-down. It is stored separately from the colour data.
pub struct Bitmap<P: Pixel> {
    /// Width of the bitmap in pixels.
    pub width: u32,
    /// Height of the bitmap in pixels.
    pub height: u32,
    /// Distance in samples between the start of consecutive rows (bytes for
    /// an 8-bit pixel type); always `≥ width * P::NCOMPS` and a multiple of
    /// `row_pad`.
    pub stride: usize,
    data: Vec<P::Sample>,
    alpha: Option<Vec<P::Sample>>,
    painted: Option<Vec<u8>>,
    _marker: PhantomData<P>,
}

impl<P: Pixel> Bitmap<P> {
    /// Allocate a new zeroed bitmap.
    ///
    /// `row_pad` pads each row to a multiple of that many samples (pass 1 for no padding).
    /// `with_alpha` allocates a separate alpha plane initialised to 0.
    ///
    /// # Panics
    ///
    /// Panics if `row_pad` is 0 or the buffer size overflows `usize`.
    #[must_use]
    pub fn new(width: u32, height: u32, row_pad: usize, with_alpha: bool) -> Self {
        Self::new_filled(width, height, row_pad, with_alpha, P::Sample::default())
    }

    /// Allocate a new bitmap whose colour samples are all `fill` (row padding
    /// included), written once as the buffer is allocated.
    ///
    /// `row_pad` and `with_alpha` are as for [`Bitmap::new`]; the alpha
    /// plane, when allocated, is initialised to 0.
    ///
    /// # Panics
    ///
    /// Panics if `row_pad` is 0 or the buffer size overflows `usize`.
    #[must_use]
    pub fn new_filled(
        width: u32,
        height: u32,
        row_pad: usize,
        with_alpha: bool,
        fill: P::Sample,
    ) -> Self {
        let (stride, data_len, alpha_len) = Self::layout(width, height, row_pad, with_alpha)
            .expect("Bitmap::new: buffer size overflows usize");
        Self {
            width,
            height,
            stride,
            data: vec![fill; data_len],
            alpha: alpha_len.map(|len| vec![P::Sample::default(); len]),
            painted: None,
            _marker: PhantomData,
        }
    }

    /// [`Bitmap::new_filled`] that reports a buffer size overflowing
    /// `usize`, or an allocation the allocator refuses, as an error.  The
    /// buffer is written at once, so its memory is committed here: an
    /// allocator that overcommits (Linux by default) seldom refuses, and the
    /// out-of-memory killer may act instead when memory runs out.
    ///
    /// # Errors
    ///
    /// [`BitmapAllocError`] when either buffer cannot be allocated.
    ///
    /// # Panics
    ///
    /// Panics if `row_pad` is 0.
    pub fn try_new_filled(
        width: u32,
        height: u32,
        row_pad: usize,
        with_alpha: bool,
        fill: P::Sample,
    ) -> Result<Self, BitmapAllocError> {
        Self::try_new_filled_in(
            BitmapBuffers::default(),
            width,
            height,
            row_pad,
            with_alpha,
            fill,
        )
    }

    /// [`Bitmap::try_new_filled`] built in `buffers`: a buffer whose
    /// capacity suffices is reused without allocating, a shorter one is
    /// replaced.  The alpha buffer is dropped when `with_alpha` is false.
    ///
    /// # Errors
    ///
    /// [`BitmapAllocError`] when a buffer that must be allocated cannot be.
    ///
    /// # Panics
    ///
    /// Panics if `row_pad` is 0.
    pub fn try_new_filled_in(
        buffers: BitmapBuffers<P::Sample>,
        width: u32,
        height: u32,
        row_pad: usize,
        with_alpha: bool,
        fill: P::Sample,
    ) -> Result<Self, BitmapAllocError> {
        let error = BitmapAllocError { width, height };
        let (stride, data_len, alpha_len) =
            Self::layout(width, height, row_pad, with_alpha).ok_or(error)?;
        let data = refill(buffers.data, data_len, fill).ok_or(error)?;
        let alpha = match alpha_len {
            Some(len) => Some(refill(buffers.alpha, len, P::Sample::default()).ok_or(error)?),
            None => None,
        };
        Ok(Self {
            width,
            height,
            stride,
            data,
            alpha,
            painted: None,
            _marker: PhantomData,
        })
    }

    /// A bitmap without an alpha plane whose samples are unspecified, for a
    /// caller that writes every sample before it reads one: built in
    /// `buffers.data` when its capacity suffices, keeping the samples it
    /// holds, else in a new zeroed allocation, which the allocator may
    /// grant without writing it.  The alpha buffer is dropped.
    ///
    /// # Errors
    ///
    /// [`BitmapAllocError`] when a buffer that must be allocated cannot be.
    ///
    /// # Panics
    ///
    /// Panics if `row_pad` is 0.
    pub fn try_new_unpainted_in(
        buffers: BitmapBuffers<P::Sample>,
        width: u32,
        height: u32,
        row_pad: usize,
    ) -> Result<Self, BitmapAllocError> {
        let error = BitmapAllocError { width, height };
        let (stride, data_len, _) = Self::layout(width, height, row_pad, false).ok_or(error)?;
        let mut data = buffers.data;
        if data.capacity() < data_len {
            data = bytemuck::allocation::try_zeroed_slice_box(data_len)
                .map_err(|()| error)?
                .into_vec();
        } else {
            data.truncate(data_len);
            data.resize(data_len, P::Sample::default());
        }
        Ok(Self {
            width,
            height,
            stride,
            data,
            alpha: None,
            painted: None,
            _marker: PhantomData,
        })
    }

    /// Row stride, colour buffer length and, when `with_alpha`, alpha
    /// plane length of a `width` × `height` bitmap with rows padded to
    /// `row_pad` samples; `None` when a length overflows `usize`.
    fn layout(
        width: u32,
        height: u32,
        row_pad: usize,
        with_alpha: bool,
    ) -> Option<(usize, usize, Option<usize>)> {
        assert!(row_pad >= 1, "row_pad must be ≥ 1");
        let raw_stride = u32_to_usize(width).checked_mul(P::NCOMPS)?;
        let stride = if row_pad <= 1 {
            raw_stride
        } else {
            raw_stride.div_ceil(row_pad).checked_mul(row_pad)?
        };
        let data_len = stride.checked_mul(u32_to_usize(height))?;
        let alpha_len = if with_alpha {
            Some(u32_to_usize(width).checked_mul(u32_to_usize(height))?)
        } else {
            None
        };
        Some((stride, data_len, alpha_len))
    }

    // ── Row access ────────────────────────────────────────────────────────────

    /// Typed read-only access to row `y`.
    ///
    /// Returns a slice of exactly `width` pixels.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    #[must_use]
    pub fn row(&self, y: u32) -> &[P] {
        let samples = self.row_samples(y);
        bytemuck::cast_slice(&samples[..u32_to_usize(self.width) * P::NCOMPS])
    }

    /// Typed mutable access to row `y`.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn row_mut(&mut self, y: u32) -> &mut [P] {
        let w = u32_to_usize(self.width) * P::NCOMPS;
        let samples = self.row_samples_mut(y);
        bytemuck::cast_slice_mut(&mut samples[..w])
    }

    /// Shared bounds check used by every row accessor.
    #[inline]
    fn assert_row_in_bounds(&self, y: u32) {
        assert!(
            y < self.height,
            "row index {y} is out of bounds for bitmap height {}",
            self.height
        );
    }

    /// The samples of the full stride of row `y` (including padding).
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    #[must_use]
    pub fn row_samples(&self, y: u32) -> &[P::Sample] {
        self.assert_row_in_bounds(y);
        let off = u32_to_usize(y) * self.stride;
        &self.data[off..off + self.stride]
    }

    /// Mutable access to the samples of the full stride of row `y`.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn row_samples_mut(&mut self, y: u32) -> &mut [P::Sample] {
        self.assert_row_in_bounds(y);
        let off = u32_to_usize(y) * self.stride;
        &mut self.data[off..off + self.stride]
    }

    /// The bytes of the full stride of row `y` (including padding): its
    /// samples in native byte order.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    #[must_use]
    pub fn row_bytes(&self, y: u32) -> &[u8] {
        bytemuck::cast_slice(self.row_samples(y))
    }

    /// Mutable access to the bytes of the full stride of row `y`.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn row_bytes_mut(&mut self, y: u32) -> &mut [u8] {
        bytemuck::cast_slice_mut(self.row_samples_mut(y))
    }

    // ── Alpha access ──────────────────────────────────────────────────────────

    /// Alpha plane row `y`, if the alpha plane was allocated.
    ///
    /// Returns `None` if this bitmap was created without an alpha plane.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    #[must_use]
    pub fn alpha_row(&self, y: u32) -> Option<&[P::Sample]> {
        self.assert_row_in_bounds(y);
        self.alpha.as_ref().map(|a| {
            let w = u32_to_usize(self.width);
            let off = u32_to_usize(y) * w;
            &a[off..off + w]
        })
    }

    /// Returns `true` if this bitmap has a separate alpha plane.
    #[must_use]
    pub const fn has_alpha(&self) -> bool {
        self.alpha.is_some()
    }

    /// Read-only access to the full alpha plane (`width × height` samples).
    ///
    /// Returns `None` if this bitmap was created without an alpha plane.
    #[must_use]
    pub fn alpha_plane(&self) -> Option<&[P::Sample]> {
        self.alpha.as_deref()
    }

    /// Mutable access to the full alpha plane (`width × height` samples).
    ///
    /// Returns `None` if this bitmap was created without an alpha plane.
    pub fn alpha_plane_mut(&mut self) -> Option<&mut [P::Sample]> {
        self.alpha.as_deref_mut()
    }

    /// Remove and return the alpha plane, leaving the colour data: the
    /// bitmap is opaque from here on.  `None`, the bitmap unchanged, for a
    /// bitmap without one.
    pub const fn take_alpha_plane(&mut self) -> Option<Vec<P::Sample>> {
        self.alpha.take()
    }

    /// The bitmap with the alpha plane `alpha` (`width × height` samples,
    /// top-down), or with none for `None`, in place of its own.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` does not hold `width × height` samples.
    #[must_use]
    pub fn with_alpha_plane(mut self, alpha: Option<Vec<P::Sample>>) -> Self {
        assert!(
            alpha.as_ref().is_none_or(|a| {
                Some(a.len()) == u32_to_usize(self.width).checked_mul(u32_to_usize(self.height))
            }),
            "Bitmap::with_alpha_plane: the plane must hold width * height samples"
        );
        self.alpha = alpha;
        self
    }

    /// Give the bitmap a painted-channels plane, all zero: one byte per
    /// pixel (`width × height`, top-down) that the paints composited
    /// through [`render_bitmap_span`](crate::pipe::render_bitmap_span) set
    /// to the union of the channel masks they wrote at the pixel (see
    /// [`render_span_marked`](crate::pipe::render_span_marked)).  An
    /// existing plane is kept.
    ///
    /// Only those paints write the plane exactly; any other writer of the
    /// bitmap's samples may at most add channels to it, never remove them,
    /// so the plane holds a superset of the channels painted at each pixel.
    ///
    /// # Errors
    ///
    /// [`BitmapAllocError`] when the plane cannot be allocated.
    pub fn track_painted(&mut self) -> Result<(), BitmapAllocError> {
        if self.painted.is_some() {
            return Ok(());
        }
        let error = BitmapAllocError {
            width: self.width,
            height: self.height,
        };
        let len = u32_to_usize(self.width)
            .checked_mul(u32_to_usize(self.height))
            .ok_or(error)?;
        self.painted = Some(refill(Vec::new(), len, 0).ok_or(error)?);
        Ok(())
    }

    /// The painted-channels plane (see [`Self::track_painted`]); `None`
    /// for a bitmap that does not track them.
    #[must_use]
    pub fn painted_plane(&self) -> Option<&[u8]> {
        self.painted.as_deref()
    }

    /// Row `y` of the painted-channels plane, `width` bytes; `None` for a
    /// bitmap that does not track them.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    #[must_use]
    pub fn painted_row(&self, y: u32) -> Option<&[u8]> {
        self.assert_row_in_bounds(y);
        let w = u32_to_usize(self.width);
        let off = u32_to_usize(y) * w;
        self.painted.as_ref().map(|p| &p[off..off + w])
    }

    /// Mutable row `y` of the painted-channels plane; `None` for a bitmap
    /// that does not track them.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn painted_row_mut(&mut self, y: u32) -> Option<&mut [u8]> {
        self.row_planes_mut(y).2
    }

    /// [`Self::row_and_alpha_mut`] with the row of the painted-channels
    /// plane, when the bitmap tracks them.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn row_planes_mut(&mut self, y: u32) -> RowPlanes<'_, P::Sample> {
        self.assert_row_in_bounds(y);
        let w = u32_to_usize(self.width);
        let off = u32_to_usize(y) * w;
        let pixels_off = u32_to_usize(y) * self.stride;
        let pixels = &mut self.data[pixels_off..pixels_off + self.stride];
        let alpha = self.alpha.as_mut().map(|a| &mut a[off..off + w]);
        let painted = self.painted.as_mut().map(|p| &mut p[off..off + w]);
        (pixels, alpha, painted)
    }

    /// Remove the painted-channels plane: the bitmap no longer tracks
    /// them.
    pub fn untrack_painted(&mut self) {
        self.painted = None;
    }

    /// Simultaneous mutable access to the pixel row and the alpha row.
    ///
    /// Returns `(pixel_row_samples, Some(alpha_row))` or `(pixel_row_samples, None)`.
    /// Provided because the borrow checker rejects holding two mutable
    /// references into the same `&mut self` (pixel data and alpha plane) via
    /// separate accessor calls.
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn row_and_alpha_mut(&mut self, y: u32) -> (&mut [P::Sample], Option<&mut [P::Sample]>) {
        self.assert_row_in_bounds(y);
        let stride = self.stride;
        let w = u32_to_usize(self.width);
        let off = u32_to_usize(y) * stride;
        let pixels = &mut self.data[off..off + stride];
        let alpha = self.alpha.as_mut().map(|a| {
            let aoff = u32_to_usize(y) * w;
            &mut a[aoff..aoff + w]
        });
        (pixels, alpha)
    }

    // ── Bulk operations ───────────────────────────────────────────────────────

    /// Fill the entire bitmap with a solid colour and an alpha value; a
    /// painted-channels plane is reset to no channels.
    ///
    /// `alpha` is ignored if the bitmap has no alpha plane.
    pub fn clear(&mut self, color: P, alpha: P::Sample) {
        let pixel: &[P::Sample] = bytemuck::cast_slice(std::slice::from_ref(&color));
        if P::NCOMPS == 1 {
            // Single-sample pixels: fill the entire data buffer.
            self.data.fill(pixel[0]);
        } else {
            debug_assert!(
                P::NCOMPS > 0,
                "clear: P::NCOMPS must be non-zero for chunked fill"
            );
            // Write one pixel-sized chunk per pixel in each row, then zero the
            // stride padding. Using `chunks_exact_mut` avoids manual index arithmetic.
            let w = u32_to_usize(self.width);
            let n = w * P::NCOMPS;
            let stride = self.stride;
            // A zero-width bitmap has no pixels and a zero stride.
            for row in self.data.chunks_exact_mut(stride.max(1)) {
                // `as_chunks_mut::<P::NCOMPS>()` would need an associated const as a
                // const-generic argument, which stable Rust does not accept.
                for dst in row[..n].chunks_exact_mut(P::NCOMPS) {
                    dst.copy_from_slice(pixel);
                }
                row[n..].fill(P::Sample::default());
            }
        }
        if let Some(ref mut a) = self.alpha {
            a.fill(alpha);
        }
        if let Some(painted) = &mut self.painted {
            painted.fill(0);
        }
    }

    /// The bytes of the bitmap's buffers: its colour samples, its alpha
    /// plane and its painted-channels plane, each when present.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        size_of_val(self.data.as_slice())
            + self.alpha.as_deref().map_or(0, size_of_val)
            + self.painted.as_ref().map_or(0, Vec::len)
    }

    /// Total sample count of the colour data buffer (its byte size for an
    /// 8-bit pixel type).
    #[must_use]
    pub const fn data_len(&self) -> usize {
        self.data.len()
    }

    /// Access the full colour data buffer as a flat sample slice.
    #[must_use]
    pub fn data(&self) -> &[P::Sample] {
        &self.data
    }

    /// Mutable access to the full colour data buffer as a flat sample slice.
    pub fn data_mut(&mut self) -> &mut [P::Sample] {
        &mut self.data
    }

    /// Consume the bitmap and return its colour buffer (`stride * height`
    /// samples); the alpha plane, if any, is dropped.
    #[must_use]
    pub fn into_data(self) -> Vec<P::Sample> {
        self.data
    }

    /// Consume the bitmap and return its colour buffer and alpha plane for
    /// reuse by [`Bitmap::try_new_filled_in`]; the alpha buffer is empty
    /// when the bitmap has no alpha plane.  A painted-channels plane is
    /// dropped.
    #[must_use]
    pub fn into_buffers(self) -> BitmapBuffers<P::Sample> {
        BitmapBuffers {
            data: self.data,
            alpha: self.alpha.unwrap_or_default(),
        }
    }

    /// A bitmap without an alpha plane over `data`, rows packed with no
    /// padding (`stride == width * P::NCOMPS`).
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != width * height * P::NCOMPS`.
    #[must_use]
    pub fn from_packed(width: u32, height: u32, data: Vec<P::Sample>) -> Self {
        let stride = u32_to_usize(width) * P::NCOMPS;
        assert_eq!(
            Some(data.len()),
            stride.checked_mul(u32_to_usize(height)),
            "Bitmap::from_packed: data must hold exactly width * height pixels",
        );
        Self {
            width,
            height,
            stride,
            data,
            alpha: None,
            painted: None,
            _marker: PhantomData,
        }
    }

    /// The bitmap's pixels with every sample on the scale of `Q`'s samples
    /// ([`Sample::from_sample`]): the same values at the same depth,
    /// widened exactly from 8 bits, narrowed to the nearest 8-bit level.
    /// Packed, without the alpha plane or the painted-channels plane.  `Q`
    /// has the components of `P`.
    #[must_use]
    pub fn converted<Q: Pixel>(&self) -> Bitmap<Q> {
        const { assert!(P::NCOMPS == Q::NCOMPS, "a conversion keeps the components") };
        let live = u32_to_usize(self.width) * P::NCOMPS;
        let mut data = Vec::with_capacity(live * u32_to_usize(self.height));
        for y in 0..self.height {
            data.extend(
                self.row_samples(y)[..live]
                    .iter()
                    .map(|&v| Q::Sample::from_sample(v)),
            );
        }
        Bitmap::from_packed(self.width, self.height, data)
    }

    /// The bitmap's pixels and alpha plane with every sample on the scale
    /// of `Q`'s samples, as [`Self::converted`] maps them, and its
    /// painted-channels plane as it is, in a bitmap of rows padded to 1
    /// built in `buffers` ([`Self::try_new_filled_in`]).  `Q` has the
    /// components of `P`.
    ///
    /// # Errors
    ///
    /// [`BitmapAllocError`] when a buffer that must be allocated cannot be.
    pub fn try_converted_in<Q: Pixel>(
        &self,
        buffers: BitmapBuffers<Q::Sample>,
    ) -> Result<Bitmap<Q>, BitmapAllocError> {
        const { assert!(P::NCOMPS == Q::NCOMPS, "a conversion keeps the components") };
        let mut out = Bitmap::<Q>::try_new_filled_in(
            buffers,
            self.width,
            self.height,
            1,
            self.has_alpha(),
            Q::Sample::default(),
        )?;
        let live = u32_to_usize(self.width) * P::NCOMPS;
        for y in 0..self.height {
            let row = &mut out.row_samples_mut(y)[..live];
            for (d, &s) in row.iter_mut().zip(&self.row_samples(y)[..live]) {
                *d = Q::Sample::from_sample(s);
            }
        }
        if let (Some(from), Some(to)) = (self.alpha_plane(), out.alpha_plane_mut()) {
            for (d, &s) in to.iter_mut().zip(from) {
                *d = Q::Sample::from_sample(s);
            }
        }
        if let Some(from) = self.painted_plane() {
            let mut painted = Vec::new();
            painted
                .try_reserve_exact(from.len())
                .map_err(|_| BitmapAllocError {
                    width: self.width,
                    height: self.height,
                })?;
            painted.extend_from_slice(from);
            out.painted = Some(painted);
        }
        Ok(out)
    }
}

// ── Row interleaving ──────────────────────────────────────────────────────────

/// Interleave the packed pixels of `colour` with the samples of `alpha`.
///
/// Each pixel of `colour` is `N` samples; each of `out` is `N + 1`, the
/// alpha last and not premultiplied. Every pixel is opaque
/// ([`Sample::MAX`]) when `alpha` is `None`.
///
/// The pixel count is that of the shortest input: `out.len() / (N + 1)`,
/// `colour.len() / N` and `alpha.len()`.
pub fn interleave_alpha<S: Sample, const N: usize>(
    colour: &[S],
    alpha: Option<&[S]>,
    out: &mut [S],
) {
    let colour = colour.as_chunks::<N>().0;
    let out = out.chunks_exact_mut(N + 1);
    match alpha {
        Some(alpha) => {
            for ((d, px), &a) in out.zip(colour).zip(alpha) {
                d[..N].copy_from_slice(px);
                d[N] = a;
            }
        }
        None => {
            for (d, px) in out.zip(colour) {
                d[..N].copy_from_slice(px);
                d[N] = S::MAX;
            }
        }
    }
}

/// Append the pixels of `colour`, `N` samples each, to `out` with the
/// samples of `alpha` interleaved ([`interleave_alpha`]): `N + 1`
/// samples for each whole pixel of `colour`.
pub fn push_with_alpha<S: Sample, const N: usize>(
    colour: &[S],
    alpha: Option<&[S]>,
    out: &mut Vec<S>,
) {
    debug_assert!(
        alpha.is_none_or(|a| a.len() * N >= colour.len()),
        "an alpha row shorter than its colour row"
    );
    let start = out.len();
    out.resize(start + colour.len() / N * (N + 1), S::ZERO);
    interleave_alpha::<S, N>(colour, alpha, &mut out[start..]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Rgb8;

    #[test]
    fn bitmap_stride_alignment() {
        let bm = Bitmap::<Rgb8>::new(7, 3, 4, false);
        // 7 * 3 = 21 bytes, next multiple of 4 = 24
        assert_eq!(bm.stride, 24);
    }

    #[test]
    fn try_new_filled_matches_new_filled() {
        let a = Bitmap::<Rgb8>::new_filled(7, 3, 4, true, 9);
        let b = Bitmap::<Rgb8>::try_new_filled(7, 3, 4, true, 9).unwrap();
        assert_eq!(a.stride, b.stride);
        assert_eq!(a.data(), b.data());
        assert_eq!(a.alpha_plane(), b.alpha_plane());
    }

    #[test]
    fn try_new_filled_reports_overflow_and_refusal() {
        let overflow = BitmapAllocError {
            width: u32::MAX,
            height: u32::MAX,
        };
        assert_eq!(
            Bitmap::<Rgb8>::try_new_filled(u32::MAX, u32::MAX, 1, false, 0).err(),
            Some(overflow)
        );
        // 13 PB: representable, but no allocator grants it.
        assert!(Bitmap::<Rgb8>::try_new_filled(u32::MAX, 1 << 20, 1, false, 0).is_err());
    }

    #[test]
    fn bitmap_row_len() {
        let bm = Bitmap::<Rgb8>::new(5, 2, 1, false);
        assert_eq!(bm.row(0).len(), 5);
        assert_eq!(bm.row(1).len(), 5);
    }

    #[test]
    fn bitmap_clear() {
        let mut bm = Bitmap::<Rgb8>::new(4, 2, 1, true);
        bm.clear(
            Rgb8 {
                r: 255,
                g: 0,
                b: 128,
            },
            200,
        );
        for y in 0..2u32 {
            for px in bm.row(y) {
                assert_eq!(
                    *px,
                    Rgb8 {
                        r: 255,
                        g: 0,
                        b: 128
                    }
                );
            }
            for &a in bm.alpha_row(y).unwrap() {
                assert_eq!(a, 200);
            }
        }
    }

    /// Clearing a zero-width bitmap of multi-byte pixels is a no-op.
    #[test]
    fn clear_zero_width_bitmap() {
        let mut bm = Bitmap::<Rgb8>::new(0, 3, 1, true);
        bm.clear(Rgb8 { r: 1, g: 2, b: 3 }, 9);
        assert_eq!(bm.data_len(), 0);
    }

    #[test]
    fn clear_resets_and_conversion_keeps_the_painted_channels() {
        use color::{Gray8, Gray16};
        let mut bm = Bitmap::<Gray8>::new(2, 1, 1, true);
        bm.track_painted().unwrap();
        bm.painted_row_mut(0).unwrap().copy_from_slice(&[0b101, 0]);
        let wide = bm
            .try_converted_in::<Gray16>(BitmapBuffers::default())
            .unwrap();
        assert_eq!(wide.painted_plane(), Some(&[0b101, 0][..]));
        bm.clear(Gray8 { v: 0 }, 0);
        assert_eq!(bm.painted_plane(), Some(&[0, 0][..]));
    }

    #[test]
    fn try_new_filled_in_reuses_a_large_enough_buffer() {
        let first = Bitmap::<Rgb8>::try_new_filled(8, 4, 1, true, 7).unwrap();
        let buffers = first.into_buffers();
        let (data_ptr, alpha_ptr) = (buffers.data.as_ptr(), buffers.alpha.as_ptr());
        let b = Bitmap::<Rgb8>::try_new_filled_in(buffers, 4, 4, 1, true, 255).unwrap();
        assert_eq!(b.data().as_ptr(), data_ptr, "colour buffer reused");
        assert_eq!(b.alpha_plane().unwrap().as_ptr(), alpha_ptr, "alpha reused");
        assert_eq!(b.data_len(), 4 * 4 * 3);
        assert!(b.data().iter().all(|&v| v == 255));
        assert!(b.alpha_plane().unwrap().iter().all(|&v| v == 0));
        let want = Bitmap::<Rgb8>::new_filled(4, 4, 1, true, 255);
        assert_eq!(b.stride, want.stride);
    }

    #[test]
    fn an_unpainted_bitmap_keeps_or_allocates_its_buffer() {
        let held = Bitmap::<Rgb8>::new_filled(8, 4, 1, true, 7).into_buffers();
        let ptr = held.data.as_ptr();
        let b = Bitmap::<Rgb8>::try_new_unpainted_in(held, 4, 4, 1).unwrap();
        assert_eq!(b.data().as_ptr(), ptr, "colour buffer reused");
        assert!(!b.has_alpha());
        assert_eq!(b.data_len(), 4 * 4 * 3);
        assert_eq!(b.stride, Bitmap::<Rgb8>::new(4, 4, 1, false).stride);
        let fresh =
            Bitmap::<Rgb8>::try_new_unpainted_in(BitmapBuffers::default(), 5, 3, 4).unwrap();
        assert_eq!(
            fresh.data_len(),
            Bitmap::<Rgb8>::new(5, 3, 4, false).data_len()
        );
        assert!(fresh.data().iter().all(|&v| v == 0));
    }

    #[test]
    fn try_new_filled_in_grows_a_short_buffer() {
        let small = Bitmap::<Rgb8>::new_filled(2, 2, 1, false, 1).into_buffers();
        let b = Bitmap::<Rgb8>::try_new_filled_in(small, 5, 3, 4, false, 9).unwrap();
        assert_eq!(b.data_len(), Bitmap::<Rgb8>::new(5, 3, 4, false).data_len());
        assert!(b.data().iter().all(|&v| v == 9));
        assert!(b.alpha_plane().is_none());
    }

    #[test]
    fn reclaim_keeps_a_taken_alpha_plane() {
        let mut b = Bitmap::<Rgb8>::new(4, 4, 1, true);
        let alpha = b.take_alpha_plane().expect("an alpha plane");
        assert!(!b.has_alpha() && b.take_alpha_plane().is_none());
        let mut buffers = BitmapBuffers {
            data: Vec::new(),
            alpha,
        };
        buffers.reclaim(b);
        assert!(buffers.data.capacity() >= 48 && buffers.alpha.capacity() >= 16);
        buffers.reclaim(Bitmap::<Rgb8>::new(2, 2, 1, true));
        assert_eq!(
            buffers.alpha.len(),
            4,
            "a bitmap's own plane replaces the held one"
        );
    }

    #[test]
    fn take_for_an_opaque_bitmap_leaves_the_alpha_buffer() {
        let mut buffers = Bitmap::<Rgb8>::new(4, 4, 1, true).into_buffers();
        let alpha = buffers.alpha.as_ptr();
        let opaque =
            Bitmap::<Rgb8>::try_new_filled_in(buffers.take_for(false), 4, 4, 1, false, 0).unwrap();
        assert!(!opaque.has_alpha() && buffers.data.is_empty());
        assert_eq!(buffers.alpha.as_ptr(), alpha, "alpha buffer left in place");
        let taken = buffers.take_for(true);
        assert_eq!(taken.alpha.as_ptr(), alpha);
        assert_eq!(buffers.alpha, Vec::<u8>::new());
    }

    #[test]
    fn interleave_alpha_pairs_each_pixel_with_its_alpha() {
        let rgb = [1, 2, 3, 4, 5, 6];
        let mut out = [0; 8];
        interleave_alpha::<u8, 3>(&rgb, Some(&[7, 8]), &mut out);
        assert_eq!(out, [1, 2, 3, 7, 4, 5, 6, 8]);
        interleave_alpha::<u8, 3>(&rgb, None, &mut out);
        assert_eq!(out, [1, 2, 3, 255, 4, 5, 6, 255]);
        let mut short = [0; 4];
        interleave_alpha::<u8, 3>(&rgb, Some(&[7, 8]), &mut short);
        assert_eq!(short, [1, 2, 3, 7]);
    }

    #[test]
    fn push_with_alpha_appends_gray_and_alpha_at_either_depth() {
        let mut out = vec![9u8];
        push_with_alpha::<u8, 1>(&[1, 2], Some(&[7, 8]), &mut out);
        push_with_alpha::<u8, 1>(&[3], None, &mut out);
        assert_eq!(out, [9, 1, 7, 2, 8, 3, 255]);
        let mut wide = Vec::new();
        push_with_alpha::<u16, 1>(&[1, 2], None, &mut wide);
        push_with_alpha::<u16, 3>(&[1, 2, 3], Some(&[4]), &mut wide);
        assert_eq!(wide, [1, u16::MAX, 2, u16::MAX, 1, 2, 3, 4]);
    }

    #[test]
    fn conversion_widens_exactly_and_narrows_to_the_nearest_level() {
        use color::{Gray8, Gray16};
        let mut eight = Bitmap::<Gray8>::new(3, 2, 4, true);
        eight.row_samples_mut(0)[..3].copy_from_slice(&[0, 1, 255]);
        eight.row_samples_mut(1)[..3].copy_from_slice(&[128, 7, 9]);
        let wide: Bitmap<Gray16> = eight.converted();
        assert_eq!((wide.width, wide.height, wide.stride), (3, 2, 3));
        assert!(wide.alpha_plane().is_none());
        assert_eq!(wide.data(), [0, 257, 65_535, 32_896, 1799, 2313]);
        let back: Bitmap<Gray8> = wide.converted();
        assert_eq!(back.data(), [0, 1, 255, 128, 7, 9]);
        let narrow: Bitmap<Gray8> = Bitmap::<Gray16>::from_packed(2, 1, vec![128, 129]).converted();
        assert_eq!(narrow.data(), [0, 1]);
    }

    #[test]
    fn conversion_in_buffers_narrows_the_alpha_plane_too() {
        use color::{Gray8, Gray16};
        let mut wide = Bitmap::<Gray16>::new(2, 2, 4, true);
        wide.row_samples_mut(0)[..2].copy_from_slice(&[128, 129]);
        wide.row_samples_mut(1)[..2].copy_from_slice(&[65_535, 32_896]);
        wide.alpha_plane_mut()
            .expect("an alpha plane")
            .copy_from_slice(&[0, 129, 65_535, 257]);
        let narrow: Bitmap<Gray8> = wide
            .try_converted_in(BitmapBuffers::default())
            .expect("allocation");
        assert_eq!((narrow.width, narrow.height, narrow.stride), (2, 2, 2));
        assert_eq!(narrow.data(), [0, 1, 255, 128]);
        assert_eq!(narrow.alpha_plane(), Some(&[0, 1, 255, 1][..]));
        let opaque: Bitmap<Gray8> = Bitmap::<Gray16>::from_packed(1, 1, vec![257])
            .try_converted_in(BitmapBuffers::default())
            .expect("allocation");
        assert!(opaque.alpha_plane().is_none() && opaque.data() == [1]);
    }
}
