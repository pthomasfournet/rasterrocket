//! Adaptive Bezier curve flattening via De Casteljau subdivision.
//!
//! Subdivision uses an explicit `cx/cy/cNext` stack and is bounded by the
//! `MAX_CURVE_SPLITS = 1024` hard limit.
//!
//! ## Algorithm
//!
//! The curve is stored as a linked list of pending segments in the `CurveData`
//! array. Each segment `[p1, p2]` covers control points `cx[p1*3..p1*3+3]` and
//! endpoint `cx[p2*3]`. The loop advances `p1` rightward, either emitting a
//! line segment when both control points lie within `flatness` of the chord,
//! or splitting via De Casteljau and inserting a midpoint `p3`.  A cubic lies
//! in the convex hull of its control points, so its distance from the chord
//! is then at most `flatness` too.
//!
//! ## Output convention
//!
//! `p0` (the curve start) is **implicit** — it is the caller's current point and
//! is **not** included in `out`. The first point appended to `out` is the
//! endpoint of the first emitted sub-segment, and the last point appended is
//! always `p3` (the curve endpoint).

use std::cell::Cell;

use super::PathPoint;
use crate::types::MAX_CURVE_SPLITS;

// ── helpers ───────────────────────────────────────────────────────────────────

/// Squared distance from `(px, py)` to the segment from `(ax, ay)` to
/// `(bx, by)`: to the nearer endpoint when the point projects outside the
/// segment, so that a curve doubling back along its chord is not taken for
/// the chord.  A zero-length segment is its endpoint.
#[inline]
fn dist_sq_to_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let (cx, cy) = (bx - ax, by - ay);
    let (vx, vy) = (px - ax, py - ay);
    let chord_sq = cx.mul_add(cx, cy * cy);
    let along = vx.mul_add(cx, vy * cy);
    if along <= 0.0 || chord_sq == 0.0 {
        vx.mul_add(vx, vy * vy)
    } else if along >= chord_sq {
        let (wx, wy) = (px - bx, py - by);
        wx.mul_add(wx, wy * wy)
    } else {
        let cross = vx.mul_add(cy, -(vy * cx));
        cross * cross / chord_sq
    }
}

// ── CurveData ─────────────────────────────────────────────────────────────────

/// Stack storage for the De Casteljau subdivision loop.
///
/// Its three slices total about 57 KB.  Each thread keeps one, allocated at
/// its first curve and reused, uncleared, by every later one: the loop
/// reads only slots it has written for the current curve.
///
/// ## Array sizing
///
/// `MAX_CURVE_SPLITS = 1024`, so the slot count is `n = 1025`.
///
/// * `cx` / `cy`: length `n * 3 = 3075`.  The maximum slot index used is
///   `MAX_CURVE_SPLITS = 1024`, giving a maximum array index of `1024 * 3 + 2 = 3074`,
///   which is within bounds (no off-by-one).
/// * `c_next`: length `n = 1025`.  The maximum index used is `MAX_CURVE_SPLITS = 1024`,
///   which is also within bounds.
struct CurveData {
    /// X coordinates: 3 control points per slot, indexed by `slot * 3 + {0,1,2}`.
    cx: Box<[f64]>,
    /// Y coordinates: same layout as `cx`.
    cy: Box<[f64]>,
    /// `cNext[p1]` = index of the next segment's first slot after `p1`.
    c_next: Box<[usize]>,
}

thread_local! {
    /// The calling thread's subdivision storage, between curves.
    static CURVE_DATA: Cell<Option<CurveData>> = const { Cell::new(None) };
}

impl CurveData {
    /// Allocate a new `CurveData`.
    #[must_use]
    fn new() -> Self {
        let n = MAX_CURVE_SPLITS + 1;
        Self {
            cx: vec![0.0f64; n * 3].into_boxed_slice(),
            cy: vec![0.0f64; n * 3].into_boxed_slice(),
            c_next: vec![0; n].into_boxed_slice(),
        }
    }
}

// ── flatten_curve ─────────────────────────────────────────────────────────────

/// The grid, `2^-20` px, to which [`flatten_curve`] rounds a point relative
/// to its curve's first whole pixel.  A coordinate of that grid plus a
/// whole pixel below `2^32` is exact in `f64`.
const LOCAL_GRID: f64 = 1.0 / (1u32 << 20) as f64;

/// `v` rounded to the nearest multiple of [`LOCAL_GRID`].
fn on_local_grid(v: f64) -> f64 {
    (v / LOCAL_GRID).round() * LOCAL_GRID
}

/// Flatten a cubic Bezier curve into a sequence of line endpoints.
///
/// Appends one `PathPoint` per emitted line segment endpoint to `out`. The
/// implicit start point `p0` (the caller's current point) is **not** appended.
/// The first appended point is the endpoint of the first sub-segment; the last
/// appended point is always `p3`.
///
/// `flatness_sq` is the **squared** maximum allowed distance of a control
/// point, and hence of the curve, from the chord that replaces it.  Use
/// `flatness * flatness` when calling from `XPath::new`.
///
/// Midpoints are computed with `f64::midpoint` / `usize::midpoint`, which are
/// correctly rounded and cannot overflow.
///
/// The subdivision runs on the control points less `p0`'s whole pixel,
/// and each point it emits is rounded to [`LOCAL_GRID`] before that pixel
/// is added back, which leaves the sum exact; the last point is `p3`
/// itself.  The points emitted for a curve moved by whole pixels are
/// therefore those of the curve, moved by as many, whatever the magnitude
/// of its coordinates: a window of a page flattens the page's curves as
/// the page does.
pub(crate) fn flatten_curve(
    p0: PathPoint,
    p1: PathPoint,
    p2: PathPoint,
    p3: PathPoint,
    flatness_sq: f64,
    out: &mut Vec<PathPoint>,
) {
    // A curve with a non-finite point has no shape to approximate: its
    // chord stands for it, without subdividing.
    if ![p0, p1, p2, p3]
        .iter()
        .all(|p| p.x.is_finite() && p.y.is_finite())
    {
        out.push(p3);
        return;
    }
    let mut data = CURVE_DATA
        .try_with(Cell::take)
        .ok()
        .flatten()
        .unwrap_or_else(CurveData::new);
    subdivide([p0, p1, p2, p3], flatness_sq, out, &mut data);
    // A thread being torn down keeps no storage.
    let _ = CURVE_DATA.try_with(|spare| spare.set(Some(data)));
}

/// The subdivision loop of [`flatten_curve`] over the finite points `p`,
/// on the storage `data`.
fn subdivide(p: [PathPoint; 4], flatness_sq: f64, out: &mut Vec<PathPoint>, data: &mut CurveData) {
    let [p0, p1, p2, p3] = p;
    let (bx, by) = (p0.x.floor(), p0.y.floor());
    let local = |p: PathPoint| (p.x - bx, p.y - by);
    let ((x0, y0), (x1, y1), (x2, y2), (x3, y3)) = (local(p0), local(p1), local(p2), local(p3));
    let placed = |x: f64, y: f64| PathPoint::new(bx + on_local_grid(x), by + on_local_grid(y));

    let max = MAX_CURVE_SPLITS;

    // Initialise the stack: one segment covering [0, max].
    let i0 = 0usize;
    let i2 = max;
    // Slot 0: control points (x0/y0, x1/y1, x2/y2).
    data.cx[0] = x0;
    data.cy[0] = y0;
    data.cx[1] = x1;
    data.cy[1] = y1;
    data.cx[2] = x2;
    data.cy[2] = y2;
    // Slot max: just the endpoint (x3/y3).
    data.cx[i2 * 3] = x3;
    data.cy[i2 * 3] = y3;
    data.c_next[i0] = max;

    // Invariant: `pp1 <= pp2` for the segment `[pp1, pp2]`, since `pp2` is a
    // later slot linked from `pp1` and a split point lies between them.
    let mut pp1 = 0usize; // current left slot

    while pp1 < max {
        let pp2 = data.c_next[pp1];

        // Read this segment's endpoints and control points.
        let xl0 = data.cx[pp1 * 3];
        let yl0 = data.cy[pp1 * 3];
        let xx1 = data.cx[pp1 * 3 + 1];
        let yy1 = data.cy[pp1 * 3 + 1];
        let xx2 = data.cx[pp1 * 3 + 2];
        let yy2 = data.cy[pp1 * 3 + 2];
        let xr3 = data.cx[pp2 * 3];
        let yr3 = data.cy[pp2 * 3];

        // Squared distances of the two control points from the chord.
        let d1 = dist_sq_to_segment(xx1, yy1, xl0, yl0, xr3, yr3);
        let d2 = dist_sq_to_segment(xx2, yy2, xl0, yl0, xr3, yr3);

        if pp2 - pp1 == 1 || (d1 <= flatness_sq && d2 <= flatness_sq) {
            // Emit this segment as a straight line.
            out.push(if pp2 == max { p3 } else { placed(xr3, yr3) });
            pp1 = pp2;
        } else {
            // De Casteljau midpoint subdivision.
            let xl1 = xl0.midpoint(xx1);
            let yl1 = yl0.midpoint(yy1);
            let xh = xx1.midpoint(xx2);
            let yh = yy1.midpoint(yy2);
            let xl2 = xl1.midpoint(xh);
            let yl2 = yl1.midpoint(yh);
            let xr2 = xx2.midpoint(xr3);
            let yr2 = yy2.midpoint(yr3);
            let xr1 = xh.midpoint(xr2);
            let yr1 = yh.midpoint(yr2);
            let xr0 = xl2.midpoint(xr1);
            let yr0 = yl2.midpoint(yr1);

            // usize::midpoint gives the floor of the average,
            // always in [pp1, pp2], so pp3 is a valid slot index.
            let pp3 = usize::midpoint(pp1, pp2);

            // Update left segment: [pp1, pp3] with left sub-curve controls.
            data.cx[pp1 * 3 + 1] = xl1;
            data.cy[pp1 * 3 + 1] = yl1;
            data.cx[pp1 * 3 + 2] = xl2;
            data.cy[pp1 * 3 + 2] = yl2;
            data.c_next[pp1] = pp3;

            // New right sub-curve at pp3: [xr0, xr1, xr2] then endpoint at pp2.
            data.cx[pp3 * 3] = xr0;
            data.cy[pp3 * 3] = yr0;
            data.cx[pp3 * 3 + 1] = xr1;
            data.cy[pp3 * 3 + 1] = yr1;
            data.cx[pp3 * 3 + 2] = xr2;
            data.cy[pp3 * 3 + 2] = yr2;
            data.c_next[pp3] = pp2;
            // (endpoint at pp2 is already set from a prior iteration or init)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pt(x: f64, y: f64) -> PathPoint {
        PathPoint::new(x, y)
    }

    #[test]
    fn flat_curve_emits_one_segment() {
        // A degenerate curve with all control points on the chord y=0
        // between its ends is the chord: one segment to (3, 0).
        let mut out = Vec::new();
        flatten_curve(
            pt(0.0, 0.0),
            pt(1.0, 0.0),
            pt(2.0, 0.0),
            pt(3.0, 0.0),
            0.1,
            &mut out,
        );
        assert_eq!(out, [pt(3.0, 0.0)]);
    }

    #[test]
    fn endpoints_match_cubic() {
        // Quarter-circle-ish curve.
        let p0 = pt(0.0, 0.0);
        let p3 = pt(1.0, 1.0);
        let k = crate::types::BEZIER_CIRCLE;
        let p1 = pt(0.0, k);
        let p2 = pt(1.0 - k, 1.0);
        let mut out = Vec::new();
        flatten_curve(p0, p1, p2, p3, 0.01 * 0.01, &mut out);
        // First emitted point is the last in the sequence → approaches p3.
        let last = out.last().unwrap();
        assert!((last.x - p3.x).abs() < 1e-10, "last x = {}", last.x);
        assert!((last.y - p3.y).abs() < 1e-10, "last y = {}", last.y);
    }

    #[test]
    fn does_not_exceed_max_curve_splits() {
        // Adversarial: a curve that would recurse forever without the split limit.
        let p0 = pt(0.0, 0.0);
        let p1 = pt(1e8, -1e8);
        let p2 = pt(-1e8, 1e8);
        let p3 = pt(0.0, 0.0);
        let mut out = Vec::new();
        flatten_curve(p0, p1, p2, p3, 0.5 * 0.5, &mut out);
        // Must terminate and emit ≤ MAX_CURVE_SPLITS segments.
        assert!(out.len() <= MAX_CURVE_SPLITS);
    }

    #[test]
    fn curve_to_line_is_two_points() {
        // Degenerate curve: all four control points are identical.
        // The chord has zero length and both control points sit on its
        // endpoint (distance 0), so the flatness test passes
        // immediately. The output must contain exactly one point (the endpoint
        // p3 = p0 = the single shared coordinate).
        let origin = pt(5.0, 7.0);
        let mut out = Vec::new();
        flatten_curve(origin, origin, origin, origin, f64::EPSILON, &mut out);
        assert_eq!(out.len(), 1, "degenerate curve must emit exactly one point");
        assert_eq!(out[0], origin, "emitted point must equal p3");
    }

    #[test]
    fn curve_doubling_back_along_its_chord_is_split() {
        // Control points on the chord's line but beyond its ends: the curve
        // overshoots both ends, so it is not replaced by the chord.
        let mut out = Vec::new();
        flatten_curve(
            pt(0.0, 0.0),
            pt(4.0, 0.0),
            pt(-3.0, 0.0),
            pt(1.0, 0.0),
            0.1 * 0.1,
            &mut out,
        );
        assert!(out.len() > 1);
        let reach = out.iter().fold(0.0_f64, |m, p| m.max(p.x));
        assert!(reach > 1.0, "the overshoot past x = 1 is kept: {reach}");
        assert_eq!(*out.last().unwrap(), pt(1.0, 0.0));
    }

    #[test]
    fn quarter_circle_stays_within_flatness() {
        // A radius-100 quarter circle at flatness 0.1: every chord stays
        // within 0.1 of the arc, with far fewer chords than a split until
        // each is a few flatness units long.
        let k = crate::types::BEZIER_CIRCLE * 100.0;
        let mut out = Vec::new();
        flatten_curve(
            pt(100.0, 0.0),
            pt(100.0, k),
            pt(k, 100.0),
            pt(0.0, 100.0),
            0.1 * 0.1,
            &mut out,
        );
        let mut prev = pt(100.0, 0.0);
        for p in &out {
            let mid = pt(prev.x.midpoint(p.x), prev.y.midpoint(p.y));
            let sag = 100.0 - mid.x.hypot(mid.y);
            assert!(sag <= 0.1 + 1e-3, "chord sag {sag}");
            prev = *p;
        }
        assert!(out.len() <= 32, "{} chords", out.len());
    }
}
