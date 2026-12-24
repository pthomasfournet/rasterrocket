//! Blend modes.
//!
//! A command pushed after [`PageCommands::set_blend`] composites the
//! result of its mode's blend function `B(c_src, c_bd)` in place of its
//! colour, `c_bd` being the pixel under it; a group started by
//! [`PageCommands::begin_group_under`] composites so into the pixel below
//! it.  With `M = 2^bits − 1`, `div_max(v) = v / M` rounded to nearest and
//! every other quotient truncated:
//!
//! ```text
//! over an opaque pixel:  c = div_max((M − a_src) · c_dst + a_src · B(c_src, c_dst))
//! into a group pixel:    a = min(a_src + a_dst − div_max(a_src · a_dst), M)
//!                        c = ((a − a_src) · c_dst
//!                             + a_src · ((M − a_bd) · c_src + a_bd · B(c_src, c_bd)) / M) / a
//! ```
//!
//! `c = 0` when `a = 0`.  `(c_bd, a_bd)` is the group pixel itself, or, in
//! a group that is not isolated, the group pixel united with the group's
//! backdrop `(c_0, a_0)`:
//!
//! ```text
//! a_bd = min(a_dst + a_0 − div_max(a_dst · a_0), M)
//! c_bd = min((a_dst · c_dst · M + (M − a_dst) · a_0 · c_0) / (M · a_bd), M)
//! ```
//!
//! `c_bd = 0` when `a_bd = 0`.  The backdrop of such a group is the pixel
//! below it, united the same way with that pixel's own backdrop when it
//! belongs to a group that is not isolated; the page's opaque pixel has
//! alpha `M`.
//!
//! Every function is computed in 32-bit integers: a product of three
//! samples divided by `M` is taken as `a · (x / M) + a · (x mod M) / M`,
//! which equals `a · x / M` truncated, and a signed quotient as the
//! quotient of the magnitudes with the sign applied.

use super::PageCommands;
use super::reference::div_max;

/// A blend mode (ISO 32000-2 §11.3.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BlendMode {
    /// The source colour.
    #[default]
    Normal = 0,
    /// `s · d`.
    Multiply = 1,
    /// `s + d − s · d`.
    Screen = 2,
    /// `HardLight` with the operands exchanged.
    Overlay = 3,
    /// `min(s, d)`.
    Darken = 4,
    /// `max(s, d)`.
    Lighten = 5,
    /// `d / (1 − s)`.
    ColorDodge = 6,
    /// `1 − (1 − d) / s`.
    ColorBurn = 7,
    /// `Multiply` or `Screen` by the source.
    HardLight = 8,
    /// Darkens or lightens by the source.
    SoftLight = 9,
    /// `|s − d|`.
    Difference = 10,
    /// `s + d − 2 · s · d`.
    Exclusion = 11,
    /// The source's hue.
    Hue = 12,
    /// The source's saturation.
    Saturation = 13,
    /// The source's hue and saturation.
    Color = 14,
    /// The source's luminosity.
    Luminosity = 15,
}

impl BlendMode {
    /// Every mode, in the order of their words.
    pub const ALL: [Self; 16] = [
        Self::Normal,
        Self::Multiply,
        Self::Screen,
        Self::Overlay,
        Self::Darken,
        Self::Lighten,
        Self::ColorDodge,
        Self::ColorBurn,
        Self::HardLight,
        Self::SoftLight,
        Self::Difference,
        Self::Exclusion,
        Self::Hue,
        Self::Saturation,
        Self::Color,
        Self::Luminosity,
    ];

    /// The mode as a command's or a group record's word.
    pub(super) const fn word(self) -> u32 {
        self as u32
    }
}

/// [`BlendMode::Normal`]'s word.
pub(super) const NORMAL: u32 = BlendMode::Normal.word();

impl PageCommands {
    /// Composite the commands pushed from now on under `mode`.
    pub const fn set_blend(&mut self, mode: BlendMode) {
        self.modifiers.blend = mode.word();
    }
}

/// `a · x / M` truncated, for `a ≤ M` and `x ≤ M²`.
const fn mul_div(a: u32, x: u32, m: u32) -> u32 {
    a * (x / m) + a * (x % m) / m
}

/// The square root of `n`, truncated.
const fn isqrt(n: u32) -> u32 {
    let mut root = 0u32;
    let mut bit = 1u32 << 15;
    while bit != 0 {
        let t = root | bit;
        if t * t <= n {
            root = t;
        }
        bit >>= 1;
    }
    root
}

/// `Overlay` of the source `s` over `d`.
const fn overlay(s: u32, d: u32, bits: u32) -> u32 {
    let m = (1u32 << bits) - 1;
    if d < m.div_ceil(2) {
        div_max(2 * s * d, bits)
    } else {
        m - div_max(2 * (m - s) * (m - d), bits)
    }
}

/// `SoftLight` of the source `src` over `dst`.
const fn soft_light(src: u32, dst: u32, bits: u32) -> u32 {
    let max = (1u32 << bits) - 1;
    if src < max.div_ceil(2) {
        return dst - mul_div(max - 2 * src, dst * (max - dst), max) / max;
    }
    let lit = if dst < (max + 1) / 4 {
        (4 * max - mul_div(dst, 12 * max - 16 * dst, max)) * dst / max
    } else {
        isqrt(dst * max)
    };
    let weight = 2 * src - max;
    if lit >= dst {
        dst + weight * (lit - dst) / max
    } else {
        dst - weight * (dst - lit) / max
    }
}

/// The separable mode `mode` of the source sample `s` over `d`.
fn separable(mode: BlendMode, s: u32, d: u32, bits: u32) -> u32 {
    let m = (1u32 << bits) - 1;
    match mode {
        BlendMode::Multiply => div_max(s * d, bits),
        BlendMode::Screen => s + d - div_max(s * d, bits),
        BlendMode::Overlay => overlay(s, d, bits),
        BlendMode::Darken => s.min(d),
        BlendMode::Lighten => s.max(d),
        BlendMode::ColorDodge => {
            if d == 0 {
                0
            } else if s == m {
                m
            } else {
                (d * m / (m - s)).min(m)
            }
        }
        BlendMode::ColorBurn => {
            if d == m {
                m
            } else {
                ((m - d) * m)
                    .checked_div(s)
                    .map_or(0, |x| m.saturating_sub(x))
            }
        }
        BlendMode::HardLight => overlay(d, s, bits),
        BlendMode::SoftLight => soft_light(s, d, bits),
        BlendMode::Difference => s.abs_diff(d),
        BlendMode::Exclusion => {
            let p = s * d;
            (s + d).saturating_sub(2 * (p / m) + (2 * (p % m) + m / 2) / m)
        }
        BlendMode::Normal
        | BlendMode::Hue
        | BlendMode::Saturation
        | BlendMode::Color
        | BlendMode::Luminosity => s,
    }
}

/// The luminosity of the colour `c`.
const fn lum(c: [i32; 3]) -> i32 {
    (77 * c[0] + 151 * c[1] + 28 * c[2] + 128) >> 8
}

/// The saturation of the colour `c`.
fn sat(c: [i32; 3]) -> i32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// `a · b / d` truncated toward zero, for `b ≥ 0` and `d > 0`.
const fn signed_quotient(a: i32, b: i32, d: i32) -> i32 {
    let q = (a.unsigned_abs() * b.unsigned_abs() / d.unsigned_abs()).cast_signed();
    if a < 0 { -q } else { q }
}

/// The colour `c` scaled to the saturation `s`.
fn set_sat(c: [i32; 3], s: i32) -> [i32; 3] {
    let lo = c[0].min(c[1]).min(c[2]);
    let hi = c[0].max(c[1]).max(c[2]);
    if hi == lo {
        return [0; 3];
    }
    c.map(|v| signed_quotient(v - lo, s, hi - lo))
}

/// The colour `c` shifted to the luminosity `l`, clipped to `0..=m`.
fn set_lum(c: [i32; 3], l: i32, m: i32) -> [i32; 3] {
    let shift = l - lum(c);
    // The luminosity of the shifted colour is `l`.
    let v = c.map(|x| x + shift);
    let lo = v[0].min(v[1]).min(v[2]);
    let hi = v[0].max(v[1]).max(v[2]);
    if lo < 0 {
        v.map(|x| (l + signed_quotient(x - l, l, l - lo)).clamp(0, m))
    } else if hi > m {
        v.map(|x| (l + signed_quotient(x - l, m - l, hi - l)).clamp(0, m))
    } else {
        v
    }
}

/// The blend function of `mode` (a [`BlendMode`]'s word) for the source
/// colour `src` over `dst`, samples of `bits` bits.
pub(super) fn blend(mode: u32, src: [u32; 3], dst: [u32; 3], bits: u32) -> [u32; 3] {
    let mode = BlendMode::ALL[mode as usize];
    let m = (1i32 << bits) - 1;
    let signed = |c: [u32; 3]| c.map(u32::cast_signed);
    let (s, d) = (signed(src), signed(dst));
    let out = match mode {
        BlendMode::Hue => set_lum(set_sat(s, sat(d)), lum(d), m),
        BlendMode::Saturation => set_lum(set_sat(d, sat(s)), lum(d), m),
        BlendMode::Color => set_lum(s, lum(d), m),
        BlendMode::Luminosity => set_lum(d, lum(s), m),
        _ => {
            return [0, 1, 2].map(|i| separable(mode, src[i], dst[i], bits));
        }
    };
    out.map(i32::cast_unsigned)
}

/// The group pixel `px`, `[r, g, b, a]`, united with its backdrop `bd`.
fn union(px: [u16; 4], bd: [u16; 4], bits: u32) -> [u16; 4] {
    let m = (1u32 << bits) - 1;
    let sample = |v: u32| u16::try_from(v).expect("a union is a sample");
    let (a_dst, a_0) = (u32::from(px[3]), u32::from(bd[3]));
    let a = (a_dst + a_0 - div_max(a_dst * a_0, bits)).min(m);
    if a == 0 {
        return [0; 4];
    }
    let p = (m - a_dst) * a_0;
    let mut out = [0, 0, 0, sample(a)];
    for i in 0..3 {
        let (c_d, c_0) = (u32::from(px[i]), u32::from(bd[i]));
        out[i] = sample(((a_dst * c_d + mul_div(c_0, p, m)) / a).min(m));
    }
    out
}

/// The backdrop of a group whose pixel below is `below`, `under` being the
/// backdrop of the group `below` belongs to, if that group has one.
pub(super) fn backdrop_over(below: [u16; 4], under: Option<[u16; 4]>, bits: u32) -> [u16; 4] {
    under.map_or(below, |u| union(below, u, bits))
}

/// Composite the colour `src` at source alpha `a_src` under the blend mode
/// `mode`, which is not `Normal`, into the group pixel `dst`, `[r, g, b,
/// a]`, of a group whose backdrop is `backdrop`.
pub(super) fn composite_blend(
    dst: &mut [u16; 4],
    src: [u32; 3],
    a_src: u32,
    mode: u32,
    backdrop: Option<[u16; 4]>,
    bits: u32,
) {
    let m = (1u32 << bits) - 1;
    let sample = |v: u32| u16::try_from(v).expect("a composite is a sample");
    let under = backdrop
        .map_or(*dst, |bd| union(*dst, bd, bits))
        .map(u32::from);
    let a_bd = under[3];
    let blended = blend(mode, src, [under[0], under[1], under[2]], bits);
    let a_dst = u32::from(dst[3]);
    let a = (a_src + a_dst - div_max(a_src * a_dst, bits)).min(m);
    if a == 0 {
        *dst = [0; 4];
        return;
    }
    for i in 0..3 {
        let mixed = mul_div(a_src, (m - a_bd) * src[i] + a_bd * blended[i], m);
        dst[i] = sample(((a - a_src) * u32::from(dst[i]) + mixed) / a);
    }
    dst[3] = sample(a);
}

/// Composite the colour `src` at source alpha `a_src` under the blend mode
/// `mode` over the opaque pixel `dst`.
pub(super) fn composite_opaque(dst: &mut [u16], src: [u32; 3], a_src: u32, mode: u32, bits: u32) {
    let m = (1u32 << bits) - 1;
    let under = [dst[0], dst[1], dst[2]].map(u32::from);
    let colour = if mode == NORMAL {
        src
    } else {
        blend(mode, src, under, bits)
    };
    for (d, c) in dst.iter_mut().zip(colour) {
        *d = u16::try_from(div_max((m - a_src) * u32::from(*d) + a_src * c, bits))
            .expect("a composite is a sample");
    }
}

#[cfg(test)]
pub(super) mod tests;
