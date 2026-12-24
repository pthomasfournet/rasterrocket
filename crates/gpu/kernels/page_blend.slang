// Blend modes of the page raster, included by page_raster.slang.
//
// A command's blend word, and the blend word of a group's record, names
// the blend function B(c_src, c_bd) whose result composites in place of
// the source colour, c_bd being the pixel under the paint
// (page_groups.slang):
//   0 Normal, 1 Multiply, 2 Screen, 3 Overlay, 4 Darken, 5 Lighten,
//   6 ColorDodge, 7 ColorBurn, 8 HardLight, 9 SoftLight, 10 Difference,
//   11 Exclusion, 12 Hue, 13 Saturation, 14 Color, 15 Luminosity.
//
// The functions are the CPU's, on samples of the page's depth,
// M = 2^bits - 1, in 32-bit integers.  A product of three samples divided
// by M is taken as a * (x / M) + a * (x % M) / M, which is a * x / M
// truncated for a <= M and x <= M^2, both products at most M^2.  A signed
// quotient truncated toward zero is the quotient of the magnitudes with
// the sign applied, so every division is unsigned.

static const uint BLEND_NORMAL = 0;
static const uint BLEND_MULTIPLY = 1;
static const uint BLEND_SCREEN = 2;
static const uint BLEND_OVERLAY = 3;
static const uint BLEND_DARKEN = 4;
static const uint BLEND_LIGHTEN = 5;
static const uint BLEND_COLOR_DODGE = 6;
static const uint BLEND_COLOR_BURN = 7;
static const uint BLEND_HARD_LIGHT = 8;
static const uint BLEND_SOFT_LIGHT = 9;
static const uint BLEND_DIFFERENCE = 10;
static const uint BLEND_EXCLUSION = 11;
static const uint BLEND_HUE = 12;
static const uint BLEND_SATURATION = 13;
static const uint BLEND_COLOR = 14;
static const uint BLEND_LUMINOSITY = 15;

// a * x / m truncated, for a <= m and x <= m^2.
uint mul_div(uint a, uint x, uint m)
{
    return a * (x / m) + a * (x % m) / m;
}

// The square root of n, truncated.
uint blend_sqrt(uint n)
{
    uint root = 0;
    for (uint bit = 0x8000u; bit != 0; bit >>= 1) {
        uint t = root | bit;
        if (t * t <= n) root = t;
    }
    return root;
}

// Overlay of the source s over d.  2 * s * d is at most M * (M - 1) on
// either side, within div_max's range.
uint blend_overlay(uint s, uint d, uint bits)
{
    uint m = (1u << bits) - 1;
    if (d < (m + 1) / 2) return div_max(2 * s * d, bits);
    return m - div_max(2 * (m - s) * (m - d), bits);
}

// SoftLight of the source s over d.
uint blend_soft_light(uint s, uint d, uint bits)
{
    uint m = (1u << bits) - 1;
    if (s < (m + 1) / 2) return d - mul_div(m - 2 * s, d * (m - d), m) / m;
    uint lit;
    if (d < (m + 1) / 4) lit = (4 * m - mul_div(d, 12 * m - 16 * d, m)) * d / m;
    else lit = blend_sqrt(d * m);
    uint weight = 2 * s - m;
    if (lit >= d) return d + weight * (lit - d) / m;
    return d - weight * (d - lit) / m;
}

// The separable mode `mode` of the source sample s over d.
uint blend_separable(uint mode, uint s, uint d, uint bits)
{
    uint m = (1u << bits) - 1;
    switch (mode) {
    case BLEND_MULTIPLY:
        return div_max(s * d, bits);
    case BLEND_SCREEN:
        return s + d - div_max(s * d, bits);
    case BLEND_OVERLAY:
        return blend_overlay(s, d, bits);
    case BLEND_DARKEN:
        return min(s, d);
    case BLEND_LIGHTEN:
        return max(s, d);
    case BLEND_COLOR_DODGE:
        if (d == 0) return 0;
        if (s == m) return m;
        return min(d * m / (m - s), m);
    case BLEND_COLOR_BURN: {
        if (d == m) return m;
        if (s == 0) return 0;
        uint x = (m - d) * m / s;
        return x >= m ? 0u : m - x;
    }
    case BLEND_HARD_LIGHT:
        return blend_overlay(d, s, bits);
    case BLEND_SOFT_LIGHT:
        return blend_soft_light(s, d, bits);
    case BLEND_DIFFERENCE:
        return s > d ? s - d : d - s;
    case BLEND_EXCLUSION: {
        uint p = s * d;
        uint twice = 2 * (p / m) + (2 * (p % m) + m / 2) / m;
        return s + d > twice ? s + d - twice : 0u;
    }
    default:
        return s;
    }
}

// The luminosity of the colour c, of non-negative samples.
int blend_lum(int3 c)
{
    return (77 * c.x + 151 * c.y + 28 * c.z + 128) >> 8;
}

// The saturation of the colour c.
int blend_sat(int3 c)
{
    return max(c.x, max(c.y, c.z)) - min(c.x, min(c.y, c.z));
}

// a * b / d truncated toward zero, for b >= 0 and d > 0; |a| * b <= M^2.
int blend_quotient(int a, int b, int d)
{
    uint magnitude = a < 0 ? uint(-a) : uint(a);
    int q = int(magnitude * uint(b) / uint(d));
    return a < 0 ? -q : q;
}

// The colour c scaled to the saturation s.
int3 blend_set_sat(int3 c, int s)
{
    int lo = min(c.x, min(c.y, c.z));
    int hi = max(c.x, max(c.y, c.z));
    if (hi == lo) return int3(0, 0, 0);
    int span = hi - lo;
    return int3(blend_quotient(c.x - lo, s, span), blend_quotient(c.y - lo, s, span),
                blend_quotient(c.z - lo, s, span));
}

// The colour c shifted to the luminosity l and clipped to 0..m.  The
// luminosity of the shifted colour is l, and each sample is within m of
// it.
int3 blend_set_lum(int3 c, int l, int m)
{
    int shift = l - blend_lum(c);
    int3 v = int3(c.x + shift, c.y + shift, c.z + shift);
    int lo = min(v.x, min(v.y, v.z));
    int hi = max(v.x, max(v.y, v.z));
    if (lo < 0) {
        int d = l - lo;
        v = int3(l + blend_quotient(v.x - l, l, d), l + blend_quotient(v.y - l, l, d),
                 l + blend_quotient(v.z - l, l, d));
    } else if (hi > m) {
        int d = hi - l;
        v = int3(l + blend_quotient(v.x - l, m - l, d), l + blend_quotient(v.y - l, m - l, d),
                 l + blend_quotient(v.z - l, m - l, d));
    } else {
        return v;
    }
    return int3(clamp(v.x, 0, m), clamp(v.y, 0, m), clamp(v.z, 0, m));
}

// The blend function of `mode`, which is not Normal, for the source
// colour s over d.
uint3 blend_rgb(uint mode, uint3 s, uint3 d)
{
    uint bits = pc.bits;
    if (mode < BLEND_HUE) {
        return uint3(blend_separable(mode, s.x, d.x, bits), blend_separable(mode, s.y, d.y, bits),
                     blend_separable(mode, s.z, d.z, bits));
    }
    int m = int((1u << bits) - 1);
    int3 cs = int3(int(s.x), int(s.y), int(s.z));
    int3 cd = int3(int(d.x), int(d.y), int(d.z));
    int3 v;
    if (mode == BLEND_HUE) v = blend_set_lum(blend_set_sat(cs, blend_sat(cd)), blend_lum(cd), m);
    else if (mode == BLEND_SATURATION)
        v = blend_set_lum(blend_set_sat(cd, blend_sat(cs)), blend_lum(cd), m);
    else if (mode == BLEND_COLOR) v = blend_set_lum(cs, blend_lum(cd), m);
    else v = blend_set_lum(cd, blend_lum(cs), m);
    return uint3(uint(v.x), uint(v.y), uint(v.z));
}
