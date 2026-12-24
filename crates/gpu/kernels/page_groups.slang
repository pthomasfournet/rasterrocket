// Transparency groups of the page raster, included by page_raster.slang.
// A group's record is ten words of the table from word pc.mods_base on:
//   parent, depth, a_input, plane, x0, y0, x1, y1, blend, flags: one more
//   than the word of the enclosing group's record (0 for none), the
//   number of groups open with it (from 1), the constant alpha of its
//   composite, one more than the word of its mask's plane (0 for none),
//   the mask's inclusive rectangle (x0, y0) - (x1, y1), the blend mode of
//   its composite (page_blend.slang) and its flags: GROUP_BACKDROP for a
//   group that is not isolated, GROUP_PAGE for the page group.
//
// A command's group word is one more than the word of the record of the
// innermost group it paints into, 0 for a command painting the page.  The
// groups open at an item are its group and that group's ancestors; a
// thread keeps one pixel (r, g, b, a) per open group, at most GROUP_DEPTH.
// Before an item whose group is not the innermost open one, the open
// groups that are not among the item's close, innermost first, and those
// of the item's that are not open open with the pixel (0, 0, 0, 0); after
// a tile's last item every group closes.  The open groups depend on the
// tile's items alone, so every thread of a workgroup holds the same ones.
//
// With M = 2^bits - 1, a command of colour c_src and source alpha
// a_src = div_max(a_input * shape) composites under Normal into a group
// pixel (c_dst, a_dst) as the CPU's AA pipe on a bitmap with an alpha
// plane:
//   a_src == M:               c = c_src, a = M;
//   a_src == 0 && a_dst == 0: c = 0, a = 0;
//   otherwise:                a = a_src + a_dst - div_max(a_src * a_dst),
//                             c = ((a - a_src) * c_dst + a_src * c_src) / a,
// the quotient truncated.  a >= max(a_src, a_dst) > 0 in the last case, and
// the dividend is at most a * M <= M^2, below 2^32.
//
// Under another blend mode it composites as the CPU's general pipe, B
// being the mode's function (page_blend.slang):
//   over the page's opaque pixel:
//     c = div_max((M - a_src) * c_dst + a_src * B(c_src, c_dst));
//   into a group pixel, (c_bd, a_bd) being the pixel B reads:
//     a = min(a_src + a_dst - div_max(a_src * a_dst), M),
//     c = ((a - a_src) * c_dst
//          + a_src * ((M - a_bd) * c_src + a_bd * B(c_src, c_bd)) / M) / a,
//     c = 0 when a == 0.
// (c_bd, a_bd) is the group pixel itself in an isolated group, and in any
// other the group pixel united with the group's backdrop (c_0, a_0):
//     a_bd = min(a_dst + a_0 - div_max(a_dst * a_0), M),
//     c_bd = min((a_dst * c_dst * M + (M - a_dst) * a_0 * c_0) / (M * a_bd), M),
//     c_bd = 0 when a_bd == 0.
// The backdrop of a group is the pixel below it, which does not change
// while the group is open, united the same way with that pixel's own
// backdrop when it belongs to a group that is not isolated; the page's
// pixel has alpha M.  Every product of three samples is divided by M
// first (mul_div), so every operand stays below 2^32.
//
// A closing group whose pixel (c_g, a_g) has a_g != 0 composites into the
// pixel below it as a command of colour c_g and shape a_g at the group's
// a_input under the group's blend mode, after which, under a mask, the
// page pixel is blended back toward its value before the composite
// (mask_blend, page_modifiers.slang).  The page group composites onto the
// paper w as c = (c_g * a_g + w * (M - a_g)) / M, the quotient truncated.
// A group pixel with a_g == 0 changes nothing.

static const uint GROUP_DEPTH = 4;
static const uint GROUP_BACKDROP = 1;
static const uint GROUP_PAGE = 2;

struct Groups {
    uint depth;              // the open groups
    uint word[GROUP_DEPTH];  // 1 + the word of each one's record, outermost first
    uint flags[GROUP_DEPTH]; // each one's record flags
    uint4 px[GROUP_DEPTH];   // each one's pixel: r, g, b, a
};

// No open group.
Groups no_groups()
{
    Groups gs;
    gs.depth = 0;
    for (uint i = 0; i < GROUP_DEPTH; i++) {
        gs.word[i] = 0;
        gs.flags[i] = 0;
        gs.px[i] = uint4(0, 0, 0, 0);
    }
    return gs;
}

// Composite the colour (cr, cg, cb) at source alpha a_src into the group
// pixel d.
void composite_alpha(inout uint4 d, uint cr, uint cg, uint cb, uint a_src)
{
    uint bits = pc.bits;
    uint max_sample = (1u << bits) - 1;
    if (a_src == max_sample) {
        d = uint4(cr, cg, cb, max_sample);
        return;
    }
    if (a_src == 0 && d.w == 0) {
        d = uint4(0, 0, 0, 0);
        return;
    }
    uint a = a_src + d.w - div_max(a_src * d.w, bits);
    if (a == 0) return;
    uint keep = a - a_src;
    d = uint4((keep * d.x + a_src * cr) / a, (keep * d.y + a_src * cg) / a,
              (keep * d.z + a_src * cb) / a, a);
}

// The group pixel px united with its backdrop bd.
uint4 backdrop_union(uint4 px, uint4 bd)
{
    uint bits = pc.bits;
    uint m = (1u << bits) - 1;
    uint a = min(px.w + bd.w - div_max(px.w * bd.w, bits), m);
    if (a == 0) return uint4(0, 0, 0, 0);
    uint p = (m - px.w) * bd.w;
    return uint4(min((px.w * px.x + mul_div(bd.x, p, m)) / a, m),
                 min((px.w * px.y + mul_div(bd.y, p, m)) / a, m),
                 min((px.w * px.z + mul_div(bd.z, p, m)) / a, m), a);
}

// The backdrop of the innermost open group over the page pixel (r, g, b);
// false for an isolated group.
bool group_backdrop(Groups gs, uint r, uint g, uint b, out uint4 bd)
{
    bool has = false;
    bd = uint4(0, 0, 0, 0);
    for (uint k = 0; k < gs.depth; k++) {
        if ((gs.flags[k] & GROUP_BACKDROP) == 0) {
            has = false;
            continue;
        }
        if (k == 0) bd = uint4(r, g, b, (1u << pc.bits) - 1);
        else if (has) bd = backdrop_union(gs.px[k - 1], bd);
        else bd = gs.px[k - 1];
        has = true;
    }
    return has;
}

// Composite the colour c at source alpha a_src under the blend mode
// `mode`, which is not Normal, into the group pixel d of a group whose
// backdrop is bd when has_bd.
void composite_blend(inout uint4 d, uint3 c, uint a_src, uint mode, bool has_bd, uint4 bd)
{
    uint bits = pc.bits;
    uint m = (1u << bits) - 1;
    uint4 under = d;
    if (has_bd) under = backdrop_union(d, bd);
    uint3 blended = blend_rgb(mode, c, under.xyz);
    uint a = min(a_src + d.w - div_max(a_src * d.w, bits), m);
    if (a == 0) {
        d = uint4(0, 0, 0, 0);
        return;
    }
    uint keep = a - a_src;
    uint inv = m - under.w;
    d = uint4((keep * d.x + mul_div(a_src, inv * c.x + under.w * blended.x, m)) / a,
              (keep * d.y + mul_div(a_src, inv * c.y + under.w * blended.y, m)) / a,
              (keep * d.z + mul_div(a_src, inv * c.z + under.w * blended.z, m)) / a, a);
}

// Composite the colour (cr, cg, cb) at source alpha a_src under the blend
// mode `mode` into the pixel of the innermost open group, or over the
// page pixel (r, g, b) when none is open.
void paint_top(inout Groups gs, uint cr, uint cg, uint cb, uint a_src, uint mode, inout uint r,
               inout uint g, inout uint b)
{
    if (gs.depth == 0) {
        uint bits = pc.bits;
        uint3 c = uint3(cr, cg, cb);
        if (mode != BLEND_NORMAL) c = blend_rgb(mode, c, uint3(r, g, b));
        uint inv = ((1u << bits) - 1) - a_src;
        r = div_max(inv * r + a_src * c.x, bits);
        g = div_max(inv * g + a_src * c.y, bits);
        b = div_max(inv * b + a_src * c.z, bits);
        return;
    }
    uint4 top = gs.px[gs.depth - 1];
    if (mode == BLEND_NORMAL) {
        composite_alpha(top, cr, cg, cb, a_src);
    } else {
        uint4 bd;
        bool has_bd = group_backdrop(gs, r, g, b, bd);
        composite_blend(top, uint3(cr, cg, cb), a_src, mode, has_bd, bd);
    }
    gs.px[gs.depth - 1] = top;
}

// Close the innermost open group: composite its pixel into the group
// below it, or over the page pixel (r, g, b) at (x, y).
void close_group(inout Groups gs, int x, int y, inout uint r, inout uint g, inout uint b)
{
    uint level = gs.depth - 1;
    uint w = gs.word[level] - 1;
    uint flags = gs.flags[level];
    uint4 s = gs.px[level];
    gs.depth = level;
    if (s.w == 0) return;
    uint bits = pc.bits;
    if ((flags & GROUP_PAGE) != 0) {
        uint m = (1u << bits) - 1;
        uint inv = m - s.w;
        r = (s.x * s.w + (pc.paper_rg & 0xFFFF) * inv) / m;
        g = (s.y * s.w + (pc.paper_rg >> 16) * inv) / m;
        b = (s.z * s.w + pc.paper_b * inv) / m;
        return;
    }
    uint pr = r;
    uint pg = g;
    uint pb = b;
    paint_top(gs, s.x, s.y, s.z, div_max(mod_word(w + 2) * s.w, bits), mod_word(w + 8), r, g, b);
    if (level != 0) return;
    uint plane = mod_word(w + 3);
    if (plane != 0) mask_blend(plane - 1, w + 4, x, y, pr, pg, pb, r, g, b);
}

// Before an item of group `group` (1 + its record's word, 0 for none):
// when it is not the innermost open group, close the open groups that do
// not enclose it and open those enclosing it that are not open.
void switch_group(uint group, int x, int y, inout Groups gs, inout uint r, inout uint g,
                  inout uint b)
{
    uint top = 0;
    if (gs.depth != 0) top = gs.word[gs.depth - 1];
    if (group == top) return;
    // The item's groups, outermost first.
    uint chain[GROUP_DEPTH];
    for (uint i = 0; i < GROUP_DEPTH; i++) chain[i] = 0;
    uint n = 0;
    if (group != 0) {
        n = min(mod_word(group), GROUP_DEPTH);
        uint w = group;
        for (uint i = n; i > 0; i--) {
            chain[i - 1] = w;
            w = mod_word(w - 1);
        }
    }
    uint kept = 0;
    while (kept < gs.depth && kept < n && gs.word[kept] == chain[kept]) kept++;
    while (gs.depth > kept) close_group(gs, x, y, r, g, b);
    for (uint i = kept; i < n; i++) {
        gs.word[i] = chain[i];
        gs.flags[i] = mod_word(chain[i] + 8);
        gs.px[i] = uint4(0, 0, 0, 0);
    }
    gs.depth = n;
}

// Close every open group.
void close_groups(inout Groups gs, int x, int y, inout uint r, inout uint g, inout uint b)
{
    while (gs.depth != 0) close_group(gs, x, y, r, g, b);
}

// Paint pixel (x, y), inside its bounds, by the image command c: into the
// innermost open group, or over the page pixel (r, g, b).
void paint_image(Cmd c, int x, int y, inout Groups gs, inout uint r, inout uint g, inout uint b)
{
    if (gs.depth == 0 && c.blend == BLEND_NORMAL) {
        image_paint(c, x, y, r, g, b);
        return;
    }
    uint shape, cr, cg, cb;
    if (!image_source(c, x, y, shape, cr, cg, cb)) return;
    paint_top(gs, cr, cg, cb, div_max(c.a_input * shape, pc.bits), c.blend, r, g, b);
}

// Paint the table, outline or mask command c with coverage cov > 0, its
// clip applied: into the innermost open group, or over the page pixel
// (r, g, b).
void paint_solid(Cmd c, uint cov, inout Groups gs, inout uint r, inout uint g, inout uint b)
{
    if (gs.depth == 0 && c.blend == BLEND_NORMAL) {
        composite(c, cov, r, g, b);
        return;
    }
    uint bits = pc.bits;
    uint shape = cov * (((1u << bits) - 1) / 255);
    paint_top(gs, c.rg & 0xFFFF, c.rg >> 16, c.b, div_max(c.a_input * shape, bits), c.blend, r, g,
              b);
}
