// Transparency groups of the page raster, included by page_raster.slang.
// A group's record is eight words of the table from word pc.mods_base on:
//   parent, depth, a_input, plane, x0, y0, x1, y1: one more than the word
//   of the enclosing group's record (0 for none), the number of groups
//   open with it (from 1), the constant alpha of its composite, one more
//   than the word of its mask's plane (0 for none) and the mask's
//   inclusive rectangle (x0, y0) - (x1, y1).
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
// a_src = div_max(a_input * shape) composites into a group pixel
// (c_dst, a_dst) as the CPU's AA pipe on a bitmap with an alpha plane:
//   a_src == M:               c = c_src, a = M;
//   a_src == 0 && a_dst == 0: c = 0, a = 0;
//   otherwise:                a = a_src + a_dst - div_max(a_src * a_dst),
//                             c = ((a - a_src) * c_dst + a_src * c_src) / a,
// the quotient truncated.  a >= max(a_src, a_dst) > 0 in the last case, and
// the dividend is at most a * M <= M^2, below 2^32.
//
// A closing group whose pixel (c_g, a_g) has a_g != 0 composites into the
// pixel below it as a command of colour c_g and shape a_g at the group's
// a_input: by the formula above into a group pixel, and over the page's
// opaque pixel as c = div_max((M - a_src) * c_dst + a_src * c_g), after
// which, under a mask, the page pixel is blended back toward its value
// before the composite (mask_blend, page_modifiers.slang).  A group pixel
// with a_g == 0 changes nothing.

static const uint GROUP_DEPTH = 4;

struct Groups {
    uint depth;              // the open groups
    uint word[GROUP_DEPTH];  // 1 + the word of each one's record, outermost first
    uint4 px[GROUP_DEPTH];   // each one's pixel: r, g, b, a
};

// No open group.
Groups no_groups()
{
    Groups gs;
    gs.depth = 0;
    for (uint i = 0; i < GROUP_DEPTH; i++) {
        gs.word[i] = 0;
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

// Composite the colour (cr, cg, cb) at source alpha a_src into the pixel
// of the innermost open group.
void group_paint(inout Groups gs, uint cr, uint cg, uint cb, uint a_src)
{
    uint4 top = gs.px[gs.depth - 1];
    composite_alpha(top, cr, cg, cb, a_src);
    gs.px[gs.depth - 1] = top;
}

// Close the innermost open group: composite its pixel into the group
// below it, or over the page pixel (r, g, b) at (x, y).
void close_group(inout Groups gs, int x, int y, inout uint r, inout uint g, inout uint b)
{
    uint level = gs.depth - 1;
    uint w = gs.word[level] - 1;
    uint4 s = gs.px[level];
    gs.depth = level;
    if (s.w == 0) return;
    uint bits = pc.bits;
    uint a = div_max(mod_word(w + 2) * s.w, bits);
    if (level != 0) {
        uint4 below = gs.px[level - 1];
        composite_alpha(below, s.x, s.y, s.z, a);
        gs.px[level - 1] = below;
        return;
    }
    uint pr = r;
    uint pg = g;
    uint pb = b;
    uint inv = ((1u << bits) - 1) - a;
    r = div_max(inv * r + a * s.x, bits);
    g = div_max(inv * g + a * s.y, bits);
    b = div_max(inv * b + a * s.z, bits);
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
    if (gs.depth == 0) {
        image_paint(c, x, y, r, g, b);
        return;
    }
    uint shape, cr, cg, cb;
    if (!image_source(c, x, y, shape, cr, cg, cb)) return;
    group_paint(gs, cr, cg, cb, div_max(c.a_input * shape, pc.bits));
}

// Paint the table, outline or mask command c with coverage cov > 0, its
// clip applied: into the innermost open group, or over the page pixel
// (r, g, b).
void paint_solid(Cmd c, uint cov, inout Groups gs, inout uint r, inout uint g, inout uint b)
{
    if (gs.depth == 0) {
        composite(c, cov, r, g, b);
        return;
    }
    uint bits = pc.bits;
    uint shape = cov * (((1u << bits) - 1) / 255);
    group_paint(gs, c.rg & 0xFFFF, c.rg >> 16, c.b, div_max(c.a_input * shape, bits));
}
