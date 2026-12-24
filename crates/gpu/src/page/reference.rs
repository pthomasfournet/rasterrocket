//! The page raster on the host: the device kernel's algorithm, tile by
//! tile, in the same integer arithmetic, clips, soft-masked objects and
//! transparency groups included.  It is the oracle the device is
//! tested against and the model a twin of the kernel on another device
//! API reproduces.

use super::group::{GroupRecord, GroupStack, Layer, composite_alpha, group_alpha};
use super::image::{DIRECT, ImageModel};
use super::path::{LIST_LEN, NO_BACKDROP, TILE_PIXELS, TileCells, UNIFORM_BACKDROP};
use super::{
    KIND_IMAGE, KIND_MASK, KIND_PATH, PAGE_TILE, PageCmd, PageCommands, PageCommandsError,
};

/// `x / M` rounded to nearest for `x ≤ M²`, `M = 2^bits − 1`.
pub(super) const fn div_max(x: u32, bits: u32) -> u32 {
    let t = x + (1 << (bits - 1));
    let v = (t + (t >> bits)) >> bits;
    let max = (1 << bits) - 1;
    if v > max { max } else { v }
}

/// Coverage of pixel `x` in spans `[x0, x1, offset]` of one row, sorted.
pub(super) fn row_coverage(spans: &[[i32; 3]], bytes: &[u8], x: i32) -> u8 {
    let i = spans.partition_point(|s| s[1] < x);
    match spans.get(i) {
        Some(&[x0, _, offset]) if x0 <= x => {
            if offset < 0 {
                u8::MAX
            } else {
                bytes[usize::try_from(offset + x - x0).unwrap_or(0)]
            }
        }
        _ => 0,
    }
}

/// The coverage of the pixels of tile `(tx, ty)`, row-major, by the item
/// `[command, list, len, backdrop]` of a binning of `page`
/// ([`super::TileBins::items`]).
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "pixel coordinates of a page within the push limit fit i32"
)]
fn item_coverage(page: &PageCommands, item: [u32; 4], tx: usize, ty: usize) -> [u8; TILE_PIXELS] {
    let [cmd, list, len, backdrop] = item;
    let c = &page.cmds[cmd as usize];
    let tile = PAGE_TILE as usize;
    if c.kind == KIND_PATH {
        let mut cells = TileCells::new();
        if len & UNIFORM_BACKDROP != 0 {
            cells.add_backdrop(&[backdrop as i32; PAGE_TILE as usize]);
        } else if backdrop != NO_BACKDROP {
            cells.add_backdrop(&page.backdrops[backdrop as usize * tile..][..tile]);
        }
        let (ox, oy) = ((tx * tile) as i64 * 256, (ty * tile) as i64 * 256);
        let segments = match len & LIST_LEN {
            1 => std::slice::from_ref(&list),
            n => &page.seg_lists[list as usize..][..n as usize],
        };
        for &s in segments {
            let [x0, y0, x1, y1] = page.segs[s as usize].map(i64::from);
            let rel = [x0 - ox, y0 - oy, x1 - ox, y1 - oy];
            for row in 0..PAGE_TILE {
                cells.add_row(rel, i64::from(row));
            }
        }
        return cells.coverage(c.flags & 1 != 0, ((c.flags >> 8) & 0xFF) as u8);
    }
    let mut coverage = [0u8; TILE_PIXELS];
    if c.kind == KIND_MASK {
        let left = c.flags as i32;
        for (i, v) in coverage.iter_mut().enumerate() {
            let (x, y) = ((tx * tile + i % tile) as i32, (ty * tile + i / tile) as i32);
            if (c.x0..=c.x1).contains(&x) && (c.y0..=c.y1).contains(&y) {
                let at = c.row_base as usize
                    + (y - c.table_y0) as usize * c.n_rows as usize
                    + (x - left) as usize;
                *v = page.bytes[at];
            }
        }
        return coverage;
    }
    for (i, v) in coverage.iter_mut().enumerate() {
        let (x, y) = ((tx * tile + i % tile) as i32, (ty * tile + i / tile) as i32);
        let row = y - c.table_y0;
        if row < 0 || row as u32 >= c.n_rows {
            continue;
        }
        let r = c.row_base as usize + row as usize;
        let spans = &page.spans[page.row_starts[r] as usize..page.row_starts[r + 1] as usize];
        *v = row_coverage(spans, &page.bytes, x);
    }
    coverage
}

/// Composite `src` with shape `shape > 0`, samples of `bits` bits, over
/// the pixel `dst` as the antialiasing pipe at constant alpha `a_input`.
fn composite_pipe(dst: &mut [u16], src: [u32; 3], shape: u32, a_input: u32, bits: u32) {
    let max = (1u32 << bits) - 1;
    let alpha = div_max(a_input * shape, bits);
    for (d, s) in dst.iter_mut().zip(src) {
        *d = u16::try_from(div_max((max - alpha) * u32::from(*d) + alpha * s, bits))
            .expect("a composite is a sample");
    }
}

/// Composite `src` with shape `shape > 0`, samples of `bits` bits, over
/// the pixel `dst` directly: a full shape writes `src`, any other blends
/// with the quotient truncated.
fn composite_direct(dst: &mut [u16], src: [u32; 3], shape: u32, bits: u32) {
    let max = (1u32 << bits) - 1;
    for (d, s) in dst.iter_mut().zip(src) {
        let v = if shape == max {
            s
        } else {
            (s * shape + u32::from(*d) * (max - shape)) / max
        };
        *d = u16::try_from(v).expect("a composite is a sample");
    }
}

/// The pixels of tile `(tx, ty)` of a `width × height` page that the image
/// command `c` paints: each its index in the tile, its colour and its
/// shape, the clip's scaling applied, which is not 0.
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    reason = "pixel coordinates of a page within the push limit fit i32"
)]
fn image_pixels<'a>(
    page: &'a PageCommands,
    model: &'a ImageModel<'a>,
    c: &'a PageCmd,
    (tx, ty): (usize, usize),
    (width, height): (usize, usize),
) -> impl Iterator<Item = (usize, [u32; 3], u32)> + 'a {
    let tile = PAGE_TILE as usize;
    (0..TILE_PIXELS).filter_map(move |i| {
        let (px, py) = (tx * tile + i % tile, ty * tile + i / tile);
        let (x, y) = (px as i32, py as i32);
        if px >= width || py >= height || !(c.x0..=c.x1).contains(&x) || !(c.y0..=c.y1).contains(&y)
        {
            return None;
        }
        let (src, mut shape) = model.pixel(c, x, y)?;
        if let Some(clip) = c.clip.checked_sub(1) {
            let s = u32::from(page.clip_scale(clip, x, y, u8::MAX));
            shape = div_max(shape * s * (((1 << model.bits) - 1) / 255), model.bits);
        }
        (shape != 0).then_some((i, src, shape))
    })
}

/// The pixels of `page`, RGB samples of its depth, row-major without
/// padding, as the device raster renders them.
///
/// # Errors
///
/// As [`PageCommands::bin`].
#[expect(
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation,
    reason = "pixel coordinates of a page within the push limit fit i32"
)]
pub fn render_page(page: &PageCommands) -> Result<Vec<u16>, PageCommandsError> {
    let binned = page.bin()?;
    let (width, height) = (page.width() as usize, page.height() as usize);
    let bits = u32::from(page.depth().bits());
    let shape_scale = ((1u32 << bits) - 1) / 255;
    let model = ImageModel {
        words: &page.image_words,
        bytes: &page.bytes,
        bits,
    };
    let mut out: Vec<u16> = (0..width * height).flat_map(|_| page.paper()).collect();
    let tile = PAGE_TILE as usize;
    // The pixels of a tile on the page, as (index in the tile, x, y,
    // sample offset).
    let pixels = |tx: usize, ty: usize| {
        (0..TILE_PIXELS).filter_map(move |i| {
            let (px, py) = (tx * tile + i % tile, ty * tile + i / tile);
            (px < width && py < height).then(|| (i, px as i32, py as i32, (py * width + px) * 3))
        })
    };
    for ty in 0..binned.tiles_y as usize {
        for tx in 0..binned.tiles_x as usize {
            let at = ty * binned.tiles_x as usize + tx;
            // The open groups and their pixels.
            let mut groups = GroupStack::default();
            // The object being painted, and the tile before its first item.
            let mut open = 0u32;
            let mut prior = Vec::new();
            for &item in &binned.items[binned.offsets[at] as usize..binned.offsets[at + 1] as usize]
            {
                let c = &page.cmds[item[0] as usize];
                groups.switch(page, c.group, bits, &mut |group, layer| {
                    close_group(page, group, layer, pixels(tx, ty), bits, &mut out);
                });
                if c.object != open {
                    close_object(page, open, &prior, pixels(tx, ty), bits, &mut out);
                    open = c.object;
                    prior = pixels(tx, ty)
                        .map(|(.., o)| [out[o], out[o + 1], out[o + 2]])
                        .collect();
                }
                // The pixel `i` of the tile takes `src` at `shape`.
                let mut paint = |i: usize, src: [u32; 3], shape: u32, direct: bool| {
                    if let Some(layer) = groups.top() {
                        let a_src = group_alpha(c.a_input, shape, bits);
                        composite_alpha(&mut layer[i], src, a_src, bits);
                        return;
                    }
                    let o = ((ty * tile + i / tile) * width + tx * tile + i % tile) * 3;
                    if direct {
                        composite_direct(&mut out[o..o + 3], src, shape, bits);
                    } else {
                        composite_pipe(&mut out[o..o + 3], src, shape, c.a_input, bits);
                    }
                };
                if c.kind == KIND_IMAGE {
                    let direct = c.flags & DIRECT != 0;
                    for (i, src, shape) in image_pixels(page, &model, c, (tx, ty), (width, height))
                    {
                        paint(i, src, shape, direct);
                    }
                    continue;
                }
                let src = [c.rg & 0xFFFF, c.rg >> 16, c.b];
                for (i, &cov) in item_coverage(page, item, tx, ty).iter().enumerate() {
                    let (px, py) = (tx * tile + i % tile, ty * tile + i / tile);
                    let (x, y) = (px as i32, py as i32);
                    let inside = px < width
                        && py < height
                        && (c.x0..=c.x1).contains(&x)
                        && (c.y0..=c.y1).contains(&y);
                    if !inside || cov == 0 {
                        continue;
                    }
                    let cov = match c.clip.checked_sub(1) {
                        None => cov,
                        Some(clip) if c.kind == KIND_MASK => color::convert::div255(
                            u32::from(cov) * u32::from(page.clip_scale(clip, x, y, u8::MAX)),
                        ),
                        Some(clip) => page.clip_scale(clip, x, y, cov),
                    };
                    if cov == 0 {
                        continue;
                    }
                    paint(i, src, u32::from(cov) * shape_scale, false);
                }
            }
            groups.switch(page, 0, bits, &mut |group, layer| {
                close_group(page, group, layer, pixels(tx, ty), bits, &mut out);
            });
            close_object(page, open, &prior, pixels(tx, ty), bits, &mut out);
        }
    }
    Ok(out)
}

/// Composite `layer`, the pixels of a tile painted by the outermost group
/// `group`, into the tile's pixels `pixels` of `out`, and blend each back
/// by the group's mask within its rectangle.
fn close_group(
    page: &PageCommands,
    group: &GroupRecord,
    layer: &Layer,
    pixels: impl Iterator<Item = (usize, i32, i32, usize)>,
    bits: u32,
    out: &mut [u16],
) {
    for (i, x, y, o) in pixels {
        let [r, g, b, a] = layer[i].map(u32::from);
        if a == 0 {
            continue;
        }
        let prior = [out[o], out[o + 1], out[o + 2]];
        composite_pipe(&mut out[o..o + 3], [r, g, b], a, group.a_input, bits);
        if let Some(m) = page.group_mask(group, x, y) {
            blend_back(&mut out[o..o + 3], prior, u32::from(m), bits);
        }
    }
}

/// Blend the pixel `dst` back toward `prior` by the mask value `m`.
fn blend_back(dst: &mut [u16], prior: [u16; 3], m: u32, bits: u32) {
    let max = (1u32 << bits) - 1;
    if m == max {
        return;
    }
    for (d, b) in dst.iter_mut().zip(prior) {
        let v = div_max(u32::from(*d) * m + u32::from(b) * (max - m), bits);
        *d = u16::try_from(v).expect("a blend is a sample");
    }
}

/// Blend the tile's pixels `pixels` of `out` back toward `prior`, their
/// values before the first item of the object `open` (one more than its
/// record's word; 0 for none), by the object's mask within its rectangle.
fn close_object(
    page: &PageCommands,
    open: u32,
    prior: &[[u16; 3]],
    pixels: impl Iterator<Item = (usize, i32, i32, usize)>,
    bits: u32,
    out: &mut [u16],
) {
    let Some(object) = open.checked_sub(1) else {
        return;
    };
    for ((_, x, y, o), &p) in pixels.zip(prior) {
        if let Some(m) = page.object_mask(object, x, y) {
            blend_back(&mut out[o..o + 3], p, u32::from(m), bits);
        }
    }
}
