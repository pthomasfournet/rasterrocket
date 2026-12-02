/*
 * Copyright (c) 2023.
 *
 * This software is free software;
 *
 * You can redistribute it or modify it under terms of the MIT, Apache License or Zlib license
 */

//! The triangle filters with libjpeg's rounding.
//!
//! With `c` the input sample nearest an output sample and `n` the next
//! nearest, the horizontal filter writes `(3c + n + 1) >> 2` to the even
//! output and `(3c + n + 2) >> 2` to the odd one; the sample beyond either
//! end of a row is the end sample itself.  The vertical filter writes
//! `(3c + n + 1) >> 2` to the upper output row and `(3c + n + 2) >> 2` to
//! the lower.  The combined filter keeps the vertical sums `3c + n` whole,
//! filters them horizontally with the biases 8 (even) and 7 (odd), and
//! shifts by 4 once.

pub fn upsample_horizontal(
    input: &[i16],
    _ref: &[i16],
    _in_near: &[i16],
    _scratch: &mut [i16],
    output: &mut [i16],
) {
    upsample_horizontal_filtered::<2, 1, 2>(input, output);
}

/// The horizontal filter: `(3c + n + EVEN) >> SHIFT` to even outputs,
/// `(3c + n + ODD) >> SHIFT` to odd ones.
pub(super) fn upsample_horizontal_filtered<const SHIFT: i32, const EVEN: i16, const ODD: i16>(
    input: &[i16],
    output: &mut [i16],
) {
    assert_eq!(
        input.len() * 2,
        output.len(),
        "Input length is not half the size of the output length"
    );
    assert!(input.len() > 2, "Too Short of a vector, cannot upsample");

    output[0] = (4 * input[0] + EVEN) >> SHIFT;
    output[1] = (3 * input[0] + input[1] + ODD) >> SHIFT;

    for (output_window, input_window) in output[2..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(input.windows(3))
    {
        let current = 3 * input_window[1];

        output_window[0] = (current + input_window[0] + EVEN) >> SHIFT;
        output_window[1] = (current + input_window[2] + ODD) >> SHIFT;
    }

    let last = input.len() - 1;
    let end = output.len() - 2;
    output[end] = (3 * input[last] + input[last - 1] + EVEN) >> SHIFT;
    output[end + 1] = (4 * input[last] + ODD) >> SHIFT;
}

pub fn upsample_vertical(
    input: &[i16],
    in_near: &[i16],
    in_far: &[i16],
    _scratch_space: &mut [i16],
    output: &mut [i16],
) {
    upsample_vertical_filtered::<true>(input, in_near, in_far, output);
}

/// The vertical filter into two rows of `output`: rounded and shifted when
/// `ROUND`, else the whole sums `3c + n`.
pub(super) fn upsample_vertical_filtered<const ROUND: bool>(
    input: &[i16],
    in_near: &[i16],
    in_far: &[i16],
    output: &mut [i16],
) {
    assert_eq!(input.len() * 2, output.len());
    assert_eq!(in_near.len(), input.len());
    assert_eq!(in_far.len(), input.len());

    let middle = output.len() / 2;

    let (out_top, out_bottom) = output.split_at_mut(middle);

    // The upper row's next nearest row is `in_near`, the lower row's `in_far`.
    for ((current, near), x) in input.iter().zip(in_near).zip(out_top) {
        let sum = 3 * current + near;
        *x = if ROUND { (sum + 1) >> 2 } else { sum };
    }
    for ((current, far), x) in input.iter().zip(in_far).zip(out_bottom) {
        let sum = 3 * current + far;
        *x = if ROUND { (sum + 2) >> 2 } else { sum };
    }
}

pub fn upsample_hv(
    input: &[i16],
    in_near: &[i16],
    in_far: &[i16],
    scratch_space: &mut [i16],
    output: &mut [i16],
) {
    assert_eq!(input.len() * 4, output.len());

    assert!(input.len() * 2 <= scratch_space.len());
    let scratch_space = &mut scratch_space[..input.len() * 2];

    upsample_vertical_filtered::<false>(input, in_near, in_far, scratch_space);

    // Each of the two rows is filtered horizontally on its own.
    let scratch_half = scratch_space.len() / 2;
    let output_half = output.len() / 2;

    upsample_horizontal_filtered::<4, 8, 7>(
        &scratch_space[..scratch_half],
        &mut output[..output_half],
    );
    upsample_horizontal_filtered::<4, 8, 7>(
        &scratch_space[scratch_half..],
        &mut output[output_half..],
    );
}

pub fn upsample_generic(
    input: &[i16],
    _in_near: &[i16],
    _in_far: &[i16],
    _scratch_space: &mut [i16],
    output: &mut [i16],
) {
    // use nearest sample
    let difference = output.len() / input.len();
    if difference > 0 {
        // nearest neighbour
        for (input, chunk_output) in input.iter().zip(output.chunks_exact_mut(difference)) {
            for x in chunk_output.iter_mut() {
                *x = *input;
            }
        }
    }
}
