//! Run a loop compiled for the host's vector extensions.
//!
//! [`vectorised`] runs a [`Kernel`] from inside a function compiled with
//! the x86-64-v3 feature set (AVX2, FMA, BMI1/2, LZCNT, MOVBE, F16C) when
//! the host has it, else directly.  A kernel's `run`, marked
//! `#[inline(always)]`, and the `#[inline(always)]` functions it calls are
//! inlined into that function, so their loops are vectorised for 256-bit
//! registers where the build's baseline target allows only 128-bit SSE2
//! (no 32-bit lane multiply, no byte shuffle).  A closure would not do: it
//! is compiled as a function of its own, at the baseline target.
//!
//! The result is the same on either path: integer arithmetic is exact at
//! any vector width, floating-point operations are neither reassociated
//! nor contracted by the compiler, and `mul_add` is the correctly rounded
//! fused operation whether it compiles to an instruction or a call.

/// A unit of work [`vectorised`] runs.
///
/// Implementations mark [`Kernel::run`] `#[inline(always)]`, as they do the
/// loop functions it calls: what is not inlined runs at the build's
/// baseline target.
pub trait Kernel {
    /// What the work yields.
    type Output;
    /// Do the work.
    fn run(self) -> Self::Output;
}

/// Run `kernel`, compiled for x86-64-v3 when the host supports it.
#[inline]
pub fn vectorised<K: Kernel>(kernel: K) -> K::Output {
    #[cfg(target_arch = "x86_64")]
    if has_v3() {
        // SAFETY: every feature `v3` enables was detected on this host.
        return unsafe { v3(kernel) };
    }
    kernel.run()
}

/// Whether the host has every feature of [`v3`]; the detection macros
/// cache their result, so a call costs one atomic load per feature.
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_v3() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("lzcnt")
        && is_x86_feature_detected!("movbe")
        && is_x86_feature_detected!("f16c")
}

/// `kernel.run()`, compiled with the x86-64-v3 features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,bmi1,bmi2,lzcnt,movbe,f16c")]
unsafe fn v3<K: Kernel>(kernel: K) -> K::Output {
    kernel.run()
}

#[cfg(test)]
#[expect(
    clippy::inline_always,
    reason = "kernels are inlined into the vector tier"
)]
mod tests {
    use super::{Kernel, vectorised};

    struct Sum<'a>(&'a [u32]);

    impl Kernel for Sum<'_> {
        type Output = u32;
        #[inline(always)]
        fn run(self) -> u32 {
            self.0.iter().map(|&x| x * 3 + 1).sum()
        }
    }

    struct Fma(f64, f64, f64);

    impl Kernel for Fma {
        type Output = f64;
        #[inline(always)]
        fn run(self) -> f64 {
            self.0.mul_add(self.1, self.2)
        }
    }

    #[test]
    fn returns_the_kernel_s_result() {
        let v: Vec<u32> = (0..1000).collect();
        assert_eq!(vectorised(Sum(&v)), Sum(&v).run());
    }

    #[test]
    fn fused_multiply_add_rounds_once_on_either_path() {
        let (a, b, c) = (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0);
        assert_eq!(vectorised(Fma(a, b, c)), -f64::EPSILON * f64::EPSILON);
        assert_eq!(Fma(a, b, c).run(), -f64::EPSILON * f64::EPSILON);
    }
}
