//! # Simple succinct data structures
//!
//! These structures are comparable to those in [SDSL](https://github.com/simongog/sdsl-lite) in performance and scalability.
//! As the focus is on (relative) simplicity, ugly low-level optimizations are generally avoided.
//!
//! # Notes
//!
//! * This crate is designed for the x86_64 architecture with the BMI2 instruction set (Intel Haswell / AMD Excavator or later).
//!   Some operations may be slow without the POPCNT, LZCNT, TZCNT, and PDEP instructions.
//! * 64-bit ARM is also supported.
//! * Memory-mapped structures are enabled with feature `mmap` (on by default; `libc` is a deprecated alias).
//!   They are supported on Unix-like systems and Windows.
//!   Build with `default-features = false` to leave them out.
//! * Things may not work if the system is not little-endian or if `usize` is not 64-bit.

#![allow(clippy::uninlined_format_args)]

#[cfg(all(feature = "mmap", not(any(unix, windows))))]
compile_error!("Feature `mmap` requires a Unix-like OS or Windows; build simple-sds with `default-features = false`");

pub mod binaries;
pub mod bit_vector;
pub mod bits;
pub mod int_vector;
pub mod ops;
pub mod raw_vector;
pub mod rl_vector;
pub mod rlwm;
pub mod serialize;
pub mod sparse_vector;
pub mod support;
pub mod wavelet_matrix;

#[cfg(any(test, feature = "benchmark"))]
#[doc(hidden)]
pub mod internal;
