# Simple-SDS releases

## Simple-SDS 0.5.1 (2026-12-09)

* Windows support:
  * Simple-SDS now supports Windows.
  * Memory-mapped structures are enabled with feature `mmap`. Feature `libc` is now a deprecated alias for it.
  * `libc` is only a dependency on Unix-like systems.

## Simple-SDS 0.5.0 (2026-11-21)

* Minor changes:
  * A `SparseVector` with no set bits is now compressed properly.
  * `IntVector` width is now validated during deserialization.
  * `Serializable` trait now requires `Copy` and enforces that the size of the type is a non-zero multiple of 8 bytes.
  * `Serialize` trait has a default implementation for `size_in_elements`.
* Bug fixes:
  * Memory-mapped structures check for `mmap()` failure correctly.
  * Memory-mapped structures are unmapped correctly.
  * Correct out-of-bounds checks when creating a `MappedSlice`.
  * `IntVector` length validation no longer overflows during deserialization.
  * `Serialize` implementation for a `Vec` of `Serializable` no longer uses uninitialized memory.

## Simple-SDS 0.4.2 (2026-08-24)

* `SerializeVersion` trait for data structures with multiple versions of the serialization format.

## Simple-SDS 0.4.1 (2026-04-17)

* Exposes some utilities used in binaries to dependents.
* Command line arguments can use suffixes (e.g. `k`, `MiB`) for sizes and counts that can plausibly be large.

## Simple-SDS 0.4.0 (2025-12-26)

### Bitvectors

* `RLVector`: Run-length encoded bitvector similar to the one in RLCSA.
* `FullBitVec`: A marker trait indicating a fully functional bitvector.
* `Rank::inverse_select` method for bitvectors.
* Consistent conversions between bitvector types:
  * `From` trait between any two bitvector types from both values and references.
  * Associated function `copy_bit_vec` for copying from a type that implements `Select`.

### Wavelet matrices

* Trait `VectorIndex` for rank/select-type queries over integer vectors.
* Implementations of `VectorIndex`:
  * `WaveletMatrix`: Balanced plain wavelet matrix.
  * `RLWM`: Balanced run-length encoded wavelet matrix.

### Other

* Better `Access` trait.
  * The default implementation is immutable.
  * The trait includes an iterator over the values.
  * `AccessIter` is a trivial implementation of the iterator using `Access::get`.
  * `Access::get_or` returns a default value if the index is not valid.
* `IntVector` construction from a slice of integers.
* Memory-mapped structures are enabled with feature `libc`.
* Error type is always `String` or `io::Error`.

## Simple-SDS 0.3.1 (2022-02-17)

* Minor patch release for the GBZ paper.

## Simple-SDS 0.3.0 (2021-11-17)

### Compressed multisets

* Elias-Fano encoding can store duplicate values, which simplifies some uses of `SparseVector`.
* Built with `SparseBuilder::multiset` or `SparseVector::try_from`.
* Most bitvector operations generalize from sets to multisets naturally, but `rank_zero` does not work.
  * If there are multiple occurrences of value `i`, the predecessor of `i` has a higher rank than its successor.

### Interface changes

* `select` and related queries return `Option` instead of `Result`.
* `Element` trait is now `Vector`.

### Other

* Vectors have items instead of elements to avoid confusion between vector elements and serialization elements.
* Serialization improvements:
  * `skip_option`, `absent_option`, and `absent_option_size` for dealing with optional structures.
  * `test` for running basic serialization tests for a new type.

## Simple-SDS 0.2.0 (2021-05-02)

This is no longer a pre-release, but things may still change without warning.

### Serialization

* Documentation on the serialization formats: https://github.com/jltsiren/simple-sds/blob/main/SERIALIZATION.md
* Trait `Serializable` that indicates that a fixed-size type can be serialized by copying the bytes as one or more `u64` elements.
  * A `Vec` of `Serializable` values can always be serialized.
* Serialization for `Vec` of `u8` values and `String`.
* Some sanity checks when loading serialized structures.

### Memory mapping

* `MemoryMap` that maps a file as an immutable array of `u64` elements.
* Trait `MemoryMapped` for structures that correspond to an interval in `MemoryMap`.
* Several `MemoryMapped` implementations:
  * `MappedSlice`: `Vec` of `Serializable` values.
  * `MappedBytes`: `Vec` of `u8` values.
  * `MappedStr`: `String`.
  * `MappedOption`:  Optional structure.
  * `RawVectorMapper`: `RawVector`.
  * `IntVectorMapper`: `IntVector`.

### Other

* 64-bit ARM is now supported.
* Removed the unnecessary `Writer` trait and simplified `RawVectorWriter` and `IntVectorWriter`.
* Smaller `SparseVector`, especially for high-density vectors:
  * Approximate the optimal number of buckets / width of the low parts better.
  * Do not create unnecessary buckets.
  * Removed a redundant field from the header.

## Simple-SDS 0.1.0 (2021-01-14)

This initial release implements bit-packed integer vectors, plain bitvectors, and sparse (Elias-Fano encoded) bitvectors as well as various bitvector iterators. The performance is generally comparable to SDSL. As this is a pre-release, anything can change without warning.

## Release process

* Clean up with `cargo clean`.
* Update version in `Cargo.toml`.
* Update `RELEASES.md`.
* Run `cargo clippy --features benchmark`.
* Run tests with `cargo test` and `cargo test -- --ignored`.
* Build documentation with `cargo doc`.
* Build the optimized version with `cargo build --release --features benchmark`.
* Commit the final changes for the release.
* Publish in crates.io with `cargo publish`.
* Push to GitHub.
* Draft a new release in GitHub.
