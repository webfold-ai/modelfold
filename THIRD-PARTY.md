# Third-party dependency licences

Registry crates from the committed `Cargo.lock` (licences fetched from the crates.io API by crate name and version; not independently verified). Git dependencies are `webfold-ai` repositories declared Apache-2.0 in their manifests (`guardfold`, `apeiron`, `wirefold`, `boost`, `transport`, `relayfold`, `tokenizer`); `transcode` declares **no `license` field** in its manifest (**UNKNOWN**; the repository has a LICENSE file whose text was not read). The lock also records two git sources under the `Ptyktos` GitHub organisation (`relayfold`, `transport`) that must be re-pinned to `webfold-ai` before an outside build is reliable. No copyleft-only licence found; two `r-efi` versions offer LGPL-2.1-or-later only as one alternative of an OR expression.

| crate | version | licence | source |
|---|---|---|---|
| ahash | 0.8.12 | MIT OR Apache-2.0 | crates.io |
| allocator-api2 | 0.2.21 | MIT OR Apache-2.0 | crates.io |
| android_system_properties | 0.1.6 | MIT OR Apache-2.0 | crates.io |
| arrow-array | 58.4.2 | Apache-2.0 AND MIT | crates.io |
| arrow-buffer | 58.4.2 | Apache-2.0 | crates.io |
| arrow-data | 58.4.2 | Apache-2.0 | crates.io |
| arrow-ipc | 58.4.2 | Apache-2.0 | crates.io |
| arrow-schema | 58.4.2 | Apache-2.0 | crates.io |
| arrow-select | 58.4.2 | Apache-2.0 | crates.io |
| autocfg | 1.5.1 | Apache-2.0 OR MIT | crates.io |
| aws-lc-rs | 1.19.0 | ISC AND (Apache-2.0 OR ISC) | crates.io |
| aws-lc-sys | 0.47.0 | ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0) | crates.io |
| base64 | 0.22.1 | MIT OR Apache-2.0 | crates.io |
| bitflags | 2.13.2 | MIT OR Apache-2.0 | crates.io |
| bumpalo | 3.20.3 | MIT OR Apache-2.0 | crates.io |
| byteorder | 1.5.0 | Unlicense OR MIT | crates.io |
| bytes | 1.12.1 | MIT | crates.io |
| cc | 1.4.6 | MIT OR Apache-2.0 | crates.io |
| cfg-if | 1.0.4 | MIT OR Apache-2.0 | crates.io |
| chrono | 0.4.45 | MIT OR Apache-2.0 | crates.io |
| cmake | 0.1.58 | MIT OR Apache-2.0 | crates.io |
| const-random | 0.1.18 | MIT OR Apache-2.0 | crates.io |
| const-random-macro | 0.1.16 | MIT OR Apache-2.0 | crates.io |
| core-foundation | 0.10.1 | MIT OR Apache-2.0 | crates.io |
| core-foundation-sys | 0.8.7 | MIT OR Apache-2.0 | crates.io |
| core_maths | 0.1.1 | MIT | crates.io |
| crossbeam-deque | 0.8.8 | MIT OR Apache-2.0 | crates.io |
| crossbeam-epoch | 0.9.21 | MIT OR Apache-2.0 | crates.io |
| crossbeam-utils | 0.8.23 | MIT OR Apache-2.0 | crates.io |
| crunchy | 0.2.4 | MIT | crates.io |
| dunce | 1.0.5 | CC0-1.0 OR MIT-0 OR Apache-2.0 | crates.io |
| either | 1.18.0 | MIT OR Apache-2.0 | crates.io |
| equivalent | 1.0.2 | Apache-2.0 OR MIT | crates.io |
| find-msvc-tools | 0.1.12 | MIT OR Apache-2.0 | crates.io |
| flatbuffers | 25.12.19 | Apache-2.0 | crates.io |
| foldhash | 0.1.5 | Zlib | crates.io |
| fontdue | 0.9.4 | MIT OR Apache-2.0 OR Zlib | crates.io |
| fs_extra | 1.3.0 | MIT | crates.io |
| futures-core | 0.3.34 | MIT OR Apache-2.0 | crates.io |
| futures-task | 0.3.34 | MIT OR Apache-2.0 | crates.io |
| futures-util | 0.3.34 | MIT OR Apache-2.0 | crates.io |
| getrandom | 0.2.17 | MIT OR Apache-2.0 | crates.io |
| getrandom | 0.3.4 | MIT OR Apache-2.0 | crates.io |
| getrandom | 0.4.3 | MIT OR Apache-2.0 | crates.io |
| half | 2.7.1 | MIT OR Apache-2.0 | crates.io |
| hashbrown | 0.15.5 | MIT OR Apache-2.0 | crates.io |
| hashbrown | 0.17.2 | MIT OR Apache-2.0 | crates.io |
| iana-time-zone | 0.1.65 | MIT OR Apache-2.0 | crates.io |
| iana-time-zone-haiku | 0.1.2 | MIT OR Apache-2.0 | crates.io |
| integer-encoding | 3.0.4 | MIT | crates.io |
| itoa | 1.0.18 | MIT OR Apache-2.0 | crates.io |
| jobserver | 0.1.35 | MIT OR Apache-2.0 | crates.io |
| js-sys | 0.3.105 | MIT OR Apache-2.0 | crates.io |
| libc | 0.2.189 | MIT OR Apache-2.0 | crates.io |
| libm | 0.2.16 | MIT | crates.io |
| log | 0.4.34 | MIT OR Apache-2.0 | crates.io |
| memchr | 2.8.3 | Unlicense OR MIT | crates.io |
| num-bigint | 0.4.8 | MIT OR Apache-2.0 | crates.io |
| num-complex | 0.4.6 | MIT OR Apache-2.0 | crates.io |
| num-integer | 0.1.47 | MIT OR Apache-2.0 | crates.io |
| num-traits | 0.2.19 | MIT OR Apache-2.0 | crates.io |
| once_cell | 1.21.4 | MIT OR Apache-2.0 | crates.io |
| openssl-probe | 0.2.2 | MIT OR Apache-2.0 | crates.io |
| ordered-float | 3.9.2 | MIT | crates.io |
| parquet | 58.4.2 | Apache-2.0 | crates.io |
| paste | 1.0.15 | MIT OR Apache-2.0 | crates.io |
| pin-project-lite | 0.2.17 | Apache-2.0 OR MIT | crates.io |
| pkg-config | 0.3.34 | MIT OR Apache-2.0 | crates.io |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 | crates.io |
| quote | 1.0.47 | MIT OR Apache-2.0 | crates.io |
| rayon | 1.12.0 | MIT OR Apache-2.0 | crates.io |
| rayon-core | 1.13.0 | MIT OR Apache-2.0 | crates.io |
| r-efi | 5.3.0 | MIT OR Apache-2.0 OR LGPL-2.1-or-later | crates.io |
| r-efi | 6.0.0 | MIT OR Apache-2.0 OR LGPL-2.1-or-later | crates.io |
| rustc_version | 0.4.1 | MIT OR Apache-2.0 | crates.io |
| rustls-native-certs | 0.8.5 | Apache-2.0 OR ISC OR MIT | crates.io |
| rustls-pki-types | 1.16.0 | MIT OR Apache-2.0 | crates.io |
| rustversion | 1.0.23 | MIT OR Apache-2.0 | crates.io |
| schannel | 0.1.30 | MIT | crates.io |
| security-framework | 3.7.0 | MIT OR Apache-2.0 | crates.io |
| security-framework-sys | 2.17.0 | MIT OR Apache-2.0 | crates.io |
| semver | 1.0.28 | MIT OR Apache-2.0 | crates.io |
| seq-macro | 0.3.6 | MIT OR Apache-2.0 | crates.io |
| serde | 1.0.229 | MIT OR Apache-2.0 | crates.io |
| serde_core | 1.0.229 | MIT OR Apache-2.0 | crates.io |
| serde_derive | 1.0.229 | MIT OR Apache-2.0 | crates.io |
| serde_json | 1.0.151 | MIT OR Apache-2.0 | crates.io |
| shlex | 2.0.1 | MIT OR Apache-2.0 | crates.io |
| slab | 0.4.12 | MIT | crates.io |
| snap | 1.1.2 | BSD-3-Clause | crates.io |
| syn | 2.0.119 | MIT OR Apache-2.0 | crates.io |
| syn | 3.0.5 | MIT OR Apache-2.0 | crates.io |
| thrift | 0.23.0 | Apache-2.0 | crates.io |
| tiny-keccak | 2.0.2 | CC0-1.0 | crates.io |
| ttf-parser | 0.25.1 | MIT OR Apache-2.0 | crates.io |
| twox-hash | 2.1.5 | MIT | crates.io |
| unicode-ident | 1.0.24 | (MIT OR Apache-2.0) AND Unicode-3.0 | crates.io |
| untrusted | 0.7.1 | ISC | crates.io |
| uuid | 1.29.3 | Apache-2.0 OR MIT | crates.io |
| version_check | 0.9.5 | MIT/Apache-2.0 | crates.io |
| wasi | 0.11.1+wasi-snapshot-preview1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | crates.io |
| wasip2 | 1.0.4+wasi-0.2.12 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | crates.io |
| wasm-bindgen | 0.2.128 | MIT OR Apache-2.0 | crates.io |
| wasm-bindgen-macro | 0.2.128 | MIT OR Apache-2.0 | crates.io |
| wasm-bindgen-macro-support | 0.2.128 | MIT OR Apache-2.0 | crates.io |
| wasm-bindgen-shared | 0.2.128 | MIT OR Apache-2.0 | crates.io |
| windows-core | 0.62.2 | MIT OR Apache-2.0 | crates.io |
| windows-implement | 0.60.2 | MIT OR Apache-2.0 | crates.io |
| windows-interface | 0.59.3 | MIT OR Apache-2.0 | crates.io |
| windows-link | 0.2.1 | MIT OR Apache-2.0 | crates.io |
| windows-result | 0.4.1 | MIT OR Apache-2.0 | crates.io |
| windows-strings | 0.5.1 | MIT OR Apache-2.0 | crates.io |
| windows-sys | 0.61.2 | MIT OR Apache-2.0 | crates.io |
| wit-bindgen | 0.57.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | crates.io |
| zerocopy | 0.8.57 | BSD-2-Clause OR Apache-2.0 OR MIT | crates.io |
| zerocopy-derive | 0.8.57 | BSD-2-Clause OR Apache-2.0 OR MIT | crates.io |
| zeroize | 1.9.1 | Apache-2.0 OR MIT | crates.io |
| zmij | 1.0.23 | MIT | crates.io |
| zstd | 0.13.4 | BSD-3-Clause | crates.io |
| zstd-safe | 7.4.1 | BSD-3-Clause | crates.io |
| zstd-sys | 2.1.3+zstd.1.5.7 | BSD-3-Clause AND BSD-2-Clause | crates.io |
