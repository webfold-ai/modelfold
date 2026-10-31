//! `modelfold::integrity` — the shared defence the persisted model formats use against truncated and
//! corrupted input: a trailing checksum, and a bounds-checked byte reader.
//!
//! The pattern is the `NSS1` trainer state's (`NullSeed::save_state`): the NEW version of each format ends
//! in an FNV-1a 64 of every preceding byte, and the loader checks it BEFORE it trusts a single header word, so
//! a flipped or missing byte is an `Err` and never a different model. FNV-1a was chosen over `hashtrinity`'s
//! sha256 because it is already the crate's integrity hash (one format family, one trailer), costs nothing
//! on a multi-GB `.seed`, and needs no extra `hashtrinity` feature in the manifest; the threat is damage
//! (truncation, bit rot, a half-written file), not an adversary, and a damaged body slips past a 64-bit hash
//! with probability 2^-64. It is NOT a security boundary: anyone who can write the file can recompute it.
//!
//! An OLD file (the pre-trailer magic) has nothing to check. It still loads, byte for byte as before, and the
//! `*_checked` loaders say so with [`Integrity::Unchecked`]; the length and count fields of an old file are
//! still validated against the bytes that are actually there, so it cannot panic or over-allocate, but a
//! corrupt payload byte that leaves the structure intact is undetectable by construction.

/// Whether a loaded artifact's bytes were verified against a trailing checksum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Integrity {
    /// A trailer was present and matched: the bytes are exactly what the saver wrote.
    Verified,
    /// An old-format file with no trailer: structurally validated only, a damaged payload may go unnoticed.
    Unchecked,
}

/// FNV-1a 64 — the integrity hash of the trailer (corruption detection, not security).
pub fn fnv1a64(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h = (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Append the trailer: an FNV-1a 64 (little-endian) of every byte already in `out`.
pub fn seal(out: &mut Vec<u8>) {
    let h = fnv1a64(out);
    out.extend_from_slice(&h.to_le_bytes());
}

/// Check the trailer of a sealed artifact and return the body without it. Run this before reading any header
/// word: a truncated, extended or flipped file fails here, before anything is sized from it.
pub fn unseal<'a>(bytes: &'a [u8], what: &str) -> Result<&'a [u8], String> {
    let Some(cut) = bytes.len().checked_sub(8) else {
        return Err(format!("{what}: too short to hold its checksum trailer"));
    };
    let (body, tail) = bytes.split_at(cut);
    if fnv1a64(body).to_le_bytes() != tail {
        return Err(format!("{what}: checksum mismatch (truncated or corrupt)"));
    }
    Ok(body)
}

/// A cursor over untrusted bytes in which every read is bounds-checked and every error names the field.
pub struct Rd<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Rd<'a> {
    /// A reader at the start of `b`.
    pub fn new(b: &'a [u8]) -> Self {
        Rd { b, pos: 0 }
    }

    /// Bytes not yet read.
    pub fn remaining(&self) -> usize {
        self.b.len() - self.pos
    }

    /// The next `n` bytes, or an `Err` naming `field` if fewer remain (`n` is untrusted: no `pos + n` overflow).
    pub fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], String> {
        if n > self.remaining() {
            return Err(format!(
                "truncated {field}: needs {n} bytes, {} remain",
                self.remaining()
            ));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    /// Skip `n` bytes.
    pub fn skip(&mut self, n: usize, field: &str) -> Result<(), String> {
        self.take(n, field).map(|_| ())
    }

    /// One byte.
    pub fn u8(&mut self, field: &str) -> Result<u8, String> {
        Ok(self.take(1, field)?[0])
    }

    /// A little-endian `u32`.
    pub fn u32(&mut self, field: &str) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4, field)?.try_into().unwrap()))
    }

    /// A little-endian `u64`.
    pub fn u64(&mut self, field: &str) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8, field)?.try_into().unwrap()))
    }

    /// A little-endian `f32`.
    pub fn f32(&mut self, field: &str) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4, field)?.try_into().unwrap()))
    }

    /// `n` little-endian `f32`s. The byte count is checked against what remains BEFORE the vector is
    /// allocated, so a corrupt `n` cannot ask for memory the file does not back.
    pub fn f32s(&mut self, n: usize, field: &str) -> Result<Vec<f32>, String> {
        let nb = n
            .checked_mul(4)
            .ok_or_else(|| format!("{field}: element count {n} overflows"))?;
        Ok(self
            .take(nb, field)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// `n` little-endian `f64`s, with the same check-before-allocate rule as [`Rd::f32s`].
    pub fn f64s(&mut self, n: usize, field: &str) -> Result<Vec<f64>, String> {
        let nb = n
            .checked_mul(8)
            .ok_or_else(|| format!("{field}: element count {n} overflows"))?;
        Ok(self
            .take(nb, field)?
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// An error unless every byte has been consumed: a length that disagrees with the header both ways is damage.
    pub fn finish(&self, what: &str) -> Result<(), String> {
        match self.remaining() {
            0 => Ok(()),
            n => Err(format!("{what}: {n} unexpected trailing bytes")),
        }
    }
}

/// `count * elem` bytes, checked, for a count read from the file; an `Err` names `field` on overflow.
pub fn span(count: u64, elem: usize, field: &str) -> Result<usize, String> {
    usize::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(elem))
        .ok_or_else(|| format!("{field}: count {count} x {elem} bytes overflows"))
}

/// Wrap a loader's `String` error as the `InvalidData` `io::Error` the loaders return.
pub fn invalid(m: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seal_unseal_roundtrip_and_every_flip_and_cut_is_caught() {
        let mut v: Vec<u8> = (0..40u8).collect();
        seal(&mut v);
        assert_eq!(unseal(&v, "t").unwrap(), &v[..40]);
        for i in 0..v.len() {
            let mut w = v.clone();
            w[i] ^= 1;
            assert!(unseal(&w, "t").is_err(), "flip at {i}");
            assert!(unseal(&v[..i], "t").is_err(), "cut at {i}");
        }
    }

    #[test]
    fn reader_refuses_to_run_past_the_end_and_to_overflow() {
        let mut r = Rd::new(&[1, 2, 3]);
        assert!(r.u32("w").is_err());
        assert_eq!(r.u8("a").unwrap(), 1);
        assert!(r.take(usize::MAX, "huge").is_err());
        assert!(r.f32s(usize::MAX / 2, "huge f32s").is_err());
        assert!(span(u64::MAX, 16, "n").is_err());
        assert_eq!(r.remaining(), 2);
    }
}
