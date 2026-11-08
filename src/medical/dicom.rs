//! A strict, dependency-free DICOM Part 10 image reader.
//!
//! The supported conformance boundary is deliberately narrow: a 128-byte Part
//! 10 preamble and `DICM` marker, an explicit-VR little-endian file meta
//! information header, the Explicit VR Little Endian transfer syntax
//! (`1.2.840.10008.1.2.1`), defined-length data elements, and native single-frame
//! MONOCHROME1/MONOCHROME2 Pixel Data with one 8- or 16-bit integer sample per
//! pixel. Sequences, undefined lengths, implicit VR, big endian, deflated data,
//! encapsulated/compressed pixel data, color, floating-point pixels, overlays,
//! and multi-frame images are rejected or outside this reader's output model.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use std::fmt;

const EXPLICIT_VR_LE: &str = "1.2.840.10008.1.2.1";
const IMPLICIT_VR_LE: &str = "1.2.840.10008.1.2";
const EXPLICIT_VR_BE: &str = "1.2.840.10008.1.2.2";
const SEEN_SAMPLES: u16 = 1 << 0;
const SEEN_PHOTOMETRIC: u16 = 1 << 1;
const SEEN_ROWS: u16 = 1 << 2;
const SEEN_COLUMNS: u16 = 1 << 3;
const SEEN_BITS_ALLOCATED: u16 = 1 << 4;
const SEEN_BITS_STORED: u16 = 1 << 5;
const SEEN_HIGH_BIT: u16 = 1 << 6;
const SEEN_PIXEL_REPRESENTATION: u16 = 1 << 7;

/// A DICOM tag represented as `(group, element)`.
pub type Tag = (u16, u16);

/// Errors produced by strict Part 10 ingestion.
#[derive(Clone, Debug, PartialEq)]
pub enum DicomError {
    /// The input does not have a complete Part 10 preamble and marker.
    InvalidPreamble,
    /// An element header or value extends beyond the input.
    Truncated { offset: usize },
    /// An explicit VR code is not recognized.
    InvalidVr { tag: Tag, vr: [u8; 2] },
    /// DICOM requires even encoded value lengths.
    OddLength { tag: Tag, length: u32 },
    /// Undefined-length elements are outside the supported native-data subset.
    UndefinedLength { tag: Tag },
    /// The file declares Implicit VR Little Endian.
    ImplicitVr,
    /// The file declares Explicit VR Big Endian.
    BigEndian,
    /// The transfer syntax describes compressed, deflated, or encapsulated data.
    CompressedTransferSyntax(String),
    /// The transfer syntax is neither a recognized unsupported syntax nor the supported one.
    UnsupportedTransferSyntax(String),
    /// A required image element is absent.
    MissingElement(Tag),
    /// An element value cannot be interpreted according to its VR.
    InvalidValue { tag: Tag, reason: &'static str },
    /// Only one-sample monochrome images are supported.
    UnsupportedColor {
        samples_per_pixel: u16,
        photometric_interpretation: String,
    },
    /// The integer pixel layout is outside the supported 8/16-bit subset.
    UnsupportedPixelFormat {
        bits_allocated: u16,
        bits_stored: u16,
        high_bit: u16,
        pixel_representation: u16,
    },
    /// Native Pixel Data has a length inconsistent with the image dimensions.
    PixelDataLength { expected: usize, actual: usize },
    /// VOI linear window width must be at least one.
    InvalidWindowWidth(f32),
}

impl fmt::Display for DicomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DICOM error: {self:?}")
    }
}

impl std::error::Error for DicomError {}

/// Integer samples after stored-bit extraction and signed sign extension.
#[derive(Clone, Debug, PartialEq)]
pub enum PixelSamples {
    /// Unsigned samples in their stored-bit numeric range.
    Unsigned(Vec<u16>),
    /// Signed samples sign-extended from `Bits Stored`.
    Signed(Vec<i16>),
}

impl PixelSamples {
    /// Number of decoded samples.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Unsigned(values) => values.len(),
            Self::Signed(values) => values.len(),
        }
    }

    /// Whether there are no decoded samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Metadata lifted from the supported DICOM image elements.
#[derive(Clone, Debug, PartialEq)]
pub struct Metadata {
    /// Transfer Syntax UID from file meta information.
    pub transfer_syntax_uid: String,
    /// SOP Class UID.
    pub sop_class_uid: Option<String>,
    /// SOP Instance UID.
    pub sop_instance_uid: Option<String>,
    /// Study Instance UID.
    pub study_instance_uid: Option<String>,
    /// Series Instance UID.
    pub series_instance_uid: Option<String>,
    /// Modality code.
    pub modality: Option<String>,
    /// Image rows.
    pub rows: u16,
    /// Image columns.
    pub columns: u16,
    /// Samples per pixel.
    pub samples_per_pixel: u16,
    /// Photometric interpretation.
    pub photometric_interpretation: String,
    /// Container width in bits.
    pub bits_allocated: u16,
    /// Number of meaningful stored bits.
    pub bits_stored: u16,
    /// Index of the most significant stored bit.
    pub high_bit: u16,
    /// Zero for unsigned pixels, one for signed pixels.
    pub pixel_representation: u16,
    /// Modality rescale slope, defaulting to one when absent.
    pub rescale_slope: f32,
    /// Modality rescale intercept, defaulting to zero when absent.
    pub rescale_intercept: f32,
    /// First Window Center value, when present.
    pub window_center: Option<f32>,
    /// First Window Width value, when present.
    pub window_width: Option<f32>,
    /// Image Position (Patient).
    pub image_position: Option<[f32; 3]>,
    /// Image Orientation (Patient).
    pub image_orientation: Option<[f32; 6]>,
    /// Pixel Spacing in row, column order.
    pub pixel_spacing: Option<[f32; 2]>,
    /// Instance Number.
    pub instance_number: Option<i32>,

    // ── Acquisition identity — the site/scanner fingerprint ────────────────
    //
    // WHY THESE ARE HERE. Grouped cross-validation needs a grouping key, and
    // `train_series.csv` does not carry one — it ships only StudyInstanceUID,
    // SeriesInstanceUID, Fluid_Sensitive, Fat_Suppression, Anatomical_Plane.
    // The key lives in the pixel files' own headers. A participant clustering
    // exactly these tags recovered 265 distinct scanner fingerprints and
    // measured the random-vs-grouped gap at 0.0534 macro AUC (Kaggle
    // discussion 733517) — i.e. site memorisation is worth more than our whole
    // pixel pipeline's margin over the reservoir, so it has to be measurable.
    /// Institution Name `(0008,0080)` — the site itself, when the exporter kept it.
    pub institution_name: Option<String>,
    /// Station Name `(0008,1010)` — the individual scanner console.
    pub station_name: Option<String>,
    /// Manufacturer `(0008,0070)`.
    pub manufacturer: Option<String>,
    /// Manufacturer's Model Name `(0008,1090)`.
    pub manufacturer_model: Option<String>,
    /// Software Versions `(0018,1020)` — separates scanner revisions within a site.
    pub software_versions: Option<String>,
    /// Receive Coil Name `(0018,1250)`.
    pub receive_coil: Option<String>,
    /// Imaging Frequency `(0018,0084)`, MHz — a near-unique per-magnet value.
    pub imaging_frequency: Option<f32>,
    /// Magnetic Field Strength `(0018,0087)`, tesla.
    pub field_strength: Option<f32>,
}

impl Default for Metadata {
    fn default() -> Self {
        Self {
            transfer_syntax_uid: String::new(),
            sop_class_uid: None,
            sop_instance_uid: None,
            study_instance_uid: None,
            series_instance_uid: None,
            modality: None,
            rows: 0,
            columns: 0,
            samples_per_pixel: 0,
            photometric_interpretation: String::new(),
            bits_allocated: 0,
            bits_stored: 0,
            high_bit: 0,
            pixel_representation: 0,
            rescale_slope: 1.0,
            rescale_intercept: 0.0,
            window_center: None,
            window_width: None,
            image_position: None,
            image_orientation: None,
            pixel_spacing: None,
            instance_number: None,
            institution_name: None,
            station_name: None,
            manufacturer: None,
            manufacturer_model: None,
            software_versions: None,
            receive_coil: None,
            imaging_frequency: None,
            field_strength: None,
        }
    }
}

/// A decoded single-frame monochrome DICOM image.
#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    /// Parsed image metadata.
    pub metadata: Metadata,
    /// Integer samples after bit alignment and sign extension.
    pub raw_samples: PixelSamples,
    /// Samples after `stored * RescaleSlope + RescaleIntercept`.
    pub pixels: Vec<f32>,
}

impl Dataset {
    /// Apply the DICOM LINEAR VOI function and return display-ready 8-bit pixels.
    ///
    /// The supplied center and width are in modality-rescaled units. MONOCHROME1
    /// output is inverted after windowing. A width of one is the standard binary
    /// threshold case.
    pub fn window_u8(&self, center: f32, width: f32) -> Result<Vec<u8>, DicomError> {
        if !width.is_finite() || width < 1.0 || !center.is_finite() {
            return Err(DicomError::InvalidWindowWidth(width));
        }
        let monochrome1 = self.metadata.photometric_interpretation == "MONOCHROME1";
        let low = center - 0.5 - (width - 1.0) / 2.0;
        let high = center - 0.5 + (width - 1.0) / 2.0;
        let mut out = Vec::with_capacity(self.pixels.len());
        for &sample in &self.pixels {
            let value = if sample <= low {
                0
            } else if sample > high {
                255
            } else {
                (((sample - (center - 0.5)) / (width - 1.0) + 0.5) * 255.0)
                    .clamp(0.0, 255.0)
                    .round() as u8
            };
            out.push(if monochrome1 { 255 - value } else { value });
        }
        Ok(out)
    }

    /// Apply the first Window Center/Width values carried by the dataset.
    pub fn window_u8_from_metadata(&self) -> Result<Vec<u8>, DicomError> {
        let center = self
            .metadata
            .window_center
            .ok_or(DicomError::MissingElement((0x0028, 0x1050)))?;
        let width = self
            .metadata
            .window_width
            .ok_or(DicomError::MissingElement((0x0028, 0x1051)))?;
        self.window_u8(center, width)
    }
}

#[derive(Default)]
struct Accumulator {
    metadata: Metadata,
    pixel_data: Option<Vec<u8>>,
    seen: u16,
}

struct Element<'a> {
    tag: Tag,
    value: &'a [u8],
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], offset: usize) -> Self {
        Self { bytes, offset }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn peek_tag(&self) -> Result<Tag, DicomError> {
        let bytes = self
            .bytes
            .get(self.offset..self.offset.saturating_add(4))
            .ok_or(DicomError::Truncated {
                offset: self.offset,
            })?;
        Ok((
            u16::from_le_bytes([bytes[0], bytes[1]]),
            u16::from_le_bytes([bytes[2], bytes[3]]),
        ))
    }

    fn element(&mut self) -> Result<Element<'a>, DicomError> {
        let start = self.offset;
        let header = self
            .bytes
            .get(start..start.saturating_add(8))
            .ok_or(DicomError::Truncated { offset: start })?;
        let tag = (
            u16::from_le_bytes([header[0], header[1]]),
            u16::from_le_bytes([header[2], header[3]]),
        );
        let vr = [header[4], header[5]];
        let long = match &vr {
            b"OB" | b"OD" | b"OF" | b"OL" | b"OV" | b"OW" | b"SQ" | b"UC" | b"UR" | b"UT"
            | b"UN" => true,
            b"AE" | b"AS" | b"AT" | b"CS" | b"DA" | b"DS" | b"DT" | b"FD" | b"FL" | b"IS"
            | b"LO" | b"LT" | b"PN" | b"SH" | b"SL" | b"SS" | b"ST" | b"SV" | b"TM" | b"UI"
            | b"UL" | b"US" | b"UV" => false,
            _ => return Err(DicomError::InvalidVr { tag, vr }),
        };
        let (header_len, length) = if long {
            let full = self
                .bytes
                .get(start..start.saturating_add(12))
                .ok_or(DicomError::Truncated { offset: start })?;
            if full[6] != 0 || full[7] != 0 {
                return Err(DicomError::InvalidValue {
                    tag,
                    reason: "reserved long-VR bytes are not zero",
                });
            }
            (
                12usize,
                u32::from_le_bytes([full[8], full[9], full[10], full[11]]),
            )
        } else {
            (
                8usize,
                u32::from(u16::from_le_bytes([header[6], header[7]])),
            )
        };
        if length == u32::MAX {
            return Err(DicomError::UndefinedLength { tag });
        }
        if length % 2 != 0 {
            return Err(DicomError::OddLength { tag, length });
        }
        let value_start = start
            .checked_add(header_len)
            .ok_or(DicomError::Truncated { offset: start })?;
        let end = value_start
            .checked_add(length as usize)
            .ok_or(DicomError::Truncated { offset: start })?;
        let value = self
            .bytes
            .get(value_start..end)
            .ok_or(DicomError::Truncated {
                offset: value_start,
            })?;
        self.offset = end;
        Ok(Element { tag, value })
    }
}

/// Parse and decode a DICOM Part 10 byte stream within this module's supported subset.
pub fn parse_part10(bytes: &[u8]) -> Result<Dataset, DicomError> {
    if bytes.get(128..132) != Some(b"DICM") {
        return Err(DicomError::InvalidPreamble);
    }

    let mut reader = Reader::new(bytes, 132);
    let mut acc = Accumulator::default();
    while reader.remaining() != 0 && reader.peek_tag()?.0 == 0x0002 {
        let element = reader.element()?;
        if element.tag == (0x0002, 0x0010) {
            acc.metadata.transfer_syntax_uid = text(element.value);
        }
    }
    if acc.metadata.transfer_syntax_uid.is_empty() {
        return Err(DicomError::MissingElement((0x0002, 0x0010)));
    }
    validate_transfer_syntax(&acc.metadata.transfer_syntax_uid)?;

    while reader.remaining() != 0 {
        lift(reader.element()?, &mut acc)?;
    }
    finish(acc)
}

fn validate_transfer_syntax(uid: &str) -> Result<(), DicomError> {
    match uid {
        EXPLICIT_VR_LE => Ok(()),
        IMPLICIT_VR_LE => Err(DicomError::ImplicitVr),
        EXPLICIT_VR_BE => Err(DicomError::BigEndian),
        // JPEG, JPEG-LS, JPEG 2000, MPEG, RLE, and deflated explicit VR families.
        _ if uid.starts_with("1.2.840.10008.1.2.4.")
            || uid == "1.2.840.10008.1.2.5"
            || uid == "1.2.840.10008.1.2.1.99" =>
        {
            Err(DicomError::CompressedTransferSyntax(uid.to_owned()))
        }
        _ => Err(DicomError::UnsupportedTransferSyntax(uid.to_owned())),
    }
}

fn lift(element: Element<'_>, acc: &mut Accumulator) -> Result<(), DicomError> {
    let tag = element.tag;
    let value = element.value;
    match tag {
        (0x0008, 0x0016) => acc.metadata.sop_class_uid = Some(text(value)),
        (0x0008, 0x0018) => acc.metadata.sop_instance_uid = Some(text(value)),
        (0x0008, 0x0060) => acc.metadata.modality = Some(text(value)),
        // Acquisition identity — the grouping key for site-wise CV (see `Metadata`).
        (0x0008, 0x0070) => acc.metadata.manufacturer = Some(text(value)),
        (0x0008, 0x0080) => acc.metadata.institution_name = Some(text(value)),
        (0x0008, 0x1010) => acc.metadata.station_name = Some(text(value)),
        (0x0008, 0x1090) => acc.metadata.manufacturer_model = Some(text(value)),
        (0x0018, 0x0084) => acc.metadata.imaging_frequency = parse_first_f32(tag, value).ok(),
        (0x0018, 0x0087) => acc.metadata.field_strength = parse_first_f32(tag, value).ok(),
        (0x0018, 0x1020) => acc.metadata.software_versions = Some(text(value)),
        (0x0018, 0x1250) => acc.metadata.receive_coil = Some(text(value)),
        (0x0020, 0x000d) => acc.metadata.study_instance_uid = Some(text(value)),
        (0x0020, 0x000e) => acc.metadata.series_instance_uid = Some(text(value)),
        (0x0020, 0x0013) => acc.metadata.instance_number = Some(parse_i32(tag, value)?),
        (0x0020, 0x0032) => acc.metadata.image_position = Some(parse_f32_array(tag, value)?),
        (0x0020, 0x0037) => acc.metadata.image_orientation = Some(parse_f32_array(tag, value)?),
        (0x0028, 0x0002) => {
            acc.metadata.samples_per_pixel = parse_u16(tag, value)?;
            acc.seen |= SEEN_SAMPLES;
        }
        (0x0028, 0x0004) => {
            acc.metadata.photometric_interpretation = text(value);
            acc.seen |= SEEN_PHOTOMETRIC;
        }
        (0x0028, 0x0010) => {
            acc.metadata.rows = parse_u16(tag, value)?;
            acc.seen |= SEEN_ROWS;
        }
        (0x0028, 0x0011) => {
            acc.metadata.columns = parse_u16(tag, value)?;
            acc.seen |= SEEN_COLUMNS;
        }
        (0x0028, 0x0030) => acc.metadata.pixel_spacing = Some(parse_f32_array(tag, value)?),
        (0x0028, 0x0100) => {
            acc.metadata.bits_allocated = parse_u16(tag, value)?;
            acc.seen |= SEEN_BITS_ALLOCATED;
        }
        (0x0028, 0x0101) => {
            acc.metadata.bits_stored = parse_u16(tag, value)?;
            acc.seen |= SEEN_BITS_STORED;
        }
        (0x0028, 0x0102) => {
            acc.metadata.high_bit = parse_u16(tag, value)?;
            acc.seen |= SEEN_HIGH_BIT;
        }
        (0x0028, 0x0103) => {
            acc.metadata.pixel_representation = parse_u16(tag, value)?;
            acc.seen |= SEEN_PIXEL_REPRESENTATION;
        }
        (0x0028, 0x1050) => acc.metadata.window_center = Some(parse_first_f32(tag, value)?),
        (0x0028, 0x1051) => acc.metadata.window_width = Some(parse_first_f32(tag, value)?),
        (0x0028, 0x1052) => acc.metadata.rescale_intercept = parse_first_f32(tag, value)?,
        (0x0028, 0x1053) => acc.metadata.rescale_slope = parse_first_f32(tag, value)?,
        (0x7fe0, 0x0010) => acc.pixel_data = Some(value.to_vec()),
        _ => {}
    }
    Ok(())
}

fn finish(mut acc: Accumulator) -> Result<Dataset, DicomError> {
    let m = &mut acc.metadata;
    for (flag, tag) in [
        (SEEN_SAMPLES, (0x0028, 0x0002)),
        (SEEN_PHOTOMETRIC, (0x0028, 0x0004)),
        (SEEN_ROWS, (0x0028, 0x0010)),
        (SEEN_COLUMNS, (0x0028, 0x0011)),
        (SEEN_BITS_ALLOCATED, (0x0028, 0x0100)),
        (SEEN_BITS_STORED, (0x0028, 0x0101)),
        (SEEN_HIGH_BIT, (0x0028, 0x0102)),
        (SEEN_PIXEL_REPRESENTATION, (0x0028, 0x0103)),
    ] {
        if acc.seen & flag == 0 {
            return Err(DicomError::MissingElement(tag));
        }
    }
    if m.rows == 0 || m.columns == 0 || m.samples_per_pixel == 0 {
        return Err(DicomError::InvalidValue {
            tag: (0x0028, 0x0010),
            reason: "image dimensions and sample count must be nonzero",
        });
    }
    if m.samples_per_pixel != 1
        || !matches!(
            m.photometric_interpretation.as_str(),
            "MONOCHROME1" | "MONOCHROME2"
        )
    {
        return Err(DicomError::UnsupportedColor {
            samples_per_pixel: m.samples_per_pixel,
            photometric_interpretation: m.photometric_interpretation.clone(),
        });
    }
    let valid_layout = matches!(m.bits_allocated, 8 | 16)
        && m.bits_stored > 0
        && m.bits_stored <= m.bits_allocated
        && m.high_bit < m.bits_allocated
        && m.high_bit + 1 >= m.bits_stored
        && m.pixel_representation <= 1;
    if !valid_layout {
        return Err(DicomError::UnsupportedPixelFormat {
            bits_allocated: m.bits_allocated,
            bits_stored: m.bits_stored,
            high_bit: m.high_bit,
            pixel_representation: m.pixel_representation,
        });
    }
    let count = usize::from(m.rows)
        .checked_mul(usize::from(m.columns))
        .ok_or(DicomError::InvalidValue {
            tag: (0x7fe0, 0x0010),
            reason: "pixel count overflow",
        })?;
    let bytes_per_sample = usize::from(m.bits_allocated / 8);
    let expected = count
        .checked_mul(bytes_per_sample)
        .ok_or(DicomError::InvalidValue {
            tag: (0x7fe0, 0x0010),
            reason: "pixel byte count overflow",
        })?;
    let encoded_expected = expected + expected % 2;
    let data = acc
        .pixel_data
        .ok_or(DicomError::MissingElement((0x7fe0, 0x0010)))?;
    if data.len() != encoded_expected {
        return Err(DicomError::PixelDataLength {
            expected: encoded_expected,
            actual: data.len(),
        });
    }

    let shift = u32::from(m.high_bit + 1 - m.bits_stored);
    let mask = if m.bits_stored == 16 {
        u16::MAX
    } else {
        (1u16 << m.bits_stored) - 1
    };
    let mut unsigned = Vec::with_capacity(count);
    let mut signed = Vec::with_capacity(count);
    let mut pixels = Vec::with_capacity(count);
    for index in 0..count {
        let stored = if bytes_per_sample == 1 {
            u16::from(data[index])
        } else {
            let offset = index * 2;
            u16::from_le_bytes([data[offset], data[offset + 1]])
        };
        let aligned = (stored >> shift) & mask;
        if m.pixel_representation == 0 {
            unsigned.push(aligned);
            pixels.push(f32::from(aligned) * m.rescale_slope + m.rescale_intercept);
        } else {
            let sign_bit = 1u16 << (m.bits_stored - 1);
            let extended = if aligned & sign_bit == 0 {
                i32::from(aligned)
            } else {
                i32::from(aligned) - (1i32 << m.bits_stored)
            } as i16;
            signed.push(extended);
            pixels.push(f32::from(extended) * m.rescale_slope + m.rescale_intercept);
        }
    }
    let raw_samples = if m.pixel_representation == 0 {
        PixelSamples::Unsigned(unsigned)
    } else {
        PixelSamples::Signed(signed)
    };
    Ok(Dataset {
        metadata: acc.metadata,
        raw_samples,
        pixels,
    })
}

fn text(value: &[u8]) -> String {
    String::from_utf8_lossy(value)
        .trim_end_matches(['\0', ' '])
        .to_owned()
}

fn parse_u16(tag: Tag, value: &[u8]) -> Result<u16, DicomError> {
    if value.len() != 2 {
        return Err(DicomError::InvalidValue {
            tag,
            reason: "US value is not two bytes",
        });
    }
    Ok(u16::from_le_bytes([value[0], value[1]]))
}

fn parse_first_f32(tag: Tag, value: &[u8]) -> Result<f32, DicomError> {
    let string = text(value);
    let first = string.split('\\').next().unwrap_or_default().trim();
    let parsed: f32 = first.parse().map_err(|_| DicomError::InvalidValue {
        tag,
        reason: "invalid decimal string",
    })?;
    if !parsed.is_finite() {
        return Err(DicomError::InvalidValue {
            tag,
            reason: "non-finite decimal string",
        });
    }
    Ok(parsed)
}

fn parse_i32(tag: Tag, value: &[u8]) -> Result<i32, DicomError> {
    text(value)
        .trim()
        .parse()
        .map_err(|_| DicomError::InvalidValue {
            tag,
            reason: "invalid integer string",
        })
}

fn parse_f32_array<const N: usize>(tag: Tag, value: &[u8]) -> Result<[f32; N], DicomError> {
    let string = text(value);
    let mut parts = string.split('\\');
    let mut output = [0.0; N];
    for slot in &mut output {
        let part = parts.next().ok_or(DicomError::InvalidValue {
            tag,
            reason: "too few decimal components",
        })?;
        let parsed: f32 = part.trim().parse().map_err(|_| DicomError::InvalidValue {
            tag,
            reason: "invalid decimal component",
        })?;
        if !parsed.is_finite() {
            return Err(DicomError::InvalidValue {
                tag,
                reason: "non-finite decimal component",
            });
        }
        *slot = parsed;
    }
    if parts.next().is_some() {
        return Err(DicomError::InvalidValue {
            tag,
            reason: "too many decimal components",
        });
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn short(out: &mut Vec<u8>, tag: Tag, vr: &[u8; 2], value: &[u8]) {
        assert_eq!(value.len() % 2, 0);
        out.extend_from_slice(&tag.0.to_le_bytes());
        out.extend_from_slice(&tag.1.to_le_bytes());
        out.extend_from_slice(vr);
        out.extend_from_slice(&(value.len() as u16).to_le_bytes());
        out.extend_from_slice(value);
    }

    fn long(out: &mut Vec<u8>, tag: Tag, vr: &[u8; 2], value: &[u8]) {
        assert_eq!(value.len() % 2, 0);
        out.extend_from_slice(&tag.0.to_le_bytes());
        out.extend_from_slice(&tag.1.to_le_bytes());
        out.extend_from_slice(vr);
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(value);
    }

    fn us(out: &mut Vec<u8>, tag: Tag, value: u16) {
        short(out, tag, b"US", &value.to_le_bytes());
    }

    fn text_value(out: &mut Vec<u8>, tag: Tag, vr: &[u8; 2], value: &str) {
        let mut bytes = value.as_bytes().to_vec();
        if !bytes.len().is_multiple_of(2) {
            bytes.push(if vr == b"UI" { 0 } else { b' ' });
        }
        short(out, tag, vr, &bytes);
    }

    fn fixture(
        syntax: &str,
        signed: bool,
        bits_stored: u16,
        high_bit: u16,
        photo: &str,
        pixels: &[u16],
    ) -> Vec<u8> {
        let mut out = vec![0; 128];
        out.extend_from_slice(b"DICM");
        text_value(&mut out, (0x0002, 0x0010), b"UI", syntax);
        text_value(&mut out, (0x0008, 0x0016), b"UI", "1.2.3");
        text_value(&mut out, (0x0008, 0x0018), b"UI", "1.2.3.4");
        text_value(&mut out, (0x0008, 0x0060), b"CS", "MR");
        text_value(&mut out, (0x0020, 0x000d), b"UI", "1.2.5");
        text_value(&mut out, (0x0020, 0x000e), b"UI", "1.2.6");
        text_value(&mut out, (0x0020, 0x0013), b"IS", "7");
        text_value(&mut out, (0x0020, 0x0032), b"DS", "1\\2\\3");
        text_value(&mut out, (0x0020, 0x0037), b"DS", "1\\0\\0\\0\\1\\0");
        us(&mut out, (0x0028, 0x0002), 1);
        text_value(&mut out, (0x0028, 0x0004), b"CS", photo);
        us(&mut out, (0x0028, 0x0010), 1);
        us(&mut out, (0x0028, 0x0011), pixels.len() as u16);
        text_value(&mut out, (0x0028, 0x0030), b"DS", "0.5\\0.75");
        us(
            &mut out,
            (0x0028, 0x0100),
            if bits_stored <= 8 { 8 } else { 16 },
        );
        us(&mut out, (0x0028, 0x0101), bits_stored);
        us(&mut out, (0x0028, 0x0102), high_bit);
        us(&mut out, (0x0028, 0x0103), u16::from(signed));
        let mut pixel_bytes = Vec::with_capacity(pixels.len() * 2);
        for pixel in pixels {
            pixel_bytes.extend_from_slice(&pixel.to_le_bytes());
        }
        long(&mut out, (0x7fe0, 0x0010), b"OW", &pixel_bytes);
        out
    }

    #[test]
    fn decodes_unsigned_16_bit_and_metadata() {
        let data = fixture(
            EXPLICIT_VR_LE,
            false,
            16,
            15,
            "MONOCHROME2",
            &[0, 1024, 65535],
        );
        let image = parse_part10(&data).unwrap();
        assert_eq!(
            image.raw_samples,
            PixelSamples::Unsigned(vec![0, 1024, 65535])
        );
        assert_eq!(image.pixels, vec![0.0, 1024.0, 65535.0]);
        assert_eq!(image.metadata.rows, 1);
        assert_eq!(image.metadata.columns, 3);
        assert_eq!(image.metadata.instance_number, Some(7));
        assert_eq!(image.metadata.image_position, Some([1.0, 2.0, 3.0]));
        assert_eq!(image.metadata.pixel_spacing, Some([0.5, 0.75]));
    }

    #[test]
    fn sign_extends_left_justified_signed_12_bit() {
        // Stored values -2048, -1, 0, 2047 are shifted to bits 15..4.
        let data = fixture(
            EXPLICIT_VR_LE,
            true,
            12,
            15,
            "MONOCHROME2",
            &[0x8000, 0xfff0, 0x0000, 0x7ff0],
        );
        let image = parse_part10(&data).unwrap();
        assert_eq!(
            image.raw_samples,
            PixelSamples::Signed(vec![-2048, -1, 0, 2047])
        );
    }

    #[test]
    fn applies_rescale_slope_and_intercept() {
        let mut data = fixture(EXPLICIT_VR_LE, false, 16, 15, "MONOCHROME2", &[0, 2, 10]);
        let pixel_header = data.len() - (12 + 6);
        let mut replacement = Vec::new();
        text_value(&mut replacement, (0x0028, 0x1052), b"DS", "-100");
        text_value(&mut replacement, (0x0028, 0x1053), b"DS", "2.5");
        data.splice(pixel_header..pixel_header, replacement);
        let image = parse_part10(&data).unwrap();
        assert_eq!(image.pixels, vec![-100.0, -95.0, -75.0]);
    }

    #[test]
    fn windows_linearly_and_inverts_monochrome1() {
        let mut data = fixture(EXPLICIT_VR_LE, false, 16, 15, "MONOCHROME1", &[0, 50, 100]);
        let pixel_header = data.len() - (12 + 6);
        let mut replacement = Vec::new();
        text_value(&mut replacement, (0x0028, 0x1050), b"DS", "50.5");
        text_value(&mut replacement, (0x0028, 0x1051), b"DS", "101");
        data.splice(pixel_header..pixel_header, replacement);
        let image = parse_part10(&data).unwrap();
        assert_eq!(image.window_u8_from_metadata().unwrap(), vec![255, 127, 0]);
    }

    #[test]
    fn rejects_truncated_value() {
        let mut data = fixture(EXPLICIT_VR_LE, false, 16, 15, "MONOCHROME2", &[1]);
        data.pop();
        assert!(matches!(
            parse_part10(&data),
            Err(DicomError::Truncated { .. })
        ));
    }

    #[test]
    fn rejects_malformed_vr() {
        let mut data = fixture(EXPLICIT_VR_LE, false, 16, 15, "MONOCHROME2", &[1]);
        let dataset_start = 132 + 8 + 20;
        data[dataset_start + 4..dataset_start + 6].copy_from_slice(b"ZZ");
        assert!(matches!(
            parse_part10(&data),
            Err(DicomError::InvalidVr {
                vr: [b'Z', b'Z'],
                ..
            })
        ));
    }

    #[test]
    fn rejects_unsupported_transfer_syntaxes() {
        let implicit = fixture(IMPLICIT_VR_LE, false, 16, 15, "MONOCHROME2", &[1]);
        assert_eq!(parse_part10(&implicit), Err(DicomError::ImplicitVr));

        let jpeg = fixture("1.2.840.10008.1.2.4.50", false, 16, 15, "MONOCHROME2", &[1]);
        assert!(matches!(
            parse_part10(&jpeg),
            Err(DicomError::CompressedTransferSyntax(_))
        ));
    }

    #[test]
    fn decodes_even_padded_8_bit_pixel_data() {
        let mut data = fixture(EXPLICIT_VR_LE, false, 8, 7, "MONOCHROME2", &[1, 2, 3]);
        // Replace 16-bit fixture Pixel Data with three bytes plus its required pad.
        data.truncate(data.len() - 18);
        long(&mut data, (0x7fe0, 0x0010), b"OB", &[1, 2, 3, 0]);
        let image = parse_part10(&data).unwrap();
        assert_eq!(image.raw_samples, PixelSamples::Unsigned(vec![1, 2, 3]));
    }

    #[test]
    fn rejects_undefined_length() {
        let mut data = fixture(EXPLICIT_VR_LE, false, 16, 15, "MONOCHROME2", &[1]);
        let length = data.len() - 6;
        data[length..].fill(0xff);
        assert!(matches!(
            parse_part10(&data),
            Err(DicomError::UndefinedLength {
                tag: (0x7fe0, 0x0010)
            })
        ));
    }
}
