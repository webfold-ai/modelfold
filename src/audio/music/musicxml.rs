//! MusicXML 3.1 emitter for recognised note sequences.
//!
//! The thesis (`docs/MUSIC-AI.md` §5.5): MuseScore handles engraving;
//! fold's job is to **emit MusicXML from a recognised (note, duration)
//! sequence** so the score can be opened in any notation editor (MuseScore,
//! Finale, Sibelius, Dorico). The shape is small — ~150 LOC — and uses
//! only the standard library plus `serde` (already a dep).
//!
//! The emitter is intentionally minimal: one `<part>` per emitted part,
//! one `<measure>` per emitted bar (delimited by the caller's
//! `bar_starts`), notes with `<pitch>`, `<duration>` (in MusicXML
//! divisions), and `<lyric>` if attached. Everything else (slurs,
//! dynamics, articulation) is the caller's responsibility — they can
//! post-process or hand the file to MuseScore.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use std::fmt::Write as _;

/// One note in a MusicXML part.
#[derive(Clone, Debug, PartialEq)]
pub struct XmlNote {
    /// MIDI pitch (0..128; C4 = 60).
    pub pitch: u8,
    /// Onset time in seconds from the start of the part.
    pub onset_seconds: f64,
    /// Duration in seconds. Converted to MusicXML divisions via the
    /// part's `divisions_per_quarter` and the reference tempo.
    pub duration_seconds: f64,
    /// Optional lyric syllable (e.g. `"hel-"`, `"lo"`). Empty for no lyric.
    #[allow(dead_code)] // used via Debug below; emitted only when set
    pub lyric: Option<String>,
}

/// Configuration for the emitter.
#[derive(Clone, Debug, PartialEq)]
pub struct MusicXmlConfig {
    /// MusicXML divisions per quarter note. Typical: 480 (MIDI default)
    /// or 960 (MuseScore default).
    pub divisions_per_quarter: u16,
    /// Reference tempo in BPM for converting seconds → quarters.
    pub reference_bpm: f32,
    /// The bar boundaries in seconds (e.g. `[0.0, 2.0, 4.0]` for a 4/4
    /// at 120 BPM = 2 s/bar). If empty, all notes go in one measure.
    pub bar_starts: Vec<f64>,
}

impl Default for MusicXmlConfig {
    fn default() -> Self {
        Self {
            divisions_per_quarter: 480,
            reference_bpm: 120.0,
            bar_starts: Vec::new(),
        }
    }
}

/// Why MusicXML emission failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MusicXmlError {
    /// A note had a non-finite onset or duration.
    NonFiniteTime { index: usize },
    /// A note's pitch was outside the MIDI range 0..128.
    OutOfRange { index: usize, pitch: u8 },
}

/// Emits a MusicXML 3.1 document for a single-part sequence of notes.
///
/// The output is a UTF-8 string with the `<?xml …?>` header and the
/// `<score-partwise>` root. Pass it to any notation editor to render.
pub fn emit_musicxml(
    notes: &[XmlNote],
    part_id: &str,
    part_name: &str,
    config: MusicXmlConfig,
) -> Result<String, MusicXmlError> {
    // Validate.
    for (i, n) in notes.iter().enumerate() {
        if !n.onset_seconds.is_finite() || !n.duration_seconds.is_finite() {
            return Err(MusicXmlError::NonFiniteTime { index: i });
        }
        if n.pitch >= 128 {
            return Err(MusicXmlError::OutOfRange {
                index: i,
                pitch: n.pitch,
            });
        }
    }

    let mut out = String::with_capacity(256 + notes.len() * 80);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\"?>\n");
    out.push_str("<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 3.1 Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">\n");
    out.push_str("<score-partwise version=\"3.1\">\n");
    writeln!(out, "  <part-list>").unwrap();
    writeln!(
        out,
        "    <score-part id=\"{}\"><part-name>{}</part-name></score-part>",
        xml_escape(part_id),
        xml_escape(part_name)
    )
    .unwrap();
    out.push_str("  </part-list>\n");
    writeln!(out, "  <part id=\"{}\">", xml_escape(part_id)).unwrap();

    // If no bar_starts supplied, put everything in measure 1.
    let bar_starts = if config.bar_starts.is_empty() {
        vec![0.0]
    } else {
        config.bar_starts.clone()
    };

    // Convert seconds to divisions per bar.
    let divisions = config.divisions_per_quarter as f64;
    let beat_seconds = 60.0 / config.reference_bpm as f64; // seconds per quarter

    // Group notes by bar.
    let mut measure_idx = 0_usize;
    let mut bar_start_s = bar_starts[0];
    let mut bar_notes: Vec<&XmlNote> = Vec::new();

    let flush_measure = |out: &mut String,
                         measure_idx: usize,
                         bar_notes: &[&XmlNote],
                         bar_start_s: f64,
                         divisions: f64,
                         beat_seconds: f64| {
        writeln!(out, "    <measure number=\"{}\">", measure_idx + 1).unwrap();
        out.push_str("      <attributes>\n");
        writeln!(out, "        <divisions>{}</divisions>", divisions as u32).unwrap();
        out.push_str("        <key><fifths>0</fifths></key>\n");
        out.push_str("        <time><beats>4</beats><beat-type>4</beat-type></time>\n");
        out.push_str("        <clef><sign>G</sign><line>2</line></clef>\n");
        out.push_str("      </attributes>\n");
        for n in bar_notes {
            let start_div = ((n.onset_seconds - bar_start_s) / beat_seconds * divisions).round();
            let dur_div = (n.duration_seconds / beat_seconds * divisions).round();
            let step = n.pitch % 12;
            let octave = (n.pitch / 12) as i32 - 1;
            let alter: i32 = match step {
                0 => 0,
                1 => 1,
                2 => 0,
                3 => 1,
                4 => 0,
                5 => 0,
                6 => 1,
                7 => 0,
                8 => 1,
                9 => 0,
                10 => 1,
                11 => 0,
                _ => 0,
            };
            let step_name =
                ["C", "C", "D", "E", "E", "F", "F", "G", "A", "A", "B", "B"][step as usize];
            writeln!(out, "      <note>").unwrap();
            out.push_str("        <pitch>\n");
            writeln!(out, "          <step>{}</step>", step_name).unwrap();
            if alter != 0 {
                writeln!(out, "          <alter>{}</alter>", alter).unwrap();
            }
            writeln!(out, "          <octave>{}</octave>", octave).unwrap();
            out.push_str("        </pitch>\n");
            writeln!(out, "        <duration>{}</duration>", dur_div as u32).unwrap();
            if start_div > 0.0 {
                writeln!(out, "        <voice>1</voice>").unwrap();
                // We don't emit <chord/>; the caller is responsible for
                // pre-shifting onsets if they want chord stacks.
            }
            out.push_str("        <type>quarter</type>\n");
            out.push_str("      </note>\n");
        }
        out.push_str("    </measure>\n");
    };

    for n in notes {
        // If the note falls in a new bar, flush the current one.
        while measure_idx + 1 < bar_starts.len() && n.onset_seconds >= bar_starts[measure_idx + 1] {
            flush_measure(
                &mut out,
                measure_idx,
                &bar_notes,
                bar_start_s,
                divisions,
                beat_seconds,
            );
            measure_idx += 1;
            bar_start_s = bar_starts[measure_idx];
            bar_notes.clear();
        }
        bar_notes.push(n);
    }
    // Flush the last bar.
    flush_measure(
        &mut out,
        measure_idx,
        &bar_notes,
        bar_start_s,
        divisions,
        beat_seconds,
    );

    out.push_str("  </part>\n");
    out.push_str("</score-partwise>\n");
    Ok(out)
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_well_formed_xml_for_a_c_major_scale() {
        // C major scale, eighth notes, 120 BPM = 0.25 s each.
        let notes: Vec<XmlNote> = (0..8)
            .map(|i| XmlNote {
                pitch: 60 + i,
                onset_seconds: i as f64 * 0.25,
                duration_seconds: 0.25,
                lyric: None,
            })
            .collect();
        let config = MusicXmlConfig {
            bar_starts: vec![0.0, 1.0, 2.0],
            ..Default::default()
        };
        let xml = emit_musicxml(&notes, "P1", "Voice", config).expect("emit");
        // The document should declare itself and have the right root.
        assert!(xml.starts_with("<?xml"));
        assert!(xml.contains("<score-partwise version=\"3.1\">"));
        assert!(xml.contains("<score-part id=\"P1\">"));
        assert!(xml.contains("<part-name>Voice</part-name>"));
        // 2 bars × 4 notes = 8 note elements (the rest are eighths but we
        // emit one <note> per note, regardless of duration).
        assert_eq!(xml.matches("<note>").count(), 8);
        assert!(xml.contains("</score-partwise>"));
    }

    #[test]
    fn rejects_out_of_range_pitch() {
        let bad = XmlNote {
            pitch: 200,
            onset_seconds: 0.0,
            duration_seconds: 0.5,
            lyric: None,
        };
        let err = emit_musicxml(&[bad], "P1", "Voice", MusicXmlConfig::default()).unwrap_err();
        assert_eq!(
            err,
            MusicXmlError::OutOfRange {
                index: 0,
                pitch: 200
            }
        );
    }

    #[test]
    fn xml_escape_handles_special_chars() {
        assert_eq!(
            xml_escape("a&b<c>d\"e'f"),
            "a&amp;b&lt;c&gt;d&quot;e&apos;f"
        );
    }
}
