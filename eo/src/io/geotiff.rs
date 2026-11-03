//! GeoTIFF writer: multi-band Float32, single striped chunky image, with the georeference
//! written as ModelPixelScale / ModelTiepoint and (when `epsg` is set) a GeoKeyDirectory
//! carrying ProjectedCSTypeGeoKey.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use tiff::encoder::TiffEncoder;
use tiff::tags::Tag;

use super::cog::Chip;
use super::IoError;

const GEOKEY_PROJECTED_CS: u16 = 3072;
const GEOKEY_MODEL_TYPE: u16 = 1024;
const GEOKEY_RASTER_TYPE: u16 = 1025;

fn tiff_err(e: tiff::TiffError) -> IoError {
    IoError::Tiff(e.to_string())
}

fn io_err(path: &Path, e: std::io::Error) -> IoError {
    IoError::Tiff(format!("{}: {e}", path.display()))
}

/// Write `chip` to `path` as a multi-band Float32 GeoTIFF (one strip, pixel-interleaved).
///
/// The georeference is written as ModelPixelScale and ModelTiepoint (origin = top-left corner).
/// The GeoKeyDirectory with ProjectedCSTypeGeoKey is written only when `chip.georef.epsg` is Some.
pub fn write_chip(path: &Path, chip: &Chip) -> Result<(), IoError> {
    let (nb, h, w) = (chip.bands, chip.h, chip.w);
    if nb == 0 || h == 0 || w == 0 {
        return Err(IoError::Shape("chip has a zero dimension"));
    }
    if chip.data.len() != nb * h * w {
        return Err(IoError::Shape("chip data length != bands*h*w"));
    }
    if nb > u16::MAX as usize || w > u32::MAX as usize || h > u32::MAX as usize {
        return Err(IoError::Shape("chip dimensions exceed TIFF limits"));
    }

    // CHW -> HWC (pixel-interleaved), which is the layout of a chunky TIFF strip.
    let mut hwc = vec![0f32; chip.data.len()];
    for b in 0..nb {
        for y in 0..h {
            for x in 0..w {
                hwc[(y * w + x) * nb + b] = chip.data[(b * h + y) * w + x];
            }
        }
    }

    let file = File::create(path).map_err(|e| io_err(path, e))?;
    let mut out = BufWriter::new(file);
    {
        let mut enc = TiffEncoder::new(&mut out).map_err(tiff_err)?;
        let mut dir = enc.new_directory().map_err(tiff_err)?;

        let offset = dir.write_data(&hwc[..]).map_err(tiff_err)?;
        let byte_count = (hwc.len() * 4) as u64;
        if offset + byte_count > u32::MAX as u64 {
            return Err(IoError::Shape(
                "chip exceeds classic (32-bit offset) TIFF size",
            ));
        }

        let bits = vec![32u16; nb];
        let sample_format = vec![3u16; nb]; // IEEEFP
        dir.write_tag(Tag::ImageWidth, w as u32).map_err(tiff_err)?;
        dir.write_tag(Tag::ImageLength, h as u32)
            .map_err(tiff_err)?;
        dir.write_tag(Tag::BitsPerSample, &bits[..])
            .map_err(tiff_err)?;
        dir.write_tag(Tag::Compression, 1u16).map_err(tiff_err)?; // none
                                                                  // tiff 0.9 only decodes multi-sample images as RGB/RGBA (3 or 4 samples); a multi-sample
                                                                  // BlackIsZero file is rejected by its colour-type check. So 3 and 4 bands are tagged RGB
                                                                  // (plain sample storage, readable by GDAL and by this crate); 1 band is BlackIsZero.
        let photometric: u16 = if nb == 3 || nb == 4 { 2 } else { 1 };
        dir.write_tag(Tag::PhotometricInterpretation, photometric)
            .map_err(tiff_err)?;
        dir.write_tag(Tag::StripOffsets, offset as u32)
            .map_err(tiff_err)?;
        dir.write_tag(Tag::SamplesPerPixel, nb as u16)
            .map_err(tiff_err)?;
        dir.write_tag(Tag::RowsPerStrip, h as u32)
            .map_err(tiff_err)?;
        dir.write_tag(Tag::StripByteCounts, byte_count as u32)
            .map_err(tiff_err)?;
        dir.write_tag(Tag::PlanarConfiguration, 1u16)
            .map_err(tiff_err)?; // chunky
        dir.write_tag(Tag::SampleFormat, &sample_format[..])
            .map_err(tiff_err)?;

        let g = &chip.georef;
        let pixel_scale = [g.pixel_x, g.pixel_y, 0.0f64];
        let tiepoint = [0.0f64, 0.0, 0.0, g.origin_x, g.origin_y, 0.0];
        dir.write_tag(Tag::ModelPixelScaleTag, &pixel_scale[..])
            .map_err(tiff_err)?;
        dir.write_tag(Tag::ModelTiepointTag, &tiepoint[..])
            .map_err(tiff_err)?;

        if let Some(epsg) = g.epsg {
            if epsg > u16::MAX as u32 {
                return Err(IoError::Shape("EPSG code does not fit a GeoKey SHORT"));
            }
            // Header: version 1, key revision 1.0, 3 keys. Each key: id, location(0=inline), count, value.
            let keys: [u16; 16] = [
                1,
                1,
                0,
                3, //
                GEOKEY_MODEL_TYPE,
                0,
                1,
                1, // ModelTypeProjected
                GEOKEY_RASTER_TYPE,
                0,
                1,
                1, // RasterPixelIsArea
                GEOKEY_PROJECTED_CS,
                0,
                1,
                epsg as u16,
            ];
            dir.write_tag(Tag::GeoKeyDirectoryTag, &keys[..])
                .map_err(tiff_err)?;
        }

        dir.finish().map_err(tiff_err)?;
    }
    out.flush().map_err(|e| io_err(path, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::cog::Georef;
    use tiff::decoder::{Decoder, DecodingResult};

    #[test]
    fn geotiff_round_trip() {
        let (nb, h, w) = (3usize, 5usize, 7usize);
        let data: Vec<f32> = (0..nb * h * w).map(|i| i as f32 * 0.5 - 3.0).collect();
        let chip = Chip {
            bands: nb,
            h,
            w,
            data: data.clone(),
            georef: Georef {
                epsg: Some(32755),
                origin_x: 500_000.0,
                origin_y: 5_300_000.0,
                pixel_x: 10.0,
                pixel_y: 10.0,
            },
        };

        let dir = std::env::temp_dir().join(format!("eofold-geotiff-rt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("chip.tif");
        write_chip(&path, &chip).unwrap();

        let file = File::open(&path).unwrap();
        let mut dec = Decoder::new(file).unwrap();
        assert_eq!(dec.dimensions().unwrap(), (w as u32, h as u32));
        assert_eq!(
            dec.find_tag_unsigned::<u16>(Tag::SamplesPerPixel).unwrap(),
            Some(nb as u16)
        );
        let scale = dec.get_tag_f64_vec(Tag::ModelPixelScaleTag).unwrap();
        assert_eq!(&scale[..2], &[10.0, 10.0]);
        let tie = dec.get_tag_f64_vec(Tag::ModelTiepointTag).unwrap();
        assert_eq!(&tie[3..5], &[500_000.0, 5_300_000.0]);
        let keys = dec.get_tag_u16_vec(Tag::GeoKeyDirectoryTag).unwrap();
        assert_eq!(keys[3] as usize, 3);
        assert_eq!(&keys[keys.len() - 4..], &[GEOKEY_PROJECTED_CS, 0, 1, 32755]);

        let back = match dec.read_image().unwrap() {
            DecodingResult::F32(v) => v,
            other => panic!("expected F32, got {other:?}"),
        };
        // read_image returns pixel-interleaved HWC; compare against the CHW source.
        assert_eq!(back.len(), data.len());
        for b in 0..nb {
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(back[(y * w + x) * nb + b], data[(b * h + y) * w + x]);
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
