//! Pinhole-camera metadata and dense-depth unprojection.

use super::observation::{DenseDepth, Point3};

/// Unit represented by scaled depth values and unprojected point coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DepthUnit {
    /// Metres.
    Metres,
    /// Millimetres.
    Millimetres,
    /// Model-relative values without a physical calibration.
    ModelUnits,
}

/// Pinhole camera intrinsics, without a distortion model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraIntrinsics {
    /// Horizontal focal length in pixels.
    pub fx: f32,
    /// Vertical focal length in pixels.
    pub fy: f32,
    /// Principal-point x coordinate in pixels.
    pub cx: f32,
    /// Principal-point y coordinate in pixels.
    pub cy: f32,
}

/// A dense depth map with an explicit unit after applying `depth.scale`.
#[derive(Clone, Copy, Debug)]
pub struct ScaledDepth<'a> {
    /// Stored depth values; `scale` converts each value to `unit`.
    pub depth: &'a DenseDepth,
    /// Unit of scaled depths and resulting point coordinates.
    pub unit: DepthUnit,
}

/// An unprojected point cloud and its coordinate unit.
#[derive(Clone, Debug, PartialEq)]
pub struct PointCloud {
    /// Valid points in row-major source-pixel order.
    pub points: Vec<Point3>,
    /// Unit of every point coordinate.
    pub unit: DepthUnit,
}

/// Why a dense depth map cannot be unprojected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnprojectionError {
    /// Focal lengths and principal point must be finite, with positive focal lengths.
    InvalidIntrinsics,
    /// Depth dimensions, stride, or scale are invalid.
    InvalidDepthLayout,
    /// Depth storage does not cover the declared layout.
    DepthDataTooShort,
    /// Confidence dimensions or stride do not align with depth.
    InvalidConfidenceLayout,
    /// Confidence storage does not cover the declared layout.
    ConfidenceDataTooShort,
    /// The confidence threshold must be finite.
    InvalidConfidenceThreshold,
}

/// Unprojects valid dense depths through a pinhole camera model.
///
/// Stored depth is multiplied by [`DenseDepth::scale`]. Non-finite or
/// non-positive scaled depths are omitted. When confidence is supplied,
/// non-finite values and values below `minimum_confidence` are omitted; the
/// scaled confidence is copied to [`Point3::score`]. Complexity is `O(w * h)`
/// time and `O(w * h)` worst-case output space.
pub fn unproject_depth(
    source: ScaledDepth<'_>,
    intrinsics: CameraIntrinsics,
    confidence: Option<&DenseDepth>,
    minimum_confidence: f32,
) -> Result<PointCloud, UnprojectionError> {
    validate_intrinsics(intrinsics)?;
    validate_depth(source.depth)?;
    if !minimum_confidence.is_finite() {
        return Err(UnprojectionError::InvalidConfidenceThreshold);
    }
    if let Some(confidence) = confidence {
        validate_confidence(source.depth, confidence)?;
    }

    let capacity = usize::try_from(source.depth.width)
        .ok()
        .and_then(|width| {
            usize::try_from(source.depth.height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .ok_or(UnprojectionError::InvalidDepthLayout)?;
    let mut points = Vec::with_capacity(capacity);

    for y in 0..source.depth.height {
        for x in 0..source.depth.width {
            let depth_index = y as usize * source.depth.stride as usize + x as usize;
            let z = source.depth.values[depth_index] * source.depth.scale;
            if !z.is_finite() || z <= 0.0 {
                continue;
            }

            let score = if let Some(confidence) = confidence {
                let confidence_index = y as usize * confidence.stride as usize + x as usize;
                let value = confidence.values[confidence_index] * confidence.scale;
                if !value.is_finite() || value < minimum_confidence {
                    continue;
                }
                Some(value)
            } else {
                None
            };

            points.push(Point3 {
                x: (x as f32 - intrinsics.cx) * z / intrinsics.fx,
                y: (y as f32 - intrinsics.cy) * z / intrinsics.fy,
                z,
                score,
                color: None,
            });
        }
    }

    Ok(PointCloud {
        points,
        unit: source.unit,
    })
}

fn validate_intrinsics(intrinsics: CameraIntrinsics) -> Result<(), UnprojectionError> {
    if intrinsics.fx.is_finite()
        && intrinsics.fy.is_finite()
        && intrinsics.cx.is_finite()
        && intrinsics.cy.is_finite()
        && intrinsics.fx > 0.0
        && intrinsics.fy > 0.0
    {
        Ok(())
    } else {
        Err(UnprojectionError::InvalidIntrinsics)
    }
}

fn validate_depth(depth: &DenseDepth) -> Result<(), UnprojectionError> {
    if depth.width == 0
        || depth.height == 0
        || depth.stride < depth.width
        || !depth.scale.is_finite()
        || depth.scale <= 0.0
    {
        return Err(UnprojectionError::InvalidDepthLayout);
    }
    let required = (depth.height as usize - 1)
        .checked_mul(depth.stride as usize)
        .and_then(|offset| offset.checked_add(depth.width as usize))
        .ok_or(UnprojectionError::InvalidDepthLayout)?;
    if depth.values.len() < required {
        return Err(UnprojectionError::DepthDataTooShort);
    }
    Ok(())
}

fn validate_confidence(
    depth: &DenseDepth,
    confidence: &DenseDepth,
) -> Result<(), UnprojectionError> {
    if confidence.width != depth.width
        || confidence.height != depth.height
        || confidence.stride < confidence.width
        || !confidence.scale.is_finite()
        || confidence.scale <= 0.0
    {
        return Err(UnprojectionError::InvalidConfidenceLayout);
    }
    let required = (confidence.height as usize - 1)
        .checked_mul(confidence.stride as usize)
        .and_then(|offset| offset.checked_add(confidence.width as usize))
        .ok_or(UnprojectionError::InvalidConfidenceLayout)?;
    if confidence.values.len() < required {
        return Err(UnprojectionError::ConfidenceDataTooShort);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::observation::DenseDepth;
    use super::{unproject_depth, CameraIntrinsics, DepthUnit, ScaledDepth};

    fn intrinsics() -> CameraIntrinsics {
        CameraIntrinsics {
            fx: 2.0,
            fy: 4.0,
            cx: 1.0,
            cy: 1.0,
        }
    }

    #[test]
    fn pinhole_points_match_hand_calculation() {
        let depth = DenseDepth {
            width: 2,
            height: 2,
            stride: 2,
            scale: 2.0,
            values: vec![1.0, 1.0, 2.0, 2.0],
        };
        let cloud = unproject_depth(
            ScaledDepth {
                depth: &depth,
                unit: DepthUnit::Metres,
            },
            intrinsics(),
            None,
            0.0,
        )
        .unwrap();

        assert_eq!(cloud.unit, DepthUnit::Metres);
        assert_eq!(cloud.points[0].x, -1.0);
        assert_eq!(cloud.points[0].y, -0.5);
        assert_eq!(cloud.points[0].z, 2.0);
        assert_eq!(cloud.points[3].x, 0.0);
        assert_eq!(cloud.points[3].y, 0.0);
        assert_eq!(cloud.points[3].z, 4.0);
    }

    #[test]
    fn invalid_depth_and_low_confidence_are_omitted() {
        let depth = DenseDepth {
            width: 2,
            height: 1,
            stride: 2,
            scale: 1.0,
            values: vec![f32::NAN, 2.0],
        };
        let confidence = DenseDepth {
            width: 2,
            height: 1,
            stride: 2,
            scale: 0.1,
            values: vec![10.0, 8.0],
        };
        let cloud = unproject_depth(
            ScaledDepth {
                depth: &depth,
                unit: DepthUnit::Millimetres,
            },
            intrinsics(),
            Some(&confidence),
            0.75,
        )
        .unwrap();

        assert_eq!(cloud.points.len(), 1);
        assert_eq!(cloud.points[0].x, 0.0);
        assert_eq!(cloud.points[0].y, -0.5);
        assert_eq!(cloud.points[0].z, 2.0);
        assert_eq!(cloud.points[0].score, Some(0.8));
    }
}
