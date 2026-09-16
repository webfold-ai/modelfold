//! Wire serialization for [`Geometry`] and its payload types — the one label-JSON
//! representation every surface (OpsFold HTTP, CLI, annotation providers) speaks.
//!
//! The format is the tagged object `{"kind": <kind>, ...}` and is stable: the
//! `rect` shape matches the original OpsFold catalog wire so stored lake labels
//! keep parsing. Every variant round-trips; floats use `to_string()`'s shortest
//! representation and parse back exactly. The wire rides
//! `hashtrinity::codec::syntax` (`parse_surface`/`render_surface`) — never a
//! foreign serializer.
//!
//! The codec is total: all eight `Geometry` variants serialize. Rectangle-only
//! consumers filter on [`Geometry::as_rect`].

use crate::vision::geometry::Rect;
use crate::vision::observation::{
    DenseDepth, Geometry, Keypoint, Mask, MaskData, MaskRun, OrientedRect, Point2, Point3,
};

use hashtrinity::codec::syntax::{
    field, field_str, parse_surface, render_surface, term_num, Atom, Surface, SyntaxTerm,
};

fn num_term(value: impl ToString) -> SyntaxTerm {
    SyntaxTerm::B(Atom::Num(value.to_string()))
}

fn str_term(value: &str) -> SyntaxTerm {
    SyntaxTerm::B(Atom::Str(value.to_string()))
}

fn f64_term(value: f64) -> SyntaxTerm {
    SyntaxTerm::B(Atom::Num(value.to_string()))
}

fn bool_term(value: bool) -> SyntaxTerm {
    SyntaxTerm::B(Atom::Bool(value))
}

fn term_to_i64(term: &SyntaxTerm) -> Option<i64> {
    term_num(term).ok().and_then(|s| s.parse().ok())
}

fn term_to_f32(term: &SyntaxTerm) -> Option<f32> {
    match term {
        SyntaxTerm::B(Atom::Num(s)) | SyntaxTerm::B(Atom::Str(s)) => s.parse().ok(),
        _ => None,
    }
}

fn term_to_u32(term: &SyntaxTerm) -> Option<u32> {
    term_num(term).ok().and_then(|s| s.parse().ok())
}

fn key(kind: &str) -> (String, SyntaxTerm) {
    ("kind".to_string(), str_term(kind))
}

// ── payload codecs ──────────────────────────────────────────────────────────────────────────

impl Point2 {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            ("x".to_string(), f64_term(f64::from(self.x))),
            ("y".to_string(), f64_term(f64::from(self.y))),
        ])
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("point is not an object".to_string());
        };
        Ok(Point2 {
            x: term_to_f32(field(fields, "x").ok_or("point x missing")?)
                .ok_or("point x invalid")?,
            y: term_to_f32(field(fields, "y").ok_or("point y missing")?)
                .ok_or("point y invalid")?,
        })
    }
}

fn points_term(points: &[Point2]) -> SyntaxTerm {
    SyntaxTerm::Fourth(points.iter().map(Point2::to_term).collect())
}

fn points_from_term(term: &SyntaxTerm) -> Result<Vec<Point2>, String> {
    let SyntaxTerm::Fourth(items) = term else {
        return Err("points must be a list".to_string());
    };
    items.iter().map(Point2::from_term).collect()
}

impl OrientedRect {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            key("oriented_rect"),
            ("cx".to_string(), f64_term(f64::from(self.center_x))),
            ("cy".to_string(), f64_term(f64::from(self.center_y))),
            ("w".to_string(), f64_term(f64::from(self.width))),
            ("h".to_string(), f64_term(f64::from(self.height))),
            ("angle".to_string(), f64_term(f64::from(self.angle_radians))),
        ])
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("oriented rect is not an object".to_string());
        };
        Ok(OrientedRect {
            center_x: term_to_f32(field(fields, "cx").ok_or("oriented_rect cx missing")?)
                .ok_or("oriented_rect cx invalid")?,
            center_y: term_to_f32(field(fields, "cy").ok_or("oriented_rect cy missing")?)
                .ok_or("oriented_rect cy invalid")?,
            width: term_to_f32(field(fields, "w").ok_or("oriented_rect w missing")?)
                .ok_or("oriented_rect w invalid")?,
            height: term_to_f32(field(fields, "h").ok_or("oriented_rect h missing")?)
                .ok_or("oriented_rect h invalid")?,
            angle_radians: term_to_f32(
                field(fields, "angle").ok_or("oriented_rect angle missing")?,
            )
            .ok_or("oriented_rect angle invalid")?,
        })
    }
}

impl MaskRun {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            ("start".to_string(), num_term(self.start)),
            ("len".to_string(), num_term(self.len)),
        ])
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("mask run is not an object".to_string());
        };
        Ok(MaskRun {
            start: term_to_u32(field(fields, "start").ok_or("run start missing")?)
                .ok_or("run start invalid")?,
            len: term_to_u32(field(fields, "len").ok_or("run len missing")?)
                .ok_or("run len invalid")?,
        })
    }
}

impl MaskData {
    fn to_term(&self) -> SyntaxTerm {
        match self {
            MaskData::Compact(runs) => SyntaxTerm::Bu(vec![(
                "runs".to_string(),
                SyntaxTerm::Fourth(runs.iter().map(MaskRun::to_term).collect()),
            )]),
            MaskData::Dense { stride, values } => SyntaxTerm::Bu(vec![(
                "dense".to_string(),
                SyntaxTerm::Bu(vec![
                    ("stride".to_string(), num_term(*stride)),
                    (
                        "values".to_string(),
                        SyntaxTerm::Fourth(values.iter().map(|v| num_term(*v)).collect()),
                    ),
                ]),
            )]),
        }
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("mask data is not an object".to_string());
        };
        if let Some(runs) = field(fields, "runs") {
            let SyntaxTerm::Fourth(items) = runs else {
                return Err("mask runs must be a list".to_string());
            };
            return Ok(MaskData::Compact(
                items
                    .iter()
                    .map(MaskRun::from_term)
                    .collect::<Result<_, _>>()?,
            ));
        }
        if let Some(dense) = field(fields, "dense") {
            let SyntaxTerm::Bu(dense_fields) = dense else {
                return Err("mask dense must be an object".to_string());
            };
            let stride = term_to_u32(field(dense_fields, "stride").ok_or("dense stride missing")?)
                .ok_or("dense stride invalid")?;
            let values = match field(dense_fields, "values") {
                Some(SyntaxTerm::Fourth(items)) => items
                    .iter()
                    .filter_map(|t| term_to_u32(t))
                    .map(|v| v as u8)
                    .collect(),
                _ => Vec::new(),
            };
            return Ok(MaskData::Dense { stride, values });
        }
        Err("mask data must be {runs:...} or {dense:...}".to_string())
    }
}

impl Mask {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            key("mask"),
            ("x".to_string(), num_term(self.x)),
            ("y".to_string(), num_term(self.y)),
            ("w".to_string(), num_term(self.width)),
            ("h".to_string(), num_term(self.height)),
            ("data".to_string(), self.data.to_term()),
        ])
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("mask is not an object".to_string());
        };
        Ok(Mask {
            x: term_to_i64(field(fields, "x").ok_or("mask x missing")?).ok_or("mask x invalid")?,
            y: term_to_i64(field(fields, "y").ok_or("mask y missing")?).ok_or("mask y invalid")?,
            width: term_to_u32(field(fields, "w").ok_or("mask w missing")?)
                .ok_or("mask w invalid")?,
            height: term_to_u32(field(fields, "h").ok_or("mask h missing")?)
                .ok_or("mask h invalid")?,
            data: MaskData::from_term(field(fields, "data").ok_or("mask data missing")?)?,
        })
    }
}

impl Keypoint {
    fn to_term(&self) -> SyntaxTerm {
        let mut fields = vec![
            ("x".to_string(), f64_term(f64::from(self.x))),
            ("y".to_string(), f64_term(f64::from(self.y))),
        ];
        if let Some(label) = &self.label {
            fields.push(("label".to_string(), str_term(label)));
        }
        if let Some(score) = self.score {
            fields.push(("score".to_string(), f64_term(f64::from(score))));
        }
        if let Some(visible) = self.visible {
            fields.push(("visible".to_string(), bool_term(visible)));
        }
        SyntaxTerm::Bu(fields)
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("keypoint is not an object".to_string());
        };
        Ok(Keypoint {
            label: match field(fields, "label") {
                Some(SyntaxTerm::B(Atom::Str(s))) => Some(s.clone()),
                _ => None,
            },
            x: term_to_f32(field(fields, "x").ok_or("keypoint x missing")?)
                .ok_or("keypoint x invalid")?,
            y: term_to_f32(field(fields, "y").ok_or("keypoint y missing")?)
                .ok_or("keypoint y invalid")?,
            score: field(fields, "score").and_then(term_to_f32),
            visible: field(fields, "visible").and_then(|t| match t {
                SyntaxTerm::B(Atom::Bool(b)) => Some(*b),
                _ => None,
            }),
        })
    }
}

fn keypoints_term(points: &[Keypoint]) -> SyntaxTerm {
    SyntaxTerm::Fourth(points.iter().map(Keypoint::to_term).collect())
}

fn keypoints_from_term(term: &SyntaxTerm) -> Result<Vec<Keypoint>, String> {
    let SyntaxTerm::Fourth(items) = term else {
        return Err("keypoints must be a list".to_string());
    };
    items.iter().map(Keypoint::from_term).collect()
}

impl DenseDepth {
    fn to_term(&self) -> SyntaxTerm {
        SyntaxTerm::Bu(vec![
            key("depth"),
            ("w".to_string(), num_term(self.width)),
            ("h".to_string(), num_term(self.height)),
            ("stride".to_string(), num_term(self.stride)),
            ("scale".to_string(), f64_term(f64::from(self.scale))),
            (
                "values".to_string(),
                SyntaxTerm::Fourth(
                    self.values
                        .iter()
                        .map(|v| f64_term(f64::from(*v)))
                        .collect(),
                ),
            ),
        ])
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("depth is not an object".to_string());
        };
        Ok(DenseDepth {
            width: term_to_u32(field(fields, "w").ok_or("depth w missing")?)
                .ok_or("depth w invalid")?,
            height: term_to_u32(field(fields, "h").ok_or("depth h missing")?)
                .ok_or("depth h invalid")?,
            stride: term_to_u32(field(fields, "stride").ok_or("depth stride missing")?)
                .ok_or("depth stride invalid")?,
            scale: term_to_f32(field(fields, "scale").ok_or("depth scale missing")?)
                .ok_or("depth scale invalid")?,
            values: match field(fields, "values") {
                Some(SyntaxTerm::Fourth(items)) => items.iter().filter_map(term_to_f32).collect(),
                _ => Vec::new(),
            },
        })
    }
}

impl Point3 {
    fn to_term(&self) -> SyntaxTerm {
        let mut fields = vec![
            ("x".to_string(), f64_term(f64::from(self.x))),
            ("y".to_string(), f64_term(f64::from(self.y))),
            ("z".to_string(), f64_term(f64::from(self.z))),
        ];
        if let Some(score) = self.score {
            fields.push(("score".to_string(), f64_term(f64::from(score))));
        }
        if let Some(color) = self.color {
            fields.push((
                "color".to_string(),
                SyntaxTerm::Fourth(vec![
                    num_term(color[0]),
                    num_term(color[1]),
                    num_term(color[2]),
                ]),
            ));
        }
        SyntaxTerm::Bu(fields)
    }

    fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("point3 is not an object".to_string());
        };
        let color = match field(fields, "color") {
            Some(SyntaxTerm::Fourth(items)) => {
                let mut channels = items.iter().filter_map(term_to_i64);
                Some([
                    channels
                        .next()
                        .and_then(|v| u8::try_from(v).ok())
                        .unwrap_or(0),
                    channels
                        .next()
                        .and_then(|v| u8::try_from(v).ok())
                        .unwrap_or(0),
                    channels
                        .next()
                        .and_then(|v| u8::try_from(v).ok())
                        .unwrap_or(0),
                ])
            }
            _ => None,
        };
        Ok(Point3 {
            x: term_to_f32(field(fields, "x").ok_or("point3 x missing")?)
                .ok_or("point3 x invalid")?,
            y: term_to_f32(field(fields, "y").ok_or("point3 y missing")?)
                .ok_or("point3 y invalid")?,
            z: term_to_f32(field(fields, "z").ok_or("point3 z missing")?)
                .ok_or("point3 z invalid")?,
            score: field(fields, "score").and_then(term_to_f32),
            color,
        })
    }
}

// ── the geometry codec ───────────────────────────────────────────────────────────────────────

impl Geometry {
    /// Render this geometry to the stable tagged-object wire shape.
    pub fn to_term(&self) -> SyntaxTerm {
        match self {
            Geometry::Rect(rect) => SyntaxTerm::Bu(vec![
                key("rect"),
                ("x0".to_string(), num_term(rect.x0)),
                ("y0".to_string(), num_term(rect.y0)),
                ("x1".to_string(), num_term(rect.x1)),
                ("y1".to_string(), num_term(rect.y1)),
            ]),
            Geometry::OrientedRect(r) => r.to_term(),
            Geometry::Mask(mask) => mask.to_term(),
            Geometry::Polygon(points) => SyntaxTerm::Bu(vec![
                key("polygon"),
                ("points".to_string(), points_term(points)),
            ]),
            Geometry::Polyline(points) => SyntaxTerm::Bu(vec![
                key("polyline"),
                ("points".to_string(), points_term(points)),
            ]),
            Geometry::Keypoints(points) => SyntaxTerm::Bu(vec![
                key("keypoints"),
                ("points".to_string(), keypoints_term(points)),
            ]),
            Geometry::DenseDepth(depth) => depth.to_term(),
            Geometry::PointCloud(points) => SyntaxTerm::Bu(vec![
                key("point_cloud"),
                (
                    "points".to_string(),
                    SyntaxTerm::Fourth(points.iter().map(Point3::to_term).collect()),
                ),
            ]),
        }
    }

    /// Parse a geometry from its wire shape. Unknown kinds are a shape error, not a
    /// silent fallback to rect.
    pub fn from_term(term: &SyntaxTerm) -> Result<Self, String> {
        let SyntaxTerm::Bu(fields) = term else {
            return Err("geometry is not an object".to_string());
        };
        let kind = field_str(fields, "kind").unwrap_or("rect");
        match kind {
            "rect" => Ok(Geometry::Rect(Rect::new(
                term_to_i64(field(fields, "x0").ok_or("rect x0 missing")?)
                    .ok_or("rect x0 invalid")?,
                term_to_i64(field(fields, "y0").ok_or("rect y0 missing")?)
                    .ok_or("rect y0 invalid")?,
                term_to_i64(field(fields, "x1").ok_or("rect x1 missing")?)
                    .ok_or("rect x1 invalid")?,
                term_to_i64(field(fields, "y1").ok_or("rect y1 missing")?)
                    .ok_or("rect y1 invalid")?,
            ))),
            "oriented_rect" => OrientedRect::from_term(term).map(Geometry::OrientedRect),
            "mask" => Mask::from_term(term).map(Geometry::Mask),
            "polygon" => points_from_term(field(fields, "points").ok_or("polygon points missing")?)
                .map(Geometry::Polygon),
            "polyline" => {
                points_from_term(field(fields, "points").ok_or("polyline points missing")?)
                    .map(Geometry::Polyline)
            }
            "keypoints" => {
                keypoints_from_term(field(fields, "points").ok_or("keypoints points missing")?)
                    .map(Geometry::Keypoints)
            }
            "depth" => DenseDepth::from_term(term).map(Geometry::DenseDepth),
            "point_cloud" => {
                let SyntaxTerm::Fourth(items) =
                    field(fields, "points").ok_or("point_cloud points missing")?
                else {
                    return Err("point_cloud points must be a list".to_string());
                };
                items
                    .iter()
                    .map(Point3::from_term)
                    .collect::<Result<Vec<_>, _>>()
                    .map(Geometry::PointCloud)
            }
            other => Err(format!("unsupported geometry kind {other}")),
        }
    }

    /// JSON render/parse convenience, matching the corpus types' `to_json`/`from_json`.
    pub fn to_json(&self) -> String {
        render_surface(&self.to_term(), Surface::Json)
    }

    /// JSON parse convenience, matching the corpus types' `to_json`/`from_json`.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let term = parse_surface(Surface::Json, json).map_err(|e| e.msg)?;
        Self::from_term(&term)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::geometry::Rect;
    use crate::vision::observation::{
        DenseDepth, Keypoint, Mask, MaskData, MaskRun, OrientedRect, Point2, Point3,
    };
    use hashtrinity::codec::syntax::{parse_surface, render_surface, Surface};

    fn round_trip(geometry: Geometry) {
        let json = render_surface(&geometry.to_term(), Surface::Json);
        let parsed = Geometry::from_term(&parse_surface(Surface::Json, &json).unwrap()).unwrap();
        assert_eq!(parsed, geometry, "round-trip failed for {json}");
    }

    #[test]
    fn every_geometry_kind_round_trips() {
        round_trip(Geometry::Rect(Rect::new(0, 0, 10, 20)));
        round_trip(Geometry::OrientedRect(OrientedRect {
            center_x: 5.5,
            center_y: -2.25,
            width: 10.0,
            height: 4.0,
            angle_radians: 0.5,
        }));
        round_trip(Geometry::Mask(Mask {
            x: 3,
            y: 4,
            width: 10,
            height: 5,
            data: MaskData::Compact(vec![
                MaskRun { start: 0, len: 4 },
                MaskRun { start: 12, len: 2 },
            ]),
        }));
        round_trip(Geometry::Mask(Mask {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
            data: MaskData::Dense {
                stride: 2,
                values: vec![1, 0, 0, 1],
            },
        }));
        round_trip(Geometry::Polygon(vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 10.0, y: 0.0 },
            Point2 { x: 5.0, y: 8.5 },
        ]));
        round_trip(Geometry::Polyline(vec![
            Point2 { x: 0.0, y: 0.0 },
            Point2 { x: 12.5, y: 3.0 },
        ]));
        round_trip(Geometry::Keypoints(vec![
            Keypoint {
                label: Some("nose".to_string()),
                x: 5.0,
                y: 6.0,
                score: Some(0.9),
                visible: Some(true),
            },
            Keypoint {
                label: None,
                x: -1.5,
                y: 2.0,
                score: None,
                visible: None,
            },
        ]));
        round_trip(Geometry::DenseDepth(DenseDepth {
            width: 2,
            height: 2,
            stride: 2,
            scale: 0.5,
            values: vec![0.0, 1.0, 2.0, 3.0],
        }));
        round_trip(Geometry::PointCloud(vec![
            Point3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                score: Some(1.0),
                color: Some([255, 0, 0]),
            },
            Point3 {
                x: 1.0,
                y: 2.0,
                z: 3.0,
                score: None,
                color: None,
            },
        ]));
    }

    #[test]
    fn rect_wire_shape_matches_the_original_catalog() {
        let geometry = Geometry::Rect(Rect::new(0, 0, 10, 20));
        let json = geometry.to_json();
        assert!(
            json.contains(r#""kind":"rect""#),
            "rect must keep the original wire shape: {json}"
        );
        assert!(json.contains(r#""x0":0"#), "{json}");
        assert!(json.contains(r#""y1":20"#), "{json}");
        let parsed = Geometry::from_json(&json).unwrap();
        assert_eq!(parsed, geometry);
    }

    #[test]
    fn unknown_kind_is_an_error_not_a_silent_rect() {
        let term = parse_surface(Surface::Json, r#"{"kind":"banana","points":[]}"#).unwrap();
        assert!(Geometry::from_term(&term).is_err());
    }

    #[test]
    fn as_rect_is_some_only_for_rect_kind() {
        assert_eq!(
            Geometry::Rect(Rect::new(0, 0, 1, 1)).as_rect(),
            Some(Rect::new(0, 0, 1, 1))
        );
        assert_eq!(
            Geometry::Polygon(vec![Point2 { x: 0.0, y: 0.0 }]).as_rect(),
            None
        );
        assert_eq!(Geometry::Keypoints(Vec::new()).as_rect(), None);
    }
}
