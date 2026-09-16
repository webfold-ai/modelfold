//! Raster images lifted into the existing fixed-size rotor carry.

use crate::arch::rotorlm::{RotorLM, RotorState};

use super::model::{ImageView, ImageViewError};

/// A shape-bound image stream backed by [`RotorState`].
///
/// Samples are lifted in raster order as `channel * 256 + value`. The image shape is fixed at
/// construction, so spatial position is the stream position and the carry size is independent of
/// the number of frames folded.
pub struct VisionCarry<'a> {
    model: &'a RotorLM,
    state: RotorState,
    width: u32,
    height: u32,
    channels: u8,
}

impl<'a> VisionCarry<'a> {
    /// Creates an empty carry for one fixed image shape.
    pub fn new(
        model: &'a RotorLM,
        width: u32,
        height: u32,
        channels: u8,
    ) -> Result<Self, VisionFoldError> {
        if width == 0 || height == 0 || channels == 0 {
            return Err(VisionFoldError::EmptyShape);
        }
        let required = usize::from(channels) * 256;
        if model.v_sz < required {
            return Err(VisionFoldError::VocabularyTooSmall {
                required,
                actual: model.v_sz,
            });
        }
        Ok(Self {
            model,
            state: model.decode_state(),
            width,
            height,
            channels,
        })
    }

    /// Folds one frame into the fixed carry and returns the read after its final sample.
    pub fn fold_image(&mut self, image: ImageView<'_>) -> Result<Vec<f64>, VisionFoldError> {
        image.validate().map_err(VisionFoldError::InvalidImage)?;
        if (image.width, image.height, image.channels) != (self.width, self.height, self.channels) {
            return Err(VisionFoldError::ShapeMismatch {
                expected: (self.width, self.height, self.channels),
                actual: (image.width, image.height, image.channels),
            });
        }

        let row_bytes = self.width as usize * usize::from(self.channels);
        let mut read = Vec::new();
        for row in image.data.chunks(image.stride).take(self.height as usize) {
            for (index, &sample) in row[..row_bytes].iter().enumerate() {
                let channel = index % usize::from(self.channels);
                let token = channel * 256 + usize::from(sample);
                read = self.model.step(&mut self.state, token);
            }
        }
        Ok(read)
    }

    /// Number of image samples folded so far.
    pub fn folded_samples(&self) -> usize {
        self.state.pos
    }

    /// Fixed carry width in scalar values, independent of [`Self::folded_samples`].
    pub fn state_floats(&self) -> usize {
        self.state.storage_floats()
    }
}

/// Failure to construct or advance a vision carry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VisionFoldError {
    /// Every image axis and the channel count must be nonzero.
    EmptyShape,
    /// The borrowed image layout is invalid.
    InvalidImage(ImageViewError),
    /// The rotor vocabulary cannot represent every `(channel, sample)` token.
    VocabularyTooSmall {
        /// Minimum vocabulary size for the configured channel count.
        required: usize,
        /// Vocabulary size supplied by the rotor model.
        actual: usize,
    },
    /// A frame does not match the shape that gives stream positions their spatial meaning.
    ShapeMismatch {
        /// Configured `(width, height, channels)`.
        expected: (u32, u32, u8),
        /// Supplied `(width, height, channels)`.
        actual: (u32, u32, u8),
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> RotorLM {
        RotorLM::new(3 * 256, 4, 1, 1, 7)
    }

    #[test]
    fn carry_width_is_flat_across_frames() {
        let model = model();
        let mut carry = VisionCarry::new(&model, 2, 1, 3).unwrap();
        let image = ImageView::new(2, 1, 3, 6, &[1, 2, 3, 4, 5, 6]).unwrap();
        let state_floats = carry.state_floats();

        carry.fold_image(image).unwrap();
        carry.fold_image(image).unwrap();

        assert_eq!(carry.folded_samples(), 12);
        assert_eq!(carry.state_floats(), state_floats);
        assert_eq!(state_floats, model.layers * model.h * model.hd * model.hd);
    }

    #[test]
    fn row_padding_is_not_folded() {
        let model = model();
        let packed = ImageView::new(2, 1, 3, 6, &[1, 2, 3, 4, 5, 6]).unwrap();
        let padded = ImageView::new(2, 1, 3, 8, &[1, 2, 3, 4, 5, 6, 99, 99]).unwrap();
        let mut a = VisionCarry::new(&model, 2, 1, 3).unwrap();
        let mut b = VisionCarry::new(&model, 2, 1, 3).unwrap();

        assert_eq!(a.fold_image(packed).unwrap(), b.fold_image(padded).unwrap());
        assert_eq!(a.folded_samples(), b.folded_samples());
    }

    #[test]
    fn rejects_wrong_shape_and_small_vocabulary() {
        let model = model();
        let mut carry = VisionCarry::new(&model, 2, 1, 3).unwrap();
        let wrong = ImageView::new(1, 1, 3, 3, &[1, 2, 3]).unwrap();
        assert_eq!(
            carry.fold_image(wrong),
            Err(VisionFoldError::ShapeMismatch {
                expected: (2, 1, 3),
                actual: (1, 1, 3),
            })
        );

        let small = RotorLM::new(767, 4, 1, 1, 7);
        assert!(matches!(
            VisionCarry::new(&small, 2, 1, 3),
            Err(VisionFoldError::VocabularyTooSmall {
                required: 768,
                actual: 767,
            })
        ));
    }
}
