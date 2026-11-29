//! Codec compatibility at the image-to-model boundary, using constructed PNGs.

#[test]
fn rgba_decode_preserves_dimensions_channel_order_and_alpha() {
    let image = transcode::png::decode(include_bytes!("fixtures/rgba8.png")).unwrap();
    assert_eq!((image.width, image.height), (2, 1));
    assert_eq!(image.pixels, [255, 0, 0, 255, 0, 128, 255, 64]);

    // OCR consumers dispatch through preview rather than calling the PNG reader directly.
    let preview = transcode::preview::decode_image(include_bytes!("fixtures/rgba8.png")).unwrap();
    assert_eq!((preview.width, preview.height), (image.width, image.height));
    assert_eq!(preview.pixels, image.pixels);
}

#[test]
fn rgb_and_grayscale_decode_expand_to_rgba_for_image_consumers() {
    for (input, expected) in [
        (
            include_bytes!("fixtures/rgb8.png").as_slice(),
            [255, 0, 0, 255, 0, 128, 255, 255],
        ),
        (
            include_bytes!("fixtures/gray8.png").as_slice(),
            [0, 0, 0, 255, 255, 255, 255, 255],
        ),
    ] {
        let image = transcode::png::decode(input).unwrap();
        assert_eq!((image.width, image.height), (2, 1));
        assert_eq!(image.pixels, expected);
    }
}

#[test]
fn decoded_pixels_feed_the_current_spectral_coupling() {
    let image = transcode::png::decode(include_bytes!("fixtures/gray8.png")).unwrap();
    let window: Vec<u32> = image
        .pixels
        .chunks_exact(4)
        .map(|pixel| u32::from(pixel[0] >= 128))
        .collect();
    let mut coupling = modelfold::spectral::Coupling::new(2);
    coupling.fold_window(&window);
    // The black/white pair contributes one symmetric off-diagonal edge.
    assert_eq!(coupling.frob2(), 2.0);
    // Removing the same observation must remove its contribution to the model.
    coupling.unfold(window[0], window[1], 1.0);
    assert_eq!(coupling.frob2(), 0.0);
}

#[test]
fn truncated_png_is_refused_before_image_construction() {
    let fixture = include_bytes!("fixtures/rgba8.png");
    assert!(transcode::png::decode(&fixture[..20]).is_err());
}
