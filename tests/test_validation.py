import pytest
import cv2
import numpy as np
from app.services.image_processor import ImageProcessor, ImageValidationError
from tests.conftest import create_valid_image_bytes, create_corrupt_image_bytes


def test_dark_frame_stretch_avoids_amplifying_near_blank_input():
    low = np.full((400, 900, 3), 80, dtype=np.uint8)
    low[100:130] = 10
    source = low.copy()
    fixed = ImageProcessor.preprocess_for_ocr(low, deskew=False)
    assert fixed.min() == 0 and fixed.max() == 255
    assert np.array_equal(low, source)
    noise = low // 8
    assert np.array_equal(ImageProcessor.preprocess_for_ocr(noise, deskew=False), noise)

@pytest.mark.parametrize("degrees", [-12, 12])
def test_deskew_both_directions(degrees):
    image = np.full((480, 800), 255, dtype=np.uint8)
    cv2.rectangle(image, (130, 180), (670, 300), 0, -1)
    tilted = cv2.warpAffine(image, cv2.getRotationMatrix2D((400,240),degrees,1),
                            (800,480), borderValue=255)
    fixed = ImageProcessor.deskew_image(tilted)
    assert np.mean((fixed < 128) != (image < 128)) < 0.005

def test_empty_image_bytes():
    with pytest.raises(ImageValidationError) as exc_info:
        ImageProcessor.validate_image_bytes(b"", "empty.jpg")
    assert exc_info.value.status_code == 400
    assert "rỗng" in exc_info.value.message

def test_unsupported_extension():
    data = create_valid_image_bytes()
    with pytest.raises(ImageValidationError) as exc_info:
        ImageProcessor.validate_image_bytes(data, "card.pdf")
    assert exc_info.value.status_code == 415
    assert "Định dạng tệp không được hỗ trợ" in exc_info.value.message

def test_invalid_magic_bytes():
    fake_jpg = b"Not really an image header text here"
    with pytest.raises(ImageValidationError) as exc_info:
        ImageProcessor.validate_image_bytes(fake_jpg, "card.jpg")
    assert exc_info.value.status_code == 400
    assert "không phải là hình ảnh" in exc_info.value.message

def test_corrupted_image_decode():
    corrupted = create_corrupt_image_bytes()
    with pytest.raises(ImageValidationError) as exc_info:
        ImageProcessor.validate_image_bytes(corrupted, "corrupt.jpg")
    assert exc_info.value.status_code == 400
    assert "Không thể giải mã" in exc_info.value.message

def test_image_dimensions_too_small():
    tiny = create_valid_image_bytes(width=50, height=50)
    with pytest.raises(ImageValidationError) as exc_info:
        ImageProcessor.validate_image_bytes(tiny, "tiny.jpg")
    assert exc_info.value.status_code == 400
    assert "quá nhỏ" in exc_info.value.message

def test_valid_jpeg_and_png():
    jpeg_bytes = create_valid_image_bytes(width=800, height=500, format="JPEG")
    img, meta = ImageProcessor.validate_image_bytes(jpeg_bytes, "test.jpg")
    assert img is not None
    assert meta.width == 800
    assert meta.height == 500
    assert meta.format == "JPEG"

    png_bytes = create_valid_image_bytes(width=600, height=400, format="PNG")
    img_png, meta_png = ImageProcessor.validate_image_bytes(png_bytes, "test.png")
    assert img_png is not None
    assert meta_png.width == 600
    assert meta_png.format == "PNG"

def test_preprocessing():
    jpeg_bytes = create_valid_image_bytes(width=400, height=300)
    img, _ = ImageProcessor.validate_image_bytes(jpeg_bytes)
    processed = ImageProcessor.preprocess_for_ocr(img)
    assert processed is not None
    # Verify small image was upscaled for better text recognition
    assert processed.shape[1] >= 800

def test_deskew_image_straight():
    # Straight image should not be distorted
    jpeg_bytes = create_valid_image_bytes(width=800, height=500)
    img, _ = ImageProcessor.validate_image_bytes(jpeg_bytes)
    deskewed = ImageProcessor.deskew_image(img)
    assert deskewed is not None
    assert deskewed.shape == img.shape

def test_deskew_empty_and_safety():
    import numpy as np
    assert ImageProcessor.deskew_image(None) is None
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert ImageProcessor.deskew_image(empty).size == 0

def test_clean_shadows_and_contrast():
    import numpy as np
    # Synthetic image with lighting gradient
    h, w = 400, 600
    gradient = np.tile(np.linspace(50, 200, w, dtype=np.uint8), (h, 1))
    color_img = np.stack([gradient, gradient, gradient], axis=-1)
    cleaned = ImageProcessor.clean_shadows_and_contrast(color_img)
    assert cleaned is not None
    assert cleaned.shape == color_img.shape
    # Check that contrast was stretched
    assert cleaned.max() > color_img.max() or cleaned.min() < color_img.min()
