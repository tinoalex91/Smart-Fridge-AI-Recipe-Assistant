"""Validate, inspect and resize uploaded photos before they reach the vision model."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

from config.settings import get_settings
from services.errors import AgentError

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
MIN_EDGE = 64
MAX_PIXELS = 60_000_000

# Thresholds on a 512px greyscale copy. They only reject photos with almost no detail or light;
# ordinary soft or dim photos are left to the vision model's own quality rating.
MIN_DETAIL = 2.0
MIN_BRIGHTNESS = 12.0


@dataclass(frozen=True)
class PreparedImage:
    data_url: str
    width: int
    height: int
    detail: float
    brightness: float

    @property
    def is_unusable(self) -> bool:
        return self.detail < MIN_DETAIL or self.brightness < MIN_BRIGHTNESS


def _measure(image: Image.Image) -> tuple[float, float]:
    grey = image.convert("L")
    grey.thumbnail((512, 512))
    # Cropping removes the bright frame that the edge filter leaves on the border.
    edges = grey.filter(ImageFilter.FIND_EDGES).crop((2, 2, grey.width - 2, grey.height - 2))
    return ImageStat.Stat(edges).mean[0], ImageStat.Stat(grey).mean[0]


def prepare_image(path: str | Path) -> PreparedImage:
    """Return a resized JPEG data URL, or raise an [`AgentError`] that explains the problem."""
    settings = get_settings()
    path = Path(path).expanduser()
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise AgentError("invalid_image", "Please upload a JPG, JPEG, PNG or WEBP image.")
    if not path.is_file():
        raise AgentError("invalid_image", f"I couldn't find an image named {path.name}.")
    if path.stat().st_size > settings.max_image_mb * 1024 * 1024:
        raise AgentError("invalid_image", f"That image is larger than {settings.max_image_mb:g} MB.")
    try:
        # `formats` checks the file's content, so a renamed file of another type is rejected.
        with Image.open(path, formats=ALLOWED_FORMATS) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                raise AgentError("invalid_image", "That image has too many pixels to process.")
            # Phones store rotation in EXIF. Re-encoding below also drops EXIF, including GPS.
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise AgentError("invalid_image", "That file isn't a readable image.") from error
    if min(image.size) < MIN_EDGE:
        raise AgentError("invalid_image", "That image is too small to recognise ingredients.")

    detail, brightness = _measure(image)
    image.thumbnail((settings.max_image_edge, settings.max_image_edge))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return PreparedImage(f"data:image/jpeg;base64,{encoded}", *image.size, detail, brightness)
