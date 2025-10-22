#!/usr/bin/env python3
import os
import math
import argparse
from typing import Tuple, List

import numpy as np
import cv2


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return (
        int(lerp(c1[0], c2[0], t)),
        int(lerp(c1[1], c2[1], t)),
        int(lerp(c1[2], c2[2], t)),
    )


def ease_in_out_cubic(t: float) -> float:
    t = clamp01(t)
    if t < 0.5:
        return 4 * t * t * t
    else:
        return 1 - pow(-2 * t + 2, 3) / 2


def make_vertical_gradient(height: int, width: int, top_color: Tuple[int, int, int], bottom_color: Tuple[int, int, int]) -> np.ndarray:
    # Create a vertical gradient (top to bottom) between two BGR colors
    # Ensure strict (height, width, 3) shape and contiguous memory layout
    gradient = np.linspace(0.0, 1.0, height, dtype=np.float32).reshape(height, 1, 1)
    top = np.array(top_color, dtype=np.float32).reshape(1, 1, 3)
    bottom = np.array(bottom_color, dtype=np.float32).reshape(1, 1, 3)
    col = top * (1.0 - gradient) + bottom * gradient  # (height, 1, 3)
    img = np.broadcast_to(col, (height, width, 3)).copy()
    return img.astype(np.uint8)


def add_diagonal_stripes(img: np.ndarray, color: Tuple[int, int, int], opacity: float, spacing: int = 200, thickness: int = 80, angle_deg: float = 30.0, offset: float = 0.0) -> None:
    # Draw translucent diagonal stripes over the image for texture
    h, w, _ = img.shape
    overlay = img.copy()

    angle_rad = math.radians(angle_deg)
    dx = int(spacing * math.cos(angle_rad))
    dy = int(spacing * math.sin(angle_rad))

    # Starting offset helps animate stripes moving over time
    shift = int(offset) % spacing

    # Draw a bunch of parallel lines across extended bounds
    for k in range(-int(2 * (w + h) / spacing), int(2 * (w + h) / spacing)):
        # Find a point on the line using parametric form
        x0 = -w + (k * dx + shift)
        y0 = 0
        x1 = x0 + int(2000 * math.cos(angle_rad + math.pi / 2))
        y1 = y0 + int(2000 * math.sin(angle_rad + math.pi / 2))
        cv2.line(overlay, (x0, y0), (x1, y1), color, thickness)

    cv2.addWeighted(overlay, opacity, img, 1 - opacity, 0, dst=img)


def draw_text_with_outline(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_scale: float,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    outline_color: Tuple[int, int, int] = (0, 0, 0),
    outline_thickness: int = 6,
    font=cv2.FONT_HERSHEY_DUPLEX,
    line_type=cv2.LINE_AA,
) -> None:
    # Outline
    cv2.putText(img, text, org, font, font_scale, outline_color, outline_thickness, line_type)
    # Fill
    cv2.putText(img, text, org, font, font_scale, color, thickness, line_type)


def draw_multiline_centered(
    img: np.ndarray,
    lines: List[str],
    center: Tuple[int, int],
    font_scale: float,
    color: Tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    outline_color: Tuple[int, int, int] = (0, 0, 0),
    outline_thickness: int = 6,
    line_gap_scale: float = 0.6,
    font=cv2.FONT_HERSHEY_DUPLEX,
) -> None:
    # Compute total height
    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    line_heights = [size[1] for size in sizes]
    max_ascent = max(line_heights) if line_heights else 0
    line_gap = int(max(6, max_ascent * line_gap_scale))
    total_height = sum(line_heights) + line_gap * (len(lines) - 1)

    start_y = center[1] - total_height // 2
    for i, (line, size) in enumerate(zip(lines, sizes)):
        text_width, text_height = size
        x = center[0] - text_width // 2
        y = start_y + text_height
        draw_text_with_outline(
            img,
            line,
            (x, y),
            font_scale,
            color=color,
            thickness=thickness,
            outline_color=outline_color,
            outline_thickness=outline_thickness,
            font=font,
        )
        start_y = y + line_gap


def render_frame(
    t: float,
    duration: float,
    size: Tuple[int, int],
    brand: str,
    tagline: str,
    sale_headline: str,
    highlights: List[str],
    cta_lines: List[str],
) -> np.ndarray:
    width, height = size

    # Animated background gradient colors
    # BGR colors to avoid conversion overhead later
    top_a = (30, 20, 180)    # Warm pink-ish
    bottom_a = (10, 110, 240)  # Orange-ish
    top_b = (200, 100, 30)   # Teal-ish (BGR order!)
    bottom_b = (150, 60, 10)  # Blue-ish

    phase = ease_in_out_cubic((math.sin(2 * math.pi * (t / duration)) + 1) / 2)
    top = lerp_color(top_a, top_b, phase)
    bottom = lerp_color(bottom_a, bottom_b, phase)

    frame = make_vertical_gradient(height, width, top, bottom)
    # Safety: enforce expected shape
    frame = frame.reshape(height, width, 3)

    # Add animated diagonal stripes
    add_diagonal_stripes(frame, color=(255, 255, 255), opacity=0.05, spacing=220, thickness=90, angle_deg=35, offset=t * 120)

    # Add subtle vignette
    vignette = make_vignette(width, height)
    frame = (frame.astype(np.float32) * vignette[..., None]).clip(0, 255).astype(np.uint8)

    # Timeline scenes
    # 0-3: Brand + tagline
    # 3-9: Sale headline
    # 9-13: Highlights
    # 13-15: CTA

    def fade_window(t0: float, t1: float, fade: float = 0.5) -> float:
        if t < t0 or t > t1:
            return 0.0
        t_rel = (t - t0) / (t1 - t0)
        a_in = clamp01(t_rel / fade)
        a_out = clamp01((1 - t_rel) / fade)
        return min(a_in, a_out)

    # Common overlay panel for text
    overlay = frame.copy()

    # Scene 1: Brand
    alpha1 = fade_window(0.0, 3.0, fade=0.4)
    if alpha1 > 0:
        draw_brand_scene(overlay, (width, height), brand, tagline, t, alpha1)

    # Scene 2: Sale
    alpha2 = fade_window(3.0, 9.0, fade=0.15)
    if alpha2 > 0:
        draw_sale_scene(overlay, (width, height), sale_headline, t, alpha2)

    # Scene 3: Highlights
    alpha3 = fade_window(9.0, 13.0, fade=0.2)
    if alpha3 > 0:
        draw_highlights_scene(overlay, (width, height), highlights, t, alpha3)

    # Scene 4: CTA
    alpha4 = fade_window(13.0, 15.0, fade=0.3)
    if alpha4 > 0:
        draw_cta_scene(overlay, (width, height), cta_lines, t, alpha4)

    # Blend overlay back
    cv2.addWeighted(overlay, 0.95, frame, 0.05, 0, dst=frame)

    return frame


def make_vignette(width: int, height: int, strength: float = 0.35) -> np.ndarray:
    # Radial vignette mask (1.0 in center, lower at edges)
    xv, yv = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    radius = np.sqrt(xv ** 2 + yv ** 2)
    mask = 1 - strength * np.clip((radius - 0.2) / 0.8, 0, 1)
    return mask.astype(np.float32)


def draw_brand_scene(overlay: np.ndarray, size: Tuple[int, int], brand: str, tagline: str, t: float, alpha: float) -> None:
    width, height = size

    # Semi-transparent panel
    panel = overlay.copy()
    cv2.rectangle(panel, (80, 200), (width - 80, height - 200), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.25 * alpha, overlay, 1 - 0.25 * alpha, 0, dst=overlay)

    # Slide-in effect from top for brand, bottom for tagline
    brand_y = int(0.28 * height - 60 * (1 - alpha))
    tagline_y = int(0.42 * height + 60 * (1 - alpha))

    draw_multiline_centered(
        overlay,
        [brand],
        (width // 2, brand_y),
        font_scale=2.3,
        color=(255, 255, 255),
        thickness=4,
        outline_color=(0, 0, 0),
        outline_thickness=12,
    )

    draw_multiline_centered(
        overlay,
        [tagline],
        (width // 2, tagline_y),
        font_scale=1.2,
        color=(245, 245, 245),
        thickness=3,
        outline_color=(0, 0, 0),
        outline_thickness=10,
    )


def draw_sale_scene(overlay: np.ndarray, size: Tuple[int, int], sale_headline: str, t: float, alpha: float) -> None:
    width, height = size

    # Animated bar behind text
    bar = overlay.copy()
    bar_height = int(0.18 * height)
    cy = height // 2
    offset = int(40 * math.sin(t * 2))
    cv2.rectangle(bar, (0, cy - bar_height // 2 + offset), (width, cy + bar_height // 2 + offset), (20, 20, 20), -1)
    cv2.addWeighted(bar, 0.35 * alpha, overlay, 1 - 0.35 * alpha, 0, dst=overlay)

    # Big headline with slight pop animation
    pop = 1.0 + 0.05 * math.sin(t * 6)
    draw_multiline_centered(
        overlay,
        [sale_headline],
        (width // 2, cy + offset),
        font_scale=3.3 * pop,
        color=(255, 255, 255),
        thickness=6,
        outline_color=(0, 0, 0),
        outline_thickness=16,
    )

    sub = "Limited time • While stocks last"
    draw_multiline_centered(
        overlay,
        [sub],
        (width // 2, cy + offset + int(0.16 * height)),
        font_scale=1.0,
        color=(240, 240, 240),
        thickness=2,
        outline_color=(0, 0, 0),
        outline_thickness=8,
    )


def draw_highlights_scene(overlay: np.ndarray, size: Tuple[int, int], highlights: List[str], t: float, alpha: float) -> None:
    width, height = size

    # List items slide in from left
    base_y = int(0.35 * height)
    gap = int(0.11 * height)
    for i, item in enumerate(highlights):
        y = base_y + i * gap
        x_offset = int(80 * (1 - alpha))
        # Bullet
        cv2.circle(overlay, (int(0.18 * width) - x_offset, y - 20), 12, (255, 255, 255), -1)

        draw_text_with_outline(
            overlay,
            item,
            (int(0.22 * width) - x_offset, y),
            font_scale=1.4,
            color=(255, 255, 255),
            thickness=3,
            outline_color=(0, 0, 0),
            outline_thickness=10,
        )


def draw_cta_scene(overlay: np.ndarray, size: Tuple[int, int], cta_lines: List[str], t: float, alpha: float) -> None:
    width, height = size

    # Dark bottom panel
    panel = overlay.copy()
    cv2.rectangle(panel, (0, int(0.68 * height)), (width, height), (10, 10, 10), -1)
    cv2.addWeighted(panel, 0.45 * alpha, overlay, 1 - 0.45 * alpha, 0, dst=overlay)

    # CTA text
    draw_multiline_centered(
        overlay,
        cta_lines,
        (width // 2, int(0.78 * height)),
        font_scale=1.3,
        color=(255, 255, 255),
        thickness=3,
        outline_color=(0, 0, 0),
        outline_thickness=10,
        line_gap_scale=0.8,
    )

    # Button-like rectangle
    btn_w, btn_h = int(0.6 * width), int(0.08 * height)
    x0 = (width - btn_w) // 2
    y0 = int(0.86 * height)
    x1 = x0 + btn_w
    y1 = y0 + btn_h
    button = overlay.copy()
    cv2.rectangle(button, (x0, y0), (x1, y1), (255, 255, 255), -1)
    cv2.addWeighted(button, 0.9 * alpha, overlay, 1 - 0.9 * alpha, 0, dst=overlay)

    draw_multiline_centered(
        overlay,
        ["SHOP NOW"],
        (width // 2, y0 + btn_h // 2 + 15),
        font_scale=1.3,
        color=(0, 0, 0),
        thickness=3,
        outline_color=(255, 255, 255),
        outline_thickness=0,
    )


def build_video(
    output_path: str,
    width: int = 1080,
    height: int = 1920,
    fps: int = 24,
    duration: float = 15.0,
    brand: str = "Your Clothing Outlet",
    tagline: str = "Fresh Fits. Better Prices.",
    sale_headline: str = "UP TO 50% OFF",
    highlights: List[str] = None,
    cta_lines: List[str] = None,
) -> None:
    if highlights is None:
        highlights = [
            "New arrivals weekly",
            "Essentials + statement pieces",
            "Free shipping over $75",
        ]
    if cta_lines is None:
        cta_lines = [
            "Use code: STYLE15",
            "Outlet.example / In-store",
        ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    size = (width, height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # widely compatible MPEG-4
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to open VideoWriter. Check codec availability and output path.")

    total_frames = int(duration * fps)
    for i in range(total_frames):
        t = i / fps
        frame = render_frame(
            t=t,
            duration=duration,
            size=size,
            brand=brand,
            tagline=tagline,
            sale_headline=sale_headline,
            highlights=highlights,
            cta_lines=cta_lines,
        )
        writer.write(frame)

    writer.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a clothing outlet promo video (vertical 1080x1920).")
    parser.add_argument("--output", default="/workspace/output/clothing_promo.mp4", help="Output MP4 path")
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--brand", default="Your Clothing Outlet")
    parser.add_argument("--tagline", default="Fresh Fits. Better Prices.")
    parser.add_argument("--sale", default="UP TO 50% OFF")
    parser.add_argument(
        "--highlights",
        nargs="*",
        default=["New arrivals weekly", "Essentials + statement pieces", "Free shipping over $75"],
        help="List of highlight bullets",
    )
    parser.add_argument(
        "--cta",
        nargs="*",
        default=["Use code: STYLE15", "Outlet.example / In-store"],
        help="CTA lines (2-3 short lines)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_video(
        output_path=args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        duration=args.duration,
        brand=args.brand,
        tagline=args.tagline,
        sale_headline=args.sale,
        highlights=args.highlights,
        cta_lines=args.cta,
    )
