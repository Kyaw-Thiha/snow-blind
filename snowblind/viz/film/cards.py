"""Cards and overlays: title, overview, chapter card, chapter strip, comparison and end card."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .style import Style, ease_out, window_alpha


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _fill(layer: Image.Image, box, colour) -> None:
    x0, y0, x1, y1 = (round(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        return
    patch = Image.new("RGBA", (x1 - x0, y1 - y0), colour)
    layer.alpha_composite(patch, (x0, y0))


def _round_fill(layer: Image.Image, box, radius: int, colour) -> None:
    x0, y0, x1, y1 = (round(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        return
    patch = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    ImageDraw.Draw(patch).rounded_rectangle((0, 0, x1 - x0 - 1, y1 - y0 - 1), radius=radius, fill=colour)
    layer.alpha_composite(patch, (x0, y0))


def _overview_rows(style: Style, copy: dict):
    """Shared geometry of title, subtitle, block row, block captions and footer in overview space."""
    conf = style["overview"]
    width = style["canvas"]["width"]
    blocks = copy["overview"]["blocks"]
    block_w, gap = conf["block_w"], conf["block_gap"]
    grid_w = len(blocks) * block_w + (len(blocks) - 1) * gap
    left0 = (width - grid_w) / 2
    rows = []
    for index, name in enumerate(blocks):
        left = left0 + index * (block_w + gap)
        rows.append((name, left, conf["grid_top"]))
    return rows


def title_layer(style: Style, copy: dict) -> Image.Image:
    """Static RGBA overlay for the title card: soft left gradient, title and subtitle."""
    conf = style["title_card"]
    width, height = style["canvas"]["width"], style["canvas"]["height"]
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    grad_w = int(round(width * conf["gradient_w"]))
    xs = np.linspace(0.0, 1.0, grad_w)
    # Fade across the hold, then ease the remaining shoulder to transparent.
    hold, drop = conf["gradient_hold_frac"], conf["gradient_hold_drop"]
    early = conf["gradient_alpha"] * (1.0 - xs / hold * drop)
    u = np.clip((xs - hold) / (1.0 - hold), 0.0, 1.0)
    late = conf["gradient_alpha"] * (1.0 - drop) * (1.0 - u * u * (3.0 - 2.0 * u))
    grad = np.zeros((height, grad_w, 4), dtype=np.uint8)
    grad[..., 0:3] = np.asarray(style.colour("shadow"), dtype=np.uint8)
    grad[..., 3] = np.rint(np.where(xs <= hold, early, late)).clip(0, 255).astype(np.uint8)
    layer.alpha_composite(Image.fromarray(grad, "RGBA"), (0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    x = conf["x"]
    title_y = int(round(height * conf["title_y_frac"]))
    draw.text((x, title_y), copy["title"]["title"], font=style.font(conf["title_size"], True),
              fill=style.colour("text"))
    draw.text((x, title_y + conf["title_size"] + conf["subtitle_gap"]), copy["title"]["subtitle"],
              font=style.font(conf["subtitle_size"]), fill=style.colour("text"))
    return layer


def overview_frame(style: Style, copy: dict, t: float) -> Image.Image:
    """Full-frame overview card: four blocks light up in turn, model captions and training footer."""
    conf = style["overview"]
    width, height = style["canvas"]["width"], style["canvas"]["height"]
    card = Image.new("RGBA", (width, height), (*style.colour("panel_bg"), conf["bg_alpha"]))
    draw = ImageDraw.Draw(card, "RGBA")
    title = copy["title"]["title"]
    title_font = style.font(conf["title_size"], True)
    draw.text(((width - draw.textlength(title, font=title_font)) / 2, conf["title_y"]), title,
              font=title_font, fill=style.colour("text"))
    subtitle = copy["overview"]["subtitle"]
    subtitle_font = style.font(conf["subtitle_size"])
    draw.text(((width - draw.textlength(subtitle, font=subtitle_font)) / 2, conf["subtitle_y"]), subtitle,
              font=subtitle_font, fill=style.colour("text_dim"))
    radius = conf["radius"]
    # Light each block in turn, easing its fill toward the accent colour.
    for index, (name, left, top) in enumerate(_overview_rows(style, copy)):
        box = (left, top, left + conf["block_w"], top + conf["block_h"])
        lit_at = conf["first_lit_s"] + index * conf["between_s"]
        progress = ease_out((t - lit_at) / max(conf["light_on_s"], 1e-6)) if t >= lit_at else 0.0
        _round_fill(card, box, radius, (*style.colour("card_bg"), conf["block_alpha"]))
        if progress > 0.0:
            _round_fill(card, box, radius, (*style.colour("accent"), int(230 * progress)))
        outline = style.colour("accent_soft") if progress > 0.0 else style.colour("text_faint")
        draw.rounded_rectangle((int(left), int(top), int(left + conf["block_w"] - 1),
                                int(top + conf["block_h"] - 1)), radius=radius,
                               outline=(*outline, 255 if progress > 0.0 else 150), width=2)
        label_font = style.font(conf["block_size"], True)
        label_w = draw.textlength(name, font=label_font)
        label_colour = style.colour("card_bg") if progress > 0.55 else style.colour("text")
        draw.text((left + (conf["block_w"] - label_w) / 2,
                   top + (conf["block_h"] - conf["block_size"]) / 2 + conf["block_text_dy"]),
                  name, font=label_font, fill=label_colour)
        model = copy["overview"]["models"][name]
        model_font = style.font(conf["model_size"])
        model_w = draw.textlength(model, font=model_font)
        draw.text((left + (conf["block_w"] - model_w) / 2, top + conf["block_h"] + conf["model_gap"]),
                  model, font=model_font, fill=style.colour("text_dim"))
    footer_font = style.font(conf["footer_size"])
    for index, footer in enumerate(copy["overview"]["footer_lines"]):
        footer_w = draw.textlength(footer, font=footer_font)
        draw.text(((width - footer_w) / 2, conf["footer_y"] + index * conf["footer_gap"]), footer,
                  font=footer_font, fill=style.colour("text_faint"))
    return card


def chapter_card(style: Style, copy: dict, key: str, t: float) -> tuple[Image.Image, float] | None:
    """Lower-third chapter card over the top-left of the scene, fading and rising in at the start."""
    conf = style["chapter_card"]
    opacity = window_alpha(t, 0.0, conf["hold_s"], conf["fade_in_s"], conf["fade_out_s"])
    if opacity <= 0.01:
        return None
    text = copy["chapters"][key]
    rise = int(round(conf["rise_px"] * (1.0 - ease_out(min(1.0, max(0.0, t / max(conf["fade_in_s"], 1e-6)))))))
    card = Image.new("RGBA", (conf["width"], conf["height"]), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card, "RGBA")
    draw.rounded_rectangle((0, 0, conf["width"] - 1, conf["height"] - 1), radius=conf["radius"],
                           fill=(*style.colour("card_bg"), conf["card_alpha"]))
    draw.rectangle((0, 0, conf["bar_w"] - 1, conf["height"] - 1), fill=(*style.colour("accent"), 235))
    pad = conf["pad"]
    text_x = pad + conf["text_indent"]
    draw.text((text_x, pad - 2), text["line1"], font=style.font(conf["line1_size"], True),
              fill=style.colour("text"))
    draw.text((text_x, pad + conf["line1_size"] + conf["line1_gap"]), text["line2"],
              font=style.font(conf["line2_size"]), fill=style.colour("text_dim"))
    layer = Image.new("RGBA", (style["canvas"]["width"], style["canvas"]["height"]), (0, 0, 0, 0))
    layer.alpha_composite(card, (conf["x"], conf["y"] + rise))
    return layer, opacity


def chapter_strip(style: Style, copy: dict, t: float) -> tuple[Image.Image, int, int, float] | None:
    """Bottom chapter strip: the four stack blocks, active ones in accent orange."""
    conf = style["chapter_strip"]
    opacity = window_alpha(t, 0.0, conf["hold_s"], conf["fade_in_s"], conf["fade_out_s"])
    if opacity <= 0.01:
        return None
    width, height = conf["width"], conf["height"]
    strip = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(strip, "RGBA")
    draw.rectangle((0, 0, width - 1, height - 1), fill=(*style.colour("panel_bg"), 200))
    labels = copy["chapter_strip"]["labels"]
    active = set(copy["chapter_strip"]["active"])
    gap = conf["gap"]
    block_w = (width - gap * (len(labels) - 1)) / len(labels)
    font = style.font(conf["label_size"], True)
    for index, label in enumerate(labels):
        left = round(index * (block_w + gap))
        right = round(left + block_w)
        if label in active:
            draw.rectangle((left, 0, right, height - 1), fill=(*style.colour("accent"), 235))
            draw.rectangle((left, 0, right, conf["bar_h"]), fill=(*style.colour("text"), 220))
            colour = style.colour("card_bg")
        else:
            colour = (*style.colour("text_faint"), int(255 * conf["inactive_alpha"]))
        text_w = draw.textlength(label, font=font)
        draw.text((left + (block_w - text_w) / 2, height - conf["label_size"] - conf["label_bottom"]),
                  label, font=font, fill=colour)
    return strip, conf["x"], conf["y"], opacity


def _caption_layout(style: Style, copy: dict, draw: ImageDraw.ImageDraw):
    conf = style["comparison"]
    width = style["canvas"]["width"]
    font = style.font(conf["caption_size"])
    lines = _wrap(draw, copy["comparison"]["caption"], font, width - 2 * conf["caption_margin"] - 40)
    line_h = int(round(conf["caption_size"] * conf["line_height"]))
    total_h = line_h * len(lines)
    # Anchor the last line at caption_y and grow upward.
    top = conf["caption_y"] - (total_h - line_h)
    widest = max(draw.textlength(line, font=font) for line in lines)
    left = int((width - widest) / 2)
    return lines, font, line_h, top, left, widest


def comparison_layer(style: Style, copy: dict, t: float, duration: float) -> Image.Image:
    """Clear/Snow labels at the top, centre divider and the caption band for the first part."""
    conf = style["comparison"]
    width = style["canvas"]["width"]
    height = style["canvas"]["height"]
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    fade = window_alpha(t, 0.0, max(duration - conf["fade_in_s"] - conf["fade_out_s"], 0.2),
                        conf["fade_in_s"], conf["fade_out_s"])
    if fade <= 0.01:
        return layer
    label_alpha = int(255 * fade)
    for text, x in ((copy["comparison"]["left_label"], conf["margin"]),
                    (copy["comparison"]["right_label"], width // 2 + conf["margin"])):
        font = style.font(conf["label_size"], True)
        text_w = draw.textlength(text, font=font)
        box = (x - 12, conf["label_y"] - 8, x + text_w + 12, conf["label_y"] + conf["label_size"] + 12)
        _fill(layer, box, (*style.colour("card_bg"), int(165 * fade)))
        draw.text((x, conf["label_y"]), text, font=font, fill=(*style.colour("text"), label_alpha))
    lines, font, line_h, top, left, widest = _caption_layout(style, copy, draw)
    divider_x = width // 2 - conf["divider_w"] // 2
    _fill(layer, (divider_x, 0, divider_x + conf["divider_w"], top - 16),
          (*style.colour("blue"), int(70 * fade)))
    caption_fade = window_alpha(t, conf["caption_start_s"], conf["caption_hold_s"],
                                conf["caption_fade_in_s"], conf["caption_fade_out_s"])
    if caption_fade > 0.01:
        total_h = line_h * len(lines)
        _round_fill(layer, (left - conf["caption_pad_x"], top - conf["caption_pad_y"],
                            left + widest + conf["caption_pad_x"],
                            top + total_h + conf["caption_pad_y"] + 2),
                    conf["caption_radius"], (*style.colour("shadow"), int(conf["caption_box_alpha"] * caption_fade)))
        for index, line in enumerate(lines):
            line_w = draw.textlength(line, font=font)
            draw.text(((width - line_w) / 2, top + index * line_h), line, font=font,
                      fill=(*style.colour("text"), int(255 * caption_fade)))
    return layer


def _end_rows(style: Style, copy: dict):
    conf = style["end_card"]
    height = style["canvas"]["height"]
    lines = copy["end_card"]["lines"]
    items = [(copy["end_card"]["title"], conf["title_size"], True, style.colour("text"))]
    for index, line in enumerate(lines):
        colour = style.colour("text_faint") if index == len(lines) - 1 else style.colour("text_dim")
        items.append((line, conf["line_size"], False, colour))
    total = sum(size_i for _, size_i, _, _ in items) + conf["gap"] * (len(items) - 1)
    y = int((height - total) / 2)
    rows = []
    for text, size_i, bold, colour in items:
        rows.append((text, size_i, bold, colour, y))
        y += size_i + conf["gap"]
    return rows


def end_card(style: Style, copy: dict) -> Image.Image:
    """Full-frame end card with the title and three plain lines."""
    width, height = style["canvas"]["width"], style["canvas"]["height"]
    card = Image.new("RGBA", (width, height), (*style.colour("panel_bg"), 255))
    draw = ImageDraw.Draw(card, "RGBA")
    for text, size_i, bold, colour, y in _end_rows(style, copy):
        font = style.font(size_i, bold)
        draw.text(((width - draw.textlength(text, font=font)) / 2, y), text, font=font, fill=colour)
    return card


def text_boxes(style: Style, copy: dict) -> list[dict]:
    """Every text box the film draws, grouped per segment, for the overlap check."""
    width, height = style["canvas"]["width"], style["canvas"]["height"]
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    boxes: list[dict] = []

    def add(items: list[dict], group: str, name: str, text: str, font, xy) -> None:
        items.append({"group": group, "name": name, "box": probe.textbbox(xy, text, font=font)})

    conf = style["title_card"]
    title_y = int(round(height * conf["title_y_frac"]))
    add(boxes, "title", "title", copy["title"]["title"], style.font(conf["title_size"], True),
        (conf["x"], title_y))
    add(boxes, "title", "subtitle", copy["title"]["subtitle"], style.font(conf["subtitle_size"]),
        (conf["x"], title_y + conf["title_size"] + conf["subtitle_gap"]))

    conf = style["overview"]
    title_font = style.font(conf["title_size"], True)
    add(boxes, "overview", "title", copy["title"]["title"], title_font,
        ((width - probe.textlength(copy["title"]["title"], font=title_font)) / 2, conf["title_y"]))
    subtitle_font = style.font(conf["subtitle_size"])
    add(boxes, "overview", "subtitle", copy["overview"]["subtitle"], subtitle_font,
        ((width - probe.textlength(copy["overview"]["subtitle"], font=subtitle_font)) / 2, conf["subtitle_y"]))
    for name, left, top in _overview_rows(style, copy):
        label_font = style.font(conf["block_size"], True)
        label_w = probe.textlength(name, font=label_font)
        add(boxes, "overview", f"block.{name}", name, label_font,
            (left + (conf["block_w"] - label_w) / 2,
             top + (conf["block_h"] - conf["block_size"]) / 2 + conf["block_text_dy"]))
        model_font = style.font(conf["model_size"])
        model = copy["overview"]["models"][name]
        model_w = probe.textlength(model, font=model_font)
        add(boxes, "overview", f"model.{name}", model, model_font,
            (left + (conf["block_w"] - model_w) / 2, top + conf["block_h"] + conf["model_gap"]))
    footer_font = style.font(conf["footer_size"])
    for index, footer in enumerate(copy["overview"]["footer_lines"]):
        add(boxes, "overview", f"footer.{index}", footer, footer_font,
            ((width - probe.textlength(footer, font=footer_font)) / 2,
             conf["footer_y"] + index * conf["footer_gap"]))

    conf = style["chapter_card"]
    strip_conf = style["chapter_strip"]
    labels = copy["chapter_strip"]["labels"]
    gap = strip_conf["gap"]
    block_w = (strip_conf["width"] - gap * (len(labels) - 1)) / len(labels)
    strip_font = style.font(strip_conf["label_size"], True)
    for key, text in copy["chapters"].items():
        group = f"chapter.{key}"
        x = conf["x"] + conf["pad"] + conf["text_indent"]
        add(boxes, group, "line1", text["line1"], style.font(conf["line1_size"], True),
            (x, conf["y"] + conf["pad"] - 2))
        add(boxes, group, "line2", text["line2"], style.font(conf["line2_size"]),
            (x, conf["y"] + conf["pad"] + conf["line1_size"] + conf["line1_gap"]))
        for index, label in enumerate(labels):
            left = strip_conf["x"] + index * (block_w + gap)
            text_w = probe.textlength(label, font=strip_font)
            add(boxes, group, f"strip.{label}", label, strip_font,
                (left + (block_w - text_w) / 2,
                 strip_conf["y"] + strip_conf["height"] - strip_conf["label_size"] - strip_conf["label_bottom"]))

    conf = style["comparison"]
    label_font = style.font(conf["label_size"], True)
    lines, font, line_h, top, _, _ = _caption_layout(style, copy, probe)
    for group in ("compare_a", "compare_b"):
        add(boxes, group, "left_label", copy["comparison"]["left_label"], label_font,
            (conf["margin"], conf["label_y"]))
        add(boxes, group, "right_label", copy["comparison"]["right_label"], label_font,
            (width // 2 + conf["margin"], conf["label_y"]))
        for index, line in enumerate(lines):
            line_w = probe.textlength(line, font=font)
            add(boxes, group, f"caption.{index}", line, font, ((width - line_w) / 2, top + index * line_h))

    for text, size_i, bold, _, y in _end_rows(style, copy):
        font = style.font(size_i, bold)
        add(boxes, "end", text[:18], text, font, ((width - probe.textlength(text, font=font)) / 2, y))
    return boxes
