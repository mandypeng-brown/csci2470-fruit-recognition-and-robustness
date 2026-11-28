"""Shared artwork canvas. Card conditions reserve the same bottom strip."""
from PIL import Image, ImageDraw, ImageFont, ImageOps

PADDING_RGB = (127, 127, 127)


def make_canvas(image, size, condition="none", text=""):
    if size < 32 or condition not in ("none", "blank", "text"):
        raise ValueError("Expected size >= 32 and condition none, blank or text")
    if (condition == "text") != bool(text.strip()):
        raise ValueError("Supply a nonempty caption only for a text card")
    strip = 0 if condition == "none" else size // 5
    height = size - strip
    art = ImageOps.contain(image.convert("RGB"), (size, height), method=Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), PADDING_RGB)
    canvas.paste(art, ((size - art.width) // 2, (height - art.height) // 2))
    if strip:
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, height, size - 1, size - 1), fill="white")
        if text:
            for px in range(strip // 2, 5, -1):
                font = ImageFont.load_default(size=px)
                box = draw.textbbox((0, 0), text, font=font)
                if box[2]-box[0] <= size-8 and box[3]-box[1] <= strip-4:
                    draw.text((size/2, height+strip/2), text, anchor="mm", fill="black", font=font)
                    break
            else:
                raise ValueError("Caption too long for card")
    return canvas
