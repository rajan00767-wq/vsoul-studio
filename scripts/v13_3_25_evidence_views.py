"""Lay out the four case pairs at full-frame scale and as enlarged review crops."""

from PIL import Image, ImageDraw, ImageFont, ImageOps

from v13_3_25_batch import CASES, DEST

VIEWS = (
    ("Original", "original.png"), ("Actual flat-lay", "uniform_reference.png"),
    ("Raw FASHN", "raw.png"), ("Alpha", "foreground_alpha.png"),
    ("White master", "white_master.png"), ("Passport", "passport_35x45.png"),
)


def load(path):
    with Image.open(path) as image:
        if image.mode == "I;16":
            return image.point(lambda value: value / 257).convert("RGB")
        return image.convert("RGB")


def paste_cell(sheet, title, image, x, y, width, height):
    draw = ImageDraw.Draw(sheet)
    draw.text((x + 8, y + 6), title, fill="#222222", font=ImageFont.load_default(size=16))
    if image is None:
        draw.text((x + 8, y + 30), "Unavailable", fill="#63352d")
        return
    view = ImageOps.contain(image, (width - 14, height - 34), Image.Resampling.LANCZOS)
    sheet.paste(view, (x + (width - view.width) // 2, y + 28))


def main():
    width, height = 245, 310
    sheet = Image.new("RGB", (width * len(VIEWS), height * len(CASES)), "#f4f4f4")
    for row, case in enumerate(CASES):
        directory = DEST / case
        for col, (title, filename) in enumerate(VIEWS):
            path = directory / filename
            paste_cell(sheet, f"{case[6:14]} {title}", load(path) if path.is_file() else None,
                       col * width, row * height, width, height)
        crops = Image.new("RGB", (1170, 630), "#f4f4f4")
        for col, (title, filename) in enumerate(VIEWS[i] for i in (0, 2, 4)):
            path = directory / filename
            if not path.is_file():
                continue
            image = load(path)
            for index, (label, box) in enumerate((
                ("Face and hair margins", (.12, .03, .88, .66)),
                ("Neck, collar and visible placket", (.15, .49, .85, .96)),
            )):
                region = image.crop(tuple(round(a * b) for a, b in zip(box, image.size * 2)))
                paste_cell(crops, f"{title} · {label}", region, col * 390, index * 315, 390, 315)
        if directory.is_dir():
            crops.save(directory / "enlarged_comparisons.png")
    sheet.save(DEST / "photographic_contact_sheet.png")


if __name__ == "__main__":
    main()
