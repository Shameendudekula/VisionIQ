"""Original procedural objects for synthetic training. No file or network image sources."""

import io
import math
import random

from PIL import Image, ImageDraw, ImageFont
from visioniq.ml.registry import COCO_CLASS_NAMES

LABELS = tuple(x for x in COCO_CLASS_NAMES if x) + (
    "sunscreen",
    "headset",
    "wrapper",
    "tweezers",
)
COLORS = (
    "#de534b",
    "#4389be",
    "#284563",
    "#3f9472",
    "#e9ab3e",
    "#ab5687",
    "#675fa1",
    "#83b6ba",
    "#ebe9de",
    "#424452",
)
DARK = "#252b36"
WHITE = "#fefcf3"
WOOD = "#ad7243"
GREEN = "#52963e"
GOLD = "#ffca42"
RED = "#de463b"


def object_art(label, rng, style):
    """Render a transparent object on a common 200x200 coordinate system."""
    im = Image.new("RGBA", (200, 200))
    d = ImageDraw.Draw(im)
    c, a = rng.sample(COLORS, 2)

    def rect(x, y, r, b, fill, rad=4, outline=DARK):
        d.rounded_rectangle((x, y, r, b), rad, fill, outline, width=2)

    def oval(x, y, rx, ry, fill, outline=DARK):
        d.ellipse((x - rx, y - ry, x + rx, y + ry), fill, outline, width=2)

    def line(points, fill=DARK, width=5):
        d.line(points, fill, width, joint="curve")

    def poly(points, fill):
        d.polygon(points, fill, outline=DARK, width=2)

    def wheels(xs, y, size):
        for x in xs:
            oval(x, y, size, size, DARK)
            oval(x, y, size * 0.55, size * 0.55, "#a4aeb9")

    def face(x, y, scale):
        for sign in (-1, 1):
            oval(x + sign * scale * 0.38, y, 3, 4, DARK)
        d.arc(
            (x - scale * 0.25, y + 3, x + scale * 0.25, y + scale * 0.45),
            10,
            170,
            DARK,
            2,
        )

    if label == "person":
        skin = rng.choice(("#85482a", "#c58554", "#f6c89a"))
        for s in (-1, 1):
            line([(100 + s * 12, 105), (100 + s * 27, 179)], a, 20)
            line([(100 + s * 27, 179), (100 + s * 38, 179)], DARK, 11)
            line([(100 + s * 20, 61), (100 + s * 45, 95 + s * style * 6)], skin, 14)
        rect(74, 49, 126, 116, c, 15)
        oval(100, 29, 21, 24, skin)
        face(100, 27, 19)
    elif label in ("bicycle", "motorcycle"):
        for x in (47, 153):
            oval(x, 128, 37, 37, None)
            for i in range(10):
                u = math.pi * i / 5
                line(
                    [(x, 128), (x + 34 * math.cos(u), 128 + 34 * math.sin(u))],
                    "#7c8792",
                    2,
                )
            if label == "motorcycle":
                d.ellipse((x - 35, 93, x + 35, 163), outline=DARK, width=10)
        line([(47, 128), (78, 78), (101, 128), (47, 128)], c, 7)
        line([(78, 78), (133, 78), (101, 128), (76, 61)], c, 6)
        line([(153, 128), (124, 48), (145, 48)], DARK, 6)
        line([(62, 61), (88, 61)], DARK, 9)
        if label == "motorcycle":
            rect(58, 61, 133, 91, c, 14)
            oval(100, 107, 26, 23, DARK)
            oval(147, 69, 11, 12, GOLD)
    elif label in ("car", "bus", "train", "truck"):
        if label == "car":
            poly([(25, 100), (59, 62), (135, 62), (163, 98)], c)
            poly([(46, 95), (67, 69), (128, 69), (150, 95)], "#bedce6")
            line([(95, 65), (95, 97)], DARK, 4)
            rect(8, 95, 192, 137, c, 14)
        elif label == "truck":
            rect(6, 42, 128, 136, c)
            rect(129, 75, 187, 136, a, 9)
            rect(141, 82, 181, 106, "#c0e0ec")
        else:
            rect(6, 46, 194, 139, c, 13)
            for x in range(13, 176, 29):
                rect(x, 59, x + 25, 97, "#cef0fc")
            line([(8, 111), (192, 111)], a, 9)
            if label == "train":
                line([(80, 44), (114, 28), (85, 17)], DARK, 4)
                for y in (159, 167):
                    line([(0, y), (200, y)])
            else:
                rect(141, 58, 166, 135, "#646c7b")
        wheels([42, 156] if label != "train" else [30, 57, 143, 170], 138, 18)
        rect(177, 113, 190, 122, GOLD)
    elif label == "airplane":
        poly(
            [
                (94, 47),
                (24, 133),
                (21, 149),
                (93, 114),
                (78, 176),
                (81, 184),
                (101, 170),
                (122, 184),
                (108, 114),
                (180, 149),
                (176, 131),
                (108, 47),
            ],
            c,
        )
        oval(101, 90, 13, 81, WHITE)
        oval(101, 33, 8, 7, DARK)
    elif label == "boat":
        poly([(14, 135), (188, 135), (154, 171), (42, 171)], c)
        line([(99, 132), (99, 12)])
        poly([(92, 24), (92, 125), (23, 125)], WHITE)
        poly([(106, 36), (175, 125), (106, 125)], a)
    elif label == "traffic light":
        rect(66, 8, 134, 192, DARK, 13)
        for y, shade in zip((44, 100, 156), (RED, GOLD, GREEN), strict=True):
            oval(100, y, 23, 23, shade)
    elif label == "fire hydrant":
        rect(61, 56, 139, 178, RED)
        rect(25, 75, 175, 111, RED)
        oval(100, 49, 41, 33, RED)
        for y in (62, 164):
            rect(48, y, 152, y + 12, RED)
        oval(100, 92, 21, 21, RED)
    elif label == "stop sign":
        line([(100, 117), (100, 192)], "#87898d", 11)
        for radius, fill in ((70, WHITE), (64, RED)):
            poly(
                [
                    (
                        100 + radius * math.cos((i + 0.5) * math.pi / 4),
                        76 + radius * math.sin((i + 0.5) * math.pi / 4),
                    )
                    for i in range(8)
                ],
                fill,
            )
        d.text(
            (100, 76),
            "STOP",
            anchor="mm",
            font=ImageFont.load_default(size=34),
            fill=WHITE,
        )
    elif label == "parking meter":
        rect(93, 92, 107, 194, "#878c95")
        rect(55, 10, 145, 117, "#93979b", 36)
        rect(68, 24, 132, 66, WHITE, 17)
        line([(99, 61), (87 + style * 9, 33)], RED, 3)
        rect(83, 83, 117, 91, DARK)
    elif label == "bench":
        for x in (37, 165):
            line([(x, 41), (x, 172)], DARK, 10)
        for y in (51, 78, 118, 136):
            rect(9, y, 191, y + 15, WOOD)
    elif label == "bird":
        oval(92, 112, 57, 37, c)
        oval(143, 76, 26, 27, c)
        poly([(163, 72), (194, 83), (161, 89)], GOLD)
        oval(150, 70, 4, 4, DARK)
        poly([(107, 97), (9, 76), (79, 131)], a)
        for x in (91, 116):
            line([(x, 146), (x, 167), (x + 14, 167)], WOOD, 4)
    elif label in ("cat", "dog", "bear", "teddy bear"):
        fur = ("#c2864d", "#7a5433", "#d6bb92", "#9d978e")[style]
        if label == "cat":
            line([(63, 151), (23, 140), (22, 74), (44, 81)], fur, 13)
        oval(100, 132, 46, 51, fur)
        for x in (58, 142):
            if label == "cat":
                poly([(x - 16, 68), (x, 12), (x + 29, 49)], fur)
            elif label == "dog":
                oval(x, 69, 21, 48, WOOD)
            else:
                oval(x, 41, 22, 22, fur)
            oval(x, 164, 22, 21, fur)
        oval(100, 76, 56, 48, fur)
        oval(100, 91, 24, 18, "#efcc9d")
        face(100, 69, 43)
        oval(100, 83, 7, 5, DARK)
        if label == "teddy bear":
            for x in (44, 156):
                oval(x, 128, 20, 30, fur)
            poly([(71, 110), (129, 136), (129, 110), (71, 136)], RED)
        if label == "cat":
            for x in (19, 181):
                for y in (78, 87, 96):
                    line([(x, y), (100, 88)], DARK, 1)
    elif label in ("horse", "cow", "sheep", "elephant", "zebra", "giraffe"):
        fur = {
            "horse": WOOD,
            "cow": WHITE,
            "sheep": "#eee8d2",
            "elephant": "#88949d",
            "zebra": WHITE,
            "giraffe": "#e7b052",
        }[label]
        for x in (50, 72, 116, 135):
            rect(x - 6, 106, x + 7, 176, fur)
            rect(x - 6, 171, x + 8, 181, DARK)
        line([(37, 88), (22, 104), (16, 147)], fur, 7)
        oval(92, 101, 63, 38, fur)
        if label == "sheep":
            for x in range(47, 136, 18):
                for y in (77, 111):
                    oval(x, y, 21, 23, fur, None)
        y = 31 if label == "giraffe" else 71
        line([(131, 100), (153, y)], fur, 26)
        oval(158, y, 24, 22, DARK if label == "sheep" else fur)
        if label == "elephant":
            oval(135, 76, 25, 32, fur)
            line([(177, 75), (181, 130), (168, 137)], fur, 15)
        if label in ("cow", "giraffe"):
            for x in (146, 168):
                line([(x, y - 12), (x - 4, y - 27)], WOOD, 6)
            for x in (61, 104, 121):
                oval(x, 91 + (x % 3) * 10, 10, 13, WOOD if label == "giraffe" else DARK)
        if label == "zebra":
            for x in range(55, 130, 15):
                line([(x, 76), (x + 12, 125)], DARK, 6)
        if label in ("horse", "zebra"):
            line([(110, 75), (142, 46), (164, 55)], DARK, 10)
            oval(170, 84, 20, 13, fur)
        oval(166, y - 4, 3, 3, DARK if label != "sheep" else WHITE)
    elif label in ("backpack", "handbag", "suitcase"):
        d.arc((64, 12, 136, 109), 180, 360, DARK, 10)
        if label == "backpack":
            rect(39, 36, 161, 185, c, 35)
            rect(53, 102, 147, 172, a, 16)
            line([(59, 122), (142, 122)], WHITE, 3)
        elif label == "handbag":
            poly([(42, 62), (156, 62), (182, 169), (18, 169)], c)
            oval(100, 93, 9, 10, GOLD)
        else:
            rect(13, 57, 187, 171, c, 12)
            for x in (53, 147):
                rect(x - 6, 57, x + 6, 171, WOOD)
    elif label == "umbrella":
        line([(100, 80), (100, 162)])
        d.arc((67, 146, 102, 179), 0, 180, DARK, 5)
        d.pieslice((10, 26, 190, 159), 180, 360, c, DARK, 3)
        d.arc((65, 26, 135, 159), 180, 360, DARK, 3)
    elif label == "tie":
        poly([(70, 15), (130, 15), (113, 50), (87, 50)], c)
        poly([(87, 51), (113, 51), (132, 148), (100, 190), (68, 149)], c)
        for y in (72, 101, 130):
            line([(83, y + 10), (116, y - 7)], a, 8)
    elif label == "frisbee":
        oval(100, 101, 87, 37, c)
        oval(100, 93, 67, 24, a)
    elif label in ("skis", "snowboard", "surfboard", "skateboard"):
        if label == "skis":
            for x in (74, 126):
                rect(x - 12, 7, x + 12, 193, c, 12)
                for y in (90, 121):
                    rect(x - 9, y, x + 9, y + 19, DARK)
        elif label == "surfboard":
            oval(100, 100, 38, 95, c)
            line([(100, 8), (100, 191)], a, 5)
            poly([(101, 124), (117, 156), (101, 171)], WHITE)
        elif label == "snowboard":
            rect(69, 6, 131, 194, c, 27)
            for y in (63, 136):
                rect(80, y - 9, 120, y + 9, a)
        else:
            wheels([51, 149], 123, 13)
            line([(9, 79), (32, 103), (168, 103), (191, 79)], WOOD, 13)
    elif label == "sports ball":
        oval(100, 100, 81, 81, "#e8792d")
        line([(100, 19), (100, 181)])
        line([(19, 100), (181, 100)])
        d.arc((-45, 24, 71, 176), 296, 64, DARK, 5)
        d.arc((129, 24, 245, 176), 116, 244, DARK, 5)
    elif label == "kite":
        poly([(100, 9), (167, 64), (100, 151), (33, 64)], c)
        line([(100, 9), (100, 151), (128, 172), (92, 192)], DARK, 3)
        line([(33, 64), (167, 64)], DARK, 3)
    elif label == "baseball bat":
        line([(38, 165), (113, 86)], WOOD, 15)
        line([(111, 89), (168, 31)], WOOD, 33)
        oval(169, 30, 16, 16, WOOD)
        line([(20, 154), (46, 181)], WOOD, 9)
    elif label == "baseball glove":
        for i in range(4):
            rect(63 + 25 * i, 32 + abs(i - 1) * 11, 87 + 25 * i, 138, WOOD, 12)
        oval(107, 128, 56, 48, WOOD)
        line([(67, 143), (35, 72)], WOOD, 29)
        oval(88, 94, 32, 32, WHITE)
        d.arc((68, 68, 109, 120), 290, 70, RED, 3)
    elif label == "tennis racket":
        oval(100, 68, 54, 60, None)
        for t in range(-32, 33, 8):
            line([(100 + t, 26), (100 + t, 110)], DARK, 1)
            line([(60, 68 + t), (140, 68 + t)], DARK, 1)
        line([(64, 114), (100, 147), (136, 114)], c, 9)
        line([(100, 144), (100, 190)], DARK, 14)
    elif label in ("bottle", "vase", "wine glass"):
        if label == "bottle":
            rect(84, 11, 116, 69, c)
            rect(61, 56, 139, 189, c, 20)
            rect(61, 88, 139, 150, WHITE)
            rect(82, 9, 118, 22, a)
        elif label == "vase":
            poly([(64, 19), (136, 19), (122, 75), (78, 75)], c)
            oval(100, 119, 63, 69, c)
            oval(100, 20, 36, 7, DARK)
            line([(50, 132), (148, 132)], a, 11)
        else:
            line([(100, 102), (100, 176)], "#a0aec0", 7)
            oval(100, 177, 49, 7, "#adbcc9")
            d.chord((49, -21, 151, 121), 325, 215, "#afc5d0", DARK, width=3)
            d.chord((54, 4, 146, 116), 0, 180, "#751626")
    elif label == "cup":
        oval(151, 103, 36, 35, None)
        d.ellipse((118, 70, 187, 136), outline=c, width=11)
        rect(32, 47, 146, 165, c, 20)
        oval(89, 52, 56, 14, WOOD)
    elif label in ("fork", "knife", "spoon"):
        rect(91, 80, 109, 190, "#a4b0ba", 8)
        if label == "spoon":
            oval(100, 48, 32, 42, "#c7cdd6")
        elif label == "knife":
            poly([(91, 111), (74, 55), (109, 8), (109, 111)], "#b8c2c7")
        else:
            for x in (76, 92, 108, 124):
                line([(x, 13), (x, 58), (100, 87)], DARK, 7)
    elif label in ("bowl", "sink", "toilet"):
        if label == "toilet":
            rect(28, 26, 76, 108, WHITE)
            rect(65, 118, 119, 178, WHITE)
        if label == "sink":
            line([(84, 87), (84, 29), (122, 29), (122, 53)], DARK, 10)
            rect(16, 87, 184, 158, WHITE, 23)
        else:
            d.chord(
                (24, 26, 176, 154),
                0,
                180,
                c if label == "bowl" else WHITE,
                DARK,
                width=3,
            )
        oval(100, 91, 76, 17, "#b6c8d4")
    elif label == "banana":
        d.arc((14, 1, 184, 166), 5, 157, GOLD, 37)
        line([(162, 89), (180, 65)], WOOD, 12)
    elif label in ("apple", "orange"):
        oval(100, 108, 67, 67, RED if label == "apple" else "#ff8d19")
        if label == "apple":
            oval(72, 81, 36, 36, RED, None)
            line([(98, 53), (112, 20)], WOOD, 8)
        oval(82, 29, 25, 11, GREEN)
    elif label in ("sandwich", "hot dog"):
        if label == "hot dog":
            rect(12, 65, 188, 140, "#f1b666", 34)
            rect(7, 84, 193, 119, "#bf4f2e", 18)
            line([(25 + 15 * i, 94 + (i % 2) * 14) for i in range(11)], GOLD, 5)
        else:
            for y, col in ((94, "#edcc92"), (81, GREEN), (69, RED), (49, "#f7d8a1")):
                poly([(18, y + 53), (89, y - 12), (181, y + 55)], col)
    elif label == "broccoli":
        line([(100, 173), (100, 74)], GREEN, 24)
        for x, y in [(55, 95), (145, 92), (100, 49), (97, 89)]:
            oval(x, y, 36, 34, "#29864b")
    elif label == "carrot":
        for x in (65, 103, 136):
            line([(100, 63), (x, 14)], GREEN, 13)
        poly([(60, 53), (140, 53), (98, 190)], "#ee852f")
        for y in (70, 91, 115):
            line([(85, y), (112, y)], WOOD, 2)
    elif label == "pizza":
        poly([(20, 50), (178, 50), (98, 186)], GOLD)
        line([(18, 46), (181, 46)], WOOD, 23)
        for x, y in ((62, 81), (132, 77), (100, 126)):
            oval(x, y, 13, 13, RED)
    elif label == "donut":
        oval(100, 102, 79, 67, WOOD)
        oval(100, 95, 71, 56, "#f993ab")
        oval(100, 95, 23, 20, (0, 0, 0, 0))
        for i in range(25):
            t = i * math.pi / 12
            x, y = 100 + 52 * math.cos(t), 95 + 40 * math.sin(t)
            line([(x - 4, y), (x + 3, y + 4)], rng.choice(COLORS), 3)
    elif label == "cake":
        rect(29, 78, 171, 166, "#e9c396")
        rect(29, 108, 171, 120, WHITE)
        oval(100, 80, 71, 17, "#fad1df")
        for x in (66, 99, 132):
            line([(x, 72), (x, 43)], c, 8)
            oval(x, 33, 5, 10, GOLD)
    elif label in ("chair", "couch", "bed", "dining table"):
        for x in (47, 153):
            line([(x, 108), (x, 176)], WOOD, 11)
        if label == "chair":
            rect(39, 23, 161, 104, WOOD, 11)
            rect(30, 99, 170, 125, c)
        elif label == "couch":
            rect(13, 54, 187, 152, c, 25)
            for x in (12, 160):
                rect(x, 91, x + 28, 157, a, 11)
            rect(41, 104, 159, 141, c)
        elif label == "bed":
            rect(10, 55, 26, 161, WOOD)
            rect(23, 87, 191, 138, WHITE)
            oval(49, 83, 23, 13, WHITE)
            rect(72, 87, 191, 138, c)
        else:
            rect(10, 89, 190, 115, WOOD)
            poly([(10, 89), (41, 47), (159, 47), (190, 89)], "#d29a68")
    elif label == "potted plant":
        for x, y in ((46, 63), (148, 54), (99, 23), (145, 98), (58, 93)):
            line([(100, 126), (x, y)], GREEN, 5)
            oval(x, y, 24, 16, GREEN)
        poly([(40, 117), (160, 117), (139, 182), (61, 182)], WOOD)
    elif label in ("tv", "laptop"):
        rect(14, 32, 186, 142, DARK, 8)
        rect(22, 40, 178, 134, c)
        if label == "laptop":
            poly([(14, 143), (186, 143), (196, 169), (4, 169)], "#a1a8b2")
        else:
            line([(100, 141), (100, 167)], DARK, 13)
            line([(53, 169), (147, 169)], DARK, 7)
    elif label == "mouse":
        oval(100, 103, 54, 81, c)
        line([(100, 23), (100, 91)], DARK, 3)
        line([(50, 91), (150, 91)], DARK, 3)
        oval(100, 59, 6, 14, DARK)
    elif label in ("remote", "cell phone", "keyboard"):
        if label == "cell phone":
            rect(49, 9, 151, 191, DARK, 15)
            rect(54, 24, 146, 173, c)
            oval(100, 181, 5, 5, WHITE)
            for i in range(12):
                rect(
                    64 + i % 3 * 26,
                    36 + i // 3 * 26,
                    80 + i % 3 * 26,
                    52 + i // 3 * 26,
                    rng.choice(COLORS),
                )
        elif label == "remote":
            rect(66, 9, 134, 191, DARK, 14)
            for i in range(21):
                oval(81 + i % 3 * 19, 28 + i // 3 * 23, 6, 6, RED if i == 0 else WHITE)
        else:
            rect(7, 56, 193, 143, DARK)
            for i in range(60):
                rect(
                    13 + i % 12 * 15,
                    62 + i // 12 * 15,
                    25 + i % 12 * 15,
                    74 + i // 12 * 15,
                    WHITE,
                    1,
                )
    elif label in ("microwave", "oven", "toaster", "refrigerator"):
        if label == "microwave":
            rect(9, 53, 191, 156, WHITE)
            rect(19, 63, 143, 147, DARK)
            for y in (78, 110, 132):
                oval(165, y, 8, 7, c)
        elif label == "oven":
            rect(33, 22, 167, 182, "#bbbcc4")
            rect(44, 79, 156, 161, DARK)
            for x in (54, 85, 116, 147):
                oval(x, 48, 9, 9, WHITE)
            line([(52, 91), (148, 91)], WHITE)
        elif label == "toaster":
            for x in (49, 107):
                rect(x, 46, x + 46, 101, "#ce9e63", 10)
            rect(20, 83, 180, 158, c, 18)
            oval(144, 119, 12, 12, WHITE)
        else:
            rect(43, 7, 157, 193, WHITE, 12)
            line([(44, 69), (156, 69)])
            for y in (33, 83):
                line([(61, y), (61, y + 23)])
    elif label == "book":
        rect(39, 22, 161, 177, c)
        rect(45, 154, 161, 172, WHITE)
        line([(54, 25), (54, 155)])
        rect(74, 54, 140, 99, a)
    elif label == "clock":
        oval(100, 100, 84, 84, WHITE)
        for i in range(1, 13):
            t = i * math.pi / 6
            d.text(
                (100 + 67 * math.sin(t), 100 - 67 * math.cos(t)),
                str(i),
                font=ImageFont.load_default(size=17),
                anchor="mm",
                fill=DARK,
            )
        line([(67, 72), (100, 100), (139, 66 + style * 10)], DARK, 7)
    elif label == "scissors":
        line([(54, 150), (150, 19)], DARK, 9)
        line([(146, 150), (48, 19)], DARK, 9)
        for x in (49, 151):
            oval(x, 151, 27, 34, c)
            oval(x, 151, 16, 21, (0, 0, 0, 0))
    elif label == "hair drier":
        rect(118, 95, 148, 185, c)
        poly([(18, 55), (129, 31), (153, 111), (18, 94)], c)
        oval(138, 72, 44, 44, c)
        oval(138, 72, 30, 30, DARK)
        for y in range(53, 99, 9):
            line([(119, y), (156, y)], WHITE, 2)
    elif label == "toothbrush":
        rect(87, 39, 106, 192, c, 9)
        for y in range(17, 68, 5):
            line([(103, y), (137, y)], WHITE, 4)
        rect(86, 12, 106, 72, c, 5)
    elif label == "sunscreen":
        poly([(43, 16), (157, 16), (138, 162), (62, 162)], rng.choice((GOLD, c, WHITE)))
        rect(62, 162, 138, 187, a)
        oval(100, 69, 28, 28, "#ff8822")
        d.text(
            (100, 121),
            rng.choice(("SPF 30", "50+", "UV")),
            font=ImageFont.load_default(size=19),
            fill=DARK,
            anchor="mm",
        )
    elif label == "headset":
        d.arc((23, 17, 177, 186), 160, 380, DARK, 15)
        for x in (34, 166):
            rect(x - 22, 97, x + 22, 168, c, 19)
            oval(x, 132, 11, 24, DARK)
        if style % 2:
            line([(166, 159), (147, 179), (111, 181)], DARK, 6)
    elif label == "wrapper":
        rect(13, 53, 187, 147, c, 1)
        for x in (18, 23, 28, 172, 177, 182):
            line([(x, 56), (x, 142)], WHITE, 2)
        poly([(32, 136), (73, 54), (143, 55), (114, 143)], a)
    elif label == "tweezers":
        line([(62, 17), (98, 181), (140, 17)], "#a1afb3", 14)
        line([(62, 17), (98, 181), (140, 17)], DARK, 3)
    else:
        raise ValueError(f"No drawing for {label}")
    return im.crop(im.getbbox())


SPLITS = {"train": 16, "validation": 4, "test": 8}


def scenes(split):
    """Shuffle layouts independently per split. Each object has one visible box."""
    rng = random.Random("viq-objects-v1/" + split)
    for variant in range(SPLITS[split]):
        labels = list(LABELS)
        rng.shuffle(labels)
        for start in range(0, len(labels), 4):
            bg = Image.new(
                "RGB",
                (384, 384),
                rng.choice(
                    (
                        "#ede5db",
                        "#bacada",
                        "#937f79",
                        "#7c8e9f",
                        "#dadada",
                        "#c7ac87",
                        "#617883",
                    )
                ),
            )
            d = ImageDraw.Draw(bg, "RGBA")
            for _ in range(12):
                x, y = rng.randint(-42, 350), rng.randint(-66, 350)
                d.rectangle(
                    (x, y, x + rng.randint(10, 165), y + rng.randint(15, 240)),
                    fill=tuple(
                        [rng.randint(5, 245) for _ in range(3)] + [rng.randint(7, 45)]
                    ),
                )
            boxes = []
            for cell, label in enumerate(labels[start : start + 4]):
                style = (
                    variant % 2
                    if split == "train"
                    else 2
                    if split == "validation"
                    else 3
                )
                obj = object_art(label, rng, style)
                if rng.random() < 0.5:
                    obj = obj.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                obj = obj.rotate(
                    rng.uniform(-22, 22), Image.Resampling.BICUBIC, expand=True
                )
                obj = obj.crop(obj.getbbox())
                aspect = rng.uniform(0.78, 1.22)
                scale = rng.randint(96, 179) / max(obj.width * aspect, obj.height)
                w, h = round(obj.width * scale * aspect), round(obj.height * scale)
                obj = obj.resize((w, h), Image.Resampling.LANCZOS)
                x = 192 * (cell % 2) + rng.randint(0, 192 - w)
                y = 192 * (cell // 2) + rng.randint(0, 192 - h)
                bg.paste(obj, (x, y), obj)
                boxes.append((LABELS.index(label), x, y, x + w, y + h))
            buf = io.BytesIO()
            bg.save(buf, "JPEG", quality=rng.randint(72, 94))
            yield Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), boxes
