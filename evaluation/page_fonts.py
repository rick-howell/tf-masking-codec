"""Computer Modern for the offline HTML pages (notes, PAM viewer).

The faces come from KaTeX (MIT licence, evaluation/fonts/LICENSE-katex.txt).
Pages opened from disk cannot load font files beside them (browsers block
file:// font requests), so the fonts travel inside the page as data URLs.
"""

import base64
from pathlib import Path

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONTS = [("CM Serif", "normal", 400, "cm-main-regular.woff2"),
         ("CM Serif", "italic", 400, "cm-main-italic.woff2"),
         ("CM Serif", "normal", 700, "cm-main-bold.woff2"),
         ("CM Mono", "normal", 400, "cm-mono.woff2")]


def font_faces(font_dir: Path = FONT_DIR) -> str:
    """@font-face rules with the woff2 files embedded."""
    rules = []
    for family, style, weight, fname in FONTS:
        b64 = base64.b64encode((font_dir / fname).read_bytes()).decode("ascii")
        rules.append(f'@font-face{{font-family:"{family}";font-style:{style};font-weight:{weight};'
                     f'font-display:block;src:url(data:font/woff2;base64,{b64}) format("woff2")}}')
    return "\n".join(rules)
