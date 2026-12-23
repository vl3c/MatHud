"""
MatHud Style Utilities Module

CSS validation and styling utilities for mathematical visualization objects.
Provides validation functions for colors, opacity values, and other styling properties.

Key Features:
    - CSS color validation for named colors, hex values, rgb(), rgba(), hsl(), hsla()
    - Opacity value validation (0.0 to 1.0 range)
    - Combined color and opacity validation
    - Comprehensive named color support (HTML/CSS standard colors)

Supported Color Formats:
    - Named colors: Standard CSS color names (red, blue, etc.)
    - Hex colors: #RGB and #RRGGBB formats, with an optional alpha (#RGBA, #RRGGBBAA)
    - Functional colors: rgb(), rgba(), hsl(), hsla(), hwb(), lab(), lch(), oklab(), oklch()

Validation Features:
    - Type safety for opacity values
    - Range checking for opacity (0-1)
    - Format validation for all color types
    - Error handling with descriptive messages

Dependencies:
    - None (pure validation utilities)
"""

from __future__ import annotations

from typing import Optional


class StyleUtils:
    """CSS styling validation utilities for mathematical visualization objects.

    Provides static methods for validating color values, opacity settings, and other
    styling properties used throughout the MatHud canvas system.
    """

    @staticmethod
    def is_valid_css_color(color: str) -> bool:
        """Validates if a string is a valid CSS color.
        Supports named colors, hex colors, rgb(), rgba(), hsl(), and hsla()."""
        # Basic named colors
        if color.lower() in [
            "aliceblue",
            "antiquewhite",
            "aqua",
            "aquamarine",
            "azure",
            "beige",
            "bisque",
            "black",
            "blanchedalmond",
            "blue",
            "blueviolet",
            "brown",
            "burlywood",
            "cadetblue",
            "chartreuse",
            "chocolate",
            "coral",
            "cornflowerblue",
            "cornsilk",
            "crimson",
            "cyan",
            "darkblue",
            "darkcyan",
            "darkgoldenrod",
            "darkgray",
            "darkgrey",
            "darkgreen",
            "darkkhaki",
            "darkmagenta",
            "darkolivegreen",
            "darkorange",
            "darkorchid",
            "darkred",
            "darksalmon",
            "darkseagreen",
            "darkslateblue",
            "darkslategray",
            "darkslategrey",
            "darkturquoise",
            "darkviolet",
            "deeppink",
            "deepskyblue",
            "dimgray",
            "dimgrey",
            "dodgerblue",
            "firebrick",
            "floralwhite",
            "forestgreen",
            "fuchsia",
            "gainsboro",
            "ghostwhite",
            "gold",
            "goldenrod",
            "gray",
            "grey",
            "green",
            "greenyellow",
            "honeydew",
            "hotpink",
            "indianred",
            "indigo",
            "ivory",
            "khaki",
            "lavender",
            "lavenderblush",
            "lawngreen",
            "lemonchiffon",
            "lightblue",
            "lightcoral",
            "lightcyan",
            "lightgoldenrodyellow",
            "lightgray",
            "lightgrey",
            "lightgreen",
            "lightpink",
            "lightsalmon",
            "lightseagreen",
            "lightskyblue",
            "lightslategray",
            "lightslategrey",
            "lightsteelblue",
            "lightyellow",
            "lime",
            "limegreen",
            "linen",
            "magenta",
            "maroon",
            "mediumaquamarine",
            "mediumblue",
            "mediumorchid",
            "mediumpurple",
            "mediumseagreen",
            "mediumslateblue",
            "mediumspringgreen",
            "mediumturquoise",
            "mediumvioletred",
            "midnightblue",
            "mintcream",
            "mistyrose",
            "moccasin",
            "navajowhite",
            "navy",
            "oldlace",
            "olive",
            "olivedrab",
            "orange",
            "orangered",
            "orchid",
            "palegoldenrod",
            "palegreen",
            "paleturquoise",
            "palevioletred",
            "papayawhip",
            "peachpuff",
            "peru",
            "pink",
            "plum",
            "powderblue",
            "purple",
            "rebeccapurple",
            "red",
            "rosybrown",
            "royalblue",
            "saddlebrown",
            "salmon",
            "sandybrown",
            "seagreen",
            "seashell",
            "sienna",
            "silver",
            "skyblue",
            "slateblue",
            "slategray",
            "slategrey",
            "snow",
            "springgreen",
            "steelblue",
            "tan",
            "teal",
            "thistle",
            "tomato",
            "transparent",
            "turquoise",
            "violet",
            "wheat",
            "white",
            "whitesmoke",
            "yellow",
            "yellowgreen",
        ]:
            return True

        # Hex colors
        if color.startswith("#") and len(color) in [4, 5, 7, 9]:  # #RGB or #RRGGBB, each with an optional alpha
            try:
                int(color[1:], 16)
                return True
            except ValueError:
                return False

        if color.lower().startswith(("rgb(", "rgba(", "hsl(", "hsla(", "hwb(", "lab(", "lch(", "oklab(", "oklch(")):
            return True

        return False

    @staticmethod
    def refuse_unknown_color(color: Optional[str]) -> None:
        """Raise ValueError for text that names no CSS color; None and "" mean the default color."""
        if color and not StyleUtils.is_valid_css_color(color.strip()):
            raise ValueError(f"Invalid CSS color: {color}")

    @staticmethod
    def validate_opacity(opacity: float) -> bool:
        """Validates if an opacity value is between 0 and 1"""
        try:
            opacity_val: float = float(opacity)
            return 0 <= opacity_val <= 1
        except (TypeError, ValueError):
            return False

    @staticmethod
    def validate_color_and_opacity(color: Optional[str], opacity: Optional[float]) -> bool:
        """Validates both color and opacity values"""
        if not StyleUtils.is_valid_css_color(color or ""):
            raise ValueError(f"Invalid CSS color: {color}")
        if not StyleUtils.validate_opacity(opacity or 0.0):
            raise ValueError(f"Invalid opacity value: {opacity}. Must be between 0 and 1")
        return True
