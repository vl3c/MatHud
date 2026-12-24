"""
MatHud Client-Side Constants Configuration

Global configuration values for the mathematical canvas visualization system.
Defines styling, interaction thresholds, and performance parameters for consistent behavior.

Categories:
    - Visual Styling: Point sizes, colors, fonts
    - User Interaction: Click thresholds, zoom factors
    - Angle Visualization: Arc display and text positioning
    - AI Interface: Timeouts, image limits
    - Action Trace Collector: Trace storage limits
    - Performance: Event throttling for smooth interactions

Dependencies:
    - None (pure configuration module)
"""

from __future__ import annotations

from typing import Dict

# ===== VISUAL STYLING CONSTANTS =====
# Default appearance settings for canvas elements
default_point_size: int = 2
default_color: str = "black"
default_area_fill_color: str = "lightblue"
default_area_opacity: float = 0.3
default_closed_shape_resolution: int = 96
closed_shape_resolution_minimum: int = 16
default_font_size: int = 16
default_font_family: str = "Inter, sans-serif"
point_label_font_size: float = default_font_size * 5 / 8  # 5/8 ratio for readable point labels
default_label_font_size: float = default_font_size * 0.875
label_min_screen_font_px: float = 0.0
label_vanish_threshold_px: float = 2.0
label_text_max_length: int = 160
label_line_wrap_threshold: int = 40
default_label_rotation_degrees: float = 0.0
successful_call_message: str = "Call successful!"
# Results of history and delete tools that changed nothing (they returned False).
nothing_to_undo_message: str = "Nothing to undo: the undo history is empty."
nothing_to_redo_message: str = "Nothing to redo: there is no undone change to restore."
nothing_deleted_message: str = "Error: nothing was deleted; no matching object exists on the canvas."

# ===== RETIRED AI TOOLS =====
# The delete tools that delete_object replaced, with its object_type for each. A model can still
# name one: saved conversations hold calls to them, and create_circle suggests delete_circle.
RETIRED_DELETE_TOOLS: Dict[str, str] = {
    "delete_point": "point",
    "delete_segment": "segment",
    "delete_vector": "vector",
    "delete_polygon": "polygon",
    "delete_circle": "circle",
    "delete_circle_arc": "circle_arc",
    "delete_ellipse": "ellipse",
    "delete_label": "label",
    "delete_angle": "angle",
    "delete_function": "function",
    "delete_piecewise_function": "function",
    "delete_parametric_function": "function",
    "delete_polar_function": "function",
    "delete_implicit_curve": "function",
    "delete_colored_area": "colored_area",
    "delete_graph": "graph",
    "delete_plot": "plot",
    "delete_parameter": "parameter",
}

# ===== USER INTERACTION CONSTANTS =====
# Timing and behavior thresholds for user interactions
double_click_threshold_s: float = 0.2  # Maximum time between clicks for double-click detection

# ===== ANGLE VISUALIZATION CONSTANTS =====
# Specialized settings for angle display and measurement
DEFAULT_ANGLE_COLOR: str = "blue"
DEFAULT_ANGLE_ARC_SCREEN_RADIUS: int = 15  # Arc radius in pixels for angle indicators
DEFAULT_ANGLE_TEXT_ARC_RADIUS_FACTOR: float = 1.8  # Text positioning relative to arc radius

# ===== CIRCLE ARC VISUALIZATION CONSTANTS =====
DEFAULT_CIRCLE_ARC_COLOR: str = default_color
DEFAULT_CIRCLE_ARC_STROKE_WIDTH: float = 2.0
DEFAULT_CIRCLE_ARC_RADIUS_SCALE: float = 1.0

# ===== ZOOM AND NAVIGATION CONSTANTS =====
# Scaling factors for canvas zoom operations
zoom_in_scale_factor: float = 1.1  # 10% increase per zoom in action
zoom_out_scale_factor: float = 1 / zoom_in_scale_factor  # exact inverse so in/out cycles do not drift
# The view a new, cleared or reset canvas shows: at least -10 to 10 on both axes, centered on the origin
STARTING_VIEW_HALF_RANGE: float = 10.0

# ===== RENDERER SELECTION =====
# Default rendering backend used by Canvas when none is specified
DEFAULT_RENDERER_MODE: str = "canvas2d"  # other option: "svg"

# ===== AI INTERFACE CONSTANTS =====
# Timeouts and limits for AI communication
AI_RESPONSE_TIMEOUT_MS: int = 60000  # Timeout for AI responses (60 seconds)
REASONING_TIMEOUT_MS: int = 300000  # Extended timeout for reasoning models (5 minutes)
MAX_ATTACHED_IMAGES: int = 5  # Maximum number of images per message
IMAGE_SIZE_WARNING_BYTES: int = 10 * 1024 * 1024  # Warning threshold for image size (10MB)

# ===== WORKSPACE CHAT PERSISTENCE CONSTANTS =====
# Client-side caps for the chat saved with a workspace. They match the server's
# authoritative caps in server/config.py, so the client never sends more than is kept.
MAX_SAVED_CHAT_MESSAGES: int = 200  # Oldest messages are dropped first
MAX_SAVED_CHAT_MESSAGE_CHARS: int = 20000  # Longer messages are cut off
MAX_SAVED_CHAT_TOTAL_CHARS: int = 400000  # Oldest messages are dropped until the chat fits
MAX_SAVED_CHAT_TOOL_ENTRIES: int = 30  # Compact tool-call entries kept per assistant message
MAX_SAVED_CHAT_STEPS: int = 8  # Sentences kept of an explanation
MAX_SAVED_CHAT_STEP_CHARS: int = 300  # Of one sentence, and of the explanation's title

# ===== ACTION TRACE COLLECTOR CONSTANTS =====
# Limits for the action trace storage system
MAX_TRACES: int = 100  # Maximum number of traces kept in FIFO store
MAX_RESULT_STR_LEN: int = 500  # Truncation length for result strings in exports
