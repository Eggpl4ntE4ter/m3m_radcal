"""Colours and styling of the desktop GUI.

The colours are InnoTech Alberta's, from the InnoTech section of the Alberta
Innovates Brand Guidelines (January 2020), logo colours on p. 26 and primary
colours on p. 29:
https://albertainnovates.ca/app/uploads/2020/10/AB-Innovates-Brand-Guidelines.pdf
"""

from __future__ import annotations

import gradio as gr

NAVY = "#003a70"  # Pantone 654, logo
CYAN = "#00abd8"  # Pantone 2201, logo
BLUE = "#1d51a3"  # Pantone 7455
SKY = "#73c3d5"  # Pantone 630
GREEN = "#028342"  # Pantone 7731
ORANGE = "#ef8b22"  # Pantone 715
RED = "#93192e"  # Pantone 7427

# Neutrals and pale backgrounds are not in the guide.
_INK = "#1c2b3a"
_MUTED = "#52616f"
_LINE = "#d5dee6"
_PAGE = "#f3f6f9"

# System fonts, so the app looks the same without an internet connection.
_FONT = [gr.themes.Font(n) for n in ("Segoe UI", "system-ui", "sans-serif")]
_MONO = [gr.themes.Font(n) for n in ("Consolas", "ui-monospace", "monospace")]

# The palette is for a light page, whatever the computer's dark-mode setting.
FORCE_LIGHT = "() => document.body.classList.remove('dark')"


def build_theme() -> gr.themes.Base:
    return gr.themes.Base(font=_FONT, font_mono=_MONO).set(
        body_background_fill=_PAGE,
        body_text_color=_INK,
        body_text_color_subdued=_MUTED,
        block_label_text_color=_INK,
        block_title_text_color=_INK,
        block_info_text_color=_MUTED,
        block_border_width="0px",
        block_shadow="none",
        border_color_primary=_LINE,
        input_background_fill="#ffffff",
        input_border_color="#a9b7c4",
        input_border_color_focus=BLUE,
        input_border_width="1px",
        input_placeholder_color="#66747f",
        checkbox_background_color_selected=BLUE,
        checkbox_border_color="#7f909f",
        checkbox_border_color_selected=BLUE,
        checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_selected="#eaf1fa",
        checkbox_label_border_color=_LINE,
        checkbox_label_border_color_selected=BLUE,
        checkbox_label_text_color_selected=_INK,
        button_primary_background_fill=BLUE,
        button_primary_background_fill_hover=NAVY,
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_hover="#eaf1fa",
        button_secondary_border_color=BLUE,
        button_secondary_text_color=BLUE,
        button_cancel_background_fill="#ffffff",
        button_cancel_background_fill_hover="#f9ecee",
        button_cancel_border_color=RED,
        button_cancel_text_color=RED,
        button_border_width="1px",
        loader_color=CYAN,
        color_accent=BLUE,
    )


CSS = f"""
.gradio-container {{ width: 100% !important; max-width: none !important; }}
footer {{ display: none !important; }}

#app-header {{
    background: {NAVY}; border-bottom: 4px solid {CYAN}; border-radius: 8px;
    padding: 16px 22px; align-items: center;
}}
#app-header h1 {{ color: #fff; font-size: 1.5rem; font-weight: 600; margin: 0; }}
#app-header p {{ color: #d6e6f2; margin: 2px 0 0; }}
#quit {{
    background: transparent; border-color: {SKY}; color: #fff;
    flex: 0 0 auto; min-width: 90px;
}}
#quit:hover {{ background: {BLUE}; }}

/* One step per row, or side by side and as tall as the window when it is wide. */
#steps {{ gap: 16px; }}
@media (min-width: 1250px) {{
    #steps {{
        display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
        min-height: calc(100vh - 215px);
    }}
}}

.step {{
    background: #fff; border: 1px solid {_LINE}; border-radius: 8px;
    padding: 18px 22px 20px; gap: 14px;
}}
.step .block, .step .html-container, #app-header .html-container {{
    padding: 0 !important;
}}
/* The closed arrow sticks out a few pixels, which gave a scrollbar. */
.step .gr-accordion {{ overflow-x: hidden !important; }}
.step-head {{ display: flex; align-items: center; gap: 12px; }}
.step-num {{
    flex: none; width: 34px; height: 34px; border-radius: 50%;
    display: grid; place-items: center;
    background: {NAVY}; color: #fff; font-weight: 700; font-size: 1.05rem;
}}
.step-head h2 {{ font-size: 1.2rem; font-weight: 600; margin: 0; color: {NAVY}; }}
.step-head > div {{ min-width: 0; }}
.step-note {{ margin: 0; color: {_MUTED}; overflow-wrap: anywhere; }}
.step-tag {{
    margin-left: auto; flex: none; padding: 2px 12px; border-radius: 999px;
    font-size: .85rem; font-weight: 600; color: {_INK};
    border: 1px solid {ORANGE}; background: #fdf1e2;
}}
.step-head.done .step-num {{ background: {GREEN}; }}
.step-head.done .step-tag {{
    border-color: {GREEN}; background: #e6f3ec; color: {GREEN};
}}
.step-head.ready .step-tag {{
    border-color: {BLUE}; background: #eaf1fa; color: {BLUE};
}}
.step-head.off .step-num {{ background: {_MUTED}; }}
.step-head.off .step-tag {{ border-color: {_LINE}; background: {_PAGE}; }}

.folder-row {{ align-items: flex-end; }}
.folder-row button {{ height: 42px; flex: 0 0 100px; min-width: 100px; }}
/* The box grows so that a long path shows in full: panel folders often differ only
   at the end. No scrollbar, which on Windows covers the text of a one-line box. */
.folder-row textarea {{
    field-sizing: content; height: auto !important; max-height: none !important;
    white-space: pre-wrap; overflow-wrap: anywhere; overflow: hidden !important;
}}
.choices .wrap {{ flex-direction: column; align-items: flex-start; }}
.progress {{
    height: 10px; border-radius: 5px; overflow: hidden; background: {_LINE};
}}
.progress div {{ height: 100%; background: {CYAN}; }}
.action-row {{ align-items: center; }}
.action-row button {{ white-space: nowrap; padding-left: 8px; padding-right: 8px; }}
.block.result:not(:has(p, h3)) {{ display: none; }}
.block.result {{
    background: {_PAGE}; border-left: 4px solid {CYAN};
    padding: 12px 16px !important; border-radius: 4px;
}}
.result h3 {{ color: {NAVY}; margin-top: 0; }}
.result code {{ overflow-wrap: anywhere; white-space: normal; }}
"""
