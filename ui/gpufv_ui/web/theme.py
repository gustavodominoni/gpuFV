"""Visual style: a compact, neutral-grey desktop-application look (in the
spirit of Fluent / STAR-CCM+ / COMSOL), light and dark.

Chart colours follow a validated categorical palette (fixed order, never
cycled) with separate light and dark steps; status colours are reserved for
run states and always come with an icon and a label.
"""

from __future__ import annotations

FONT = '"Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif'
MONO = '"Cascadia Mono", "Cascadia Code", Consolas, "DejaVu Sans Mono", "Liberation Mono", monospace'

# Categorical series colours (slot order is part of the CVD-safety design)
SERIES = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"],
}

CHART = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
              "grid": "#e1e0d9", "axis": "#c3c2b7", "tooltip_bg": "#ffffff", "tooltip_border": "#c3c2b7"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835", "tooltip_bg": "#232325", "tooltip_border": "#383835"},
}

# Colour maps for field previews (low -> high); the first one is the default
COLORMAPS = {
    "Blue": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    "Inferno": ["#000004", "#1f0c48", "#550f6d", "#88226a", "#ba3655", "#e35933", "#f98e09", "#f9cb35", "#fcffa4"],
    "Viridis": ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"],
    "Plasma": ["#0d0887", "#4c02a1", "#7e03a8", "#a92395", "#cc4778", "#e56b5d", "#f89540", "#fdc527", "#f0f921"],
    "Magma": ["#000004", "#1c1044", "#4f127b", "#812581", "#b5367a", "#e55964", "#fb8761", "#fec287", "#fcfdbf"],
    "Cividis": ["#00224e", "#123570", "#3b496c", "#575d6d", "#707173", "#8a8779", "#a69d75", "#c4b56c", "#e4cf5b",
                "#fee838"],
    "Turbo": ["#30123b", "#4662d7", "#36aaf9", "#1ae4b6", "#72fe5e", "#c8ef34", "#faba39", "#f66b19", "#ca2a04",
              "#7a0403"],
    "Rainbow": ["#0000ff", "#00a2ff", "#00ffd0", "#3cff00", "#f2ff00", "#ff9d00", "#ff0000"],
    "Jet": ["#00007f", "#0000ff", "#007fff", "#00ffff", "#7fff7f", "#ffff00", "#ff7f00", "#ff0000", "#7f0000"],
    "Cool-warm": ["#3b4cc0", "#688aef", "#9abbff", "#c9d8ef", "#dddddd", "#f2cbb7", "#f7a889", "#e36a53", "#b40426"],
    "Blue-red": ["#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d",
                 "#b2182b", "#67001f"],        # RdBu reversed: blue low, red high
    "Grey": ["#000000", "#404040", "#808080", "#bfbfbf", "#ffffff"],
    # white (or near white) at the low end: cold metal fades into a light page, the hot part stands out
    "White-red": ["#fff5f0", "#fee0d2", "#fcbba1", "#fc9272", "#fb6a4a", "#ef3b2c", "#cb181d", "#a50f15", "#67000d"],
    "White-yellow-red": ["#ffffff", "#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c", "#fc4e2a", "#e31a1c",
                         "#bd0026", "#800026"],
    "White-blue": ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"],
    "White-heat": ["#ffffff", "#fff2a0", "#ffd34d", "#ff9f1a", "#e85d04", "#b5280d", "#6e0e0a", "#1a0000"],
    "White-rainbow": ["#ffffff", "#b4c8ff", "#3c64ff", "#00b4ff", "#00dc8c", "#b4f000", "#ffc800", "#ff6400",
                      "#d20000", "#780000"],
    # a welding temperature scale: light grey, through a grey-pink to dark red, red, orange, yellow, white at the
    # top (values above a fixed range then show white)
    "Grey-heat": ["#e1e1e1", "#cdcdcd", "#b8b8b8", "#b29ba2", "#ac7c8c", "#8b4048", "#6a0203", "#740000", "#810000",
                 "#8e0000", "#9a0000", "#a60000", "#b30000", "#c00000", "#cc0000", "#d80000", "#e50000", "#f10000",
                 "#fe0000", "#ff3800", "#ff7700", "#ffb700", "#fff600", "#ffff6f", "#ffffff"],
}
COLORMAP_ALIASES = {"Blue (sequential)": "Blue", "Rainbow (classic CFD)": "Rainbow", "RdBu": "Blue-red",
                    "Gray": "Grey", "Coolwarm": "Cool-warm"}


def colormap_name(name: str | None) -> str:
    """A stored colour-map name (old names with '(...)' too) -> a key of COLORMAPS (else the default)."""
    name = COLORMAP_ALIASES.get(name or "", name or "")
    if name not in COLORMAPS:
        name = COLORMAP_ALIASES.get(name.split(" (")[0], name.split(" (")[0])
    return name if name in COLORMAPS else next(iter(COLORMAPS))

STATUS = {   # state -> (icon, css class)
    "running": ("play_circle", "st-run"),
    "replay": ("replay_circle_filled", "st-run"),
    "finished": ("check_circle", "st-good"),
    "stopped": ("pause_circle", "st-warn"),
    "failed": ("error", "st-crit"),
    "new": ("radio_button_unchecked", "st-muted"),
    "nolog": ("description", "st-muted"),
    "unknown": ("help", "st-muted"),
}

CSS = r"""
:root {
  --gf-font: FONT_STACK;
  --gf-mono: MONO_STACK;
  --gf-frame: #dfe1e4;
  --gf-panel: #f4f5f6;
  --gf-surface: #fcfcfb;
  --gf-head: #e6e8eb;
  --gf-head2: #eceef0;
  --gf-border: #bfc3c9;
  --gf-border-soft: #d6d9dd;
  --gf-text: #1c1e21;
  --gf-text2: #4d5056;
  --gf-muted: #7b7f86;
  --gf-accent: #2a78d6;
  --gf-accent-ink: #1c5cab;
  --gf-sel: #d3e3f7;
  --gf-hover: #e7ebf0;
  --gf-title: #2b2e33;
  --gf-title-text: #e9eaec;
  --gf-title-muted: #a9adb4;
  --gf-input: #ffffff;
  --gf-good: #0ca30c;
  --gf-warn: #b87a00;
  --gf-crit: #d03b3b;
  --gf-code: #f0f1f3;
  --gf-err-bg: #fbe6e6;
  --gf-warn-bg: #fdf3dc;
  --gf-diff-add: #e3f4e3;
  --gf-diff-del: #fbe6e6;
  --gf-metal: #b4bfcc;
  --gf-metalB: #d2bc92;
  --gf-gas: #eef3f9;
  --gf-mesh: rgba(40, 52, 70, .16);
  --gf-beam: #eb6834;
}
body.body--dark {
  --gf-frame: #101113;
  --gf-panel: #1b1c1f;
  --gf-surface: #1a1a19;
  --gf-head: #24262a;
  --gf-head2: #202226;
  --gf-border: #3a3d43;
  --gf-border-soft: #2e3035;
  --gf-text: #e4e5e7;
  --gf-text2: #b6b9bf;
  --gf-muted: #858991;
  --gf-accent: #3987e5;
  --gf-accent-ink: #86b6ef;
  --gf-sel: #22384f;
  --gf-hover: #262a30;
  --gf-title: #0c0d0f;
  --gf-title-text: #e4e5e7;
  --gf-title-muted: #8e939a;
  --gf-input: #141517;
  --gf-good: #2fbf2f;
  --gf-warn: #fab219;
  --gf-crit: #e66767;
  --gf-code: #141517;
  --gf-err-bg: #3a1d1d;
  --gf-warn-bg: #3a3017;
  --gf-diff-add: #17301a;
  --gf-diff-del: #3a1d1d;
  --gf-metal: #4b5666;
  --gf-metalB: #6e5c3d;
  --gf-gas: #1d242d;
  --gf-mesh: rgba(220, 228, 240, .13);
  --gf-beam: #f07a45;
}
html, body { height: 100%; overflow: hidden; }
body { font-family: var(--gf-font); font-size: 12px; color: var(--gf-text); background: var(--gf-frame); }
.q-layout, .q-page-container, .q-page { min-height: 0 !important; }
.nicegui-content { padding: 0 !important; gap: 0 !important; height: 100%; }
.q-field__native, .q-field__input, .q-item__label, .q-tab__label, .q-btn, .q-table { font-family: var(--gf-font); }

/* ---- title bar, menus, toolbar ------------------------------------------- */
.gf-header { background: var(--gf-title) !important; color: var(--gf-title-text); padding: 0 !important; gap: 0 !important;
  box-shadow: none; flex-direction: column !important; align-items: stretch !important; flex-wrap: nowrap !important; }
.gf-header > .q-header { padding: 0; }
.gf-titlebar { height: 32px; padding: 0 8px; gap: 2px; align-items: center; flex-wrap: nowrap; }
.gf-brand { font-weight: 600; font-size: 13px; letter-spacing: .3px; margin-right: 10px; display: flex;
  align-items: center; gap: 6px; white-space: nowrap; }
.gf-brand .mark { width: 16px; height: 16px; border-radius: 3px;
  background: linear-gradient(135deg, #3987e5 0%, #1c5cab 55%, #eb6834 100%); }
.gf-brand .sub { color: var(--gf-title-muted); font-weight: 400; font-size: 11.5px; }
.gf-menu-btn { color: var(--gf-title-text) !important; font-size: 12px !important; text-transform: none !important;
  padding: 0 8px !important; min-height: 26px !important; border-radius: 3px; }
.gf-menu-btn:hover { background: rgba(255,255,255,.08); }
.q-btn.gf-menu-btn { color: var(--gf-title-text) !important; }
.q-btn.gf-tb { color: var(--gf-text2) !important; }
.q-btn.gf-tb:hover { color: var(--gf-text) !important; }
.gf-casebox { min-width: 300px; max-width: 460px; margin-left: 12px; }
.gf-casebox .q-field__control { min-height: 24px !important; height: 24px; background: rgba(255,255,255,.08) !important;
  border-radius: 3px; padding: 0 6px; }
.gf-casebox .q-field__native, .gf-casebox .q-field__input, .gf-casebox .q-select__dropdown-icon
  { color: var(--gf-title-text) !important; min-height: 24px !important; padding: 0 !important; font-size: 12px; }
.gf-casebox .q-field__control:before, .gf-casebox .q-field__control:after { display: none; }
.gf-title-chip { font-size: 11px; padding: 1px 8px; border-radius: 10px; border: 1px solid rgba(255,255,255,.18);
  display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; cursor: default; }
.gf-dry { background: #6b4d00; color: #ffe2a3; border-color: #9a7000; cursor: pointer; }
.gf-live { background: #1d4d1d; color: #c8f0c8; border-color: #2f7a2f; cursor: pointer; }
.gf-toolbar { height: 30px; background: var(--gf-head); border-bottom: 1px solid var(--gf-border); color: var(--gf-text);
  padding: 0 6px; gap: 1px; align-items: center; flex-wrap: nowrap; overflow-x: auto; overflow-y: hidden;
  scrollbar-width: thin; }
.gf-toolbar > * { flex-shrink: 0; }
.gf-toolbar .sep { width: 1px; height: 18px; background: var(--gf-border); margin: 0 5px; }
.gf-tb { color: var(--gf-text2) !important; min-height: 24px !important; min-width: 26px !important; padding: 0 5px !important;
  border-radius: 3px; text-transform: none !important; font-size: 12px !important; }
.gf-tb:hover { background: var(--gf-hover); color: var(--gf-text) !important; }
.gf-tb .q-icon { font-size: 17px; }
.gf-tb.lbl { padding: 0 8px 0 5px !important; }
.gf-tb.lbl .q-icon { margin-right: 4px; }
.gf-tb.danger .q-icon { color: var(--gf-crit); }
.gf-tb.go .q-icon { color: var(--gf-good); }
.gf-tb.warn .q-icon { color: var(--gf-warn); }
.gf-tb.on { background: var(--gf-hover); color: var(--gf-text) !important; box-shadow: inset 0 -2px 0 var(--gf-accent); }
.gf-tb-menu .gf-props-sec { margin-top: 4px; }
.gf-palette { margin-top: 70px; padding: 8px !important; }
.gf-palette-list { max-height: 420px; overflow-y: auto; margin-top: 6px; }
.gf-pal-item { display: flex; align-items: center; gap: 8px; padding: 5px 8px; border-radius: 3px; cursor: pointer;
  font-size: 12.5px; color: var(--gf-text); }
.gf-pal-item .q-icon { font-size: 17px; color: var(--gf-text2); }
.gf-pal-item:hover { background: var(--gf-hover); }
.gf-pal-item.sel { background: var(--gf-hover); box-shadow: inset 2px 0 0 var(--gf-accent); }
kbd { font-family: inherit; font-size: 11px; padding: 0 5px; border: 1px solid var(--gf-border); border-bottom-width: 2px;
  border-radius: 3px; background: var(--gf-surface); color: var(--gf-text2); white-space: nowrap; }
.q-btn.disabled { opacity: .38 !important; }

/* ---- frame and panels ----------------------------------------------------- */
.gf-main { height: calc(100vh - 62px - 22px); width: 100%; background: var(--gf-frame); }
.gf-main .q-splitter__separator { background: var(--gf-frame); }
.gf-main .q-splitter--vertical > .q-splitter__separator { width: 4px; }
.gf-main .q-splitter--horizontal > .q-splitter__separator { height: 4px; }
.gf-pane { background: var(--gf-panel); border: 1px solid var(--gf-border); height: 100%; width: 100%; display: flex;
  flex-direction: column; min-height: 0; min-width: 0; }
.gf-pane-head { height: 26px; min-height: 26px; background: var(--gf-head); border-bottom: 1px solid var(--gf-border);
  display: flex; align-items: center; gap: 6px; padding: 0 8px; font-size: 11.5px; font-weight: 600; color: var(--gf-text2);
  white-space: nowrap; overflow: hidden; }
.gf-pane-head .q-icon { font-size: 15px; color: var(--gf-muted); }
.gf-pane-body { flex: 1 1 auto; overflow: auto; min-height: 0; }
.gf-crumb { font-weight: 600; color: var(--gf-text); }
.gf-crumb .dim { color: var(--gf-muted); font-weight: 400; }

/* ---- outline tree ----------------------------------------------------------- */
.gf-tree { padding: 4px 0; user-select: none; }
.gf-node { display: flex; align-items: center; gap: 5px; height: 22px; padding: 0 8px; cursor: pointer;
  color: var(--gf-text); white-space: nowrap; border-left: 2px solid transparent; }
.gf-node:hover { background: var(--gf-hover); }
.gf-node.sel { background: var(--gf-sel); border-left-color: var(--gf-accent); }
.gf-node .q-icon { font-size: 15px; color: var(--gf-muted); }
.gf-node.group { font-weight: 600; color: var(--gf-text2); }
.gf-node.leaf { padding-left: 26px; }
.gf-node .caret { font-size: 14px; margin-right: -2px; }

/* ---- workspace content -------------------------------------------------------- */
.gf-ws { padding: 10px 12px; display: flex; flex-direction: column; gap: 10px; min-height: 0; }
.gf-ws-fill { padding: 6px 8px; height: 100%; display: flex; flex-direction: column; gap: 6px; min-height: 0; }
.gf-group { border: 1px solid var(--gf-border-soft); background: var(--gf-surface); border-radius: 2px; }
.gf-group-title { font-size: 12.5px; font-weight: 600; color: var(--gf-text); background: var(--gf-head2);
  padding: 5px 10px; border-bottom: 1px solid var(--gf-border-soft); display: flex; align-items: center; gap: 6px;
  min-width: 0; }
.gf-group-title .q-icon { color: var(--gf-muted); }
.gf-group-title .src { margin-left: auto; padding-left: 12px; font-size: 11px; font-weight: 400; color: var(--gf-muted);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.gf-group-body { padding: 8px 10px; }
.gf-expand .q-item { min-height: 28px; padding: 0 4px; font-size: 12px; color: var(--gf-accent-ink); }
.gf-expand .q-item__section--avatar { min-width: 0; }
.gf-measure { display: inline-flex; align-items: center; gap: 2px; padding: 0 1px 0 6px; font-size: 11px;
  font-family: var(--gf-mono); border: 1px solid var(--gf-border); border-radius: 3px;
  background: var(--gf-panel); white-space: nowrap; }
.gf-measure .q-btn { color: var(--gf-muted); min-height: 18px; min-width: 18px; }
.gf-measure .q-btn:hover { color: var(--gf-text); }
/* 3-D view ribbon: one button per tool, its controls in the pane beside the view (one at a time) */
.gf-ribbon { display: flex; align-items: stretch; flex-wrap: wrap; background: var(--gf-head); flex-shrink: 0;
  border: 1px solid var(--gf-border-soft); border-radius: 2px; padding: 2px 2px 0; }
.gf-ribbon .grp { display: flex; flex-direction: column; align-items: center; padding: 0 6px;
  border-right: 1px solid var(--gf-border-soft); }
.gf-ribbon .grp.end { margin-left: auto; border-right: none; }
.gf-ribbon .btns { display: flex; align-items: center; gap: 1px; flex: 1; }
.gf-ribbon .grid2 { display: grid; grid-template-columns: auto auto; gap: 1px 2px; }
.gf-ribbon .cap { font-size: 9.5px; color: var(--gf-muted); letter-spacing: .03em; padding: 1px 0 2px; }
.q-btn.gf-rb { color: var(--gf-text2) !important; min-width: 56px; min-height: 40px; padding: 2px 6px !important;
  border-radius: 3px; position: relative; }
.q-btn.gf-rb .q-btn__content { font-size: 11px; line-height: 1.15; text-transform: none; }
.q-btn.gf-rb .q-icon { font-size: 20px; margin: 0 !important; }
.q-btn.gf-rb.mini { min-width: 34px; min-height: 19px; padding: 0 6px !important; }
.q-btn.gf-rb:hover { background: var(--gf-hover); color: var(--gf-text) !important; }
.q-btn.gf-rb.sel { background: var(--gf-sel); color: var(--gf-text) !important; box-shadow: inset 0 -2px 0 var(--gf-accent); }
.q-btn.gf-rb.act::after { content: ""; position: absolute; top: 4px; right: 9px; width: 7px; height: 7px;
  border-radius: 50%; background: var(--gf-good); box-shadow: 0 0 0 1.5px var(--gf-head); }
.gf-note { color: var(--gf-text2); font-size: 11.5px; line-height: 1.45; }
.gf-muted { color: var(--gf-muted); }
.gf-mono { font-family: var(--gf-mono); font-size: 11.5px; }
.gf-banner { border: 1px solid var(--gf-border); border-left: 3px solid var(--gf-accent); background: var(--gf-surface);
  padding: 6px 10px; display: flex; align-items: center; gap: 8px; font-size: 12px; }
.gf-banner.warn { border-left-color: var(--gf-warn); }
.gf-banner.crit { border-left-color: var(--gf-crit); }
.gf-banner .q-icon { font-size: 17px; }

/* key-value property grid */
.gf-kv { display: grid; grid-template-columns: minmax(110px, 40%) 1fr; font-size: 11.5px; }
.gf-kv > div { padding: 3px 8px; border-bottom: 1px solid var(--gf-border-soft); min-width: 0; overflow-wrap: anywhere; }
.gf-kv .k { color: var(--gf-text2); background: var(--gf-head2); }
.gf-kv .v { color: var(--gf-text); font-variant-numeric: tabular-nums; }
.gf-props .gf-kv { grid-template-columns: 96px 1fr; }
.gf-props .gf-kv .v { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; overflow-wrap: normal; }
.gf-props-sec { font-size: 11px; font-weight: 600; color: var(--gf-text2); background: var(--gf-head);
  padding: 3px 8px; border-bottom: 1px solid var(--gf-border-soft); border-top: 1px solid var(--gf-border-soft); }

/* settings form rows */
.gf-form { display: grid; grid-template-columns: minmax(170px, 230px) minmax(140px, 220px) 60px 1fr; align-items: center;
  column-gap: 10px; row-gap: 3px; }
.gf-form .lbl { color: var(--gf-text); white-space: nowrap; display: flex; align-items: center; gap: 4px; }
.gf-form .lbl .q-icon { font-size: 13px; color: var(--gf-muted); cursor: help; }
.gf-form .unit { color: var(--gf-muted); font-size: 11.5px; }
.gf-form .orig { color: var(--gf-muted); font-size: 11px; font-family: var(--gf-mono); }
.gf-form .pending .q-field__control { background: var(--gf-warn-bg) !important; }
.gf-input .q-field__control { min-height: 24px !important; height: 24px; background: var(--gf-input); padding: 0 6px; }
.gf-input .q-field__native, .gf-input .q-field__input { min-height: 24px !important; padding: 0 !important;
  font-family: var(--gf-mono); font-size: 11.5px; color: var(--gf-text); }
.gf-input .q-field__marginal { height: 24px; }
.gf-input.q-field--outlined .q-field__control:before { border-color: var(--gf-border); }
.gf-input .q-field__bottom { padding: 1px 0 0; min-height: 0; font-size: 10.5px; }
.gf-input.changed .q-field__control, .gf-cell-input.changed .q-field__control { background: var(--gf-warn-bg) !important; }

/* table-like input grids (geometry, materials, boundary conditions) */
.gf-grid { display: grid; align-items: center; column-gap: 8px; row-gap: 3px; }
.gf-grid .h { font-size: 11px; font-weight: 600; color: var(--gf-muted); white-space: nowrap; }
.gf-grid .ax { font-weight: 600; color: var(--gf-text); white-space: nowrap; display: flex; align-items: center; gap: 4px; }
.gf-grid .ax .q-icon { font-size: 13px; color: var(--gf-muted); cursor: help; }
.gf-grid .d { color: var(--gf-text2); font-family: var(--gf-mono); font-size: 11px; white-space: nowrap; }
.gf-grid .u { color: var(--gf-muted); font-size: 11px; white-space: nowrap; }
.gf-grid .desc { color: var(--gf-text2); font-size: 11px; line-height: 1.35; white-space: normal; min-width: 0; }
.gf-grid .ax .k { font-family: var(--gf-mono); font-weight: 400; color: var(--gf-muted); font-size: 11px; }
.gf-grid .ax.mono { font-family: var(--gf-mono); font-size: 11.5px; font-weight: 500; }
.gf-grid .note { display: flex; align-items: center; gap: 4px; color: var(--gf-muted); font-size: 11px; white-space: nowrap; }
.gf-grid .note .q-btn { min-height: 20px !important; }
.gf-mat { row-gap: 4px; }
.gf-mat .ax { white-space: normal; flex-wrap: wrap; column-gap: 6px; row-gap: 0; line-height: 1.3; min-width: 0; }
.gf-bc .gf-input { max-width: 340px; }
.gf-checks { display: flex; flex-direction: column; gap: 3px; font-size: 11.5px; }
.gf-checks .row1 { display: flex; gap: 6px; align-items: flex-start; line-height: 1.4; }
.gf-checks .q-icon { font-size: 15px; margin-top: 1px; }
.gf-membar { height: 8px; background: var(--gf-head); border: 1px solid var(--gf-border-soft); position: relative; margin-top: 3px; }
.gf-membar > div { position: absolute; left: 0; top: 0; bottom: 0; background: var(--gf-accent); }
.gf-membar.warn > div { background: var(--gf-warn); }
.gf-membar.crit > div { background: var(--gf-crit); }
.gf-patch { display: flex; align-items: center; gap: 6px; height: 24px; padding: 0 8px; cursor: pointer;
  border-left: 2px solid transparent; white-space: nowrap; }
.gf-patch:hover { background: var(--gf-hover); }
.gf-patch.sel { background: var(--gf-sel); border-left-color: var(--gf-accent); }
.gf-patch .t { color: var(--gf-muted); font-size: 11px; }
.gf-patch .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--gf-warn); flex: none; }
.gf-patch .n { color: var(--gf-text); font-family: var(--gf-mono); font-size: 11.5px; }
.gf-patch.extra .n { color: var(--gf-muted); font-style: italic; }
.gf-patch-list { margin: -4px -10px 0; }

/* buttons */
.gf-btn { text-transform: none !important; font-size: 12px !important; min-height: 26px !important; padding: 0 10px !important;
  border-radius: 3px !important; }
.gf-btn.flat { color: var(--gf-text) !important; border: 1px solid var(--gf-border); background: var(--gf-panel) !important; }
.gf-btn.flat:hover { background: var(--gf-hover) !important; }

/* KPI strip and progress */
.gf-kpis { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 0; border: 1px solid var(--gf-border-soft);
  background: var(--gf-surface); }
.gf-kpi { padding: 6px 10px; border-right: 1px solid var(--gf-border-soft); border-bottom: 1px solid var(--gf-border-soft);
  min-width: 0; overflow: hidden; }
.gf-kpi .k { font-size: 11px; font-weight: 600; color: var(--gf-muted); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.gf-kpi .v { font-size: 16px; color: var(--gf-text); font-variant-numeric: tabular-nums; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.gf-kpi .s { font-size: 11px; color: var(--gf-text2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.gf-progress { height: 8px; background: var(--gf-head); border: 1px solid var(--gf-border-soft); position: relative; }
.gf-progress > div { position: absolute; left: 0; top: 0; bottom: 0; background: var(--gf-accent); }

/* charts */
.gf-chart { width: 100%; height: 100%; min-height: 160px; }
.gf-chart-box { border: 1px solid var(--gf-border-soft); background: var(--gf-surface); min-height: 0; display: flex;
  flex-direction: column; }
.gf-chart-box .cap { font-size: 11px; color: var(--gf-text2); padding: 3px 8px; border-bottom: 1px solid var(--gf-border-soft);
  display: flex; gap: 8px; align-items: center; white-space: nowrap; }
.gf-grid2 { display: grid; grid-template-columns: 1fr 1fr; grid-auto-rows: minmax(190px, 1fr); gap: 6px; flex: 1 1 auto;
  min-height: 0; }

/* field preview: selection bounds, depth bar, playback */
.gf-selgrid { display:grid; grid-template-columns: 58px 1fr 1fr; gap:3px 4px; align-items:center; }
.gf-selgrid .ax { font-family: var(--gf-mono); font-size: 11px; color: var(--gf-text2); }
.gf-depthbar { position:relative; height:8px; background:var(--gf-head); border:1px solid var(--gf-border-soft); margin:4px 0; }
.gf-depthbar .rng { position:absolute; top:0; bottom:0; background:var(--gf-accent); opacity:.55; }
.gf-depthbar .pos { position:absolute; top:-3px; bottom:-3px; width:2px; margin-left:-1px; background:var(--gf-crit); }
.gf-play { border: 1px solid var(--gf-border-soft); background: var(--gf-surface); padding: 4px 8px; display: flex;
  flex-direction: column; gap: 4px; }
.gfp-bar { display: flex; align-items: center; gap: 4px; }
.gfp-btn { background: transparent; border: 1px solid var(--gf-border-soft); color: var(--gf-text); cursor: pointer;
  height: 26px; width: 30px; display: inline-flex; align-items: center; justify-content: center; padding: 0; }
.gfp-btn:hover { background: var(--gf-hover); }
.gfp-btn .q-icon { font-size: 18px; }
.gf-play .tlabel { font-family: var(--gf-mono); font-size: 12px; min-width: 120px; flex: none; max-width: 60%;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }   /* one line: the view must not resize while playing */

/* tabs inside panes */
.gf-tabs { min-height: 26px; background: var(--gf-head2); border-bottom: 1px solid var(--gf-border); }
.gf-tabs .q-tab { min-height: 26px; padding: 0 10px; text-transform: none; font-size: 12px; color: var(--gf-text2); }
.gf-tabs .q-tab--active { color: var(--gf-text); background: var(--gf-surface); }
.gf-tabs .q-tab__indicator { height: 2px; background: var(--gf-accent); }
.gf-tabs .q-tab__label { font-size: 12px; }
.q-tab-panels { background: transparent !important; }
.q-tab-panel { padding: 0 !important; }

/* console */
.gf-console { font-family: var(--gf-mono); font-size: 11.5px; line-height: 1.35; background: var(--gf-surface); color: var(--gf-text);
  white-space: pre; padding: 4px 8px; overflow: auto; height: 100%; }
.gf-console .err { background: var(--gf-err-bg); color: var(--gf-crit); display: inline-block; min-width: 100%; }
.gf-console .warn { background: var(--gf-warn-bg); color: var(--gf-warn); display: inline-block; min-width: 100%; }
.gf-console .time { color: var(--gf-accent-ink); font-weight: 600; }
.gf-console .cmd { color: var(--gf-accent-ink); }
.gf-console .hit { background: #fff3a0; color: #000; }
body.body--dark .gf-console .hit { background: #6b5a00; color: #fff; }

/* code / diff blocks */
.gf-code { font-family: var(--gf-mono); font-size: 11.5px; background: var(--gf-code); border: 1px solid var(--gf-border-soft);
  padding: 6px 8px; white-space: pre-wrap; overflow-wrap: anywhere; color: var(--gf-text); position: relative; }
.gf-diff .add { background: var(--gf-diff-add); display: block; }
.gf-diff .del { background: var(--gf-diff-del); display: block; }
.gf-diff .hunk { color: var(--gf-accent-ink); display: block; }

/* status */
.st-run { color: var(--gf-accent); }
.st-good { color: var(--gf-good); }
.st-warn { color: var(--gf-warn); }
.st-crit { color: var(--gf-crit); }
.st-muted { color: var(--gf-muted); }
.gf-status { display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }
.gf-status .q-icon { font-size: 15px; }
.gf-title-chip .q-icon { font-size: 14px; }

/* status bar */
.gf-footer { background: var(--gf-head) !important; color: var(--gf-text2); border-top: 1px solid var(--gf-border);
  padding: 0 !important; gap: 0 !important; min-height: 0 !important; }
.gf-footer > div { width: 100%; }
.gf-statusbar { height: 22px; font-size: 11.5px; padding: 0 8px; align-items: center; gap: 0; flex-wrap: nowrap; overflow: hidden; }
.gf-statusbar .cell { padding: 0 10px; border-right: 1px solid var(--gf-border); white-space: nowrap;
  font-variant-numeric: tabular-nums; display: inline-flex; align-items: center; gap: 4px; }
.gf-statusbar .cell .q-icon { font-size: 14px; }
.gf-statusbar .cell b { color: var(--gf-text); font-weight: 600; }

/* tables */
.gf-table { font-size: 11.5px; }
.gf-table .q-table__container, .gf-table.q-table__card { background: var(--gf-surface); box-shadow: none; border: 1px solid var(--gf-border-soft);
  border-radius: 0; }
.gf-table thead tr th { font-size: 11px; font-weight: 600; color: var(--gf-text2); background: var(--gf-head2);
  position: sticky; top: 0; z-index: 1; }
.gf-table .q-table th, .gf-table .q-table td { padding: 3px 8px; height: 24px; }
.gf-table tbody td { font-variant-numeric: tabular-nums; }
.gf-table tbody tr { cursor: default; }
.gf-table tbody tr.selected td, .gf-table tbody tr:hover td { background: var(--gf-hover); }
.gf-table .q-table__bottom { min-height: 26px; font-size: 11px; }
table.gf-plain { border-collapse: collapse; font-size: 11.5px; width: 100%; }
table.gf-plain th { text-align: left; font-weight: 600; color: var(--gf-text2); background: var(--gf-head2); }
table.gf-plain th, table.gf-plain td { border: 1px solid var(--gf-border-soft); padding: 3px 8px; font-variant-numeric: tabular-nums; }
table.gf-plain td.num, table.gf-plain th.num { text-align: right; }
table.gf-plain tr.diff td { background: var(--gf-warn-bg); }
table.gf-plain td.pend { background: var(--gf-warn-bg); }
table.gf-plain tr.sel td:first-child { box-shadow: inset 3px 0 0 var(--gf-accent); background: var(--gf-sel); }

/* dialogs */
.gf-dialog { min-width: 420px; max-width: 92vw; background: var(--gf-panel) !important; border: 1px solid var(--gf-border);
  border-radius: 3px !important; padding: 0 !important; box-shadow: 0 8px 32px rgba(0,0,0,.35) !important; }
.gf-dialog-head { background: var(--gf-head); border-bottom: 1px solid var(--gf-border); padding: 6px 10px; font-weight: 600;
  display: flex; align-items: center; gap: 6px; }
.gf-dialog-body { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; max-height: 70vh; overflow: auto; }
.gf-dialog-foot { border-top: 1px solid var(--gf-border-soft); padding: 6px 10px; display: flex; justify-content: flex-end; gap: 6px; }
.q-menu { border: 1px solid var(--gf-border); border-radius: 2px; box-shadow: 0 4px 16px rgba(0,0,0,.25) !important;
  background: var(--gf-panel); color: var(--gf-text); }
.q-menu .q-item { min-height: 26px; font-size: 12px; padding: 2px 12px; }
.q-menu .q-item .q-icon { font-size: 16px; color: var(--gf-muted); }
.q-tooltip { font-size: 11.5px; background: #2b2e33; max-width: 420px; }
.q-notification { font-size: 12px; }
.q-field--dense .q-field__label { font-size: 11.5px; }
.q-checkbox__label, .q-toggle__label, .q-radio__label { font-size: 12px; }
""".replace("FONT_STACK", FONT).replace("MONO_STACK", MONO)
