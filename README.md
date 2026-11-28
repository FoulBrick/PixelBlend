# PixelBlend

Pixel-art painting for Blender. Paint crisp, pixel-perfect textures in the **Image Editor** or straight onto your model in the **3D viewport**, with a pixel grid, layers, blend modes and Paint.NET-style tools.

Made for low-res texturing: Minecraft-style textures, retro game assets, stylized props.

## Features

**Canvas & grid**
- Layered pixel canvases of any size (16×16, 64×64, 128×64, ...)
- Pixel grid overlay with stronger lines every N pixels; it fades out when you zoom far away
- UV overlay of the objects using the canvas, with adjustable opacity

**Tools**
- Pencil, Brush (square or circle), Eraser
- Paint Bucket and Magic Wand with four modes: **Contiguous**, **Global**, **UV Island** and **Object**
- Color Picker (layer or whole image)
- Line, Rectangle, Ellipse (outline / filled / both), Gradient (linear / radial)
- Rectangle Select, Move Pixels, copy / paste to a new layer
- Primary and secondary colors with 0-255 opacity sliders, plus an editable palette (PICO-8 by default)
- Pixel undo / redo

**Mirror / symmetry**
- Live symmetry in the Image Editor: Mirror X (left | right), Mirror Y (top | bottom), or both for 4-way
- Drag the mirror lines on the canvas to move them (snaps to pixel edges and centers)
- One-shot Mirror Over: Left → Right, Right → Left, Top → Bottom, Bottom → Top
- 3D symmetry in Pixel Paint across X / Y / Z, around the object's origin or the world origin, with visible mirror planes

**Layers**
- Add, delete, duplicate, merge down, reorder
- Opacity and 12 blend modes (Normal, Multiply, Additive, Subtract, Screen, Overlay, Darken, Lighten, Difference, Color Dodge, Color Burn, Hard Light)
- Layers can be higher resolution than the canvas (same aspect ratio), e.g. a 1024×1024 reference under a 64×64 texture
- Import or paste images as reference layers (skipped on export)
- Flip, invert colors, black & white

**3D Pixel Paint**
- Paint directly on the model in the viewport
- Pixel grid drawn over the model's UVs
- "Show Transparency" checkerboard highlights transparent pixels
- Strokes don't bleed across UV seams
- X / Y / Z mirror painting (needs a symmetrical mesh; UVs can be anything)

**Export**
- PNG, JPEG, TGA, BMP, TIFF, WebP
- Nearest-neighbor upscaling (2x to 32x or a custom width) for crisp results
- Remembers your settings per canvas, with a one-click **Re-export** button

## Requirements

Blender **4.2** or newer.

## Installation

1. Download `pixelblend.py` from the [latest release](https://github.com/FoulBrick/PixelBlend/releases/latest) (or open `pixelblend.py` above and click the download button).
2. In Blender: **Edit → Preferences → Add-ons**, then the dropdown (⌄) in the top right → **Install from Disk...**
3. Pick `pixelblend.py` and enable **PixelBlend**.

## Getting started

### Painting in the Image Editor
1. Open an Image Editor and press **N** to show the sidebar, then open the **PixelBlend** tab.
2. Click **New Pixel Canvas** and choose a size. Painting turns on automatically.
3. Left-click paints with the primary color, right-click with the secondary.

### Painting on a model
1. Select a mesh that has a UV map.
2. Click **Pixel Paint** in the 3D viewport header (or press **Ctrl+Shift+Tab**).
3. Paint on the model. Press **Tab** to leave Pixel Paint.

The canvas is added to the object's material with *Closest* interpolation, so the pixels stay sharp in the viewport and in renders. For the cleanest results, line your UVs up with the pixel grid.

## Shortcuts

Hover over the canvas (or the model in Pixel Paint):

| Key | Action |
| --- | --- |
| P / B / E | Pencil / Brush / Eraser |
| F | Paint Bucket |
| K (tap) | Color Picker |
| K (hold) | Quick-pick a color, release to go back to your tool |
| L / R / O / G | Line / Rectangle / Ellipse / Gradient |
| S / W / M | Rectangle Select / Magic Wand / Move Pixels |
| X | Swap primary and secondary colors |
| [ / ] | Brush size down / up |
| H | Toggle grid |
| Ctrl+Z / Ctrl+Shift+Z | Undo / redo pixels |
| Ctrl+A / Ctrl+D / Ctrl+I | Select all / deselect / invert selection |
| Ctrl+C / Ctrl+V | Copy / paste into a new layer |
| Delete / Backspace | Erase selection / fill selection with primary color |
| Esc | Cancel the current stroke |
| Middle mouse / wheel | Pan / zoom |

Shift snaps lines to 45°, makes squares and circles, and locks the Move axis. Shift/Ctrl adds to a selection, Alt subtracts.

## Good to know

- Layers are saved inside your `.blend` file.
- Blender's autosave doesn't run while painting is on. Save often (Ctrl+S works while painting).
- Ctrl+Z over the canvas undoes pixel edits; elsewhere it's Blender's normal undo.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).

Made by Brick. Found a bug? [Open an issue](https://github.com/FoulBrick/PixelBlend/issues).
