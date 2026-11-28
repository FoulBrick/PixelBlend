# SPDX-License-Identifier: GPL-3.0-or-later
# PixelBlend - pixel-art painting for Blender
# Copyright (C) 2026 Brick

bl_info = {
    "name": "PixelBlend",
    "author": "Brick",
    "version": (1, 4, 0),
    "blender": (4, 2, 0),
    "location": "Image Editor / 3D Viewport > Sidebar (N) > PixelBlend; 3D header > Pixel Paint",
    "description": "Pixel-art painting in the Image Editor and 3D viewport: pixel grid, layers with blend modes, "
                   "Paint.NET-style tools and nearest-neighbor export",
    "doc_url": "https://github.com/FoulBrick/PixelBlend",
    "tracker_url": "https://github.com/FoulBrick/PixelBlend/issues",
    "category": "Paint",
}

import math
import os
import time
import uuid

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)
from bpy.types import Operator, Panel, PropertyGroup, UIList
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

try:
    import gpu
    from gpu_extras.batch import batch_for_shader
except Exception:  # background mode
    gpu = None
    batch_for_shader = None


# ----------------------------------------------------------------------------
# Icons (fall back gracefully if a name doesn't exist in this Blender version)
# ----------------------------------------------------------------------------
_ICON_SET = None


def ic(name, fallback="DOT"):
    global _ICON_SET
    if _ICON_SET is None:
        try:
            _ICON_SET = set(bpy.types.UILayout.bl_rna.functions["prop"]
                            .parameters["icon"].enum_items.keys())
        except Exception:
            _ICON_SET = set()
    if not _ICON_SET or name in _ICON_SET:
        return name
    return fallback


# ----------------------------------------------------------------------------
# Runtime state (not saved; rebuilt from images in the .blend)
# ----------------------------------------------------------------------------
_cache = {}        # image name -> np.float32 array (h, w, 4), row 0 = bottom
_dirty = set()     # image names whose cache differs from the Blender image
_undo = {}         # doc uid -> [(image name, array before)]
_redo = {}
_last_comp = {}    # doc uid -> last displayed composite
_selection = {}    # doc uid -> bool mask (any resolution) or None
_sel_edges = {}    # doc uid -> cached outline segments (uv)
_clip = {}         # internal copy/paste
_state = {"running": False, "stop": False, "hover": None, "draw_handle": None}
_shader = [None]
_shader3d = [None]
_mesh_cache = {}   # object name -> _MeshData
_shading_backup = {}  # space pointer -> previous solid color type
_keymaps = []

UNDO_LIMIT = 50


# ----------------------------------------------------------------------------
# Pixel math
# ----------------------------------------------------------------------------
BLEND_MODES = [
    ("NORMAL", "Normal", ""),
    ("MULTIPLY", "Multiply", ""),
    ("ADD", "Additive", ""),
    ("SUBTRACT", "Subtract", ""),
    ("SCREEN", "Screen", ""),
    ("OVERLAY", "Overlay", ""),
    ("DARKEN", "Darken", ""),
    ("LIGHTEN", "Lighten", ""),
    ("DIFFERENCE", "Difference", ""),
    ("COLOR_DODGE", "Color Dodge", ""),
    ("COLOR_BURN", "Color Burn", ""),
    ("HARD_LIGHT", "Hard Light", ""),
]


def _blend_fn(mode, cb, cs):
    if mode == "MULTIPLY":
        return cb * cs
    if mode == "ADD":
        return np.minimum(cb + cs, 1.0)
    if mode == "SUBTRACT":
        return np.maximum(cb - cs, 0.0)
    if mode == "SCREEN":
        return cb + cs - cb * cs
    if mode == "DARKEN":
        return np.minimum(cb, cs)
    if mode == "LIGHTEN":
        return np.maximum(cb, cs)
    if mode == "DIFFERENCE":
        return np.abs(cb - cs)
    if mode == "OVERLAY":
        return np.where(cb <= 0.5, 2 * cb * cs, 1 - 2 * (1 - cb) * (1 - cs))
    if mode == "HARD_LIGHT":
        return np.where(cs <= 0.5, 2 * cb * cs, 1 - 2 * (1 - cb) * (1 - cs))
    if mode == "COLOR_DODGE":
        r = np.where(cs >= 1.0, 1.0, np.minimum(1.0, cb / np.maximum(1.0 - cs, 1e-6)))
        return np.where(cb <= 0.0, 0.0, r)
    if mode == "COLOR_BURN":
        r = np.where(cs <= 0.0, 0.0, 1.0 - np.minimum(1.0, (1.0 - cb) / np.maximum(cs, 1e-6)))
        return np.where(cb >= 1.0, 1.0, r)
    return cs


def blend_over(base, src, opacity=1.0, mode="NORMAL"):
    """Composite straight-alpha src onto base with a blend mode (W3C formula)."""
    a_s = src[..., 3:4] * opacity
    a_b = base[..., 3:4]
    cb = base[..., :3]
    cs = src[..., :3]
    if mode == "NORMAL":
        cm = cs
    else:
        cm = (1.0 - a_b) * cs + a_b * _blend_fn(mode, cb, cs)
    a_o = a_s + a_b * (1.0 - a_s)
    co = (a_s * cm + a_b * (1.0 - a_s) * cb) / np.maximum(a_o, 1e-8)
    out = np.empty(base.shape, np.float32)
    out[..., :3] = np.clip(co, 0.0, 1.0)
    out[..., 3:4] = np.clip(a_o, 0.0, 1.0)
    return out


def over_pixels(c, dst):
    """Single colour c (4,) over dst (n, 4)."""
    ca = float(c[3])
    da = dst[:, 3:4]
    ao = ca + da * (1.0 - ca)
    co = (c[:3] * ca + dst[:, :3] * da * (1.0 - ca)) / np.maximum(ao, 1e-8)
    return np.concatenate([co, ao], 1).astype(np.float32)


def resample(a, W, H):
    """Nearest-neighbour resample (works for (h,w) and (h,w,c))."""
    h, w = a.shape[:2]
    if h == H and w == W:
        return a
    ys = np.minimum(((np.arange(H) + 0.5) * h / H).astype(np.int64), h - 1)
    xs = np.minimum(((np.arange(W) + 0.5) * w / W).astype(np.int64), w - 1)
    return a[ys[:, None], xs[None, :]]


def shift_arr(a, dx, dy):
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    if abs(dx) >= w or abs(dy) >= h:
        return out
    sx0, dx0 = (0, dx) if dx >= 0 else (-dx, 0)
    sy0, dy0 = (0, dy) if dy >= 0 else (-dy, 0)
    cw, ch = w - abs(dx), h - abs(dy)
    out[dy0:dy0 + ch, dx0:dx0 + cw] = a[sy0:sy0 + ch, sx0:sx0 + cw]
    return out


def lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def brush_offsets(size, shape):
    size = max(1, int(size))
    lo = -(size // 2)
    r = np.arange(size) + lo
    oy, ox = np.meshgrid(r, r, indexing="ij")
    oy, ox = oy.ravel(), ox.ravel()
    if shape == "CIRCLE" and size > 2:
        c = lo + (size - 1) / 2.0
        keep = (ox - c) ** 2 + (oy - c) ** 2 <= (size / 2.0) ** 2 - 0.5
        oy, ox = oy[keep], ox[keep]
    return oy, ox


def line_pts(x0, y0, x1, y1):
    n = max(abs(x1 - x0), abs(y1 - y0))
    if n == 0:
        return np.array([y0], np.int64), np.array([x0], np.int64)
    t = np.arange(n + 1) / n
    xs = np.floor(x0 + (x1 - x0) * t + 0.5).astype(np.int64)
    ys = np.floor(y0 + (y1 - y0) * t + 0.5).astype(np.int64)
    return ys, xs


def snap45(x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) > 2 * abs(dy):
        dy = 0
    elif abs(dy) > 2 * abs(dx):
        dx = 0
    else:
        d = max(abs(dx), abs(dy))
        dx = d if dx >= 0 else -d
        dy = d if dy >= 0 else -d
    return x0 + dx, y0 + dy


def square_pt(x0, y0, x1, y1):
    d = max(abs(x1 - x0), abs(y1 - y0))
    return x0 + (d if x1 >= x0 else -d), y0 + (d if y1 >= y0 else -d)


def erode4(m, t):
    for _ in range(int(t)):
        p = np.pad(m, 1)
        m = m & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def clip_pts(ys, xs, h, w, sel):
    k = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
    ys, xs = ys[k], xs[k]
    if sel is not None and ys.size:
        k = sel[ys, xs]
        ys, xs = ys[k], xs[k]
    return ys, xs


def flood_region(match, sx, sy):
    """4-connected flood fill on a boolean mask using row runs (fast in Python)."""
    h, w = match.shape
    out = np.zeros_like(match)
    if not (0 <= sx < w and 0 <= sy < h) or not match[sy, sx]:
        return out
    pad = np.zeros((h, w + 2), np.int8)
    pad[:, 1:-1] = match
    d = np.diff(pad, axis=1)
    sr, sc = np.nonzero(d == 1)
    _er, ec = np.nonzero(d == -1)
    row_start = np.searchsorted(sr, np.arange(h + 1))
    visited = np.zeros(len(sr), bool)
    a, b = row_start[sy], row_start[sy + 1]
    k = int(a + np.searchsorted(sc[a:b], sx, "right") - 1)
    visited[k] = True
    stack = [k]
    while stack:
        k = stack.pop()
        r, s, e = sr[k], sc[k], ec[k]
        for nr in (r - 1, r + 1):
            if nr < 0 or nr >= h:
                continue
            a, b = row_start[nr], row_start[nr + 1]
            if a == b:
                continue
            lo = a + np.searchsorted(ec[a:b], s, "right")
            hi = a + np.searchsorted(sc[a:b], e, "left")
            for j in range(lo, hi):
                if not visited[j]:
                    visited[j] = True
                    stack.append(j)
    for k in np.nonzero(visited)[0]:
        out[sr[k], sc[k]:ec[k]] = True
    return out


def select_by_color(src, x, y, tol, contiguous):
    pm = np.concatenate([src[..., :3] * src[..., 3:4], src[..., 3:4]], -1)
    seed = pm[y, x]
    dist = np.sqrt(((pm - seed) ** 2).sum(-1)) / 2.0
    match = dist <= tol + 1e-5
    return flood_region(match, x, y) if contiguous else match


def conform_aspect(arr, W, H, mode):
    """Make arr match the canvas aspect ratio W:H."""
    h, w = arr.shape[:2]
    r = W / H
    if abs(w / h - r) < 1e-3:
        return arr
    if mode == "STRETCH":
        return resample(arr, w, max(1, round(w / r)))
    if mode == "CROP":
        if w / h > r:
            nw = max(1, round(h * r))
            x0 = (w - nw) // 2
            return arr[:, x0:x0 + nw].copy()
        nh = max(1, round(w / r))
        y0 = (h - nh) // 2
        return arr[y0:y0 + nh].copy()
    # FIT (letterbox with transparency)
    if w / h > r:
        nh = max(1, round(w / r))
        out = np.zeros((nh, w, 4), np.float32)
        y0 = (nh - h) // 2
        out[y0:y0 + h] = arr
        return out
    nw = max(1, round(h * r))
    out = np.zeros((h, nw, 4), np.float32)
    x0 = (nw - w) // 2
    out[:, x0:x0 + w] = arr
    return out


# ----------------------------------------------------------------------------
# Image <-> array
# ----------------------------------------------------------------------------
def image_to_array(img):
    n = len(img.pixels)  # forces the buffer to load
    w, h = img.size
    if n == 0 or w == 0 or h == 0:
        return np.zeros((1, 1, 4), np.float32)
    buf = np.empty(n, np.float32)
    img.pixels.foreach_get(buf)
    a = buf.reshape(h, w, 4)
    if img.is_float and img.colorspace_settings.name not in ("Non-Color", "Raw"):
        a[..., :3] = lin_to_srgb(a[..., :3])
    return a


def make_image(name, w, h):
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=False)
    img.alpha_mode = "STRAIGHT"
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass
    return img


def layer_array(layer):
    if layer is None or layer.image is None:
        return None
    img = layer.image
    a = _cache.get(img.name)
    if a is None:
        a = image_to_array(img)
        _cache[img.name] = a
    return a


def write_back(pack=True):
    for name in list(_dirty):
        img = bpy.data.images.get(name)
        a = _cache.get(name)
        if img is None or a is None:
            _dirty.discard(name)
            continue
        h, w = a.shape[:2]
        if tuple(img.size) != (w, h):
            img.scale(w, h)
        img.pixels.foreach_set(np.ascontiguousarray(a, np.float32).ravel())
        img.update()
        if pack:
            try:
                img.pack()
            except Exception as e:
                print("PixelBlend: could not pack", name, e)
        _dirty.discard(name)


# ----------------------------------------------------------------------------
# Documents, layers, compositing
# ----------------------------------------------------------------------------
def find_doc_by_image(scene, img):
    if img is None or scene is None or not hasattr(scene, "pxs"):
        return None
    for d in scene.pxs.docs:
        if d.composite == img:
            return d
    return None


def find_doc_by_uid(scene, uid):
    for d in scene.pxs.docs:
        if d.uid == uid:
            return d
    return None


def context_doc(context):
    sp = getattr(context, "space_data", None)
    if sp is not None and sp.type == "IMAGE_EDITOR":
        d = find_doc_by_image(context.scene, sp.image)
        if d is not None:
            return d
    if sp is not None and sp.type == "VIEW_3D":
        d = doc_for_object(context.scene, getattr(context, "active_object", None))
        if d is not None:
            return d
    P = context.scene.pxs
    if 0 <= P.active_doc < len(P.docs):
        return P.docs[P.active_doc]
    return None


def doc_for_object(scene, ob):
    if ob is None or ob.type != "MESH" or scene is None:
        return None
    uid = ob.get("pxs_doc")
    if uid:
        d = find_doc_by_uid(scene, uid)
        if d is not None:
            return d
    for slot in ob.material_slots:
        m = slot.material
        if m is None or not m.node_tree:
            continue
        for n in m.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None:
                d = find_doc_by_image(scene, n.image)
                if d is not None:
                    return d
    return None


def active_layer(doc):
    if doc is not None and 0 <= doc.active_layer < len(doc.layers):
        return doc.layers[doc.active_layer]
    return None


def visible_bottom_up(doc, include_reference=True):
    return [l for l in reversed(doc.layers)
            if l.visible and l.image is not None and (include_reference or not l.is_reference)]


def composite_layers(layers, W, H, base=None):
    out = np.zeros((H, W, 4), np.float32) if base is None else base.copy()
    for l in layers:
        a = layer_array(l)
        if a is None:
            continue
        out = blend_over(out, resample(a, W, H), l.opacity, l.blend_mode)
    return out


def display_size(doc):
    """Integer multiple of the canvas size big enough for the largest layer."""
    W, H = doc.width, doc.height
    k = 1
    for l in doc.layers:
        a = layer_array(l)
        if a is not None:
            k = max(k, math.ceil(a.shape[1] / W - 1e-9), math.ceil(a.shape[0] / H - 1e-9))
    k = min(k, max(1, doc.max_preview // max(W, H)))
    return W * k, H * k


def ensure_composite(doc):
    if doc.composite is None:
        img = make_image(f"{doc.name} (PixelBlend)", doc.width, doc.height)
        doc.composite = img
    return doc.composite


def tag_redraw():
    wm = bpy.context.window_manager
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type in ("IMAGE_EDITOR", "VIEW_3D"):
                area.tag_redraw()


def push_composite(doc, comp):
    img = ensure_composite(doc)
    H, W = comp.shape[:2]
    if tuple(img.size) != (W, H):
        img.scale(W, H)
    img.pixels.foreach_set(np.ascontiguousarray(comp, np.float32).ravel())
    img.update()
    try:
        img.update_tag()
    except Exception:
        pass
    _last_comp[doc.uid] = comp
    tag_redraw()


def refresh(doc):
    if doc is None:
        return
    W, H = display_size(doc)
    push_composite(doc, composite_layers(visible_bottom_up(doc), W, H))


def refresh_all(scene=None):
    scenes = [scene] if scene else bpy.data.scenes
    for sc in scenes:
        if hasattr(sc, "pxs"):
            for d in sc.pxs.docs:
                try:
                    refresh(d)
                except Exception as e:
                    print("PixelBlend refresh failed:", e)


def new_layer(doc, name, arr, index=None, **props):
    """Create a layer from an array. index = position in the (top-first) list."""
    arr = np.ascontiguousarray(arr, np.float32)
    h, w = arr.shape[:2]
    doc.counter += 1
    img = make_image(f"PXS_{doc.uid}_{doc.counter}", w, h)
    img.use_fake_user = True
    img.pixels.foreach_set(arr.ravel())
    img.update()
    _cache[img.name] = arr.copy()
    _dirty.add(img.name)
    L = doc.layers.add()
    L.name = name
    L.image = img
    for k, v in props.items():
        setattr(L, k, v)
    n = len(doc.layers) - 1
    if index is None:
        index = doc.active_layer if len(doc.layers) > 1 else 0
    index = max(0, min(index, n))
    if index != n:
        doc.layers.move(n, index)
    doc.active_layer = index
    return doc.layers[index]


# ---- selection ----
def get_sel(doc):
    return _selection.get(doc.uid)


def set_sel(doc, mask):
    if mask is not None and not mask.any():
        mask = None
    _selection[doc.uid] = mask
    _sel_edges.pop(doc.uid, None)
    tag_redraw()


def sel_for(doc, w, h):
    m = get_sel(doc)
    return None if m is None else resample(m, w, h)


def sel_segments(doc):
    seg = _sel_edges.get(doc.uid)
    if seg is not None:
        return seg
    m = get_sel(doc)
    if m is None:
        return None
    h, w = m.shape
    p = np.pad(m, 1)
    v = p[1:-1, :-1] != p[1:-1, 1:]
    ys, xs = np.nonzero(v)
    hz = p[:-1, 1:-1] != p[1:, 1:-1]
    ys2, xs2 = np.nonzero(hz)
    a = np.empty((len(ys) + len(ys2), 2, 2), np.float32)
    a[:len(ys), 0, 0] = xs / w
    a[:len(ys), 0, 1] = ys / h
    a[:len(ys), 1, 0] = xs / w
    a[:len(ys), 1, 1] = (ys + 1) / h
    a[len(ys):, 0, 0] = xs2 / w
    a[len(ys):, 0, 1] = ys2 / h
    a[len(ys):, 1, 0] = (xs2 + 1) / w
    a[len(ys):, 1, 1] = ys2 / h
    seg = a.reshape(-1, 2)
    _sel_edges[doc.uid] = seg
    return seg


# ---- mirror ----
def mirror_center(doc):
    """Mirror line positions in canvas pixels (multiples of 0.5)."""
    cx = doc.mirror_cx if doc.mirror_cx >= 0 else doc.width / 2.0
    cy = doc.mirror_cy if doc.mirror_cy >= 0 else doc.height / 2.0
    return cx, cy


def mirror_points_2d(doc, P, ys, xs, w, h):
    """Original points plus their live-symmetry copies (layer pixel coords)."""
    if not (P.mirror_x or P.mirror_y):
        return ys, xs
    cx, cy = mirror_center(doc)
    cxl, cyl = cx * w / doc.width, cy * h / doc.height
    mx = np.floor(2 * cxl - xs - 0.5).astype(np.int64)
    my = np.floor(2 * cyl - ys - 0.5).astype(np.int64)
    out_y, out_x = [ys], [xs]
    if P.mirror_x:
        out_y.append(ys)
        out_x.append(mx)
    if P.mirror_y:
        out_y.append(my)
        out_x.append(xs)
    if P.mirror_x and P.mirror_y:
        out_y.append(my)
        out_x.append(mx)
    return np.concatenate(out_y), np.concatenate(out_x)


def mirror_uvs_3d(P, ob):
    """[(uv, hint)] for each mirrored copy of the last 3D hit (None where it misses)."""
    axes = [i for i, f in enumerate((P.mirror3d_x, P.mirror3d_y, P.mirror3d_z)) if f]
    hit = _state.get("last_hit")
    if not axes or hit is None or len(hit) < 3 or ob is None or hit[0] != ob.name:
        return []
    md = mesh_data(ob)
    if md is None:
        return []
    loc = hit[2]
    mw = ob.matrix_world
    mi = mw.inverted_safe()
    out = []
    for mask in range(1, 1 << len(axes)):
        flip = [axes[j] for j in range(len(axes)) if mask >> j & 1]
        if P.mirror3d_space == "LOCAL":
            q = loc.copy()
            for a in flip:
                q[a] = -q[a]
        else:
            wq = mw @ loc
            for a in flip:
                wq[a] = -wq[a]
            q = mi @ wq
        loc2, _n, idx2, dist = md.bvh.find_nearest(q)
        if loc2 is None or dist > md.tol:
            out.append((None, None))
        else:
            out.append((uv_from_hit(md, idx2, loc2), (ob.name, idx2)))
    return out


# ---- undo ----
def push_undo(doc, name, before):
    st = _undo.setdefault(doc.uid, [])
    st.append((name, before))
    if len(st) > UNDO_LIMIT:
        del st[0]
    _redo[doc.uid] = []


def do_undo(doc, redo=False):
    src = (_redo if redo else _undo).get(doc.uid) or []
    if not src:
        return False
    name, arr = src.pop()
    cur = _cache.get(name)
    if cur is None:
        img = bpy.data.images.get(name)
        if img is None:
            return False
        cur = image_to_array(img)
    _cache[name] = arr
    _dirty.add(name)
    (_undo if redo else _redo).setdefault(doc.uid, []).append((name, cur))
    refresh(doc)
    return True


def layer_edit(doc, fn):
    """Apply fn(arr, sel) -> new array to the active layer with undo."""
    L = active_layer(doc)
    a = layer_array(L)
    if a is None:
        return False
    before = a.copy()
    new = fn(a.copy(), sel_for(doc, a.shape[1], a.shape[0]))
    _cache[L.image.name] = np.ascontiguousarray(new, np.float32)
    _dirty.add(L.image.name)
    push_undo(doc, L.image.name, before)
    refresh(doc)
    return True


# ----------------------------------------------------------------------------
# Properties
# ----------------------------------------------------------------------------
def _doc_from_layer(layer):
    try:
        path = layer.path_from_id()
        i = int(path.split("docs[")[1].split("]")[0])
        return layer.id_data.pxs.docs[i]
    except Exception:
        return None


def _upd_layer(self, context):
    d = _doc_from_layer(self)
    if d is not None:
        refresh(d)


def _upd_doc(self, context):
    refresh(self)


def _upd_redraw(self, context):
    tag_redraw()


def _upd_active_doc(self, context):
    if not (0 <= self.active_doc < len(self.docs)):
        return
    doc = self.docs[self.active_doc]
    ensure_composite(doc)
    sp = getattr(context, "space_data", None)
    if sp is not None and sp.type == "IMAGE_EDITOR":
        sp.image = doc.composite
    refresh(doc)


class PXS_Layer(PropertyGroup):
    name: StringProperty(name="Name", default="Layer")
    image: PointerProperty(type=bpy.types.Image)
    visible: BoolProperty(name="Visible", default=True, update=_upd_layer)
    opacity: FloatProperty(name="Opacity", default=1.0, min=0.0, max=1.0,
                           subtype="FACTOR", update=_upd_layer)
    blend_mode: EnumProperty(name="Blend Mode", items=BLEND_MODES, default="NORMAL",
                             update=_upd_layer)
    is_reference: BoolProperty(name="Reference",
                               description="Shown while painting but skipped on export",
                               default=False, update=_upd_redraw)


class PXS_Doc(PropertyGroup):
    name: StringProperty(name="Name", default="Texture")
    uid: StringProperty()
    width: IntProperty(default=64, min=1)
    height: IntProperty(default=64, min=1)
    layers: CollectionProperty(type=PXS_Layer)
    active_layer: IntProperty(default=0, update=_upd_redraw)
    composite: PointerProperty(type=bpy.types.Image)
    counter: IntProperty(default=0)
    mirror_cx: FloatProperty(name="Mirror X Line", default=-1.0, min=-1.0,
                             description="Canvas pixel position of the vertical mirror line (-1 = center)",
                             update=_upd_redraw)
    mirror_cy: FloatProperty(name="Mirror Y Line", default=-1.0, min=-1.0,
                             description="Canvas pixel position of the horizontal mirror line (-1 = center)",
                             update=_upd_redraw)
    max_preview: IntProperty(name="Max Preview Size", default=2048, min=64, max=8192,
                             description="Largest resolution the on-screen composite is built at",
                             update=_upd_doc)


class PXS_Swatch(PropertyGroup):
    color: FloatVectorProperty(subtype="COLOR_GAMMA", size=4, min=0.0, max=1.0,
                               default=(0.0, 0.0, 0.0, 1.0))


TOOL_DEFS = [
    ("PENCIL", "Pencil", "1-pixel hard pencil (P)", "GREASEPENCIL"),
    ("BRUSH", "Brush", "Hard brush with a size (B)", "BRUSH_DATA"),
    ("ERASER", "Eraser", "Erase to transparent (E)", "X"),
    ("FILL", "Paint Bucket", "Flood fill (F)", "SHADING_SOLID"),
    ("PICKER", "Color Picker", "Pick a color; right-click sets secondary. Tap K to switch, hold K to quick-pick and return", "EYEDROPPER"),
    ("LINE", "Line", "Line; hold Shift to snap to 45 degrees (L)", "IPO_LINEAR"),
    ("RECT", "Rectangle", "Rectangle; Shift = square (R)", "MESH_PLANE"),
    ("ELLIPSE", "Ellipse", "Ellipse; Shift = circle (O)", "MESH_CIRCLE"),
    ("GRADIENT", "Gradient", "Primary to secondary gradient (G)", "IPO_EASE_IN_OUT"),
    ("SELECT_RECT", "Rect Select", "Rectangle select; Shift/Ctrl add, Alt subtract, click to deselect (S)", "SELECT_SET"),
    ("WAND", "Magic Wand", "Select by color; Shift/Ctrl add, Alt subtract (W)", "SHADERFX"),
    ("MOVE", "Move Pixels", "Move the selected pixels (or whole layer); Shift locks axis (M)", "EMPTY_ARROWS"),
]
TOOL_ITEMS = [(t[0], t[1], t[2], ic(t[3]), i) for i, t in enumerate(TOOL_DEFS)]


class PXS_Props(PropertyGroup):
    docs: CollectionProperty(type=PXS_Doc)
    active_doc: IntProperty(default=0, update=_upd_active_doc)
    tool: EnumProperty(name="Tool", items=TOOL_ITEMS, default="PENCIL", update=_upd_redraw)
    primary_color: FloatVectorProperty(name="Primary", subtype="COLOR_GAMMA", size=4,
                                       min=0.0, max=1.0, default=(0.0, 0.0, 0.0, 1.0))
    secondary_color: FloatVectorProperty(name="Secondary", subtype="COLOR_GAMMA", size=4,
                                         min=0.0, max=1.0, default=(1.0, 1.0, 1.0, 1.0))
    alpha_blend: BoolProperty(name="Alpha Blending", default=True,
                              description="Semi-transparent colors blend over pixels. Off = overwrite pixels exactly")
    brush_size: IntProperty(name="Size", default=1, min=1, max=128, update=_upd_redraw)
    brush_shape: EnumProperty(name="Shape", items=[("SQUARE", "Square", ""), ("CIRCLE", "Circle", "")],
                              default="SQUARE")
    fill_mode: EnumProperty(name="Flood Mode", items=[
        ("CONTIGUOUS", "Contiguous", "Connected pixels of similar color"),
        ("GLOBAL", "Global", "Every pixel of similar color"),
        ("ISLAND", "UV Island", "Connected similar color, but only inside the clicked UV island"),
        ("OBJECT", "Object", "Every pixel the object's UVs cover")], default="CONTIGUOUS")
    tolerance: FloatProperty(name="Tolerance", default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    sample_mode: EnumProperty(name="Sampling", items=[("LAYER", "Layer", "Use the active layer"),
                                                      ("IMAGE", "Image", "Use all visible layers")],
                              default="LAYER")
    shape_style: EnumProperty(name="Style", items=[("OUTLINE", "Outline", ""), ("FILL", "Filled", ""),
                                                   ("BOTH", "Both", "Outline primary, fill secondary")],
                              default="OUTLINE")
    gradient_type: EnumProperty(name="Type", items=[("LINEAR", "Linear", ""), ("RADIAL", "Radial", "")],
                                default="LINEAR")
    show_grid: BoolProperty(name="Pixel Grid", default=True, update=_upd_redraw)
    grid_color: FloatVectorProperty(name="Grid", subtype="COLOR_GAMMA", size=4, min=0.0, max=1.0,
                                    default=(0.45, 0.45, 0.45, 0.45), update=_upd_redraw)
    grid_major: IntProperty(name="Major Every", default=8, min=0, max=256,
                            description="Draw a stronger line every N pixels (0 = off)", update=_upd_redraw)
    grid_major_color: FloatVectorProperty(name="Major", subtype="COLOR_GAMMA", size=4, min=0.0, max=1.0,
                                          default=(0.85, 0.85, 0.85, 0.55), update=_upd_redraw)
    grid_min_px: IntProperty(name="Hide Below (px)", default=6, min=1, max=64,
                             description="Hide the grid when a pixel is smaller than this on screen",
                             update=_upd_redraw)
    show_cursor: BoolProperty(name="Brush Cursor", default=True, update=_upd_redraw)
    show_uvs: BoolProperty(name="Show UVs", default=False, update=_upd_redraw,
                           description="Draw the UVs of objects that use this canvas")
    uv_opacity: FloatProperty(name="UV Opacity", default=0.8, min=0.0, max=1.0, subtype="FACTOR",
                              update=_upd_redraw)
    uv_color: FloatVectorProperty(name="UV Color", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0,
                                  default=(1.0, 0.55, 0.1), update=_upd_redraw)
    primary_alpha: IntProperty(name="Primary Opacity", min=0, max=255, subtype="NONE",
                               get=lambda self: int(round(self.primary_color[3] * 255)),
                               set=lambda self, v: _set_alpha(self, "primary_color", v),
                               description="Opacity - Alpha of the primary color (0-255)")
    secondary_alpha: IntProperty(name="Secondary Opacity", min=0, max=255,
                                 get=lambda self: int(round(self.secondary_color[3] * 255)),
                                 set=lambda self, v: _set_alpha(self, "secondary_color", v),
                                 description="Opacity - Alpha of the secondary color (0-255)")
    palette: CollectionProperty(type=PXS_Swatch)
    paint3d: BoolProperty(name="Pixel Paint", default=False)
    mirror_x: BoolProperty(name="Mirror X", default=False, update=_upd_redraw,
                           description="Live symmetry: left and right halves mirror each other")
    mirror_y: BoolProperty(name="Mirror Y", default=False, update=_upd_redraw,
                           description="Live symmetry: top and bottom halves mirror each other")
    mirror3d_x: BoolProperty(name="X", default=False, update=_upd_redraw,
                             description="Mirror 3D painting across the X axis")
    mirror3d_y: BoolProperty(name="Y", default=False, update=_upd_redraw,
                             description="Mirror 3D painting across the Y axis")
    mirror3d_z: BoolProperty(name="Z", default=False, update=_upd_redraw,
                             description="Mirror 3D painting across the Z axis")
    mirror3d_space: EnumProperty(name="Mirror Around", items=[
        ("LOCAL", "Object Origin", "Mirror around the object's origin and local axes"),
        ("WORLD", "World", "Mirror around the world origin and world axes")], default="LOCAL",
        update=_upd_redraw)
    show_mirror: BoolProperty(name="Show Mirror Plane", default=True, update=_upd_redraw)
    paint3d_object: PointerProperty(type=bpy.types.Object)
    show_alpha3d: BoolProperty(name="Show Transparency", default=False, update=_upd_redraw,
                               description="Checkerboard over transparent pixels on the model")
    grid3d_opacity: FloatProperty(name="Grid Opacity", default=1.0, min=0.0, max=1.0,
                                  subtype="FACTOR", update=_upd_redraw)


def _set_alpha(P, attr, v):
    c = list(getattr(P, attr))
    c[3] = max(0, min(255, int(v))) / 255.0
    setattr(P, attr, c)


PICO8 = ["000000", "1D2B53", "7E2553", "008751", "AB5236", "5F574F", "C2C3C7", "FFF1E8",
         "FF004D", "FFA300", "FFEC27", "00E436", "29ADFF", "83769C", "FF77A8", "FFCCAA"]


def reset_palette(P):
    P.palette.clear()
    for hx in PICO8:
        sw = P.palette.add()
        sw.color = (int(hx[0:2], 16) / 255, int(hx[2:4], 16) / 255, int(hx[4:6], 16) / 255, 1.0)


# ----------------------------------------------------------------------------
# Strokes (one per mouse press)
# ----------------------------------------------------------------------------
class _Stroke:
    needs_layer = True
    max_bridge = 1 << 30
    is3d = False
    begun = False
    last_mouse = None
    mapper = None

    def __init__(self, context, doc, area, region, event):
        self.ok = True
        self.P = context.scene.pxs
        self.doc = doc
        self.area, self.region = area, region
        self.button = event.type
        self.right = event.type == "RIGHTMOUSE"
        self.changed = False
        c1 = np.array(self.P.primary_color, np.float32)
        c2 = np.array(self.P.secondary_color, np.float32)
        self.c1, self.c2 = (c2, c1) if self.right else (c1, c2)
        self.layer = active_layer(doc)
        self.arr = None
        a = layer_array(self.layer)
        if a is not None:
            self.h, self.w = a.shape[:2]
        else:
            self.w, self.h = doc.width, doc.height
        if self.needs_layer:
            if a is None:
                self.ok = False
                return
            self.arr = a
            self.before = a.copy()
            self.sel = sel_for(doc, self.w, self.h)
            self._prep_composite()

    def px(self, uv):
        return int(math.floor(uv[0] * self.w)), int(math.floor(uv[1] * self.h))

    def _prep_composite(self):
        doc = self.doc
        self.DW, self.DH = display_size(doc)
        n, ai = len(doc.layers), doc.active_layer
        below = [doc.layers[i] for i in range(n - 1, ai, -1) if doc.layers[i].visible]
        above = [doc.layers[i] for i in range(ai - 1, -1, -1) if doc.layers[i].visible]
        self.below = composite_layers(below, self.DW, self.DH)
        self.above = [(resample(layer_array(l), self.DW, self.DH), l.opacity, l.blend_mode)
                      for l in above if l.image is not None]

    def show(self):
        out = self.below
        L = self.layer
        if L.visible:
            out = blend_over(out, resample(self.arr, self.DW, self.DH), L.opacity, L.blend_mode)
        for a, o, m in self.above:
            out = blend_over(out, a, o, m)
        push_composite(self.doc, out)

    def paint(self, ys, xs, color, erase=False, mirror=True):
        if mirror and not self.is3d:
            ys, xs = mirror_points_2d(self.doc, self.P, ys, xs, self.w, self.h)
        ys, xs = clip_pts(ys, xs, self.h, self.w, self.sel)
        if ys.size == 0:
            return
        if erase:
            if self.P.alpha_blend and color[3] < 1.0:
                p = self.before[ys, xs].copy()
                p[:, 3] *= (1.0 - color[3])
                self.arr[ys, xs] = p
            else:
                self.arr[ys, xs] = 0.0
        elif self.P.alpha_blend and color[3] < 1.0:
            self.arr[ys, xs] = over_pixels(color, self.before[ys, xs])
        else:
            self.arr[ys, xs] = color
        self.changed = True

    def begin(self, uv, event):
        pass

    def move(self, uv, event):
        pass

    # multi-channel API: channel 0 is the real cursor, the rest are 3D mirror copies
    def begin_multi(self, uvs, hints, event):
        if uvs and uvs[0] is not None:
            self.begin(uvs[0], event)

    def move_multi(self, uvs, hints, event):
        if uvs and uvs[0] is not None:
            self.move(uvs[0], event)

    def finish(self):
        if self.needs_layer and self.changed:
            push_undo(self.doc, self.layer.image.name, self.before)
            _dirty.add(self.layer.image.name)

    def cancel(self):
        if self.needs_layer and self.changed:
            self.arr[...] = self.before
            self.show()


class _BrushStroke(_Stroke):
    def _setup(self):
        t = self.P.tool
        self.erase = t == "ERASER"
        size = 1 if t == "PENCIL" else self.P.brush_size
        self.oy, self.ox = brush_offsets(size, "SQUARE" if t == "PENCIL" else self.P.brush_shape)
        self.lasts = {}

    def begin(self, uv, event):
        self.begin_multi([uv], [None], event)

    def move(self, uv, event):
        self.move_multi([uv], [None], event)

    def begin_multi(self, uvs, hints, event):
        self._setup()
        for i, uv in enumerate(uvs):
            if uv is None:
                continue
            p = self.px(uv)
            self.stamp(np.array([p[1]]), np.array([p[0]]))
            self.lasts[i] = p
        self.show()

    def move_multi(self, uvs, hints, event):
        changed = False
        for i, uv in enumerate(uvs):
            if uv is None:
                self.lasts.pop(i, None)
                continue
            p = self.px(uv)
            last = self.lasts.get(i)
            if last == p:
                continue
            if last is None or max(abs(p[0] - last[0]), abs(p[1] - last[1])) > self.max_bridge:
                # new segment, or jumped across a UV seam: don't draw through the gap
                self.stamp(np.array([p[1]]), np.array([p[0]]))
            else:
                ly, lx = line_pts(last[0], last[1], p[0], p[1])
                self.stamp(ly[1:], lx[1:])
            self.lasts[i] = p
            changed = True
        if changed:
            self.show()

    def stamp(self, ly, lx):
        ys = (ly[:, None] + self.oy[None, :]).ravel()
        xs = (lx[:, None] + self.ox[None, :]).ravel()
        self.paint(ys, xs, self.c1, self.erase)


class _ShapeStroke(_Stroke):
    def begin(self, uv, event):
        self.begin_multi([uv], [None], event)

    def move(self, uv, event):
        self.move_multi([uv], [None], event)

    def begin_multi(self, uvs, hints, event):
        self.p0s = {i: self.px(uv) for i, uv in enumerate(uvs) if uv is not None}
        self.lastkey = None
        self.move_multi(uvs, hints, event)

    def move_multi(self, uvs, hints, event):
        pts = {i: self.px(uv) for i, uv in enumerate(uvs) if uv is not None and i in self.p0s}
        if 0 not in pts:
            return
        key = (tuple(sorted(pts.items())), event.shift)
        if key == self.lastkey:
            return
        self.lastkey = key
        self.arr[...] = self.before
        self.changed = False
        for i, p in pts.items():
            if self.P.tool == "GRADIENT" and i != 0:
                continue
            self.render(self.p0s[i], p, event.shift)
        self.changed = True
        self.show()

    def render(self, p0, p1, shift):
        P = self.P
        tool = P.tool
        x0, y0 = p0
        x1, y1 = p1
        if tool == "LINE":
            if shift:
                x1, y1 = snap45(x0, y0, x1, y1)
            oy, ox = brush_offsets(P.brush_size, P.brush_shape)
            ly, lx = line_pts(x0, y0, x1, y1)
            self.paint((ly[:, None] + oy).ravel(), (lx[:, None] + ox).ravel(), self.c1)
        elif tool in ("RECT", "ELLIPSE"):
            if shift:
                x1, y1 = square_pt(x0, y0, x1, y1)
            xa, xb = sorted((x0, x1))
            ya, yb = sorted((y0, y1))
            gy, gx = np.mgrid[ya:yb + 1, xa:xb + 1]
            if tool == "RECT":
                filled = np.ones(gy.shape, bool)
            else:
                cx, cy = (xa + xb + 1) / 2.0, (ya + yb + 1) / 2.0
                rx, ry = (xb - xa + 1) / 2.0, (yb - ya + 1) / 2.0
                filled = ((gx + 0.5 - cx) / rx) ** 2 + ((gy + 0.5 - cy) / ry) ** 2 <= 1.0
            inner = erode4(filled, P.brush_size)
            outline = filled & ~inner
            if P.shape_style == "FILL":
                self.paint(gy[filled], gx[filled], self.c1)
            else:
                if P.shape_style == "BOTH":
                    self.paint(gy[inner], gx[inner], self.c2)
                self.paint(gy[outline], gx[outline], self.c1)
        elif tool == "GRADIENT":
            if (x0, y0) == (x1, y1):
                return
            yy, xx = np.mgrid[0:self.h, 0:self.w]
            fx = xx - x0
            fy = yy - y0
            dx, dy = x1 - x0, y1 - y0
            if P.gradient_type == "RADIAL":
                t = np.sqrt(fx * fx + fy * fy) / math.hypot(dx, dy)
            else:
                t = (fx * dx + fy * dy) / float(dx * dx + dy * dy)
            t = np.clip(t, 0.0, 1.0)[..., None].astype(np.float32)
            col = self.c1 * (1 - t) + self.c2 * t
            m = self.sel if self.sel is not None else np.ones((self.h, self.w), bool)
            self.arr[m] = col[m]


def region_mask(stroke, src, x, y, hint=None):
    """Mask for bucket / wand according to the flood mode."""
    P = stroke.P
    mode = P.fill_mode
    w, h = src.shape[1], src.shape[0]
    if mode in ("ISLAND", "OBJECT"):
        if hint is None and stroke.is3d:
            hint = _state.get("last_hit")
        cov = uv_coverage(bpy.context.scene, stroke.doc, w, h, mode, x, y, hint)
        if cov is None:
            mode = "CONTIGUOUS"  # canvas isn't on an object (or click missed the UVs)
        elif mode == "OBJECT":
            return cov
        else:
            match = select_by_color(src, x, y, P.tolerance, False) & cov
            if match[y, x]:
                return flood_region(match, x, y)
            return match
    return select_by_color(src, x, y, P.tolerance, mode == "CONTIGUOUS")


class _FillStroke(_Stroke):
    def begin(self, uv, event):
        self.begin_multi([uv], [None], event)

    def begin_multi(self, uvs, hints, event):
        seeds = []
        for i, uv in enumerate(uvs):
            if uv is not None:
                seeds.append((self.px(uv), hints[i] if i < len(hints) else None))
        if not seeds:
            return
        if not self.is3d and (self.P.mirror_x or self.P.mirror_y):
            (x, y), _h = seeds[0]
            my, mx = mirror_points_2d(self.doc, self.P, np.array([y]), np.array([x]), self.w, self.h)
            seeds = [((int(a), int(b)), None) for b, a in zip(my, mx)]
        if self.P.sample_mode == "IMAGE":
            src = composite_layers(visible_bottom_up(self.doc), self.w, self.h)
        else:
            src = self.arr
        mask = np.zeros((self.h, self.w), bool)
        for (x, y), hint in seeds:
            if 0 <= x < self.w and 0 <= y < self.h:
                mask |= region_mask(self, src, x, y, hint)
        if self.sel is not None:
            mask &= self.sel
        ys, xs = np.nonzero(mask)
        self.paint(ys, xs, self.c1, mirror=False)
        self.show()


class _PickerStroke(_Stroke):
    needs_layer = False

    def finish(self):
        hold = _state.get("pick_hold")
        if hold is not None:
            hold["picked"] = True
        prev = _state.pop("pick_restore", None)
        if prev is not None and self.P.tool == "PICKER":
            self.P.tool = prev  # K was released mid-pick: go back now
            tag_redraw()

    def begin(self, uv, event):
        self.pick(uv)

    def move(self, uv, event):
        self.pick(uv)

    def pick(self, uv):
        if self.P.sample_mode == "IMAGE":
            a = _last_comp.get(self.doc.uid)
        else:
            a = layer_array(self.layer)
        if a is None:
            return
        h, w = a.shape[:2]
        x, y = int(math.floor(uv[0] * w)), int(math.floor(uv[1] * h))
        if 0 <= x < w and 0 <= y < h:
            c = tuple(float(v) for v in a[y, x])
            if self.right:
                self.P.secondary_color = c
            else:
                self.P.primary_color = c
            tag_redraw()


def _combine(mode, old, new):
    if mode == "SET" or old is None:
        return new if mode != "SUB" else None
    if mode == "ADD":
        return old | new
    return old & ~new


class _SelectRectStroke(_Stroke):
    needs_layer = False

    def begin(self, uv, event):
        self.mode = "ADD" if (event.shift or event.ctrl) else ("SUB" if event.alt else "SET")
        old = get_sel(self.doc)
        self.old = None if old is None else resample(old, self.w, self.h).copy()
        self.p0 = self.px(uv)
        self.moved = False
        self.apply(self.p0)

    def move(self, uv, event):
        p = self.px(uv)
        if p != self.p0:
            self.moved = True
        self.apply(p)

    def apply(self, p1):
        x0, y0 = self.p0
        x1, y1 = p1
        xa, xb = sorted((x0, x1))
        ya, yb = sorted((y0, y1))
        xa, ya = max(xa, 0), max(ya, 0)
        xb, yb = min(xb, self.w - 1), min(yb, self.h - 1)
        m = np.zeros((self.h, self.w), bool)
        if xa <= xb and ya <= yb:
            m[ya:yb + 1, xa:xb + 1] = True
        set_sel(self.doc, _combine(self.mode, self.old, m))

    def finish(self):
        if not self.moved and self.mode == "SET":
            set_sel(self.doc, None)

    def cancel(self):
        set_sel(self.doc, self.old)


class _WandStroke(_Stroke):
    needs_layer = False

    def begin(self, uv, event):
        a = layer_array(self.layer)
        if a is None:
            return
        x, y = self.px(uv)
        if not (0 <= x < self.w and 0 <= y < self.h):
            return
        mode = "ADD" if (event.shift or event.ctrl) else ("SUB" if event.alt else "SET")
        src = composite_layers(visible_bottom_up(self.doc), self.w, self.h) \
            if self.P.sample_mode == "IMAGE" else a
        m = region_mask(self, src, x, y)
        old = get_sel(self.doc)
        old = None if old is None else resample(old, self.w, self.h)
        set_sel(self.doc, _combine(mode, old, m))


class _MoveStroke(_Stroke):
    def begin(self, uv, event):
        self.p0 = self.px(uv)
        m = self.sel if self.sel is not None else np.ones((self.h, self.w), bool)
        self.floating = self.before.copy()
        self.floating[~m] = 0.0
        self.base = self.before.copy()
        self.base[m] = 0.0
        s = get_sel(self.doc)
        self.sel0 = None if s is None else s.copy()
        self.last_d = (0, 0)

    def move(self, uv, event):
        p = self.px(uv)
        dx, dy = p[0] - self.p0[0], p[1] - self.p0[1]
        if event.shift:
            if abs(dx) >= abs(dy):
                dy = 0
            else:
                dx = 0
        if (dx, dy) == self.last_d:
            return
        self.last_d = (dx, dy)
        self.arr[...] = blend_over(self.base, shift_arr(self.floating, dx, dy))
        self.changed = True
        if self.sel0 is not None:
            sh, sw = self.sel0.shape
            set_sel(self.doc, shift_arr(self.sel0, round(dx * sw / self.w), round(dy * sh / self.h)))
        self.show()

    def cancel(self):
        super().cancel()
        set_sel(self.doc, self.sel0)


class _MirrorDragStroke(_Stroke):
    needs_layer = False
    axis = "X"

    def begin(self, uv, event):
        self.move(uv, event)

    def move(self, uv, event):
        d = self.doc
        if self.axis == "X":
            d.mirror_cx = min(max(round(uv[0] * d.width * 2) / 2.0, 0.0), float(d.width))
        else:
            d.mirror_cy = min(max(round(uv[1] * d.height * 2) / 2.0, 0.0), float(d.height))
        tag_redraw()

    def cancel(self):
        pass


def near_mirror_line(doc, P, region, mx, my, tol=7):
    """'X' / 'Y' when the mouse is within tol screen pixels of a 2D mirror line."""
    if not (P.mirror_x or P.mirror_y) or not P.show_mirror:
        return None
    v2d = region.view2d
    u, v = v2d.region_to_view(mx - region.x, my - region.y)
    u0, v0 = v2d.region_to_view(0, 0)
    u1, v1 = v2d.region_to_view(1000, 1000)
    if u1 == u0 or v1 == v0:
        return None
    su, sv = 1000.0 / (u1 - u0), 1000.0 / (v1 - v0)
    cx, cy = mirror_center(doc)
    if P.mirror_x and -0.02 <= v <= 1.02 and abs(u - cx / doc.width) * su <= tol:
        return "X"
    if P.mirror_y and -0.02 <= u <= 1.02 and abs(v - cy / doc.height) * sv <= tol:
        return "Y"
    return None


STROKES = {
    "PENCIL": _BrushStroke, "BRUSH": _BrushStroke, "ERASER": _BrushStroke,
    "LINE": _ShapeStroke, "RECT": _ShapeStroke, "ELLIPSE": _ShapeStroke, "GRADIENT": _ShapeStroke,
    "FILL": _FillStroke, "PICKER": _PickerStroke,
    "SELECT_RECT": _SelectRectStroke, "WAND": _WandStroke, "MOVE": _MoveStroke,
}


# ----------------------------------------------------------------------------
# Edit actions (shared by shortcuts and buttons)
# ----------------------------------------------------------------------------
def act_select_all(doc):
    a = layer_array(active_layer(doc))
    w, h = (a.shape[1], a.shape[0]) if a is not None else (doc.width, doc.height)
    set_sel(doc, np.ones((h, w), bool))


def act_invert_sel(doc):
    m = get_sel(doc)
    if m is not None:
        set_sel(doc, ~m)


def act_erase_sel(doc):
    def fn(a, sel):
        if sel is None:
            a[...] = 0.0
        else:
            a[sel] = 0.0
        return a
    return layer_edit(doc, fn)


def act_fill_sel(doc, color):
    c = np.array(color, np.float32)

    def fn(a, sel):
        if sel is None:
            a[...] = c
        else:
            a[sel] = c
        return a
    return layer_edit(doc, fn)


def act_copy(doc):
    a = layer_array(active_layer(doc))
    if a is None:
        return False
    m = sel_for(doc, a.shape[1], a.shape[0])
    if m is None:
        m = np.ones(a.shape[:2], bool)
    data = a.copy()
    data[~m] = 0.0
    _clip["data"], _clip["mask"] = data, m.copy()
    return True


def act_paste_new_layer(doc, P):
    data = _clip.get("data")
    if data is None:
        return False
    mask = _clip["mask"]
    h, w = data.shape[:2]
    if abs(w / h - doc.width / doc.height) > 1e-3:
        nh = max(1, round(w * doc.height / doc.width))
        data, mask = resample(data, w, nh), resample(mask, w, nh)
    new_layer(doc, "Pasted", data, index=doc.active_layer)
    set_sel(doc, mask)
    P.tool = "MOVE"
    refresh(doc)
    return True


def act_swap(P):
    a = tuple(P.primary_color)
    P.primary_color = tuple(P.secondary_color)
    P.secondary_color = a


TOOL_KEYS = {"P": "PENCIL", "B": "BRUSH", "E": "ERASER", "F": "FILL", "K": "PICKER",
             "L": "LINE", "R": "RECT", "O": "ELLIPSE", "G": "GRADIENT",
             "S": "SELECT_RECT", "W": "WAND", "M": "MOVE"}


def handle_key(context, doc, event):
    P = context.scene.pxs
    t = event.type
    if event.ctrl or event.oskey:
        if t == "Z":
            do_undo(doc, redo=event.shift)
        elif t == "Y":
            do_undo(doc, redo=True)
        elif t == "A":
            act_select_all(doc)
        elif t == "D":
            set_sel(doc, None)
        elif t == "I":
            act_invert_sel(doc)
        elif t == "C":
            act_copy(doc)
        elif t == "V":
            act_paste_new_layer(doc, P)
        else:
            return False
        return True
    if event.alt:
        return False
    if t in TOOL_KEYS:
        P.tool = TOOL_KEYS[t]
    elif t == "X":
        act_swap(P)
    elif t == "LEFT_BRACKET":
        P.brush_size = max(1, P.brush_size - 1)
    elif t == "RIGHT_BRACKET":
        P.brush_size = P.brush_size + 1
    elif t == "DEL":
        act_erase_sel(doc)
    elif t == "BACK_SPACE":
        act_fill_sel(doc, P.primary_color)
    elif t == "H":
        P.show_grid = not P.show_grid
    else:
        return False
    tag_redraw()
    return True


# ----------------------------------------------------------------------------
# Painting session (modal) + overlay drawing
# ----------------------------------------------------------------------------
_BLOCK_REGIONS = {"UI", "TOOLS", "HEADER", "TOOL_HEADER", "FOOTER", "TOOL_PROPS",
                  "ASSET_SHELF", "ASSET_SHELF_HEADER"}


def _blocked(area, mx, my):
    for r in area.regions:
        if r.type in _BLOCK_REGIONS and r.width > 1 and r.height > 1:
            if r.x <= mx < r.x + r.width and r.y <= my < r.y + r.height:
                return True
    return False


def hit_test(context, event):
    """Return (area, region, doc, mapper, is3d) for the canvas under the mouse, or None.
    mapper(mx, my) converts window mouse coords to texture UV (or None on a miss)."""
    win = context.window
    if win is None:
        return None
    mx, my = event.mouse_x, event.mouse_y
    P = context.scene.pxs
    for area in win.screen.areas:
        if not (area.x <= mx < area.x + area.width and area.y <= my < area.y + area.height):
            continue
        if area.type == "IMAGE_EDITOR":
            space = area.spaces.active
            doc = find_doc_by_image(context.scene, space.image)
            if doc is None or space.mode != "VIEW" or _blocked(area, mx, my):
                return None
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region is None:
                return None

            def mapper(x, y, region=region):
                return region.view2d.region_to_view(x - region.x, y - region.y)
            return area, region, doc, mapper, False
        if area.type == "VIEW_3D" and P.paint3d:
            ob = P.paint3d_object
            if ob is None or ob.mode != "OBJECT" or _blocked(area, mx, my):
                return None
            doc = doc_for_object(context.scene, ob)
            if doc is None:
                return None
            region = None
            for r in area.regions:
                if r.type == "WINDOW" and r.x <= mx < r.x + r.width and r.y <= my < r.y + r.height:
                    region = r
            if region is None or region.data is None:
                return None

            def mapper(x, y, region=region, ob=ob):
                return ray_uv(region, region.data, ob, x, y)
            return area, region, doc, mapper, True
        return None
    return None


# ---- 3D mesh data / raycasting ----
class _MeshData:
    pass


def build_mesh_data(ob):
    """Triangulated evaluated mesh with UVs, a BVH for raycasts and a draw batch."""
    if ob is None or ob.type != "MESH":
        return None
    dg = bpy.context.evaluated_depsgraph_get()
    ob_eval = ob.evaluated_get(dg)
    me = ob_eval.to_mesh()
    try:
        if me is None or not me.uv_layers or not me.polygons:
            return None
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        loops = np.empty(n * 3, np.int64)
        verts = np.empty(n * 3, np.int64)
        me.loop_triangles.foreach_get("loops", loops)
        me.loop_triangles.foreach_get("vertices", verts)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        uvs = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uvs)
        npoly = len(me.polygons)
        starts = np.empty(npoly, np.int64)
        totals = np.empty(npoly, np.int64)
        me.polygons.foreach_get("loop_start", starts)
        me.polygons.foreach_get("loop_total", totals)
    finally:
        ob_eval.to_mesh_clear()
    md = _MeshData()
    md.pos = np.ascontiguousarray(co.reshape(-1, 3)[verts], np.float32)
    md.uv = np.ascontiguousarray(uvs.reshape(-1, 2)[loops], np.float32)
    md.bvh = BVHTree.FromPolygons(md.pos.tolist(), np.arange(n * 3).reshape(-1, 3).tolist())
    md.batch = None
    ext = md.pos.max(0) - md.pos.min(0) if len(md.pos) else np.ones(3)
    md.tol = max(float(np.linalg.norm(ext)) * 0.03, 1e-4)  # how far a mirrored hit may miss the surface
    md.bbox = (md.pos.min(0), md.pos.max(0)) if len(md.pos) else (np.zeros(3), np.ones(3))
    md.vidx = verts
    md.rasters = {}
    md.islands = None
    # real polygon edges in UV space (for the Image Editor overlay)
    uv2 = uvs.reshape(-1, 2)
    li = np.arange(len(uv2))
    poly = np.repeat(np.arange(len(starts)), totals)
    pos_in = li - starts[poly]
    nxt = np.where(pos_in == totals[poly] - 1, starts[poly], li + 1)
    md.uv_edges = np.ascontiguousarray(np.stack([uv2[li], uv2[nxt]], 1), np.float32)  # (m, 2, 2)
    return md


def uv_islands(md):
    """Island id per triangle (triangles sharing a UV corner on the same vertex are connected)."""
    if md.islands is not None:
        return md.islands
    n = len(md.uv) // 3
    keys = np.stack([md.vidx, np.round(md.uv[:, 0] * 1e5).astype(np.int64),
                     np.round(md.uv[:, 1] * 1e5).astype(np.int64)], 1)
    _u, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    owner = {}
    for i, cid in enumerate(inv.tolist()):
        t = i // 3
        o = owner.get(cid)
        if o is None:
            owner[cid] = t
        else:
            ra, rb = find(t), find(o)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(t) for t in range(n)], np.int64)
    _r, md.islands = np.unique(roots, return_inverse=True)
    md.islands = md.islands.ravel()
    return md.islands


def uv_raster(md, w, h):
    """(h, w) map of island id per pixel (-1 = not covered by the object's UVs)."""
    lab = md.rasters.get((w, h))
    if lab is not None:
        return lab
    isl = uv_islands(md)
    lab = np.full((h, w), -1, np.int32)
    tris = (md.uv.reshape(-1, 3, 2) * np.array([w, h], np.float32)).astype(np.float64)
    for t in range(len(tris)):
        tri = tris[t]
        c = tri.mean(0)
        tri = tri - np.floor(c / np.array([w, h])) * np.array([w, h])  # wrap tiles into 0-1
        (ax, ay), (bx, by), (cx, cy) = tri
        x0 = max(int(math.floor(tri[:, 0].min())), 0)
        x1 = min(int(math.floor(tri[:, 0].max())), w - 1)
        y0 = max(int(math.floor(tri[:, 1].min())), 0)
        y1 = min(int(math.floor(tri[:, 1].max())), h - 1)
        if x0 > x1 or y0 > y1:
            continue
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        px, py = gx + 0.5, gy + 0.5
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) > 1e-12:
            l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d
            l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            lab[gy[inside], gx[inside]] = isl[t]
        for vx, vy in tri:  # make sure tiny triangles still claim their pixels
            ix, iy = int(math.floor(vx)), int(math.floor(vy))
            if 0 <= ix < w and 0 <= iy < h and lab[iy, ix] < 0:
                lab[iy, ix] = isl[t]
    md.rasters[(w, h)] = lab
    return lab


def objects_for_doc(scene, doc):
    return [ob for ob in scene.objects if ob.type == "MESH" and ob.get("pxs_doc") == doc.uid]


def uv_coverage(scene, doc, w, h, mode, x, y, hint=None):
    """Pixel mask of the clicked UV island or of whole objects using this canvas (or None)."""
    obs = objects_for_doc(scene, doc)
    if not obs:
        return None
    if mode == "OBJECT":
        m = np.zeros((h, w), bool)
        for ob in obs:
            md = mesh_data(ob)
            if md is not None:
                m |= uv_raster(md, w, h) >= 0
        return m
    if hint is not None:
        ob = bpy.data.objects.get(hint[0])
        md = mesh_data(ob) if ob is not None else None
        if md is not None and hint[1] < len(md.uv) // 3:
            return uv_raster(md, w, h) == uv_islands(md)[hint[1]]
    for ob in obs:
        md = mesh_data(ob)
        if md is None:
            continue
        lab = uv_raster(md, w, h)
        if 0 <= x < w and 0 <= y < h and lab[y, x] >= 0:
            return lab == lab[y, x]
    return None


def mesh_data(ob, build=True):
    if ob is None:
        return None
    md = _mesh_cache.get(ob.name)
    if md is None and build:
        md = build_mesh_data(ob)
        if md is not None:
            _mesh_cache[ob.name] = md
    return md


def uv_from_hit(md, idx, loc):
    a, b, c = (Vector(v) for v in md.pos[idx * 3: idx * 3 + 3])
    ua, ub, uc = (Vector((u[0], u[1], 0.0)) for u in md.uv[idx * 3: idx * 3 + 3])
    p = barycentric_transform(loc, a, b, c, ua, ub, uc)
    return p.x % 1.0, p.y % 1.0


def ray_uv(region, rv3d, ob, mx, my):
    md = mesh_data(ob)
    if md is None:
        return None
    coord = (mx - region.x, my - region.y)
    o = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    d = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    mi = ob.matrix_world.inverted_safe()
    o2 = mi @ o
    d2 = (mi.to_3x3() @ d).normalized()
    loc, _nor, idx, _dist = md.bvh.ray_cast(o2, d2)
    if loc is None:
        return None
    _state["last_hit"] = (ob.name, idx, loc.copy())
    return uv_from_hit(md, idx, loc)


def _rebuild_later(name):
    def _do():
        ob = bpy.data.objects.get(name)
        if ob is not None:
            try:
                md = build_mesh_data(ob)
                if md is not None:
                    _mesh_cache[name] = md
            except Exception as e:
                print("PixelBlend mesh rebuild failed:", e)
        _state.get("pending", set()).discard(name)
        tag_redraw()
        return None
    bpy.app.timers.register(_do, first_interval=0.05)


LETTER_KEYS = {chr(c) for c in range(ord("A"), ord("Z") + 1)} - {"N", "T"}


class PXS_OT_session(Operator):
    bl_idname = "pxs.session"
    bl_label = "Start / Stop Painting"
    bl_description = "Toggle the PixelBlend painting session (Image Editor canvases and 3D Pixel Paint)"

    def invoke(self, context, event):
        if _state["running"]:
            _state["stop"] = True
            tag_redraw()
            return {"CANCELLED"}
        _state.update(running=True, stop=False)
        self.stroke = None
        for area in context.window.screen.areas:
            if area.type == "IMAGE_EDITOR":
                sp = area.spaces.active
                d = find_doc_by_image(context.scene, sp.image)
                if d is not None:
                    sp.mode = "VIEW"
                    refresh(d)
        context.window_manager.modal_handler_add(self)
        tag_redraw()
        return {"RUNNING_MODAL"}

    def _end(self):
        if self.stroke is not None:
            self.stroke.finish()
            self.stroke = None
        _state.update(running=False, stop=False, hover=None)
        write_back(pack=False)
        tag_redraw()
        return {"FINISHED"}

    def _end_pick_hold(self, context):
        """K released: return to the previous tool if K was held or a color was picked."""
        hold = _state.pop("pick_hold", None)
        if hold is None:
            return
        P = context.scene.pxs
        if self.stroke is not None and isinstance(self.stroke, _PickerStroke):
            _state["pick_restore"] = hold["prev"]  # finish the pick first
            return
        if (hold["picked"] or time.time() - hold["t"] > 0.35) and P.tool == "PICKER":
            P.tool = hold["prev"]
        tag_redraw()

    def modal(self, context, event):
        if _state["stop"] or not _state["running"]:
            return self._end()
        try:
            if event.type == "K" and event.value == "RELEASE" and _state.get("pick_hold") is not None:
                self._end_pick_hold(context)
                if self.stroke is None and hit_test(context, event) is None:
                    return {"PASS_THROUGH"}
                return {"RUNNING_MODAL"}
            if self.stroke is not None:
                return self._stroke_event(context, event)
            hit = hit_test(context, event)
            if hit is None:
                if _state["hover"] is not None:
                    _state["hover"] = None
                    tag_redraw()
                return {"PASS_THROUGH"}
            area, region, doc, mapper, is3d = hit
            if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
                uv = mapper(event.mouse_x, event.mouse_y)
                _state["hover"] = None if uv is None else (area.as_pointer(), uv[0], uv[1], doc.uid)
                area.tag_redraw()
                return {"PASS_THROUGH"}
            if event.type in {"LEFTMOUSE", "RIGHTMOUSE"} and event.value == "PRESS":
                if not doc.layers:
                    return {"RUNNING_MODAL"}
                P = context.scene.pxs
                axis = None if is3d else near_mirror_line(doc, P, region, event.mouse_x, event.mouse_y)
                if axis is not None and event.type == "LEFTMOUSE":
                    st = _MirrorDragStroke(context, doc, area, region, event)
                    st.axis, st.mapper, st.is3d = axis, mapper, False
                    st.last_mouse = (event.mouse_x, event.mouse_y)
                    st.begin(mapper(event.mouse_x, event.mouse_y), event)
                    st.begun = True
                    self.stroke = st
                    return {"RUNNING_MODAL"}
                cls = STROKES.get(P.tool)
                st = cls(context, doc, area, region, event)
                if not st.ok:
                    self.report({"WARNING"}, "No active layer to paint on")
                    return {"RUNNING_MODAL"}
                st.mapper, st.is3d = mapper, is3d
                if is3d:
                    st.max_bridge = 6
                st.last_mouse = (event.mouse_x, event.mouse_y)
                st.ob = P.paint3d_object if is3d else None
                uvs, hints = self._channels(st, event.mouse_x, event.mouse_y)
                if uvs[0] is not None:
                    st.begin_multi(uvs, hints, event)
                    st.begun = True
                self.stroke = st
                return {"RUNNING_MODAL"}
            if event.type == "K" and event.value == "PRESS" and not (
                    event.ctrl or event.alt or event.shift or event.oskey):
                P = context.scene.pxs
                if getattr(event, "is_repeat", False) or _state.get("pick_hold") is not None:
                    return {"RUNNING_MODAL"}  # key auto-repeat while held
                if P.tool != "PICKER":
                    _state["pick_hold"] = {"prev": P.tool, "t": time.time(), "picked": False}
                    P.tool = "PICKER"
                    tag_redraw()
                return {"RUNNING_MODAL"}
            if event.value == "PRESS":
                if is3d and event.type == "TAB" and not (event.ctrl or event.shift or event.alt):
                    exit_paint3d(context)
                    return {"RUNNING_MODAL"}
                if handle_key(context, doc, event):
                    return {"RUNNING_MODAL"}
                if is3d and event.type in LETTER_KEYS and not (event.ctrl or event.alt or event.oskey):
                    return {"RUNNING_MODAL"}  # keep Blender's G/R/S/A etc. from firing in paint mode
            if is3d and event.type in {"LEFTMOUSE", "RIGHTMOUSE"}:
                return {"RUNNING_MODAL"}
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, f"PixelBlend: {e}")
            self.stroke = None
        return {"PASS_THROUGH"}

    def _channels(self, st, x, y):
        """Cursor UV plus 3D mirror copies: ([uv, ...], [hint, ...])."""
        uv = st.mapper(x, y)
        if uv is None or not st.is3d or isinstance(st, _MirrorDragStroke):
            return [uv], [None]
        hit = _state.get("last_hit")
        uvs, hints = [uv], [hit[:2] if hit else None]
        for muv, mh in mirror_uvs_3d(st.P, getattr(st, "ob", None)):
            uvs.append(muv)
            hints.append(mh)
        return uvs, hints

    def _stroke_event(self, context, event):
        st = self.stroke
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFT_SHIFT", "RIGHT_SHIFT"}:
            mx, my = event.mouse_x, event.mouse_y
            pts = [(mx, my)]
            if st.is3d and st.last_mouse is not None:
                lx, ly = st.last_mouse
                n = int(max(abs(mx - lx), abs(my - ly)) // 2)
                if n > 1:
                    pts = [(lx + (mx - lx) * i / n, ly + (my - ly) * i / n) for i in range(1, n + 1)]
            st.last_mouse = (mx, my)
            for x, y in pts:
                uvs, hints = self._channels(st, x, y)
                uv = uvs[0]
                if uv is None:
                    continue
                _state["hover"] = (st.area.as_pointer(), uv[0], uv[1], st.doc.uid)
                if not st.begun:
                    st.begin_multi(uvs, hints, event)
                    st.begun = True
                else:
                    st.move_multi(uvs, hints, event)
            if st.is3d:
                st.area.tag_redraw()
        elif event.type == st.button and event.value == "RELEASE":
            if st.begun:
                st.finish()
            self.stroke = None
        elif event.type == "ESC" and event.value == "PRESS":
            if st.begun:
                st.cancel()
            self.stroke = None
        return {"RUNNING_MODAL"}


def _get_shader():
    if _shader[0] is None and gpu is not None:
        for n in ("UNIFORM_COLOR", "2D_UNIFORM_COLOR"):
            try:
                _shader[0] = gpu.shader.from_builtin(n)
                break
            except Exception:
                pass
    return _shader[0]


def _draw_lines(coords, color):
    if coords is None or len(coords) == 0:
        return
    sh = _get_shader()
    if sh is None:
        return
    if isinstance(coords, np.ndarray):
        pos = np.ascontiguousarray(coords.reshape(-1, 2), np.float32)
    else:
        pos = [tuple(c) for c in coords]
    batch = batch_for_shader(sh, "LINES", {"pos": pos})
    sh.bind()
    sh.uniform_float("color", tuple(color))
    batch.draw(sh)


def _rect_lines(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y0), (x1, y1), (x1, y1), (x0, y1), (x0, y1), (x0, y0)]


def draw_overlay():
    try:
        ctx = bpy.context
        space, region = ctx.space_data, ctx.region
        if space is None or space.type != "IMAGE_EDITOR" or region is None:
            return
        doc = find_doc_by_image(ctx.scene, space.image)
        if doc is None:
            return
        P = ctx.scene.pxs
        v2d = region.view2d
        u0, v0 = v2d.region_to_view(0, 0)
        u1, v1 = v2d.region_to_view(1000, 1000)
        if u1 == u0 or v1 == v0:
            return
        sx, sy = 1000.0 / (u1 - u0), 1000.0 / (v1 - v0)
        ox, oy = -u0 * sx, -v0 * sy
        W, H = doc.width, doc.height
        cell = sx / W
        gpu.state.blend_set("ALPHA")
        gpu.state.line_width_set(1.0)

        bx0, by0, bx1, by1 = ox, oy, ox + sx, oy + sy
        if P.show_grid and cell >= P.grid_min_px:
            ua, ub = max(0.0, u0), min(1.0, u0 + region.width / sx)
            va, vb = max(0.0, v0), min(1.0, v0 + region.height / sy)
            minor, major = [], []
            ya, yb = max(by0, 0), min(by1, region.height)
            xa, xb = max(bx0, 0), min(bx1, region.width)
            for i in range(max(0, int(ua * W)), min(W, int(math.ceil(ub * W))) + 1):
                x = ox + i / W * sx
                (major if P.grid_major and i % P.grid_major == 0 else minor).extend([(x, ya), (x, yb)])
            for j in range(max(0, int(va * H)), min(H, int(math.ceil(vb * H))) + 1):
                y = oy + j / H * sy
                (major if P.grid_major and j % P.grid_major == 0 else minor).extend([(xa, y), (xb, y)])
            _draw_lines(minor, P.grid_color)
            _draw_lines(major, P.grid_major_color)
        _draw_lines(_rect_lines(bx0, by0, bx1, by1), (0.0, 0.0, 0.0, 0.8))

        if P.show_uvs and P.uv_opacity > 0.0:
            for ob in objects_for_doc(ctx.scene, doc):
                md = mesh_data(ob, build=False)
                if md is None:
                    if ob.name not in _state.setdefault("pending", set()):
                        _state["pending"].add(ob.name)
                        _rebuild_later(ob.name)
                    continue
                e = md.uv_edges.reshape(-1, 2)
                pts = np.empty_like(e)
                pts[:, 0] = ox + e[:, 0] * sx
                pts[:, 1] = oy + e[:, 1] * sy
                _draw_lines(pts, tuple(P.uv_color) + (P.uv_opacity,))

        if P.show_mirror and (P.mirror_x or P.mirror_y):
            cx, cy = mirror_center(doc)
            if P.mirror_x:
                x = ox + cx / W * sx
                _draw_lines([(x - 1, by0), (x - 1, by1), (x + 1, by0), (x + 1, by1)], (0, 0, 0, 0.6))
                _draw_lines([(x, by0 - 12), (x, by1 + 12)], (1.0, 0.3, 0.3, 1.0))
                ym = (by0 + by1) / 2
                _draw_lines(_rect_lines(x - 5, ym - 5, x + 5, ym + 5), (1.0, 0.3, 0.3, 1.0))
            if P.mirror_y:
                y = oy + cy / H * sy
                _draw_lines([(bx0, y - 1), (bx1, y - 1), (bx0, y + 1), (bx1, y + 1)], (0, 0, 0, 0.6))
                _draw_lines([(bx0 - 12, y), (bx1 + 12, y)], (0.35, 1.0, 0.35, 1.0))
                xm = (bx0 + bx1) / 2
                _draw_lines(_rect_lines(xm - 5, y - 5, xm + 5, y + 5), (0.35, 1.0, 0.35, 1.0))

        seg = sel_segments(doc)
        if seg is not None and len(seg):
            pts = np.empty_like(seg)
            pts[:, 0] = ox + seg[:, 0] * sx
            pts[:, 1] = oy + seg[:, 1] * sy
            _draw_lines(pts + 1.0, (0.0, 0.0, 0.0, 0.9))
            _draw_lines(pts, (0.3, 0.85, 1.0, 1.0))

        hv = _state.get("hover")
        if P.show_cursor and _state["running"] and hv and hv[0] == ctx.area.as_pointer() and hv[3] == doc.uid:
            a = layer_array(active_layer(doc))
            if a is not None:
                h, w = a.shape[:2]
                px, py = int(math.floor(hv[1] * w)), int(math.floor(hv[2] * h))
                s = P.brush_size if P.tool in ("BRUSH", "ERASER", "LINE") else 1
                lo = -(s // 2)
                x0, y0 = ox + (px + lo) / w * sx, oy + (py + lo) / h * sy
                x1, y1 = ox + (px + lo + s) / w * sx, oy + (py + lo + s) / h * sy
                _draw_lines(_rect_lines(x0 - 1, y0 - 1, x1 + 1, y1 + 1), (0, 0, 0, 0.9))
                _draw_lines(_rect_lines(x0, y0, x1, y1), (1, 1, 1, 0.95))
        gpu.state.blend_set("NONE")
    except Exception as e:
        if not _state.get("draw_err"):
            _state["draw_err"] = True
            print("PixelBlend overlay error:", e)


_VERT_SRC = """
void main()
{
    vUV = uv;
    gl_Position = MVP * vec4(pos, 1.0);
    gl_Position.z -= 0.00008 * gl_Position.w;
}
"""

_FRAG_SRC = """
vec4 over(vec4 s, vec4 d)
{
    float a = s.a + d.a * (1.0 - s.a);
    vec3 c = (s.rgb * s.a + d.rgb * d.a * (1.0 - s.a)) / max(a, 1e-5);
    return vec4(c, a);
}

void main()
{
    vec2 g = params.xy;
    vec2 pp = vUV * g;
    vec2 uvw = fract(vUV);
    vec2 fw = max(fwidth(pp), vec2(1e-6));
    float cellpx = 1.0 / max(fw.x, fw.y);
    float minpx = abs(params.w);
    vec4 col = vec4(0.0);

    if (params.w < 0.0) {
        ivec2 ts = textureSize(image, 0);
        ivec2 tc = clamp(ivec2(uvw * vec2(ts)), ivec2(0), ts - ivec2(1));
        float a = texelFetch(image, tc, 0).a;
        vec2 cp = floor(uvw * g * 2.0);
        float ch = mod(cp.x + cp.y, 2.0);
        col = vec4(mix(vec3(0.45, 0.3, 0.55), vec3(0.85, 0.75, 0.9), ch), 1.0 - a);
    }

    float vis = clamp((cellpx - minpx * 0.5) / max(minpx * 0.5, 1e-3), 0.0, 1.0);
    vec2 d = abs(fract(pp - 0.5) - 0.5) / fw;
    float ln = (1.0 - clamp(min(d.x, d.y), 0.0, 1.0)) * vis;
    col = over(vec4(gridColor.rgb, gridColor.a * ln), col);

    if (params.z > 0.0) {
        vec2 pm = pp / params.z;
        vec2 fwm = max(fwidth(pm), vec2(1e-6));
        vec2 dm = abs(fract(pm - 0.5) - 0.5) / fwm;
        float lm = 1.0 - clamp(min(dm.x, dm.y), 0.0, 1.0);
        col = over(vec4(majorColor.rgb, majorColor.a * lm), col);
    }

    if (uvw.x >= hoverRect.x && uvw.y >= hoverRect.y && uvw.x < hoverRect.z && uvw.y < hoverRect.w) {
        col = over(vec4(1.0, 1.0, 1.0, 0.45), col);
    }

    if (col.a < 0.003) {
        discard;
    }
    fragColor = col;
}
"""


def _get_shader3d():
    if _shader3d[0] is None and gpu is not None:
        iface = gpu.types.GPUStageInterfaceInfo("pxs_overlay_iface")
        iface.smooth("VEC2", "vUV")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "MVP")
        info.push_constant("VEC4", "params")      # grid w, grid h, major every, min px (negative = alpha view)
        info.push_constant("VEC4", "gridColor")
        info.push_constant("VEC4", "majorColor")
        info.push_constant("VEC4", "hoverRect")
        info.sampler(0, "FLOAT_2D", "image")
        info.vertex_in(0, "VEC3", "pos")
        info.vertex_in(1, "VEC2", "uv")
        info.vertex_out(iface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(_VERT_SRC)
        info.fragment_source(_FRAG_SRC)
        _shader3d[0] = gpu.shader.create_from_info(info)
    return _shader3d[0]


def draw_overlay3d():
    try:
        ctx = bpy.context
        P = ctx.scene.pxs
        if not P.paint3d:
            return
        ob = P.paint3d_object
        if ob is None or ob.mode != "OBJECT" or ob.name not in ctx.view_layer.objects:
            return
        doc = doc_for_object(ctx.scene, ob)
        if doc is None or doc.composite is None:
            return
        md = mesh_data(ob, build=False)
        if md is None:
            if ob.name not in _state.setdefault("pending", set()):
                _state["pending"].add(ob.name)
                _rebuild_later(ob.name)
            return
        sh = _get_shader3d()
        if md.batch is None:
            md.batch = batch_for_shader(sh, "TRIS", {"pos": md.pos, "uv": md.uv})
        tex = gpu.texture.from_image(doc.composite)
        rv3d = ctx.region_data
        W, H = doc.width, doc.height
        hover = (-1.0, -1.0, -1.0, -1.0)
        hv = _state.get("hover")
        if _state["running"] and P.show_cursor and hv and hv[0] == ctx.area.as_pointer() and hv[3] == doc.uid:
            a = layer_array(active_layer(doc))
            if a is not None:
                h, w = a.shape[:2]
                px, py = int(math.floor(hv[1] * w)), int(math.floor(hv[2] * h))
                sz = P.brush_size if P.tool in ("BRUSH", "ERASER", "LINE") else 1
                lo = -(sz // 2)
                hover = ((px + lo) / w, (py + lo) / h, (px + lo + sz) / w, (py + lo + sz) / h)
        go = P.grid3d_opacity if P.show_grid else 0.0
        gc = tuple(P.grid_color[:3]) + (P.grid_color[3] * go,)
        mc = tuple(P.grid_major_color[:3]) + (P.grid_major_color[3] * go,)
        minpx = float(P.grid_min_px)
        gpu.state.depth_test_set("LESS_EQUAL")
        gpu.state.depth_mask_set(False)
        gpu.state.blend_set("ALPHA")
        sh.bind()
        sh.uniform_float("MVP", rv3d.perspective_matrix @ ob.matrix_world)
        sh.uniform_float("params", (float(W), float(H), float(P.grid_major),
                                    -minpx if P.show_alpha3d else minpx))
        sh.uniform_float("gridColor", gc)
        sh.uniform_float("majorColor", mc)
        sh.uniform_float("hoverRect", hover)
        sh.uniform_sampler("image", tex)
        md.batch.draw(sh)
        if P.show_mirror and (P.mirror3d_x or P.mirror3d_y or P.mirror3d_z):
            draw_mirror_planes(P, ob, md)
        gpu.state.blend_set("NONE")
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
    except Exception as e:
        if not _state.get("draw3d_err"):
            _state["draw3d_err"] = True
            import traceback
            traceback.print_exc()
            print("PixelBlend 3D overlay error:", e)


_PLANE_COLORS = ((1.0, 0.25, 0.25), (0.35, 1.0, 0.35), (0.3, 0.55, 1.0))


def draw_mirror_planes(P, ob, md):
    """Translucent mirror planes (X red, Y green, Z blue) in the 3D viewport."""
    sh = _get_shader()
    if sh is None:
        return
    mw = ob.matrix_world
    lo, hi = md.bbox
    if P.mirror3d_space == "WORLD":
        corners = [mw @ Vector((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                   for z in (lo[2], hi[2])]
        lo = np.array([min(c[i] for c in corners) for i in range(3)])
        hi = np.array([max(c[i] for c in corners) for i in range(3)])
    pad = (hi - lo) * 0.15 + 1e-3
    lo, hi = lo - pad, hi + pad
    for a, on in enumerate((P.mirror3d_x, P.mirror3d_y, P.mirror3d_z)):
        if not on:
            continue
        b, c = [i for i in range(3) if i != a]
        quad = []
        for vb, vc in ((lo[b], lo[c]), (hi[b], lo[c]), (hi[b], hi[c]), (lo[b], hi[c])):
            q = [0.0, 0.0, 0.0]
            q[b], q[c] = float(vb), float(vc)
            q = Vector(q)
            quad.append(tuple(mw @ q) if P.mirror3d_space == "LOCAL" else tuple(q))
        col = _PLANE_COLORS[a]
        tris = [quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]]
        b1 = batch_for_shader(sh, "TRIS", {"pos": tris})
        sh.bind()
        sh.uniform_float("color", col + (0.12,))
        b1.draw(sh)
        edges = [quad[0], quad[1], quad[1], quad[2], quad[2], quad[3], quad[3], quad[0]]
        b2 = batch_for_shader(sh, "LINES", {"pos": edges})
        sh.uniform_float("color", col + (0.7,))
        b2.draw(sh)


# ---- entering / leaving 3D Pixel Paint ----
def setup_material(ob, doc, mode="AUTO"):
    """Show the canvas on the object through an Image Texture node (Closest = crisp pixels)."""
    img = ensure_composite(doc)
    mat = ob.active_material if ob.material_slots else None
    if mode == "NEW" or (mode == "AUTO" and mat is None):
        mat = bpy.data.materials.new(f"{doc.name} (Pixel)")
        try:
            mat.use_nodes = True
        except Exception:
            pass
        if ob.material_slots:
            ob.material_slots[ob.active_material_index].material = mat
        else:
            ob.data.materials.append(mat)
    try:
        mat.use_nodes = True
    except Exception:
        pass
    nt = mat.node_tree
    tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image == img), None)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if tex is None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        if bsdf is not None:
            tex.location = (bsdf.location.x - 320, bsdf.location.y)
            if not bsdf.inputs["Base Color"].is_linked:
                nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            if not bsdf.inputs["Alpha"].is_linked:
                nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    tex.interpolation = "Closest"
    nt.nodes.active = tex
    try:
        mat.surface_render_method = "DITHERED"
    except Exception:
        try:
            mat.blend_method = "HASHED"
        except Exception:
            pass
    ob["pxs_doc"] = doc.uid
    return mat


def _set_texture_shading(context, on):
    wm = context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            sh = area.spaces.active.shading
            key = area.spaces.active.as_pointer()
            if on and sh.type == "SOLID" and sh.color_type != "TEXTURE":
                _shading_backup[key] = sh.color_type
                sh.color_type = "TEXTURE"
            elif not on and key in _shading_backup:
                try:
                    sh.color_type = _shading_backup.pop(key)
                except Exception:
                    pass


def exit_paint3d(context):
    P = context.scene.pxs
    P.paint3d = False
    _set_texture_shading(context, False)
    _state["hover"] = None
    tag_redraw()


# ----------------------------------------------------------------------------
# Operators
# ----------------------------------------------------------------------------
class _DocOp:
    @classmethod
    def poll(cls, context):
        return context_doc(context) is not None


def _image_editor(context):
    if context.area is not None and context.area.type == "IMAGE_EDITOR":
        return context.area
    if context.window is not None:
        for area in context.window.screen.areas:
            if area.type == "IMAGE_EDITOR":
                return area
    return None


def _show_in_editor(context, doc):
    area = _image_editor(context)
    if area is None:
        return False
    sp = area.spaces.active
    sp.image = ensure_composite(doc)
    sp.mode = "VIEW"
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    if region is not None:
        try:
            with context.temp_override(area=area, region=region, space_data=sp):
                bpy.ops.image.view_all(fit_view=True)
        except Exception:
            pass
    return True


def _doc_items(self, context):
    items = [("NEW", "New Canvas", "Create a new canvas for this object")]
    if context is not None:
        items += [(d.uid, d.name, f"{d.width}x{d.height}") for d in context.scene.pxs.docs]
    _doc_items.cache = items  # keep strings alive for Blender
    return items


class PXS_OT_paint3d(Operator):
    bl_idname = "pxs.paint3d"
    bl_label = "Pixel Paint"
    bl_description = ("Toggle 3D Pixel Paint: paint the active mesh's texture in the viewport "
                      "with a pixel grid on its UVs (Ctrl+Shift+Tab, Tab to exit)")

    @classmethod
    def poll(cls, context):
        P = context.scene.pxs
        ob = context.active_object
        return P.paint3d or (ob is not None and ob.type == "MESH")

    def execute(self, context):
        P = context.scene.pxs
        if P.paint3d:
            exit_paint3d(context)
            return {"FINISHED"}
        ob = context.active_object
        if not ob.data.uv_layers:
            self.report({"ERROR"}, "This mesh has no UV map. Unwrap it first (Edit Mode > U)")
            return {"CANCELLED"}
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        doc = doc_for_object(context.scene, ob)
        if doc is None:
            if 0 <= P.active_doc < len(P.docs):
                doc = P.docs[P.active_doc]
            else:
                doc = create_doc(P, ob.name, 64, 64)
            setup_material(ob, doc)
        ob["pxs_doc"] = doc.uid
        _mesh_cache.pop(ob.name, None)
        md = mesh_data(ob)
        if md is None:
            self.report({"ERROR"}, "Could not read the mesh's UVs")
            return {"CANCELLED"}
        P.paint3d_object = ob
        P.paint3d = True
        _set_texture_shading(context, True)
        refresh(doc)
        if not _state["running"] and not bpy.app.background:
            try:
                bpy.ops.pxs.session("INVOKE_DEFAULT")
            except Exception:
                pass
        self.report({"INFO"}, f"Pixel Paint: {doc.name} ({doc.width}x{doc.height}). Tab to exit")
        return {"FINISHED"}


class PXS_OT_assign_canvas(Operator):
    bl_idname = "pxs.assign_canvas"
    bl_label = "Assign Canvas to Object"
    bl_description = "Link a PixelBlend canvas to the active mesh and show it through its material"
    bl_options = {"REGISTER", "UNDO"}

    canvas: EnumProperty(name="Canvas", items=_doc_items)
    width: IntProperty(name="Width", default=64, min=1, max=4096)
    height: IntProperty(name="Height", default=64, min=1, max=4096)
    material: EnumProperty(name="Material", items=[
        ("AUTO", "Automatic", "Use the active material, or create one if there is none"),
        ("NEW", "New Material", "Put a new canvas material in the active slot"),
        ("NODE", "Add to Active Material", "Add an Image Texture node to the active material")],
        default="AUTO")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "MESH"

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "canvas")
        if self.canvas == "NEW":
            r = col.row(align=True)
            r.prop(self, "width")
            r.prop(self, "height")
        col.prop(self, "material")

    def execute(self, context):
        P = context.scene.pxs
        ob = context.active_object
        if self.canvas == "NEW":
            doc = create_doc(P, ob.name, self.width, self.height)
        else:
            doc = find_doc_by_uid(context.scene, self.canvas)
            if doc is None:
                return {"CANCELLED"}
        setup_material(ob, doc, "NODE" if self.material == "NODE" else self.material)
        _mesh_cache.pop(ob.name, None)
        refresh(doc)
        tag_redraw()
        return {"FINISHED"}


def create_doc(P, name, width, height, background="TRANSPARENT"):
    names = {d.name for d in P.docs}
    base = name or "Texture"
    name, i = base, 1
    while name in names:
        i += 1
        name = f"{base}.{i:03d}"
    doc = P.docs.add()
    doc.name = name
    doc.uid = uuid.uuid4().hex[:8]
    doc.width, doc.height = width, height
    arr = np.zeros((height, width, 4), np.float32)
    if background == "WHITE":
        arr[...] = 1.0
    elif background == "BLACK":
        arr[..., 3] = 1.0
    elif background == "SECONDARY":
        arr[...] = np.array(P.secondary_color, np.float32)
    new_layer(doc, "Background", arr, index=0)
    if not P.palette:
        reset_palette(P)
    ensure_composite(doc)
    refresh(doc)
    idx = len(P.docs) - 1
    if P.active_doc != idx:
        P["active_doc"] = idx  # set without triggering the update callback
    return doc


class PXS_OT_new_canvas(Operator):
    bl_idname = "pxs.new_canvas"
    bl_label = "New Pixel Canvas"
    bl_description = "Create a new layered pixel-art canvas"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Name", default="Texture")
    width: IntProperty(name="Width", default=64, min=1, max=4096)
    height: IntProperty(name="Height", default=64, min=1, max=4096)
    background: EnumProperty(name="Background", items=[
        ("TRANSPARENT", "Transparent", ""), ("WHITE", "White", ""),
        ("BLACK", "Black", ""), ("SECONDARY", "Secondary Color", "")], default="TRANSPARENT")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "name")
        row = col.row(align=True)
        row.prop(self, "width")
        row.prop(self, "height")
        col.prop(self, "background")

    def execute(self, context):
        P = context.scene.pxs
        doc = create_doc(P, self.name, self.width, self.height, self.background)
        if not _show_in_editor(context, doc):
            self.report({"INFO"}, "Canvas created. Open an Image Editor to paint on it.")
        if not _state["running"] and context.window is not None and not bpy.app.background:
            try:
                bpy.ops.pxs.session("INVOKE_DEFAULT")
            except Exception:
                pass
        return {"FINISHED"}


class PXS_OT_show_canvas(_DocOp, Operator):
    bl_idname = "pxs.show_canvas"
    bl_label = "Show Canvas Here"
    bl_description = "Display this canvas in the Image Editor"

    def execute(self, context):
        doc = context_doc(context)
        refresh(doc)
        _show_in_editor(context, doc)
        return {"FINISHED"}


class PXS_OT_canvas_delete(_DocOp, Operator):
    bl_idname = "pxs.canvas_delete"
    bl_label = "Delete Canvas"
    bl_description = "Delete this canvas and all its layers"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        P = context.scene.pxs
        doc = context_doc(context)
        idx = list(P.docs).index(doc)
        for l in doc.layers:
            if l.image is not None:
                l.image.use_fake_user = False
        if doc.composite is not None:
            sp = getattr(context, "space_data", None)
            if sp is not None and sp.type == "IMAGE_EDITOR" and sp.image == doc.composite:
                sp.image = None
        P.docs.remove(idx)
        P["active_doc"] = max(0, min(idx, len(P.docs) - 1))
        tag_redraw()
        return {"FINISHED"}


class PXS_OT_undo(_DocOp, Operator):
    bl_idname = "pxs.undo"
    bl_label = "Undo Pixels"
    bl_description = "Undo the last pixel edit (Ctrl+Z over the canvas)"
    redo: BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        if not do_undo(context_doc(context), self.redo):
            self.report({"INFO"}, "Nothing to " + ("redo" if self.redo else "undo"))
        return {"FINISHED"}


class PXS_OT_edit(_DocOp, Operator):
    bl_idname = "pxs.edit"
    bl_label = "Edit"
    bl_description = "Selection / edit action"
    action: EnumProperty(items=[
        ("SELECT_ALL", "Select All", "Ctrl+A"), ("DESELECT", "Deselect", "Ctrl+D"),
        ("INVERT", "Invert Selection", "Ctrl+I"), ("ERASE", "Erase Selection", "Delete"),
        ("FILL", "Fill Selection", "Backspace: fill with primary color"),
        ("COPY", "Copy", "Ctrl+C"), ("PASTE", "Paste Into New Layer", "Ctrl+V")])

    @classmethod
    def description(cls, context, props):
        return {"SELECT_ALL": "Select everything (Ctrl+A)", "DESELECT": "Clear the selection (Ctrl+D)",
                "INVERT": "Invert the selection (Ctrl+I)", "ERASE": "Erase selected pixels (Delete)",
                "FILL": "Fill selection with the primary color (Backspace)",
                "COPY": "Copy selected pixels of the active layer (Ctrl+C)",
                "PASTE": "Paste copied pixels into a new layer and switch to Move (Ctrl+V)"}[props.action]

    def execute(self, context):
        doc, P = context_doc(context), context.scene.pxs
        a = self.action
        if a == "SELECT_ALL":
            act_select_all(doc)
        elif a == "DESELECT":
            set_sel(doc, None)
        elif a == "INVERT":
            act_invert_sel(doc)
        elif a == "ERASE":
            act_erase_sel(doc)
        elif a == "FILL":
            act_fill_sel(doc, P.primary_color)
        elif a == "COPY":
            act_copy(doc)
        elif a == "PASTE":
            if not act_paste_new_layer(doc, P):
                self.report({"INFO"}, "Nothing copied yet")
        return {"FINISHED"}


class PXS_OT_swap_colors(Operator):
    bl_idname = "pxs.swap_colors"
    bl_label = "Swap Colors"
    bl_description = "Swap primary and secondary colors (X)"

    def execute(self, context):
        act_swap(context.scene.pxs)
        return {"FINISHED"}


class PXS_OT_reset_colors(Operator):
    bl_idname = "pxs.reset_colors"
    bl_label = "Reset Colors"
    bl_description = "Primary black, secondary white"

    def execute(self, context):
        P = context.scene.pxs
        P.primary_color = (0, 0, 0, 1)
        P.secondary_color = (1, 1, 1, 1)
        return {"FINISHED"}


class PXS_OT_palette(Operator):
    bl_idname = "pxs.palette"
    bl_label = "Palette"
    action: EnumProperty(items=[("USE", "Use", ""), ("ADD", "Add", ""), ("RESET", "Reset", "")])
    index: IntProperty(default=0)

    @classmethod
    def description(cls, context, props):
        return {"USE": "Click: set primary. Shift+click: set secondary. Ctrl+click: remove swatch",
                "ADD": "Add the primary color to the palette",
                "RESET": "Load the PICO-8 16-color palette"}[props.action]

    def invoke(self, context, event):
        P = context.scene.pxs
        if self.action == "USE" and 0 <= self.index < len(P.palette):
            if event.ctrl:
                P.palette.remove(self.index)
            elif event.shift:
                P.secondary_color = tuple(P.palette[self.index].color)
            else:
                P.primary_color = tuple(P.palette[self.index].color)
            return {"FINISHED"}
        return self.execute(context)

    def execute(self, context):
        P = context.scene.pxs
        if self.action == "ADD":
            P.palette.add().color = tuple(P.primary_color)
        elif self.action == "RESET":
            reset_palette(P)
        elif self.action == "USE" and 0 <= self.index < len(P.palette):
            P.primary_color = tuple(P.palette[self.index].color)
        return {"FINISHED"}


RES_ITEMS = [("1", "1x Canvas", "Same resolution as the canvas"), ("2", "2x Canvas", ""),
             ("4", "4x Canvas", ""), ("8", "8x Canvas", ""), ("16", "16x Canvas", "")]


class PXS_OT_layer_add(_DocOp, Operator):
    bl_idname = "pxs.layer_add"
    bl_label = "Add Layer"
    bl_description = "Add a new transparent layer above the active one"
    bl_options = {"REGISTER", "UNDO"}
    scale: EnumProperty(name="Resolution", items=RES_ITEMS, default="1")

    def execute(self, context):
        doc = context_doc(context)
        k = int(self.scale)
        arr = np.zeros((doc.height * k, doc.width * k, 4), np.float32)
        new_layer(doc, f"Layer {len(doc.layers) + 1}", arr, index=doc.active_layer)
        refresh(doc)
        return {"FINISHED"}


class PXS_OT_layer_delete(_DocOp, Operator):
    bl_idname = "pxs.layer_delete"
    bl_label = "Delete Layer"
    bl_description = "Delete the active layer"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        doc = context_doc(context)
        if len(doc.layers) <= 1:
            self.report({"WARNING"}, "A canvas needs at least one layer")
            return {"CANCELLED"}
        i = doc.active_layer
        img = doc.layers[i].image
        doc.layers.remove(i)
        if img is not None:
            img.use_fake_user = False
        doc.active_layer = min(i, len(doc.layers) - 1)
        refresh(doc)
        return {"FINISHED"}


class PXS_OT_layer_duplicate(_DocOp, Operator):
    bl_idname = "pxs.layer_duplicate"
    bl_label = "Duplicate Layer"
    bl_description = "Duplicate the active layer"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        doc = context_doc(context)
        L = active_layer(doc)
        a = layer_array(L)
        if a is None:
            return {"CANCELLED"}
        props = dict(opacity=L.opacity, blend_mode=L.blend_mode, is_reference=L.is_reference,
                     visible=L.visible)
        new_layer(doc, L.name + " copy", a.copy(), index=doc.active_layer, **props)
        refresh(doc)
        return {"FINISHED"}


class PXS_OT_layer_merge_down(_DocOp, Operator):
    bl_idname = "pxs.layer_merge_down"
    bl_label = "Merge Layer Down"
    bl_description = "Combine the active layer into the one below, using its opacity and blend mode"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        doc = context_doc(context)
        i = doc.active_layer
        if i >= len(doc.layers) - 1:
            self.report({"WARNING"}, "No layer below to merge into")
            return {"CANCELLED"}
        up, low = doc.layers[i], doc.layers[i + 1]
        A, B = layer_array(up), layer_array(low)
        if A is None or B is None:
            return {"CANCELLED"}
        w, h = max(A.shape[1], B.shape[1]), max(A.shape[0], B.shape[0])
        before = B.copy()
        base = resample(B, w, h)
        res = blend_over(base, resample(A, w, h), up.opacity, up.blend_mode) if up.visible else base.copy()
        _cache[low.image.name] = np.ascontiguousarray(res, np.float32)
        _dirty.add(low.image.name)
        push_undo(doc, low.image.name, before)
        img = up.image
        doc.layers.remove(i)
        if img is not None:
            img.use_fake_user = False
        doc.active_layer = min(i, len(doc.layers) - 1)
        refresh(doc)
        return {"FINISHED"}


class PXS_OT_layer_move(_DocOp, Operator):
    bl_idname = "pxs.layer_move"
    bl_label = "Move Layer"
    bl_description = "Move the active layer up or down"
    bl_options = {"REGISTER", "UNDO"}
    direction: EnumProperty(items=[("UP", "Up", ""), ("DOWN", "Down", "")])

    def execute(self, context):
        doc = context_doc(context)
        i = doc.active_layer
        j = i - 1 if self.direction == "UP" else i + 1
        if 0 <= j < len(doc.layers):
            doc.layers.move(i, j)
            doc.active_layer = j
            refresh(doc)
        return {"FINISHED"}


class PXS_OT_layer_transform(_DocOp, Operator):
    bl_idname = "pxs.layer_transform"
    bl_label = "Layer Adjust"
    action: EnumProperty(items=[("FLIP_H", "Flip Horizontal", ""), ("FLIP_V", "Flip Vertical", ""),
                                ("INVERT", "Invert Colors", ""), ("BW", "Black and White", "")])

    @classmethod
    def description(cls, context, props):
        return {"FLIP_H": "Flip the active layer horizontally", "FLIP_V": "Flip the active layer vertically",
                "INVERT": "Invert colors (inside the selection if there is one)",
                "BW": "Make black and white (inside the selection if there is one)"}[props.action]

    def execute(self, context):
        act = self.action

        def fn(a, sel):
            if act == "FLIP_H":
                return a[:, ::-1].copy()
            if act == "FLIP_V":
                return a[::-1].copy()
            m = sel if sel is not None else np.ones(a.shape[:2], bool)
            if act == "INVERT":
                a[m, :3] = 1.0 - a[m, :3]
            else:
                lum = a[m, 0] * 0.299 + a[m, 1] * 0.587 + a[m, 2] * 0.114
                a[m, 0] = a[m, 1] = a[m, 2] = lum
            return a
        layer_edit(context_doc(context), fn)
        return {"FINISHED"}


class PXS_OT_mirror_over(_DocOp, Operator):
    bl_idname = "pxs.mirror_over"
    bl_label = "Mirror Over"
    direction: EnumProperty(items=[("L2R", "Left to Right", ""), ("R2L", "Right to Left", ""),
                                   ("T2B", "Top to Bottom", ""), ("B2T", "Bottom to Top", "")])

    @classmethod
    def description(cls, context, props):
        return {"L2R": "Copy the left side over the right side (around the mirror line)",
                "R2L": "Copy the right side over the left side (around the mirror line)",
                "T2B": "Copy the top half over the bottom half (around the mirror line)",
                "B2T": "Copy the bottom half over the top half (around the mirror line)"}[props.direction]

    def execute(self, context):
        doc = context_doc(context)
        d = self.direction
        cx, cy = mirror_center(doc)

        def fn(a, sel):
            h, w = a.shape[:2]
            out = a.copy()
            if d in ("L2R", "R2L"):
                c = cx * w / doc.width
                idx = np.arange(w)
                src = np.floor(2 * c - idx - 0.5).astype(np.int64)
                tgt = (idx + 0.5 > c) if d == "L2R" else (idx + 0.5 < c)
                ok = tgt & (src >= 0) & (src < w)
                out[:, idx[ok]] = a[:, src[ok]]
            else:
                c = cy * h / doc.height
                idx = np.arange(h)
                src = np.floor(2 * c - idx - 0.5).astype(np.int64)
                # row 0 is the bottom of the image
                tgt = (idx + 0.5 < c) if d == "T2B" else (idx + 0.5 > c)
                ok = tgt & (src >= 0) & (src < h)
                out[idx[ok]] = a[src[ok]]
            if sel is not None:
                out = np.where(sel[..., None], out, a)
            return out
        layer_edit(doc, fn)
        return {"FINISHED"}


class PXS_OT_mirror_reset(_DocOp, Operator):
    bl_idname = "pxs.mirror_reset"
    bl_label = "Center Mirror Lines"
    bl_description = "Put the mirror lines back in the middle of the canvas"

    def execute(self, context):
        doc = context_doc(context)
        doc.mirror_cx = -1.0
        doc.mirror_cy = -1.0
        return {"FINISHED"}


POS_ITEMS = [("BOTTOM", "Bottom", "Below every layer"), ("BELOW", "Below Active", ""),
             ("ABOVE", "Above Active", "")]
FIT_ITEMS = [("FIT", "Fit (letterbox)", "Keep the whole image, pad with transparency"),
             ("CROP", "Crop", "Fill the canvas and crop the overflow"),
             ("STRETCH", "Stretch", "Squash to the canvas aspect ratio")]


class _LayerFromImage:
    as_reference: BoolProperty(name="Reference Layer", default=True,
                               description="Skip this layer on export")
    position: EnumProperty(name="Position", items=POS_ITEMS, default="BOTTOM")
    fit: EnumProperty(name="Aspect", items=FIT_ITEMS, default="FIT",
                      description="What to do when the image's aspect ratio differs from the canvas")
    match_canvas: BoolProperty(name="Match Canvas Resolution", default=False,
                               description="Resample to the canvas size with nearest neighbor (for pixel art)")
    opacity: FloatProperty(name="Opacity", default=1.0, min=0.0, max=1.0, subtype="FACTOR")
    max_size: IntProperty(name="Max Size", default=2048, min=16, max=8192,
                          description="Downscale bigger images to keep painting fast")

    def draw_opts(self, layout):
        col = layout.column()
        col.prop(self, "as_reference")
        col.prop(self, "position")
        col.prop(self, "fit")
        col.prop(self, "match_canvas")
        col.prop(self, "opacity")
        col.prop(self, "max_size")

    def add_from_image(self, context, img, name):
        doc = context_doc(context)
        len(img.pixels)
        w, h = img.size
        if w == 0 or h == 0:
            raise RuntimeError("Image has no pixels")
        if max(w, h) > self.max_size:
            s = self.max_size / max(w, h)
            img.scale(max(1, round(w * s)), max(1, round(h * s)))
        arr = conform_aspect(image_to_array(img), doc.width, doc.height, self.fit)
        if self.match_canvas:
            arr = resample(arr, doc.width, doc.height)
        idx = {"BOTTOM": len(doc.layers), "BELOW": doc.active_layer + 1,
               "ABOVE": doc.active_layer}[self.position]
        prev = doc.active_layer
        new_layer(doc, name, arr, index=idx, is_reference=self.as_reference, opacity=self.opacity)
        if self.as_reference and len(doc.layers) > 1:
            # keep painting on the layer you were on
            doc.active_layer = prev + 1 if idx <= prev else prev
        refresh(doc)


class PXS_OT_layer_import(_DocOp, _LayerFromImage, Operator, ImportHelper):
    bl_idname = "pxs.layer_import"
    bl_label = "Import Image as Layer"
    bl_description = "Load an image file as a new layer (e.g. a high-res reference)"
    bl_options = {"REGISTER", "UNDO"}
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.tga;*.bmp;*.tif;*.tiff;*.webp;*.exr;*.hdr",
                                options={"HIDDEN"})

    def draw(self, context):
        self.draw_opts(self.layout)

    def execute(self, context):
        try:
            img = bpy.data.images.load(self.filepath, check_existing=False)
        except Exception as e:
            self.report({"ERROR"}, f"Could not load image: {e}")
            return {"CANCELLED"}
        try:
            self.add_from_image(context, img, os.path.splitext(os.path.basename(self.filepath))[0])
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            bpy.data.images.remove(img)
        return {"FINISHED"}


class PXS_OT_layer_paste(_DocOp, _LayerFromImage, Operator):
    bl_idname = "pxs.layer_paste"
    bl_label = "Paste Image as Layer"
    bl_description = "Paste an image from the system clipboard as a new layer"
    bl_options = {"REGISTER", "UNDO"}

    def draw(self, context):
        self.draw_opts(self.layout)

    def execute(self, context):
        area = _image_editor(context)
        if area is None:
            self.report({"ERROR"}, "Needs an Image Editor")
            return {"CANCELLED"}
        sp = area.spaces.active
        region = next((r for r in area.regions if r.type == "WINDOW"), None)
        prev = sp.image
        before = set(bpy.data.images.keys())
        try:
            with context.temp_override(area=area, region=region, space_data=sp):
                bpy.ops.image.clipboard_paste()
        except Exception as e:
            self.report({"ERROR"}, f"Clipboard paste failed (needs an image on the clipboard): {e}")
            return {"CANCELLED"}
        created = [im for im in bpy.data.images if im.name not in before]
        img = created[0] if created else (sp.image if sp.image != prev else None)
        sp.image = prev
        if img is None:
            self.report({"ERROR"}, "No image found on the clipboard")
            return {"CANCELLED"}
        try:
            self.add_from_image(context, img, "Reference" if self.as_reference else "Pasted")
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            bpy.data.images.remove(img)
        return {"FINISHED"}


FORMATS = [("PNG", "PNG", "Lossless, keeps transparency"),
           ("JPEG", "JPEG", "Lossy, no transparency"),
           ("TARGA", "TGA", "Lossless, keeps transparency"),
           ("BMP", "BMP", "No transparency"),
           ("TIFF", "TIFF", "Lossless"),
           ("WEBP", "WebP", "Keeps transparency")]
EXTS = {"PNG": ".png", "JPEG": ".jpg", "TARGA": ".tga", "BMP": ".bmp", "TIFF": ".tif", "WEBP": ".webp"}
NO_ALPHA = {"JPEG", "BMP"}


def save_array(arr, path, fmt, quality=90):
    H, W = arr.shape[:2]
    img = make_image("PXS_Export_tmp", W, H)
    try:
        img.pixels.foreach_set(np.ascontiguousarray(arr, np.float32).ravel())
        img.filepath_raw = path
        img.file_format = fmt
        try:
            img.save(filepath=path, quality=int(quality))
        except TypeError:
            img.save()
    finally:
        bpy.data.images.remove(img)


SIZE_ITEMS = [("2", "2x", ""), ("4", "4x", ""), ("8", "8x", ""), ("16", "16x", ""),
              ("32", "32x", ""), ("CUSTOM", "Custom", "Type an exact width")]
EXPORT_KEYS = ("file_format", "upscale", "size", "custom_width", "quality", "background",
               "flatten", "include_reference")


class PXS_OT_export(_DocOp, Operator, ExportHelper):
    bl_idname = "pxs.export"
    bl_label = "Export Texture"
    bl_description = "Export the canvas (optionally upscaled with nearest neighbor)"
    filename_ext = ".png"
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.tga;*.bmp;*.tif;*.tiff;*.webp",
                                options={"HIDDEN"})
    file_format: EnumProperty(name="Format", items=FORMATS, default="PNG")
    upscale: BoolProperty(name="Upscale (Nearest Neighbor)", default=False,
                          description="Scale the pixel art up with crisp, blocky pixels")
    size: EnumProperty(name="Size", items=SIZE_ITEMS, default="16")
    custom_width: IntProperty(name="Width", default=1024, min=1, max=16384,
                              description="Output width in pixels (height follows the canvas aspect)")
    quality: IntProperty(name="Quality", default=95, min=1, max=100, subtype="PERCENTAGE")
    background: FloatVectorProperty(name="Background", subtype="COLOR_GAMMA", size=3,
                                    min=0.0, max=1.0, default=(1.0, 1.0, 1.0),
                                    description="Color behind transparent pixels when flattening")
    flatten: BoolProperty(name="Flatten Transparency", default=False,
                          description="Fill transparent areas with the background color")
    include_reference: BoolProperty(name="Include Reference Layers", default=False)

    def _out_size(self, doc):
        W, H = doc.width, doc.height
        if not self.upscale:
            return W, H
        if self.size == "CUSTOM":
            return self.custom_width, max(1, round(self.custom_width * H / W))
        k = int(self.size)
        return W * k, H * k

    def check(self, context):
        ext = EXTS[self.file_format]
        self.filename_ext = ext
        base, old = os.path.splitext(self.filepath)
        if old.lower() != ext:
            self.filepath = base + ext
            return True
        return False

    def invoke(self, context, event):
        doc = context_doc(context)
        saved = doc.get("pxs_export")
        if saved:
            saved = saved.to_dict()
            for k in EXPORT_KEYS:
                if k in saved:
                    try:
                        setattr(self, k, saved[k])
                    except Exception:
                        pass
        self.filename_ext = EXTS[self.file_format]
        last = saved.get("filepath") if saved else None
        if last:
            self.filepath = os.path.splitext(last)[0] + self.filename_ext
        else:
            folder = bpy.path.abspath("//") if bpy.data.filepath else os.path.expanduser("~")
            self.filepath = os.path.join(folder, bpy.path.clean_name(doc.name) + self.filename_ext)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def draw(self, context):
        doc = context_doc(context)
        col = self.layout.column()
        col.prop(self, "file_format")
        if self.file_format == "JPEG":
            col.prop(self, "quality")
        col.separator()
        col.prop(self, "upscale")
        box = col.box()
        box.active = self.upscale
        g = box.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
        for ident, name, _d in SIZE_ITEMS:
            g.prop_enum(self, "size", ident, text=name)
        if self.size == "CUSTOM":
            box.prop(self, "custom_width")
        if doc is not None:
            w, h = self._out_size(doc)
            r = col.row()
            r.scale_y = 1.3
            r.label(text=f"Output: {w} x {h} px", icon="IMAGE_DATA")
            if self.upscale and self.size == "CUSTOM" and (w % doc.width or h % doc.height):
                col.label(text="Not a whole multiple: pixels will be uneven", icon="ERROR")
        col.separator()
        if self.file_format in NO_ALPHA:
            col.label(text="No transparency in this format", icon="INFO")
            col.prop(self, "background")
        else:
            col.prop(self, "flatten")
            if self.flatten:
                col.prop(self, "background")
        col.prop(self, "include_reference")

    def execute(self, context):
        doc = context_doc(context)
        W, H = self._out_size(doc)
        comp = composite_layers(visible_bottom_up(doc, self.include_reference), W, H)
        if self.file_format in NO_ALPHA or self.flatten:
            bg = np.array(self.background, np.float32)
            a = comp[..., 3:4]
            comp[..., :3] = comp[..., :3] * a + bg * (1.0 - a)
            comp[..., 3] = 1.0
        path = bpy.path.ensure_ext(self.filepath, EXTS[self.file_format])
        try:
            save_array(comp, path, self.file_format, self.quality)
        except Exception as e:
            self.report({"ERROR"}, f"Export failed: {e}")
            return {"CANCELLED"}
        settings = {k: getattr(self, k) for k in EXPORT_KEYS}
        settings["background"] = list(settings["background"])
        settings["filepath"] = path
        doc["pxs_export"] = settings
        self.report({"INFO"}, f"Exported {W}x{H} to {path}")
        return {"FINISHED"}


class PXS_OT_reexport(_DocOp, Operator):
    bl_idname = "pxs.reexport"
    bl_label = "Re-export"

    @classmethod
    def description(cls, context, props):
        doc = context_doc(context)
        saved = doc.get("pxs_export") if doc is not None else None
        if saved and saved.get("filepath"):
            return f"Export again with the last settings to {saved['filepath']}"
        return "Export again with the last settings (export once first)"

    def invoke(self, context, event):
        doc = context_doc(context)
        saved = doc.get("pxs_export")
        if not saved or not saved.get("filepath"):
            return bpy.ops.pxs.export("INVOKE_DEFAULT")
        return self.execute(context)

    def execute(self, context):
        doc = context_doc(context)
        saved = doc.get("pxs_export")
        if not saved or not saved.get("filepath"):
            self.report({"WARNING"}, "Export once first")
            return {"CANCELLED"}
        saved = saved.to_dict()
        kw = {k: saved[k] for k in EXPORT_KEYS if k in saved}
        kw["filepath"] = saved["filepath"]
        return bpy.ops.pxs.export("EXEC_DEFAULT", **kw)


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
class PXS_UL_layers(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "visible", text="", emboss=False,
                 icon="HIDE_OFF" if item.visible else "HIDE_ON")
        row.prop(item, "name", text="", emboss=False)
        if item.blend_mode != "NORMAL":
            row.label(text=item.blend_mode.title().replace("_", " "))
        if item.opacity < 0.999:
            row.label(text=f"{round(item.opacity * 100)}%")
        if item.is_reference:
            row.label(text="", icon=ic("IMAGE_REFERENCE", "IMAGE_DATA"))


class PXS_UL_docs(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row()
        row.prop(item, "name", text="", emboss=False, icon=ic("TEXTURE", "IMAGE_DATA"))
        row.label(text=f"{item.width}x{item.height}")


class _PXSPanel:
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = "PixelBlend"


class PXS_PT_canvas(_PXSPanel, Panel):
    bl_label = "Canvas"

    def draw(self, context):
        layout = self.layout
        P = context.scene.pxs
        if not P.docs:
            col = layout.column()
            col.scale_y = 1.6
            col.operator("pxs.new_canvas", icon="ADD")
            layout.label(text="Make a canvas to start painting.")
            return
        row = layout.row()
        row.template_list("PXS_UL_docs", "", P, "docs", P, "active_doc", rows=2)
        col = row.column(align=True)
        col.operator("pxs.new_canvas", text="", icon="ADD")
        col.operator("pxs.canvas_delete", text="", icon="REMOVE")
        doc = context_doc(context)
        if doc is None:
            return
        sp = context.space_data
        if sp.image != doc.composite:
            layout.operator("pxs.show_canvas", icon=ic("RESTRICT_VIEW_OFF"))
        elif sp.mode != "VIEW":
            layout.label(text="Switch the editor to View mode to paint", icon="ERROR")
        col = layout.column()
        col.scale_y = 1.5
        running = _state["running"]
        col.operator("pxs.session", depress=running,
                     text="Painting ON (click to stop)" if running else "Start Painting",
                     icon="PAUSE" if running else "PLAY")
        row = layout.row(align=True)
        row.scale_y = 1.5
        row.operator("pxs.export", icon="EXPORT")
        row.operator("pxs.reexport", text="", icon="FILE_REFRESH")
        row = layout.row(align=True)
        row.prop(P, "show_uvs", icon=ic("UV", "MESH_DATA"), toggle=True)
        sub = row.row(align=True)
        sub.active = P.show_uvs
        sub.prop(P, "uv_opacity", text="Opacity", slider=True)
        sub.prop(P, "uv_color", text="")
        if P.show_uvs and not objects_for_doc(context.scene, doc):
            layout.label(text="No object uses this canvas yet (Pixel Paint or Assign Canvas)", icon="INFO")
        hv = _state.get("hover")
        info = f"Canvas {doc.width} x {doc.height}"
        if hv and hv[3] == doc.uid:
            x, y = int(math.floor(hv[1] * doc.width)), int(math.floor(hv[2] * doc.height))
            if 0 <= x < doc.width and 0 <= y < doc.height:
                info += f"     Pixel {x}, {doc.height - 1 - y}"
        layout.label(text=info)


class PXS_PT_grid(_PXSPanel, Panel):
    bl_label = "Grid & Display"
    bl_parent_id = "PXS_PT_canvas"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        P = context.scene.pxs
        col = self.layout.column()
        col.prop(P, "show_grid")
        sub = col.column()
        sub.active = P.show_grid
        sub.prop(P, "grid_color")
        sub.prop(P, "grid_major")
        sub.prop(P, "grid_major_color")
        sub.prop(P, "grid_min_px")
        col.prop(P, "show_cursor")
        doc = context_doc(context)
        if doc is not None:
            col.prop(doc, "max_preview")


class _ToolsUI:
    bl_label = "Tools"

    def draw(self, context):
        layout = self.layout
        P = context.scene.pxs
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True, align=True)
        grid.scale_y = 1.3
        for ident, name, _desc, icon, _n in TOOL_ITEMS:
            grid.prop_enum(P, "tool", ident, text=name, icon=icon)
        t = P.tool
        box = layout.box()
        col = box.column()
        if t in ("BRUSH", "ERASER", "LINE"):
            col.prop(P, "brush_size")
            col.row().prop(P, "brush_shape", expand=True)
        if t in ("RECT", "ELLIPSE"):
            col.row().prop(P, "shape_style", expand=True)
            col.prop(P, "brush_size", text="Outline Width")
        if t in ("FILL", "WAND"):
            g = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            for ident in ("CONTIGUOUS", "GLOBAL", "ISLAND", "OBJECT"):
                g.prop_enum(P, "fill_mode", ident)
            sub = col.column()
            sub.active = P.fill_mode != "OBJECT"
            sub.prop(P, "tolerance")
        if t in ("FILL", "WAND", "PICKER"):
            col.row().prop(P, "sample_mode", expand=True)
        if t == "GRADIENT":
            col.row().prop(P, "gradient_type", expand=True)
        if t in ("PENCIL", "BRUSH", "LINE", "RECT", "ELLIPSE", "FILL", "ERASER"):
            col.prop(P, "alpha_blend")
        hints = {
            "PENCIL": "LMB primary, RMB secondary",
            "LINE": "Shift snaps to 45 degrees",
            "RECT": "Shift = square",
            "ELLIPSE": "Shift = circle",
            "SELECT_RECT": "Shift/Ctrl add, Alt subtract",
            "WAND": "Shift/Ctrl add, Alt subtract",
            "MOVE": "No selection = whole layer. Shift locks axis",
            "PICKER": "Hold K anywhere to quick-pick, release to go back",
        }
        if t in hints:
            col.label(text=hints[t], icon="INFO")


class _MirrorUI:
    bl_label = "Mirror"

    @classmethod
    def poll(cls, context):
        return context_doc(context) is not None or context.space_data.type == "VIEW_3D"

    def draw(self, context):
        layout = self.layout
        P = context.scene.pxs
        if context.space_data.type == "VIEW_3D":
            col = layout.column()
            col.label(text="3D Symmetry (Pixel Paint)")
            r = col.row(align=True)
            r.scale_y = 1.3
            r.prop(P, "mirror3d_x", toggle=True)
            r.prop(P, "mirror3d_y", toggle=True)
            r.prop(P, "mirror3d_z", toggle=True)
            col.label(text="Mirror around:")
            col.row().prop(P, "mirror3d_space", expand=True)
            col.prop(P, "show_mirror")
            if P.mirror3d_x or P.mirror3d_y or P.mirror3d_z:
                col.label(text="Mesh must be symmetrical", icon="INFO")
            return
        doc = context_doc(context)
        col = layout.column()
        col.label(text="Live Symmetry")
        r = col.row(align=True)
        r.scale_y = 1.3
        r.prop(P, "mirror_x", text="Mirror X  (left | right)", toggle=True)
        r.prop(P, "mirror_y", text="Mirror Y  (top | bottom)", toggle=True)
        cx, cy = mirror_center(doc)
        r = col.row(align=True)
        r.label(text=f"Lines at  x {cx:g}   y {cy:g}")
        r.operator("pxs.mirror_reset", text="Center", icon="PIVOT_MEDIAN")
        if P.mirror_x or P.mirror_y:
            col.label(text="Drag a mirror line on the canvas to move it", icon="INFO")
        col.prop(P, "show_mirror", text="Show Mirror Lines")
        col.separator()
        col.label(text="Mirror Over (active layer)")
        g = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        g.operator("pxs.mirror_over", text="Left \u2192 Right").direction = "L2R"
        g.operator("pxs.mirror_over", text="Right \u2192 Left").direction = "R2L"
        g.operator("pxs.mirror_over", text="Top \u2192 Bottom").direction = "T2B"
        g.operator("pxs.mirror_over", text="Bottom \u2192 Top").direction = "B2T"


class _ColorsUI:
    bl_label = "Colors"

    def draw(self, context):
        layout = self.layout
        P = context.scene.pxs
        row = layout.row(align=True)
        row.scale_y = 1.6
        row.prop(P, "primary_color", text="")
        row.operator("pxs.swap_colors", text="", icon=ic("ARROW_LEFTRIGHT", "FILE_REFRESH"))
        row.prop(P, "secondary_color", text="")
        row.operator("pxs.reset_colors", text="", icon="LOOP_BACK")
        row = layout.row()
        row.label(text="Primary (LMB)")
        row.label(text="Secondary (RMB)")
        col = layout.column(align=True)
        col.prop(P, "primary_alpha", text="Primary Opacity", slider=True)
        col.prop(P, "secondary_alpha", text="Secondary Opacity", slider=True)
        if not P.palette:
            layout.operator("pxs.palette", text="Load PICO-8 Palette", icon="COLOR").action = "RESET"
            return
        grid = layout.grid_flow(row_major=True, columns=4, even_columns=True, align=False)
        for i, sw in enumerate(P.palette):
            r = grid.row(align=True)
            r.prop(sw, "color", text="")
            op = r.operator("pxs.palette", text="", icon=ic("TRIA_LEFT"))
            op.action, op.index = "USE", i
        row = layout.row(align=True)
        row.operator("pxs.palette", text="Add Primary", icon="ADD").action = "ADD"
        row.operator("pxs.palette", text="Reset", icon="LOOP_BACK").action = "RESET"


class _LayersUI:
    bl_label = "Layers"

    @classmethod
    def poll(cls, context):
        return context_doc(context) is not None

    def draw(self, context):
        layout = self.layout
        doc = context_doc(context)
        row = layout.row()
        row.template_list("PXS_UL_layers", "", doc, "layers", doc, "active_layer", rows=6)
        col = row.column(align=True)
        col.operator("pxs.layer_add", text="", icon="ADD")
        col.operator_menu_enum("pxs.layer_add", "scale", text="", icon="DOWNARROW_HLT")
        col.operator("pxs.layer_delete", text="", icon="REMOVE")
        col.separator()
        col.operator("pxs.layer_duplicate", text="", icon="DUPLICATE")
        col.operator("pxs.layer_merge_down", text="", icon=ic("TRIA_DOWN_BAR", "TRIA_DOWN"))
        col.separator()
        col.operator("pxs.layer_move", text="", icon="TRIA_UP").direction = "UP"
        col.operator("pxs.layer_move", text="", icon="TRIA_DOWN").direction = "DOWN"

        L = active_layer(doc)
        if L is not None:
            box = layout.box()
            col = box.column()
            col.prop(L, "opacity", slider=True)
            col.prop(L, "blend_mode")
            r = col.row()
            r.prop(L, "visible")
            r.prop(L, "is_reference")
            a = layer_array(L)
            if a is not None:
                k = a.shape[1] / doc.width
                col.label(text=f"{a.shape[1]} x {a.shape[0]} px  ({k:g}x canvas)")
            r = col.row(align=True)
            r.operator("pxs.layer_duplicate", text="Duplicate", icon="DUPLICATE")
            r.operator("pxs.layer_merge_down", text="Merge Down", icon=ic("TRIA_DOWN_BAR", "TRIA_DOWN"))

        col = layout.column(align=True)
        r = col.row(align=True)
        op = r.operator("pxs.layer_import", text="Import Reference", icon="IMPORT")
        op.as_reference, op.position = True, "BOTTOM"
        op = r.operator("pxs.layer_import", text="Import Layer", icon="IMPORT")
        op.as_reference, op.position = False, "ABOVE"
        r = col.row(align=True)
        op = r.operator("pxs.layer_paste", text="Paste Reference", icon="PASTEDOWN")
        op.as_reference, op.position = True, "BOTTOM"
        op = r.operator("pxs.layer_paste", text="Paste Layer", icon="PASTEDOWN")
        op.as_reference, op.position = False, "ABOVE"
        col.separator()
        r = col.row(align=True)
        r.operator("pxs.layer_transform", text="Flip H", icon="MOD_MIRROR").action = "FLIP_H"
        r.operator("pxs.layer_transform", text="Flip V", icon="MOD_MIRROR").action = "FLIP_V"
        r = col.row(align=True)
        r.operator("pxs.layer_transform", text="Invert").action = "INVERT"
        r.operator("pxs.layer_transform", text="Black & White").action = "BW"


class _EditUI:
    bl_label = "Edit & Selection"

    @classmethod
    def poll(cls, context):
        return context_doc(context) is not None

    def draw(self, context):
        layout = self.layout
        r = layout.row(align=True)
        r.operator("pxs.undo", text="Undo", icon="LOOP_BACK").redo = False
        r.operator("pxs.undo", text="Redo", icon="LOOP_FORWARDS").redo = True
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for a, label in (("SELECT_ALL", "Select All"), ("DESELECT", "Deselect"),
                         ("INVERT", "Invert Sel."), ("ERASE", "Erase Sel."),
                         ("FILL", "Fill Sel."), ("COPY", "Copy"), ("PASTE", "Paste to Layer")):
            grid.operator("pxs.edit", text=label).action = a


SHORTCUT_SECTIONS = (
    ("Tools", "TOOL_SETTINGS", (
        ("P", "Pencil"), ("B", "Brush"), ("E", "Eraser"), ("F", "Paint Bucket"),
        ("K (tap)", "Color Picker"), ("K (hold)", "Quick pick, then back"),
        ("L", "Line"), ("R", "Rectangle"), ("O", "Ellipse"), ("G", "Gradient"),
        ("S", "Rect Select"), ("W", "Magic Wand"), ("M", "Move Pixels"))),
    ("Colors & Brush", "COLOR", (
        ("LMB", "Paint primary"), ("RMB", "Paint secondary"),
        ("X", "Swap colors"), ("[  /  ]", "Brush size down / up"))),
    ("Edit", "EDITMODE_HLT", (
        ("Ctrl+Z", "Undo"), ("Ctrl+Shift+Z", "Redo"),
        ("Ctrl+C", "Copy"), ("Ctrl+V", "Paste to new layer"),
        ("Delete", "Erase selection"), ("Backspace", "Fill selection"),
        ("Esc", "Cancel stroke"))),
    ("Selection", "SELECT_SET", (
        ("Ctrl+A", "Select all"), ("Ctrl+D", "Deselect"), ("Ctrl+I", "Invert selection"),
        ("Shift / Ctrl", "Add to selection"), ("Alt", "Subtract from selection"))),
    ("Modifiers", "EVENT_SHIFT", (
        ("Shift + Line", "Snap to 45\u00b0"), ("Shift + Rect", "Square"),
        ("Shift + Ellipse", "Circle"), ("Shift + Move", "Lock axis"))),
    ("View", "VIEW_PAN", (
        ("H", "Toggle grid"), ("Middle drag", "Pan"), ("Wheel", "Zoom"),
        ("Drag red/green line", "Move mirror axis"),
        ("Ctrl+Shift+Tab", "Enter Pixel Paint (3D)"), ("Tab", "Exit Pixel Paint"))),
)


class _HelpUI:
    bl_label = "Shortcuts"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.label(text="Hover the canvas while painting is ON", icon="INFO")
        for title, icon, rows in SHORTCUT_SECTIONS:
            box = layout.box()
            box.label(text=title, icon=ic(icon, "DOT"))
            col = box.column(align=True)
            for key, action in rows:
                row = col.split(factor=0.42, align=True)
                k = row.row()
                k.alignment = "LEFT"
                k.label(text=key)
                row.label(text=action)


class PXS_PT_v3d_paint(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "PixelBlend"
    bl_label = "Pixel Paint"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        P = context.scene.pxs
        ob = context.active_object
        col = layout.column()
        col.scale_y = 1.5
        if P.paint3d:
            col.operator("pxs.paint3d", text="Pixel Paint ON (Tab to exit)", icon="PAUSE", depress=True)
        else:
            col.operator("pxs.paint3d", text="Enter Pixel Paint", icon=ic("TPAINT_HLT", "BRUSH_DATA"))
        if ob is None or ob.type != "MESH":
            layout.label(text="Select a mesh object", icon="INFO")
            return
        if not ob.data.uv_layers:
            layout.label(text="Mesh needs a UV map", icon="ERROR")
        doc = doc_for_object(context.scene, ob)
        box = layout.box()
        if doc is None:
            box.label(text="No canvas on this object yet")
        else:
            box.label(text=f"Canvas: {doc.name}  ({doc.width} x {doc.height})",
                      icon=ic("TEXTURE", "IMAGE_DATA"))
        box.operator("pxs.assign_canvas", text="Assign / Change Canvas", icon="LINKED")
        col = layout.column()
        col.prop(P, "show_alpha3d", icon=ic("IMAGE_ALPHA", "TEXTURE"))
        r = col.row(align=True)
        r.prop(P, "show_grid", text="Grid")
        sub = r.row(align=True)
        sub.active = P.show_grid
        sub.prop(P, "grid3d_opacity", text="Opacity", slider=True)
        col.prop(P, "grid_min_px")
        col.prop(P, "show_cursor")
        if doc is not None:
            running = _state["running"]
            col.operator("pxs.session", depress=running,
                         text="Painting ON (click to stop)" if running else "Start Painting",
                         icon="PAUSE" if running else "PLAY")
            r = layout.row(align=True)
            r.scale_y = 1.3
            r.operator("pxs.export", icon="EXPORT")
            r.operator("pxs.reexport", text="", icon="FILE_REFRESH")


def _make_panel(mixin, name, space, order=None):
    """Build a fresh Panel class from a plain UI mixin (standard Blender pattern;
    never copy or subclass an already-registered panel)."""
    attrs = {"bl_idname": name, "bl_space_type": space, "bl_region_type": "UI",
             "bl_category": "PixelBlend", "__module__": __name__}
    if order is not None:
        attrs["bl_order"] = order
    return type(name, (mixin, Panel), attrs)


_UI_MIXINS = (("tools", _ToolsUI), ("mirror", _MirrorUI), ("colors", _ColorsUI), ("layers", _LayersUI),
              ("edit", _EditUI), ("help", _HelpUI))
PXS_PT_tools, PXS_PT_mirror, PXS_PT_colors, PXS_PT_layers, PXS_PT_edit, PXS_PT_help = (
    _make_panel(m, f"PXS_PT_{k}", "IMAGE_EDITOR") for k, m in _UI_MIXINS)
V3D_PANELS = tuple(_make_panel(m, f"PXS_PT_v3d_{k}", "VIEW_3D", i + 1)
                   for i, (k, m) in enumerate(_UI_MIXINS))


def draw_view3d_header(self, context):
    ob = context.active_object
    P = context.scene.pxs
    if P.paint3d or (ob is not None and ob.type == "MESH"):
        self.layout.operator("pxs.paint3d", text="Pixel Paint", depress=P.paint3d,
                             icon=ic("TPAINT_HLT", "BRUSH_DATA"))


# ----------------------------------------------------------------------------
# Handlers & registration
# ----------------------------------------------------------------------------
@persistent
def _on_load(_dummy=None):
    _cache.clear()
    _dirty.clear()
    _undo.clear()
    _redo.clear()
    _last_comp.clear()
    _selection.clear()
    _sel_edges.clear()
    _state.update(running=False, stop=False, hover=None)
    _mesh_cache.clear()
    _shading_backup.clear()
    _state.pop("pending", None)
    _state.pop("pick_hold", None)
    _state.pop("pick_restore", None)
    for sc in bpy.data.scenes:
        if hasattr(sc, "pxs"):
            sc.pxs.paint3d = False


@persistent
def _on_depsgraph(scene, depsgraph=None):
    try:
        if depsgraph is None or not _mesh_cache:
            return
        # Refreshing a canvas texture makes Blender report the objects that use it as
        # "geometry updated". Dropping the mesh cache on those made the grid blink while
        # painting, so ignore updates that come from our own texture refreshes.
        ours = {d.composite.name for d in scene.pxs.docs if d.composite is not None}
        if any(isinstance(u.id, bpy.types.Image) and u.id.name in ours for u in depsgraph.updates):
            return
        pending = _state.setdefault("pending", set())
        for u in depsgraph.updates:
            if not u.is_updated_geometry:
                continue
            orig = getattr(u.id, "original", u.id)
            name = getattr(orig, "name", None)
            if isinstance(orig, bpy.types.Object) and name in _mesh_cache and name not in pending:
                # keep drawing the old data until the rebuild is ready (no blank frames)
                pending.add(name)
                _rebuild_later(name)
    except Exception:
        pass


@persistent
def _on_save(_dummy=None):
    try:
        write_back(pack=True)
        for sc in bpy.data.scenes:
            if hasattr(sc, "pxs"):
                for d in sc.pxs.docs:
                    if d.composite is not None and d.composite.is_dirty:
                        d.composite.pack()
    except Exception as e:
        print("PixelBlend save error:", e)


@persistent
def _on_undo(_dummy=None):
    try:
        refresh_all()
    except Exception:
        pass


classes = (
    PXS_Layer, PXS_Doc, PXS_Swatch, PXS_Props,
    PXS_UL_layers, PXS_UL_docs,
    PXS_OT_session, PXS_OT_new_canvas, PXS_OT_show_canvas, PXS_OT_canvas_delete,
    PXS_OT_undo, PXS_OT_edit, PXS_OT_swap_colors, PXS_OT_reset_colors, PXS_OT_palette,
    PXS_OT_layer_add, PXS_OT_layer_delete, PXS_OT_layer_duplicate, PXS_OT_layer_merge_down,
    PXS_OT_layer_move, PXS_OT_layer_transform, PXS_OT_layer_import, PXS_OT_layer_paste,
    PXS_OT_export, PXS_OT_reexport, PXS_OT_paint3d, PXS_OT_mirror_over, PXS_OT_mirror_reset, PXS_OT_assign_canvas,
    PXS_PT_canvas, PXS_PT_grid, PXS_PT_tools, PXS_PT_mirror, PXS_PT_colors, PXS_PT_layers, PXS_PT_edit,
    PXS_PT_help,
    PXS_PT_v3d_paint,
) + V3D_PANELS

_HANDLERS = (("load_post", _on_load), ("save_pre", _on_save),
             ("undo_post", _on_undo), ("redo_post", _on_undo),
             ("depsgraph_update_post", _on_depsgraph))


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.pxs = PointerProperty(type=PXS_Props)
    if gpu is not None and not bpy.app.background:
        _state["draw_handle"] = bpy.types.SpaceImageEditor.draw_handler_add(
            draw_overlay, (), "WINDOW", "POST_PIXEL")
        _state["draw_handle3d"] = bpy.types.SpaceView3D.draw_handler_add(
            draw_overlay3d, (), "WINDOW", "POST_VIEW")
    bpy.types.VIEW3D_MT_editor_menus.append(draw_view3d_header)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is not None:
        km = kc.keymaps.new(name="Object Mode", space_type="EMPTY")
        kmi = km.keymap_items.new("pxs.paint3d", "TAB", "PRESS", ctrl=True, shift=True)
        _keymaps.append((km, kmi))
    for name, fn in _HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)


def unregister():
    _state.update(running=False, stop=True)
    for name, fn in _HANDLERS:
        lst = getattr(bpy.app.handlers, name)
        if fn in lst:
            lst.remove(fn)
    if _state.get("draw_handle") is not None:
        bpy.types.SpaceImageEditor.draw_handler_remove(_state["draw_handle"], "WINDOW")
        _state["draw_handle"] = None
    if _state.get("draw_handle3d") is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_state["draw_handle3d"], "WINDOW")
        _state["draw_handle3d"] = None
    try:
        bpy.types.VIEW3D_MT_editor_menus.remove(draw_view3d_header)
    except Exception:
        pass
    for km, kmi in _keymaps:
        try:
            km.keymap_items.remove(kmi)
        except Exception:
            pass
    _keymaps.clear()
    del bpy.types.Scene.pxs
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
