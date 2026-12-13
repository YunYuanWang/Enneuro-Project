"""Click-through Win32 overlay for the Udacity simulator's front-camera image."""

from __future__ import annotations

import ctypes
from ctypes import wintypes as wt
from functools import lru_cache
import logging
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


LOG = logging.getLogger(__name__)
_BACKGROUND = (20, 24, 29)


@lru_cache(maxsize=24)
def _caption_font(size):
    try:
        return ImageFont.truetype("msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def overlay_layout(client, image_size, view, dpi=96):
    """Return screen x/y, image width/height and caption height in physical pixels."""
    x, y, w, h = client
    margin = min(round(12 * dpi / 96), w // 8, h // 8) if view == "overlay" or not image_size else 0
    max_w, max_h = max(1, w - 2 * margin), max(1, h - 2 * margin)
    bar = min(max_h, max(1, round(30 * dpi / 96)))
    if view == "overlay" or not image_size:
        max_w = min(max_w, max(round(340 * dpi / 96), round(w * 0.35)), round(600 * dpi / 96))
    if image_size and max_h > bar:
        scale = min(max_w / image_size[0], (max_h - bar) / image_size[1])
        iw, ih = (max(1, round(k * scale)) for k in image_size)
    else:
        iw, ih = max_w, 0
    if view == "overlay" or not image_size:
        return x + w - margin - iw, y + margin, iw, ih, bar
    return x + (w - iw) // 2, y + (h - ih - bar) // 2, iw, ih, bar


def _typed(dll, name, result, *args):
    fn = getattr(dll, name)
    fn.restype = result
    fn.argtypes = args
    return fn


class _Win32:
    """Declare handle widths explicitly on 64-bit Windows."""

    def __init__(self):
        u = ctypes.WinDLL("user32", use_last_error=True)
        g = ctypes.WinDLL("gdi32", use_last_error=True)
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        handle, ptr = wt.HANDLE, ctypes.c_void_p
        self.dpi = getattr(u, "GetDpiForWindow", None)
        if self.dpi:
            _typed(u, "GetDpiForWindow", wt.UINT, handle)
        if hasattr(u, "SetThreadDpiAwarenessContext"):
            _typed(u, "SetThreadDpiAwarenessContext", handle, handle)(-4)  # Per-monitor aware V2.
        else:
            u.SetProcessDPIAware()
        self.create = _typed(u, "CreateWindowExW", handle, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR,
                             wt.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             handle, handle, handle, ptr)
        self.destroy = _typed(u, "DestroyWindow", wt.BOOL, handle)
        self.valid = _typed(u, "IsWindow", wt.BOOL, handle)
        self.foreground = _typed(u, "GetForegroundWindow", handle)
        self.iconic = _typed(u, "IsIconic", wt.BOOL, handle)
        self.pid = _typed(u, "GetWindowThreadProcessId", wt.DWORD, handle, ptr)
        self.classname = _typed(u, "GetClassNameW", ctypes.c_int, handle, wt.LPWSTR, ctypes.c_int)
        self.title = _typed(u, "GetWindowTextW", ctypes.c_int, handle, wt.LPWSTR, ctypes.c_int)
        self.open_process = _typed(k, "OpenProcess", handle, wt.DWORD, wt.BOOL, wt.DWORD)
        self.process_name = _typed(k, "QueryFullProcessImageNameW", wt.BOOL, handle, wt.DWORD, wt.LPWSTR, ptr)
        self.close_handle = _typed(k, "CloseHandle", wt.BOOL, handle)
        self.client = _typed(u, "GetClientRect", wt.BOOL, handle, ptr)
        self.to_screen = _typed(u, "ClientToScreen", wt.BOOL, handle, ptr)
        self.show = _typed(u, "ShowWindow", wt.BOOL, handle, ctypes.c_int)
        self.update = _typed(u, "UpdateLayeredWindow", wt.BOOL, handle, handle, ptr, ptr, handle,
                             ptr, wt.DWORD, ptr, wt.DWORD)
        self.get_dc = _typed(u, "GetDC", handle, handle)
        self.release_dc = _typed(u, "ReleaseDC", ctypes.c_int, handle, handle)
        self.create_dc = _typed(g, "CreateCompatibleDC", handle, handle)
        self.bitmap = _typed(g, "CreateCompatibleBitmap", handle, handle, ctypes.c_int, ctypes.c_int)
        self.select = _typed(g, "SelectObject", handle, handle, handle)
        self.free_obj = _typed(g, "DeleteObject", wt.BOOL, handle)
        self.free_dc = _typed(g, "DeleteDC", wt.BOOL, handle)
        self.peek = _typed(u, "PeekMessageW", wt.BOOL, ptr, handle, wt.UINT, wt.UINT, wt.UINT)
        self.dispatch = _typed(u, "DispatchMessageW", wt.LPARAM, ptr)

    def is_simulator(self, hwnd, pid):
        text = ctypes.create_unicode_buffer(256)
        self.classname(hwnd, text, len(text))
        if text.value != "UnityWndClass":
            return False
        self.title(hwnd, text, len(text))
        if text.value.strip().casefold() == "self driving car nanodegree program":
            return True
        process = self.open_process(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not process:
            return False
        try:
            path = ctypes.create_unicode_buffer(32768)
            length = wt.DWORD(len(path))
            if self.process_name(process, 0, path, ctypes.byref(length)):
                return Path(path.value).name.casefold() == "default windows desktop 64-bit.exe"
            return False
        finally:
            self.close_handle(process)

    def paint(self, hwnd, x, y, image):
        from PIL import ImageWin

        screen = self.get_dc(None)
        dc = self.create_dc(screen)
        bitmap = self.bitmap(screen, *image.size)
        old = None
        try:
            if not (screen and dc and bitmap):
                raise ctypes.WinError(ctypes.get_last_error())
            old = self.select(dc, bitmap)
            if not old:
                raise ctypes.WinError(ctypes.get_last_error())
            ImageWin.Dib(image).draw(dc, (0, 0, *image.size))
            dest, size, src = wt.POINT(x, y), wt.SIZE(*image.size), wt.POINT(0, 0)
            if not self.update(hwnd, screen, ctypes.byref(dest), ctypes.byref(size), dc,
                               ctypes.byref(src), 0, None, 4):  # ULW_OPAQUE
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            if old:
                self.select(dc, old)
            if bitmap:
                self.free_obj(bitmap)
            if dc:
                self.free_dc(dc)
            if screen:
                self.release_dc(None, screen)


class HeatmapWindow:
    """Display sampled, composited RGB frames. Call pump regularly on the creating thread."""

    def __init__(self, view: str):
        if view not in ("overlay", "full"):
            raise ValueError("heatmap view must be overlay or full")
        if os.name != "nt":
            raise RuntimeError("模拟器置顶热图显示层需要 Windows。")
        self.view = view
        self.api = _Win32()
        # Layered + WS_EX_TRANSPARENT passes mouse events to the game. NOACTIVATE
        # and SW_SHOWNOACTIVATE keep keyboard focus in Unity. TOOLWINDOW hides it from Alt-Tab.
        styles = 0x00080000 | 0x20 | 0x08000000 | 0x80 | 0x08
        self.hwnd = self.api.create(styles, "STATIC", "EnNeuro steering Grad-CAM", 0x80000000,
                                    0, 0, 1, 1, None, None, None, None)
        if not self.hwnd:
            raise ctypes.WinError(ctypes.get_last_error())
        self.frame = None
        self.caption = "Waiting for simulator frames"
        self._shown = False
        self._foreground = None
        self._attached = False
        self._layout = None
        self._reported_frame = False
        LOG.info("热图等待前台 Udacity 模拟器窗口（Default Windows desktop 64-bit.exe）。")

    def show(self, rgb, caption: str):
        self.frame = Image.fromarray(rgb)
        self.caption = caption
        self._layout = None

    def idle(self, caption: str):
        if self.frame is not None or caption != self.caption:
            self.frame, self.caption, self._layout = None, caption, None
            self._reported_frame = False

    def _compose(self, width, height, bar, canvas_size):
        panel = Image.new("RGB", canvas_size, _BACKGROUND)
        left = (panel.width - width) // 2
        top = (panel.height - height - bar) // 2
        if height and self.frame is not None:
            panel.paste(self.frame.resize((width, height), Image.Resampling.BILINEAR), (left, top))
        size = max(9, round(bar * .5))
        draw = ImageDraw.Draw(panel)
        font = _caption_font(size)
        text_width = draw.textlength(self.caption, font=font)
        if text_width > max(1, width - 12):
            font = _caption_font(max(9, int(size * (width - 12) / text_width)))
        draw.text((left + 6, top + height + bar // 2), self.caption, font=font, fill="white", anchor="lm")
        return panel

    def pump(self) -> bool:
        msg = wt.MSG()
        while self.api.peek(ctypes.byref(msg), None, 0, 0, 1):
            if msg.message == 0x12:  # WM_QUIT
                self.close()
                return False
            self.api.dispatch(ctypes.byref(msg))
        if not self.hwnd or not self.api.valid(self.hwnd):
            return False
        hwnd = self.api.foreground()
        pid = wt.DWORD()
        if hwnd:
            self.api.pid(hwnd, ctypes.byref(pid))
        key = (hwnd, pid.value)
        if key != self._foreground:
            self._foreground = key
            self._attached = bool(hwnd and self.api.is_simulator(hwnd, pid.value))
        rect, origin = wt.RECT(), wt.POINT(0, 0)
        if not (self._attached and not self.api.iconic(hwnd)
                and self.api.client(hwnd, ctypes.byref(rect))
                and self.api.to_screen(hwnd, ctypes.byref(origin)) and rect.right > 0 and rect.bottom > 0):
            if self._shown:
                self.api.show(self.hwnd, 0)  # SW_HIDE
                self._shown, self._layout = False, None
            return True
        client = (origin.x, origin.y, rect.right, rect.bottom)
        dpi = self.api.dpi(hwnd) if self.api.dpi else 96
        layout = overlay_layout(client, self.frame.size if self.frame is not None else None, self.view, dpi or 96)
        x, y, width, height, bar = layout
        # Full mode paints an opaque client-sized canvas, including the letterbox margins.
        # While waiting for telemetry, keep the small status panel so Unity menus stay visible.
        canvas = client if self.view == "full" and self.frame is not None else (x, y, width, height + bar)
        if (layout, canvas) != self._layout:
            self.api.paint(self.hwnd, canvas[0], canvas[1], self._compose(width, height, bar, canvas[2:]))
            self._layout = (layout, canvas)
        if not self._shown:
            self.api.show(self.hwnd, 4)  # SW_SHOWNOACTIVATE
            self._shown = True
        if self.frame is not None and not self._reported_frame:
            LOG.info("热力图已显示在模拟器窗口，大小 %d×%d。%s", layout[2], layout[3], self.caption)
            self._reported_frame = True
        return True

    def close(self):
        if self.hwnd:
            self.api.destroy(self.hwnd)
            self.hwnd = None
