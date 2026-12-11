"""
FourierJPEG — Настольное приложение для Windows (Python + Tkinter).
Демонстрирует сжатие изображений по принципу JPEG с использованием 2D FFT и 2D DCT.

Особенности:
1. Три окна:
   - Окно 1: Оригинал (загрузка BMP или JPEG с преобразованием в 24-bit BMP, сохранение в .BMP).
   - Окно 2: Сжатый спектр (выбор канала Y / Cb / Cr, отображение обнулённых высоких частот).
   - Окно 3: Восстановленное изображение (режим обычного просмотра и "Карта потерь ×5", сохранение в .BMP).
2. 100% сохранение оригинального разрешения (edge-padding по краям блоков 8x8 и точная обрезка).
3. Переключение между блочным 8x8 2D FFT и блочным 8x8 2D DCT, ползунок качества (1..100%), YCbCr и PSNR/MSE.

Зависимости: только стандартная библиотека Python (tkinter, math, struct, os, threading).
Для декодирования JPEG/PNG дополнительно поддерживается опциональная библиотека Pillow (PIL),
но базовый функционал BMP работает полностью без сторонних пакетов.
"""

import math
import os
import struct
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


class FourierMathEngine:
    """
    Математическое ядро для 2D БПФ (FFT 8x8) и 2D дискретного косинусного преобразования (DCT-II 8x8).
    """

    def __init__(self):
        self._init_twiddles_8()
        self._init_dct_8x8()

    def _init_twiddles_8(self):
        """Предвычисление поворачивающих множителей для 1D FFT длины 8."""
        self.cos8 = [math.cos(-2.0 * math.pi * k / 8.0) for k in range(4)]
        self.sin8 = [math.sin(-2.0 * math.pi * k / 8.0) for k in range(4)]

    def _init_dct_8x8(self):
        """Предвычисление ортонормированной матрицы косинусов 8x8 и транспонированной матрицы."""
        inv_sqrt8 = 1.0 / math.sqrt(8.0)
        half = 0.5  # math.sqrt(2.0 / 8.0)
        self.dct_c = [[0.0] * 8 for _ in range(8)]
        self.dct_ct = [[0.0] * 8 for _ in range(8)]

        for u in range(8):
            alpha = inv_sqrt8 if u == 0 else half
            for x in range(8):
                val = alpha * math.cos(((2 * x + 1) * u * math.pi) / 16.0)
                self.dct_c[u][x] = val
                self.dct_ct[x][u] = val

    def fft1d_8(self, re, im, inverse=False):
        """Быстрое преобразование Фурье (Кули — Тьюки, radix-2) для массива длины 8."""
        # Перестановка по битам для N = 8: индексы 1 <-> 4 меняются местами
        re[1], re[4] = re[4], re[1]
        im[1], im[4] = im[4], im[1]

        sign = -1.0 if inverse else 1.0

        for size in (2, 4, 8):
            halfsize = size // 2
            step = 8 // size
            for i in range(0, 8, size):
                for k in range(halfsize):
                    t_idx = k * step
                    c = self.cos8[t_idx]
                    s = sign * self.sin8[t_idx]
                    idx1 = i + k
                    idx2 = idx1 + halfsize

                    r2 = re[idx2]
                    i2 = im[idx2]
                    tpre = r2 * c - i2 * s
                    tpim = r2 * s + i2 * c

                    r1 = re[idx1]
                    i1 = im[idx1]
                    re[idx2] = r1 - tpre
                    im[idx2] = i1 - tpim
                    re[idx1] = r1 + tpre
                    im[idx1] = i1 + tpim

        if inverse:
            for i in range(8):
                re[i] /= 8.0
                im[i] /= 8.0

    def fft2d_8x8(self, re, im, inverse=False):
        """Двумерное БПФ 8x8 по строкам и столбцам."""
        try:
            for y in range(8):
                off = y * 8
                row_re = re[off:off + 8]
                row_im = im[off:off + 8]
                self.fft1d_8(row_re, row_im, inverse=inverse)
                re[off:off + 8] = row_re
                im[off:off + 8] = row_im

            col_re = [0.0] * 8
            col_im = [0.0] * 8
            for x in range(8):
                for y in range(8):
                    idx = y * 8 + x
                    col_re[y] = re[idx]
                    col_im[y] = im[idx]
                self.fft1d_8(col_re, col_im, inverse=inverse)
                for y in range(8):
                    idx = y * 8 + x
                    re[idx] = col_re[y]
                    im[idx] = col_im[y]
        except Exception as exc:
            raise RuntimeError(f"Ошибка при выполнении 2D FFT 8x8: {exc}") from exc

    def dct2d_8x8(self, block):
        """Прямое 2D DCT-II для блока 8x8 (список из 64 чисел): F = C * B * C^T."""
        try:
            C = self.dct_c
            CT = self.dct_ct
            tmp = [0.0] * 64

            for u in range(8):
                u_off = u * 8
                cu = C[u]
                for x in range(8):
                    s = 0.0
                    for k in range(8):
                        s += cu[k] * block[k * 8 + x]
                    tmp[u_off + x] = s

            for u in range(8):
                u_off = u * 8
                for v in range(8):
                    s = 0.0
                    for k in range(8):
                        s += tmp[u_off + k] * CT[k][v]
                    block[u_off + v] = s
        except Exception as exc:
            raise RuntimeError(f"Ошибка при выполнении прямого 2D DCT 8x8: {exc}") from exc

    def idct2d_8x8(self, block):
        """Обратное 2D IDCT-II для блока 8x8 (список из 64 чисел): B = C^T * F * C."""
        try:
            C = self.dct_c
            CT = self.dct_ct
            tmp = [0.0] * 64

            for y in range(8):
                y_off = y * 8
                cty = CT[y]
                for v in range(8):
                    s = 0.0
                    for k in range(8):
                        s += cty[k] * block[k * 8 + v]
                    tmp[y_off + v] = s

            for y in range(8):
                y_off = y * 8
                for x in range(8):
                    s = 0.0
                    for k in range(8):
                        s += tmp[y_off + k] * C[k][x]
                    block[y_off + x] = s
        except Exception as exc:
            raise RuntimeError(f"Ошибка при выполнении обратного 2D IDCT 8x8: {exc}") from exc


class BmpCodec:
    """
    Чтение, кодирование и генерация несжатых BMP-файлов (24-bit, 32-bit, 8-bit palette)
    в 100% оригинальном разрешении.
    """

    @staticmethod
    def encode_bmp24(width, height, rgb_bytes):
        """Упаковывает RGB-буфер (3 байта на пиксель, сверху вниз) в бинарный 24-bit BMP."""
        row_size = ((24 * width + 31) // 32) * 4
        pixel_array_size = row_size * height
        file_size = 54 + pixel_array_size

        out = bytearray(file_size)
        # BITMAPFILEHEADER (14 байт)
        out[0:2] = b"BM"
        struct.pack_into("<IHHII", out, 2, file_size, 0, 0, 54)
        # BITMAPINFOHEADER (40 байт)
        struct.pack_into("<IIIHHIIIIII", out, 14, 40, width, height, 1, 24, 0, pixel_array_size, 2835, 2835, 0, 0)

        pad_bytes = b"\x00" * (row_size - width * 3)
        for y in range(height):
            # В стандартном BMP строки хранятся снизу вверх
            src_row_start = (height - 1 - y) * width * 3
            dst_row_start = 54 + y * row_size
            for x in range(width):
                s_idx = src_row_start + x * 3
                d_idx = dst_row_start + x * 3
                out[d_idx] = rgb_bytes[s_idx + 2]      # B
                out[d_idx + 1] = rgb_bytes[s_idx + 1]  # G
                out[d_idx + 2] = rgb_bytes[s_idx]      # R
            if pad_bytes:
                out[dst_row_start + width * 3:dst_row_start + row_size] = pad_bytes

        return bytes(out)

    @staticmethod
    def decode_bmp_bytes(data):
        """Декодирует 8-, 24- или 32-битный несжатый BMP в (width, height, bpp, rgb_bytes)."""
        if len(data) < 54 or data[0:2] != b"BM":
            raise ValueError("Файл не является корректным BMP заголовком.")

        pixel_offset, dib_size = struct.unpack_from("<II", data, 10)
        width, raw_height = struct.unpack_from("<ii", data, 18)
        height = abs(raw_height)
        top_down = raw_height < 0
        planes, bpp, compression = struct.unpack_from("<HHI", data, 26)
        colors_used = struct.unpack_from("<I", data, 46)[0]

        if planes != 1 or compression != 0 or bpp not in (8, 24, 32) or width <= 0 or height <= 0:
            raise ValueError(f"Неподдерживаемый BMP формат (bpp={bpp}, compression={compression}).")

        palette = None
        if bpp == 8:
            num_colors = colors_used if colors_used > 0 else 256
            palette_offset = 14 + dib_size
            palette = []
            for i in range(num_colors):
                p_idx = palette_offset + i * 4
                if p_idx + 2 < len(data):
                    b, g, r = data[p_idx], data[p_idx + 1], data[p_idx + 2]
                    palette.append((r, g, b))
                else:
                    palette.append((0, 0, 0))

        row_size = ((bpp * width + 31) // 32) * 4
        rgb = bytearray(width * height * 3)

        for y in range(height):
            src_y = y if top_down else (height - 1 - y)
            row_start = pixel_offset + src_y * row_size
            dst_row_start = y * width * 3

            for x in range(width):
                d_idx = dst_row_start + x * 3
                if bpp == 24:
                    s_idx = row_start + x * 3
                    if s_idx + 2 < len(data):
                        rgb[d_idx] = data[s_idx + 2]
                        rgb[d_idx + 1] = data[s_idx + 1]
                        rgb[d_idx + 2] = data[s_idx]
                elif bpp == 32:
                    s_idx = row_start + x * 4
                    if s_idx + 2 < len(data):
                        rgb[d_idx] = data[s_idx + 2]
                        rgb[d_idx + 1] = data[s_idx + 1]
                        rgb[d_idx + 2] = data[s_idx]
                elif bpp == 8:
                    s_idx = row_start + x
                    if s_idx < len(data):
                        r, g, b = palette[data[s_idx]]
                        rgb[d_idx] = r
                        rgb[d_idx + 1] = g
                        rgb[d_idx + 2] = b

        return width, height, bpp, bytes(rgb)

    @staticmethod
    def load_image_file(filepath):
        """
        Загружает BMP напрямую или конвертирует JPEG / другие форматы в 24-bit BMP
        в 100% оригинальном разрешении.
        """
        ext = os.path.splitext(filepath)[1].lower()
        with open(filepath, "rb") as f:
            raw_bytes = f.read()

        if len(raw_bytes) >= 2 and raw_bytes[0:2] == b"BM":
            try:
                w, h, bpp, rgb = BmpCodec.decode_bmp_bytes(raw_bytes)
                return {
                    "width": w,
                    "height": h,
                    "bpp": bpp,
                    "bmp_bytes": raw_bytes,
                    "rgb_bytes": rgb,
                    "converted_from_jpeg": False,
                    "format_label": f"BMP {bpp}-bit",
                }
            except ValueError:
                pass

        # Если открыт JPEG или иной формат — декодируем в оригинальном разрешении и упаковываем в 24-bit BMP
        if HAS_PIL:
            with Image.open(filepath) as img:
                rgb_img = img.convert("RGB")
                w, h = rgb_img.size
                rgb = rgb_img.tobytes()
                bmp_bytes = BmpCodec.encode_bmp24(w, h, rgb)
                is_jpeg = ext in (".jpg", ".jpeg")
                return {
                    "width": w,
                    "height": h,
                    "bpp": 24,
                    "bmp_bytes": bmp_bytes,
                    "rgb_bytes": rgb,
                    "converted_from_jpeg": True,
                    "format_label": "JPEG → BMP 24-bit" if is_jpeg else "IMG → BMP 24-bit",
                }

        # Резервный вариант через встроенный tk.PhotoImage (если Pillow не установлен)
        photo = tk.PhotoImage(file=filepath)
        w, h = photo.width(), photo.height()
        rgb = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                pixel = photo.get(x, y)
                if isinstance(pixel, str):
                    parts = pixel.split()
                    r, g, b = int(parts[0]), int(parts[1]), int(parts[2])
                else:
                    r, g, b = int(pixel[0]), int(pixel[1]), int(pixel[2])
                idx = (y * w + x) * 3
                rgb[idx] = r
                rgb[idx + 1] = g
                rgb[idx + 2] = b
        rgb_bytes = bytes(rgb)
        bmp_bytes = BmpCodec.encode_bmp24(w, h, rgb_bytes)
        is_jpeg = ext in (".jpg", ".jpeg")
        return {
            "width": w,
            "height": h,
            "bpp": 24,
            "bmp_bytes": bmp_bytes,
            "rgb_bytes": rgb_bytes,
            "converted_from_jpeg": True,
            "format_label": "JPEG → BMP 24-bit" if is_jpeg else "IMG → BMP 24-bit",
        }

    @staticmethod
    def create_sample_image(variant=0):
        """Создаёт тестовое изображение (чередует 256x256 и некратное 8 разрешение 317x213)."""
        non_mult = (variant % 2 == 1)
        w = 317 if non_mult else 256
        h = 213 if non_mult else 256
        rgb = bytearray(w * h * 3)

        for y in range(h):
            ny = y / max(1, h - 1)
            for x in range(w):
                nx = x / max(1, w - 1)
                if not non_mult:
                    r = int(min(255, max(0, (1.0 - nx) * 35 + nx * ny * 225)))
                    g = int(min(255, max(0, (1.0 - ny) * 140 + 90 * math.sin(nx * math.pi))))
                    b = int(min(255, max(0, 210 * (1.0 - ny * 0.5) + 40 * math.cos(nx * 6.0))))

                    if 24 <= x < 100 and 28 <= y < 104:
                        if 38 <= x < 86 and 42 <= y < 90:
                            r, g, b = 12, 18, 34
                        else:
                            r, g, b = 248, 250, 252

                    if 24 <= x < 88 and 125 <= y < 169:
                        if ((x - 24) // 2) % 2 == 0:
                            r, g, b = 255, 255, 255
                        else:
                            r, g, b = 15, 23, 42

                    dx = x - 185
                    dy = y - 70
                    dist2 = dx * dx + dy * dy
                    if dist2 < 45 * 45:
                        factor = max(0.0, 1.0 - math.sqrt(dist2) / 45.0)
                        r = int(r * (1 - factor) + 254 * factor)
                        g = int(g * (1 - factor) + 240 * factor)
                        b = int(b * (1 - factor) + 138 * factor)
                else:
                    dx = x - w * 0.5
                    dy = y - h * 0.5
                    wave = 0.5 + 0.5 * math.cos((dx * dx + dy * dy) * 0.012)
                    r = int(min(255, max(0, wave * (128 + 127 * math.sin(x * 0.025)))))
                    g = int(min(255, max(0, wave * (128 + 127 * math.cos(y * 0.025)))))
                    b = int(min(255, max(0, (1.0 - wave * 0.5) * 220)))

                idx = (y * w + x) * 3
                rgb[idx] = r
                rgb[idx + 1] = g
                rgb[idx + 2] = b

        rgb_bytes = bytes(rgb)
        bmp_bytes = BmpCodec.encode_bmp24(w, h, rgb_bytes)
        return {
            "width": w,
            "height": h,
            "bpp": 24,
            "bmp_bytes": bmp_bytes,
            "rgb_bytes": rgb_bytes,
            "converted_from_jpeg": False,
            "format_label": "BMP 24-bit (Тест)",
        }


def colorize_spectrum_magnitude(magnitude, scale_ref):
    """Переводит магнитуду спектра в псевдоцвет (R, G, B)."""
    if magnitude <= 1e-6:
        return 8, 12, 24
    norm = min(1.0, math.log1p(magnitude) / math.log1p(scale_ref))
    if norm < 0.35:
        t = norm / 0.35
        r = int(30 + t * 110)
        g = int(15 + t * 25)
        b = int(70 + t * 140)
    elif norm < 0.75:
        t = (norm - 0.35) / 0.40
        r = int(140 + t * 115)
        g = int(40 + t * 145)
        b = int(210 - t * 160)
    else:
        t = (norm - 0.75) / 0.25
        r = 255
        g = int(185 + t * 70)
        b = int(50 + t * 205)
    return r, g, b


def rgb_to_ppm_bytes(width, height, rgb_bytes):
    """Формирует бинарный PPM (P6) в памяти для отображения в tk.PhotoImage без Pillow."""
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + rgb_bytes


def format_bytes(num_bytes):
    """Форматирует размер в байтах / КБ / МБ."""
    if num_bytes < 1024:
        return f"{num_bytes} Б"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} КБ"
    return f"{num_bytes / (1024 * 1024):.2f} МБ"


class FourierWindowsApp:
    """Главное окно настольного приложения для Windows с тремя панелями."""

    def __init__(self, root):
        self.root = root
        self.root.title("FourierJPEG — Сжатие изображений через 2D FFT и 2D DCT (Windows)")
        self.root.geometry("1380x820")
        self.root.minsize(1024, 640)
        self.root.configure(bg="#090d16")

        self.engine = FourierMathEngine()

        self.source_data = None
        self.quality_var = tk.IntVar(value=35)
        self.mode_var = tk.StringVar(value="block")  # "block" (8x8 FFT) или "dct" (8x8 DCT)
        self.chroma_var = tk.BooleanVar(value=True)
        self.spectrum_ch_var = tk.StringVar(value="Y")
        self.show_diff = False
        self.sample_counter = 0
        self.job_counter = 0

        self.recon_rgb = None
        self.diff_rgb = None
        self.spectrum_rgb = {"Y": None, "Cb": None, "Cr": None}

        self._photo_orig = None
        self._photo_spec = None
        self._photo_recon = None

        self._build_styles()
        self._build_ui()
        self.load_sample_image()

    def _build_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Dark.Horizontal.TScale", background="#0f172a", troughcolor="#1e293b")

    def _build_ui(self):
        top_bar = tk.Frame(self.root, bg="#151e32", padx=14, pady=10, highlightthickness=1, highlightbackground="#1e293b")
        top_bar.pack(fill=tk.X, padx=12, pady=(12, 8))

        q_frame = tk.Frame(top_bar, bg="#151e32")
        q_frame.pack(side=tk.LEFT, padx=(0, 20))
        q_header = tk.Frame(q_frame, bg="#151e32")
        q_header.pack(fill=tk.X)
        tk.Label(q_header, text="Качество сжатия:", bg="#151e32", fg="#f8fafc", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.quality_lbl = tk.Label(q_header, text="35%", bg="#151e32", fg="#38bdf8", font=("Consolas", 10, "bold"))
        self.quality_lbl.pack(side=tk.RIGHT)

        q_scale = ttk.Scale(
            q_frame,
            from_=1,
            to=100,
            orient=tk.HORIZONTAL,
            length=210,
            variable=self.quality_var,
            command=self._on_quality_change,
            style="Dark.Horizontal.TScale",
        )
        q_scale.pack(pady=(4, 0))

        mode_frame = tk.Frame(top_bar, bg="#151e32")
        mode_frame.pack(side=tk.LEFT, padx=(0, 20))
        tk.Label(mode_frame, text="Преобразование:", bg="#151e32", fg="#f8fafc", font=("Segoe UI", 9, "bold")).pack(anchor=tk.W)

        rb_row = tk.Frame(mode_frame, bg="#090d16", padx=6, pady=4)
        rb_row.pack(pady=(4, 0))
        tk.Radiobutton(
            rb_row,
            text="Блочный 8×8 (FFT)",
            variable=self.mode_var,
            value="block",
            command=self._on_param_change,
            bg="#090d16",
            fg="#e2e8f0",
            selectcolor="#1e293b",
            activebackground="#090d16",
            activeforeground="#38bdf8",
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Radiobutton(
            rb_row,
            text="Блочный 8×8 (DCT)",
            variable=self.mode_var,
            value="dct",
            command=self._on_param_change,
            bg="#090d16",
            fg="#e2e8f0",
            selectcolor="#1e293b",
            activebackground="#090d16",
            activeforeground="#38bdf8",
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT)

        chk_frame = tk.Frame(top_bar, bg="#151e32")
        chk_frame.pack(side=tk.LEFT, padx=(0, 12))
        tk.Checkbutton(
            chk_frame,
            text="YCbCr (сжатие цветности)",
            variable=self.chroma_var,
            command=self._on_param_change,
            bg="#151e32",
            fg="#e2e8f0",
            selectcolor="#090d16",
            activebackground="#151e32",
            activeforeground="#38bdf8",
            font=("Segoe UI", 9),
        ).pack(pady=(14, 0))

        self.status_lbl = tk.Label(top_bar, text="Готово", bg="#151e32", fg="#34d399", font=("Consolas", 9))
        self.status_lbl.pack(side=tk.RIGHT)

        windows_grid = tk.Frame(self.root, bg="#090d16")
        windows_grid.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        windows_grid.columnconfigure(0, weight=1, uniform="win")
        windows_grid.columnconfigure(1, weight=1, uniform="win")
        windows_grid.columnconfigure(2, weight=1, uniform="win")
        windows_grid.rowconfigure(0, weight=1)

        # --- ОКНО 1: ОРИГИНАЛ (BMP) ---
        win1 = tk.Frame(windows_grid, bg="#0f172a", highlightthickness=1, highlightbackground="#1e293b")
        win1.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        h1 = tk.Frame(win1, bg="#151e32", padx=10, pady=8)
        h1.pack(fill=tk.X)
        tk.Label(h1, text="1. Оригинал (BMP)", bg="#151e32", fg="#ffffff", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)

        tk.Button(
            h1,
            text="Тест BMP",
            command=self.load_sample_image,
            bg="#1e293b",
            fg="#cbd5e1",
            activebackground="#334155",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(4, 0))

        self.save_orig_bmp_btn = tk.Button(
            h1,
            text=".BMP",
            command=self.save_source_as_bmp,
            bg="#1e293b",
            fg="#34d399",
            activebackground="#334155",
            activeforeground="#6ee7b7",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Consolas", 8, "bold"),
            cursor="hand2",
        )
        self.save_orig_bmp_btn.pack(side=tk.RIGHT, padx=(4, 0))
        self.save_orig_bmp_btn.pack_forget()

        tk.Button(
            h1,
            text="Загрузить BMP / JPEG",
            command=self.open_image_file,
            bg="#059669",
            fg="#ffffff",
            activebackground="#10b981",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        self.canvas_orig = tk.Canvas(win1, bg="#0b1120", highlightthickness=0)
        self.canvas_orig.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        f1 = tk.Frame(win1, bg="#090d16", padx=10, pady=8)
        f1.pack(fill=tk.X)
        self.orig_res_lbl = tk.Label(f1, text="Разрешение: —", bg="#090d16", fg="#e2e8f0", font=("Consolas", 8))
        self.orig_res_lbl.pack(side=tk.LEFT)
        self.orig_fmt_lbl = tk.Label(f1, text="—", bg="#090d16", fg="#94a3b8", font=("Consolas", 8))
        self.orig_fmt_lbl.pack(side=tk.LEFT, padx=(10, 0))
        self.orig_size_lbl = tk.Label(f1, text="—", bg="#090d16", fg="#34d399", font=("Consolas", 8, "bold"))
        self.orig_size_lbl.pack(side=tk.RIGHT)

        # --- ОКНО 2: СЖАТЫЙ СПЕКТР (2D FFT / DCT) ---
        win2 = tk.Frame(windows_grid, bg="#0f172a", highlightthickness=1, highlightbackground="#1e293b")
        win2.grid(row=0, column=1, sticky="nsew", padx=6)

        h2 = tk.Frame(win2, bg="#151e32", padx=10, pady=8)
        h2.pack(fill=tk.X)
        self.spec_title_lbl = tk.Label(h2, text="2. Сжатый спектр (2D FFT)", bg="#151e32", fg="#ffffff", font=("Segoe UI", 10, "bold"))
        self.spec_title_lbl.pack(side=tk.LEFT)

        ch_box = tk.Frame(h2, bg="#090d16", padx=3, pady=2)
        ch_box.pack(side=tk.RIGHT)
        for ch in ("Cr", "Cb", "Y"):
            tk.Radiobutton(
                ch_box,
                text=ch,
                variable=self.spectrum_ch_var,
                value=ch,
                command=self._render_spectrum_canvas,
                indicatoron=False,
                bg="#090d16",
                fg="#94a3b8",
                selectcolor="#7e22ce",
                activebackground="#1e293b",
                activeforeground="#ffffff",
                relief=tk.FLAT,
                padx=7,
                pady=1,
                font=("Consolas", 8, "bold"),
                cursor="hand2",
            ).pack(side=tk.RIGHT, padx=1)

        self.canvas_spec = tk.Canvas(win2, bg="#0b1120", highlightthickness=0)
        self.canvas_spec.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        f2 = tk.Frame(win2, bg="#090d16", padx=10, pady=8)
        f2.pack(fill=tk.X)
        self.spec_kept_lbl = tk.Label(f2, text="Частот: —", bg="#090d16", fg="#c084fc", font=("Consolas", 8))
        self.spec_kept_lbl.pack(side=tk.LEFT)
        self.spec_ratio_lbl = tk.Label(f2, text="Сжатие: —", bg="#090d16", fg="#34d399", font=("Consolas", 8, "bold"))
        self.spec_ratio_lbl.pack(side=tk.RIGHT)
        self.spec_bytes_lbl = tk.Label(f2, text="—", bg="#090d16", fg="#38bdf8", font=("Consolas", 8))
        self.spec_bytes_lbl.pack(side=tk.RIGHT, padx=(0, 10))

        # --- ОКНО 3: ВОССТАНОВЛЕННОЕ ИЗОБРАЖЕНИЕ ---
        win3 = tk.Frame(windows_grid, bg="#0f172a", highlightthickness=1, highlightbackground="#1e293b")
        win3.grid(row=0, column=2, sticky="nsew", padx=(6, 0))

        h3 = tk.Frame(win3, bg="#151e32", padx=10, pady=8)
        h3.pack(fill=tk.X)
        self.recon_title_lbl = tk.Label(h3, text="3. Восстановленное (2D IFFT)", bg="#151e32", fg="#ffffff", font=("Segoe UI", 10, "bold"))
        self.recon_title_lbl.pack(side=tk.LEFT)

        tk.Button(
            h3,
            text="Сохранить BMP",
            command=self.save_reconstructed_bmp,
            bg="#0284c7",
            fg="#ffffff",
            activebackground="#0ea5e9",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=9,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(4, 0))

        self.diff_btn = tk.Button(
            h3,
            text="Карта потерь",
            command=self.toggle_diff_mode,
            bg="#1e293b",
            fg="#cbd5e1",
            activebackground="#334155",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        self.diff_btn.pack(side=tk.RIGHT)

        self.canvas_recon = tk.Canvas(win3, bg="#0b1120", highlightthickness=0)
        self.canvas_recon.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        f3 = tk.Frame(win3, bg="#090d16", padx=10, pady=8)
        f3.pack(fill=tk.X)
        self.psnr_lbl = tk.Label(f3, text="PSNR: —", bg="#090d16", fg="#38bdf8", font=("Consolas", 8, "bold"))
        self.psnr_lbl.pack(side=tk.LEFT)
        self.mse_lbl = tk.Label(f3, text="MSE: —", bg="#090d16", fg="#cbd5e1", font=("Consolas", 8))
        self.mse_lbl.pack(side=tk.LEFT, padx=(10, 0))
        self.time_lbl = tk.Label(f3, text="—", bg="#090d16", fg="#fbbf24", font=("Consolas", 8))
        self.time_lbl.pack(side=tk.RIGHT)

        self.canvas_orig.bind("<Configure>", lambda _e: self._render_canvas(self.canvas_orig, self.source_data["rgb_bytes"] if self.source_data else None, "_photo_orig"))
        self.canvas_spec.bind("<Configure>", lambda _e: self._render_spectrum_canvas())
        self.canvas_recon.bind("<Configure>", lambda _e: self._render_reconstructed_canvas())

    def _on_quality_change(self, val):
        q = int(float(val))
        self.quality_lbl.config(text=f"{q}%")
        self.start_compression_job()

    def _on_param_change(self):
        is_dct = self.mode_var.get() == "dct"
        self.spec_title_lbl.config(text="2. Сжатый спектр (2D DCT)" if is_dct else "2. Сжатый спектр (2D FFT)")
        self.recon_title_lbl.config(text="3. Восстановленное (2D IDCT)" if is_dct else "3. Восстановленное (2D IFFT)")
        self.start_compression_job()

    def toggle_diff_mode(self):
        self.show_diff = not self.show_diff
        if self.show_diff:
            self.diff_btn.config(bg="#e11d48", fg="#ffffff", text="Карта потерь ×5")
        else:
            self.diff_btn.config(bg="#1e293b", fg="#cbd5e1", text="Карта потерь")
        self._render_reconstructed_canvas()

    def open_image_file(self):
        filepath = filedialog.askopenfilename(
            title="Выберите BMP или JPEG файл",
            filetypes=[
                ("BMP и JPEG изображения", "*.bmp *.jpg *.jpeg"),
                ("BMP файлы", "*.bmp"),
                ("JPEG файлы", "*.jpg *.jpeg"),
                ("Все файлы", "*.*"),
            ],
        )
        if not filepath:
            return
        try:
            self.status_lbl.config(text="Загрузка и конвертация в BMP...", fg="#fbbf24")
            self.root.update_idletasks()
            loaded = BmpCodec.load_image_file(filepath)
            self.set_source_data(loaded)
        except Exception as exc:
            messagebox.showerror("Ошибка загрузки", f"Не удалось открыть файл:\n{exc}")
            self.status_lbl.config(text="Ошибка", fg="#f87171")

    def load_sample_image(self):
        self.sample_counter += 1
        sample = BmpCodec.create_sample_image(self.sample_counter)
        self.set_source_data(sample)

    def set_source_data(self, data):
        self.source_data = data
        w, h = data["width"], data["height"]

        self.orig_res_lbl.config(text=f"Разрешение: {w}×{h} px")
        self.orig_fmt_lbl.config(text=data["format_label"])
        self.orig_size_lbl.config(text=format_bytes(len(data["bmp_bytes"])))

        if data["converted_from_jpeg"]:
            self.save_orig_bmp_btn.pack(side=tk.RIGHT, padx=(4, 0))
        else:
            self.save_orig_bmp_btn.pack_forget()

        self._render_canvas(self.canvas_orig, data["rgb_bytes"], "_photo_orig")
        self.start_compression_job()

    def save_source_as_bmp(self):
        if not self.source_data:
            return
        w, h = self.source_data["width"], self.source_data["height"]
        out_path = filedialog.asksaveasfilename(
            title="Сохранить исходный кадр как 24-bit BMP",
            initialfile=f"source_{w}x{h}_24bit.bmp",
            defaultextension=".bmp",
            filetypes=[("BMP файл (24-bit)", "*.bmp")],
        )
        if out_path:
            try:
                with open(out_path, "wb") as f:
                    f.write(self.source_data["bmp_bytes"])
                self.status_lbl.config(text=f"Сохранён BMP: {os.path.basename(out_path)}", fg="#34d399")
            except Exception as exc:
                messagebox.showerror("Ошибка сохранения", f"Не удалось записать BMP:\n{exc}")

    def save_reconstructed_bmp(self):
        if not self.source_data:
            return
        rgb = self.diff_rgb if self.show_diff else self.recon_rgb
        if not rgb:
            return
        w, h = self.source_data["width"], self.source_data["height"]
        q = self.quality_var.get()
        mode = self.mode_var.get()
        suffix = "diff_x5" if self.show_diff else f"q{q}_{mode}"

        out_path = filedialog.asksaveasfilename(
            title="Сохранить восстановленное изображение как 24-bit BMP",
            initialfile=f"fourier_{w}x{h}_{suffix}.bmp",
            defaultextension=".bmp",
            filetypes=[("BMP файл (24-bit)", "*.bmp")],
        )
        if out_path:
            try:
                bmp_bytes = BmpCodec.encode_bmp24(w, h, rgb)
                with open(out_path, "wb") as f:
                    f.write(bmp_bytes)
                self.status_lbl.config(text=f"Сохранён результат: {os.path.basename(out_path)}", fg="#38bdf8")
            except Exception as exc:
                messagebox.showerror("Ошибка сохранения", f"Не удалось записать результат:\n{exc}")

    def _render_canvas(self, canvas, rgb_bytes, photo_attr):
        if not self.source_data or not rgb_bytes:
            canvas.delete("all")
            return

        src_w, src_h = self.source_data["width"], self.source_data["height"]
        cw = max(50, canvas.winfo_width() - 12)
        ch = max(50, canvas.winfo_height() - 12)

        scale = min(cw / src_w, ch / src_h, 1.0)
        disp_w = max(1, int(src_w * scale))
        disp_h = max(1, int(src_h * scale))

        if HAS_PIL:
            img = Image.frombytes("RGB", (src_w, src_h), rgb_bytes)
            if (disp_w, disp_h) != (src_w, src_h):
                img = img.resize((disp_w, disp_h), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(img)
        else:
            ppm = rgb_to_ppm_bytes(src_w, src_h, rgb_bytes)
            photo = tk.PhotoImage(data=ppm, format="PPM")
            if scale < 1.0:
                factor = max(1, int(round(1.0 / scale)))
                photo = photo.subsample(factor, factor)

        setattr(self, photo_attr, photo)
        canvas.delete("all")
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2, image=photo, anchor=tk.CENTER)

    def _render_spectrum_canvas(self):
        ch = self.spectrum_ch_var.get()
        self._render_canvas(self.canvas_spec, self.spectrum_rgb.get(ch), "_photo_spec")

    def _render_reconstructed_canvas(self):
        rgb = self.diff_rgb if self.show_diff else self.recon_rgb
        self._render_canvas(self.canvas_recon, rgb, "_photo_recon")

    def _process_channel_fft_8x8(self, src_ch, width, height, keep_ratio, quant_step):
        """Обработка одного канала через блочный 8x8 2D FFT с edge-padding и обрезкой по границам."""
        dst_ch = [0.0] * (width * height)
        spec_rgb = bytearray(width * height * 3)

        blocks_x = (width + 7) // 8
        blocks_y = (height + 7) // 8
        max_dist = math.sqrt(32.0)
        cutoff_dist = 10.0 if keep_ratio >= 0.999 else max(0.5, keep_ratio * max_dist)

        total_coeffs = 0
        kept_coeffs = 0

        for by in range(blocks_y):
            base_y = by * 8
            for bx in range(blocks_x):
                base_x = bx * 8
                re = [0.0] * 64
                im = [0.0] * 64

                for y in range(8):
                    sy = min(height - 1, base_y + y)
                    row_off = sy * width
                    r_off = y * 8
                    for x in range(8):
                        sx = min(width - 1, base_x + x)
                        re[r_off + x] = src_ch[row_off + sx]

                self.engine.fft2d_8x8(re, im, inverse=False)

                for u in range(8):
                    su = (u + 4) & 7
                    du = su - 4
                    py = base_y + su
                    for v in range(8):
                        sv = (v + 4) & 7
                        dv = sv - 4
                        idx = u * 8 + v
                        dist = math.sqrt(du * du + dv * dv)

                        total_coeffs += 1
                        r_val = re[idx]
                        i_val = im[idx]

                        if u == 0 and v == 0:
                            kept_coeffs += 1
                        elif dist > cutoff_dist:
                            r_val = 0.0
                            i_val = 0.0
                        elif quant_step > 0.0:
                            freq_weight = 1.0 + (dist / max_dist) * 2.5
                            step = quant_step * freq_weight
                            r_val = round(r_val / step) * step
                            i_val = round(i_val / step) * step
                            if r_val != 0.0 or i_val != 0.0:
                                kept_coeffs += 1
                        else:
                            if r_val != 0.0 or i_val != 0.0:
                                kept_coeffs += 1

                        re[idx] = r_val
                        im[idx] = i_val

                        px = base_x + sv
                        if px < width and py < height:
                            mag = math.hypot(r_val, i_val)
                            sr, sg, sb = colorize_spectrum_magnitude(mag, 3500.0)
                            p_idx = (py * width + px) * 3
                            spec_rgb[p_idx] = sr
                            spec_rgb[p_idx + 1] = sg
                            spec_rgb[p_idx + 2] = sb

                self.engine.fft2d_8x8(re, im, inverse=True)

                for y in range(8):
                    sy = base_y + y
                    if sy >= height:
                        break
                    row_off = sy * width
                    r_off = y * 8
                    for x in range(8):
                        sx = base_x + x
                        if sx >= width:
                            break
                        dst_ch[row_off + sx] = re[r_off + x]

        return dst_ch, bytes(spec_rgb), total_coeffs, kept_coeffs

    def _process_channel_dct_8x8(self, src_ch, width, height, keep_ratio, quant_step):
        """Обработка одного канала через блочный 8x8 2D DCT с edge-padding и обрезкой по границам."""
        dst_ch = [0.0] * (width * height)
        spec_rgb = bytearray(width * height * 3)

        blocks_x = (width + 7) // 8
        blocks_y = (height + 7) // 8
        max_dist = math.sqrt(98.0)
        cutoff_dist = 15.0 if keep_ratio >= 0.999 else max(0.8, keep_ratio * max_dist)

        total_coeffs = 0
        kept_coeffs = 0

        for by in range(blocks_y):
            base_y = by * 8
            for bx in range(blocks_x):
                base_x = bx * 8
                block = [0.0] * 64

                for y in range(8):
                    sy = min(height - 1, base_y + y)
                    row_off = sy * width
                    b_off = y * 8
                    for x in range(8):
                        sx = min(width - 1, base_x + x)
                        block[b_off + x] = src_ch[row_off + sx]

                self.engine.dct2d_8x8(block)

                for u in range(8):
                    py = base_y + u
                    for v in range(8):
                        idx = u * 8 + v
                        dist = math.sqrt(u * u + v * v)

                        total_coeffs += 1
                        val = block[idx]

                        if u == 0 and v == 0:
                            kept_coeffs += 1
                        elif dist > cutoff_dist:
                            val = 0.0
                        elif quant_step > 0.0:
                            freq_weight = 1.0 + (dist / max_dist) * 2.5
                            step = (quant_step / 8.0) * freq_weight
                            val = round(val / step) * step
                            if val != 0.0:
                                kept_coeffs += 1
                        else:
                            if val != 0.0:
                                kept_coeffs += 1

                        block[idx] = val

                        px = base_x + v
                        if px < width and py < height:
                            sr, sg, sb = colorize_spectrum_magnitude(abs(val), 850.0)
                            p_idx = (py * width + px) * 3
                            spec_rgb[p_idx] = sr
                            spec_rgb[p_idx + 1] = sg
                            spec_rgb[p_idx + 2] = sb

                self.engine.idct2d_8x8(block)

                for y in range(8):
                    sy = base_y + y
                    if sy >= height:
                        break
                    row_off = sy * width
                    b_off = y * 8
                    for x in range(8):
                        sx = base_x + x
                        if sx >= width:
                            break
                        dst_ch[row_off + sx] = block[b_off + x]

        return dst_ch, bytes(spec_rgb), total_coeffs, kept_coeffs

    def start_compression_job(self):
        if not self.source_data:
            return

        self.job_counter += 1
        job_id = self.job_counter
        quality = self.quality_var.get()
        mode = self.mode_var.get()
        chroma_sub = self.chroma_var.get()

        src_w = self.source_data["width"]
        src_h = self.source_data["height"]
        src_rgb = self.source_data["rgb_bytes"]
        orig_bmp_size = len(self.source_data["bmp_bytes"])

        self.status_lbl.config(text="Вычисление спектра...", fg="#fbbf24")

        def worker():
            try:
                t0 = time.perf_counter()
                n_pix = src_w * src_h

                ch_y = [0.0] * n_pix
                ch_cb = [0.0] * n_pix
                ch_cr = [0.0] * n_pix

                for i in range(n_pix):
                    idx = i * 3
                    r = src_rgb[idx]
                    g = src_rgb[idx + 1]
                    b = src_rgb[idx + 2]
                    ch_y[i] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
                    ch_cb[i] = -0.168736 * r - 0.331264 * g + 0.5 * b
                    ch_cr[i] = 0.5 * r - 0.418688 * g - 0.081312 * b

                q_norm = quality / 100.0
                luma_keep = q_norm ** 1.35
                chroma_keep = ((q_norm ** 1.85) * 0.65) if chroma_sub else luma_keep

                luma_step = 0.0 if quality == 100 else ((1.0 - q_norm) ** 2.2) * 180.0
                chroma_step = (
                    0.0
                    if quality == 100
                    else ((1.0 - q_norm) ** 2.0) * (320.0 if chroma_sub else 180.0)
                )

                proc_fn = self._process_channel_fft_8x8 if mode == "block" else self._process_channel_dct_8x8

                out_y, spec_y, tot_y, kept_y = proc_fn(ch_y, src_w, src_h, luma_keep, luma_step)
                if job_id != self.job_counter:
                    return

                out_cb, spec_cb, tot_cb, kept_cb = proc_fn(ch_cb, src_w, src_h, chroma_keep, chroma_step)
                if job_id != self.job_counter:
                    return

                out_cr, spec_cr, tot_cr, kept_cr = proc_fn(ch_cr, src_w, src_h, chroma_keep, chroma_step)
                if job_id != self.job_counter:
                    return

                recon_rgb = bytearray(n_pix * 3)
                diff_rgb = bytearray(n_pix * 3)
                sq_err = 0.0

                for i in range(n_pix):
                    yv = out_y[i] + 128.0
                    cbv = out_cb[i]
                    crv = out_cr[i]

                    r = min(255, max(0, int(round(yv + 1.402 * crv))))
                    g = min(255, max(0, int(round(yv - 0.344136 * cbv - 0.714136 * crv))))
                    b = min(255, max(0, int(round(yv + 1.772 * cbv))))

                    idx = i * 3
                    recon_rgb[idx] = r
                    recon_rgb[idx + 1] = g
                    recon_rgb[idx + 2] = b

                    dr = r - src_rgb[idx]
                    dg = g - src_rgb[idx + 1]
                    db = b - src_rgb[idx + 2]
                    sq_err += dr * dr + dg * dg + db * db

                    diff_rgb[idx] = min(255, abs(dr) * 5)
                    diff_rgb[idx + 1] = min(255, abs(dg) * 5)
                    diff_rgb[idx + 2] = min(255, abs(db) * 5)

                mse = sq_err / (n_pix * 3)
                psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)

                total_coeffs = tot_y + tot_cb + tot_cr
                kept_coeffs = kept_y + kept_cb + kept_cr
                kept_pct = (kept_coeffs / total_coeffs) * 100.0 if total_coeffs else 0.0

                bytes_per_coeff = 1.55 if mode == "block" else 0.85
                est_bytes = max(64, int(round(kept_coeffs * bytes_per_coeff + 64)))
                ratio = orig_bmp_size / est_bytes if est_bytes > 0 else 1.0
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                result_payload = {
                    "recon_rgb": bytes(recon_rgb),
                    "diff_rgb": bytes(diff_rgb),
                    "spec_y": spec_y,
                    "spec_cb": spec_cb,
                    "spec_cr": spec_cr,
                    "kept_pct": kept_pct,
                    "kept_coeffs": kept_coeffs,
                    "est_bytes": est_bytes,
                    "ratio": ratio,
                    "mse": mse,
                    "psnr": psnr,
                    "elapsed_ms": elapsed_ms,
                }

                self.root.after(0, lambda: self._apply_job_result(job_id, result_payload))
            except Exception as exc:
                self.root.after(0, lambda err=exc: self._handle_worker_error(job_id, err))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_worker_error(self, job_id, exc):
        if job_id != self.job_counter:
            return
        self.status_lbl.config(text="Ошибка вычислений", fg="#f87171")
        messagebox.showerror("Ошибка обработки", f"Сбой при вычислении спектра:\n{exc}")

    def _apply_job_result(self, job_id, res):
        if job_id != self.job_counter:
            return

        self.recon_rgb = res["recon_rgb"]
        self.diff_rgb = res["diff_rgb"]
        self.spectrum_rgb["Y"] = res["spec_y"]
        self.spectrum_rgb["Cb"] = res["spec_cb"]
        self.spectrum_rgb["Cr"] = res["spec_cr"]

        self._render_spectrum_canvas()
        self._render_reconstructed_canvas()

        self.spec_kept_lbl.config(text=f"Частот: {res['kept_pct']:.1f}% ({res['kept_coeffs']:,})".replace(",", " "))
        self.spec_bytes_lbl.config(text=f"~{format_bytes(res['est_bytes'])}")
        if res["ratio"] >= 1.0:
            saved_pct = max(0.0, (1.0 - 1.0 / res["ratio"]) * 100.0)
            self.spec_ratio_lbl.config(text=f"Сжатие: {res['ratio']:.1f}× ({saved_pct:.0f}%)")
        else:
            self.spec_ratio_lbl.config(text="Сжатие: 1.0×")

        self.mse_lbl.config(text=f"MSE: {res['mse']:.2f}")
        if math.isinf(res["psnr"]):
            self.psnr_lbl.config(text="PSNR: ∞ дБ")
        else:
            self.psnr_lbl.config(text=f"PSNR: {res['psnr']:.2f} дБ")

        self.time_lbl.config(text=f"{res['elapsed_ms']:.1f} мс")
        self.status_lbl.config(text="Готово", fg="#34d399")


def main():
    try:
        root = tk.Tk()
        FourierWindowsApp(root)
        root.mainloop()
    except Exception as exc:
        try:
            messagebox.showerror("Критическая ошибка", f"Не удалось запустить приложение:\n{exc}")
        except Exception:
            pass


if __name__ == "__main__":
    main()