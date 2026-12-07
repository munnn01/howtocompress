# Building Patched `myh264` (Macroblock-Level QP H.264 Encoder)

This directory contains `myh264.patch`, the exact patch applied to upstream `Alex-q-z/myh264` to build `/myh264/bin/ffmpeg` for our How2Compress reproduction on Ubuntu 24.04 (NVIDIA A100 without NVENC).

## Upstream Source

- **Repository**: `https://github.com/Alex-q-z/myh264.git` (contains vendored `x264/` and `ffmpeg/` source trees; no git submodules)
- **Pinned commit**: `920b9c0cadde9b7a7a1b27631000eb75e65204ee` (`2022-08-29`, *"Updated version after running make clean"*)
- **Bundled component versions**: `x264` (`X264_BUILD` 163 / `libx264.so.163`) and `FFmpeg` `4.4.git` (`libavcodec.so.59`, `libavformat.so.59`, `libswscale.so.6`)

## What `myh264.patch` Changes

4 files changed (+73 / -123 lines):

1. **`x264/encoder/encoder.c`**
   - Moves `operation_mode_file` and `qp_matrix_file` open/close from `x264_encoder_encode()` into `slice_write()` (including early-return cleanup), eliminating file-descriptor leaks and cross-thread pointer corruption.
   - Reads `MYH264_OP_FILE` (fallback `/myh264/operation_mode_file`, default mode `20`) and `MYH264_QP_FILE` (fallback `/myh264/qp_matrix_file`) from the environment so multiple encoder workers can run in parallel without file locks.
   - Adds per-frame seeking in mode `20` (`h->fenc->i_frame * h->mb.i_mb_height` lines, rewinding if a single-frame QP matrix is supplied) and clamps parsed QPs to `[0, 51]`.
   - Removes 14 unclosed per-frame debug dump files (`empirical_*`, `y_values_p_*`, `mb_size_matrix_file`, etc.) and the unconditional `compute_rgb_error()` call inside `slice_write()`.
2. **`ffmpeg/libavcodec/x86/mathops.h`**
   - Applies the binutils 2.41+ x86 inline-assembly constraint fix (`"ic"` -> `"Ic"` in `NEG_SSR32` and `NEG_USR32`, matching upstream FFmpeg commit `effadce6c7`).
3. **`ffmpeg/libswscale/swscale.c`**
   - Disables the hardcoded `/Users/qizhengzhang/Desktop/x264/yuv_rgb_data/*_values_decoder` pixel-dump block via `#if 0 /* myh264_sws_disabled */`, preventing null-pointer segfaults when converting JPEG/RGB inputs via `sws_scale()`.
4. **`ffmpeg/libavcodec/h264_slice.c`**
   - Redirects 6 hardcoded `/Users/qizhengzhang/Desktop/x264/...` debug `fopen()` paths to `/dev/null`.

## System Prerequisites (Ubuntu 22.04 / 24.04)

```bash
sudo apt-get update -qq
sudo apt-get install -y -qq nasm yasm pkg-config libtool build-essential
```

## Build and Install to `/myh264`

Run from the root of this repository (adjust `PATCH_FILE` if running elsewhere):

```bash
PATCH_FILE="$(pwd)/third_party/myh264/myh264.patch"
BUILD_ROOT="/tmp/myh264_src"

# 1. Fetch upstream myh264 at the pinned commit and apply the patch
git clone https://github.com/Alex-q-z/myh264.git "${BUILD_ROOT}"
git -C "${BUILD_ROOT}" checkout 920b9c0cadde9b7a7a1b27631000eb75e65204ee
git -C "${BUILD_ROOT}" apply --check "${PATCH_FILE}"
git -C "${BUILD_ROOT}" apply "${PATCH_FILE}"

# 2. Prepare install prefix and operation mode file (mode 20 = multi-frame QP matrix)
sudo mkdir -p /myh264
sudo chown -R "$(id -u):$(id -g)" /myh264
printf '20,\n' > /myh264/operation_mode_file

# 3. Build and install patched x264
cd "${BUILD_ROOT}/x264"
./configure --prefix=/myh264 --enable-shared --enable-static
make -j"$(nproc)"
make install

# 4. Build and install patched FFmpeg linked against /myh264/lib with rpath baked in
cd "${BUILD_ROOT}/ffmpeg"
export PKG_CONFIG_PATH="/myh264/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
./configure \
  --prefix=/myh264 \
  --enable-libx264 \
  --enable-gpl \
  --enable-shared \
  --disable-doc \
  --disable-ffplay \
  --disable-debug \
  --extra-cflags="-I/myh264/include -Wno-incompatible-pointer-types" \
  --extra-ldflags="-L/myh264/lib -Wl,-rpath,/myh264/lib"
make -j"$(nproc)"
make install
```

> **Note (`nasm` fallback)**: If building on a platform where x86 assembly fails, re-run `x264` `./configure` with `--disable-asm` after `make distclean`. On x86_64 Linux with `nasm` installed, full AVX2 assembly builds cleanly and is strongly recommended for encoding throughput.

## Runtime Usage and Important Notes

- **Operation mode**: `/myh264/operation_mode_file` must contain `20,` (trailing comma required by `fscanf("%d,")`). Override its location with `MYH264_OP_FILE=/path/to/operation_mode_file`.
- **QP matrix input**: Pass `MYH264_QP_FILE=/path/to/qp_matrix.txt` in the subprocess environment (otherwise defaults to `/myh264/qp_matrix_file`). Each frame occupies `ceil(height / 16)` lines of `ceil(width / 16)` space-separated integer QPs in `[0, 51]` (e.g., `68` rows x `120` columns per `1920x1080` frame), concatenated in display frame order for multi-frame chunks.
- **Custom prefix**: If installed somewhere other than `/myh264`, set `MYH264_DIR=/custom/prefix` (or `MYH264_FFMPEG=/custom/prefix/bin/ffmpeg`) before running the How2Compress Python scripts.
- **Placeholder `-qp` flag**: Always pass `-qp 30` (never `-qp 10`) on the `ffmpeg` command line when encoding in mode `20`. `libx264` enables or disables its in-loop deblocking filter from the CLI `-qp` value (`qp <= 15` disables deblocking and inflates bitrate by ~25-30% even when per-macroblock QPs are 30-45).

## Verification

Verify the installed binary resolves all shared libraries from `/myh264/lib` without requiring `LD_LIBRARY_PATH`:

```bash
env -i PATH=/usr/bin:/bin /myh264/bin/ffmpeg -version
ldd /myh264/bin/ffmpeg | grep -E 'myh264|x264|avcodec'
ldd /myh264/lib/libavcodec.so | grep -E 'myh264|x264'
```

Expected: `libavcodec.so.59`, `libswscale.so.6`, and `libx264.so.163` all resolve under `/myh264/lib/`.

Quick functional check (verifies per-macroblock QP control changes bitrate and leaves no stray debug files in the working directory):

```bash
python3 - <<'PY'
import os, subprocess, tempfile, numpy as np

W, H = 1920, 1080
mb_w, mb_h = (W + 15) // 16, (H + 15) // 16
with tempfile.TemporaryDirectory() as td:
    rng = np.random.default_rng(42)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    y = ((np.sin(xx / 15.0) * 60 + np.cos(yy / 11.0) * 60 + 128) + rng.normal(0, 18, (H, W))).clip(0, 255).astype(np.uint8)
    u = rng.integers(90, 165, (H // 2, W // 2), dtype=np.uint8)
    v = rng.integers(90, 165, (H // 2, W // 2), dtype=np.uint8)
    yuv = os.path.join(td, "frame.yuv")
    with open(yuv, "wb") as f:
        f.write(y.tobytes() + u.tobytes() + v.tobytes())

    sizes = {}
    for qp in (30, 45):
        qf = os.path.join(td, f"qp{qp}.txt")
        with open(qf, "w") as f:
            row = " ".join([str(qp)] * mb_w) + "\n"
            f.write(row * mb_h)
        out = os.path.join(td, f"out{qp}.mp4")
        env = dict(os.environ, MYH264_QP_FILE=qf)
        subprocess.run(
            ["/myh264/bin/ffmpeg", "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "25",
             "-i", yuv, "-c:v", "libx264", "-qp", "30", "-pix_fmt", "yuv420p", out],
            env=env, check=True,
        )
        sizes[qp] = os.path.getsize(out)
    print(f"QP30={sizes[30]} B, QP45={sizes[45]} B")
    assert sizes[30] > sizes[45] * 2
PY
```
