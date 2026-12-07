#include "SourceReader.h"

#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// CPU side of the training targets, see FrameScaler.swift: a decoded 4:2:0 picture to linear light RGB, then a separable
// scale with precomputed taps. The transfer curves are tables over 0...1.

#define CURVE_SIZE 65536
#define TO_LINEAR_SIZE 16384

// Table lookups: `to` takes the nearest entry of a 16384-entry table, `from` interpolates in a 65536-entry one.
static inline float interpolated(const float *table, float v) {
    float x = fminf(fmaxf(v, 0.0f), 1.0f) * (CURVE_SIZE - 1);
    int i = (int)x;
    if (i > CURVE_SIZE - 2) i = CURVE_SIZE - 2;
    return table[i] + (x - (float)i) * (table[i + 1] - table[i]);
}

static inline int clampi(int v, int low, int high) { return v < low ? low : (v > high ? high : v); }

// Four consecutive codes of a row as floats: 8 bit, or 10 bit stored at the top of 16.
static inline float32x4_t codes(const void *row, int i, const int deep) {
    if (deep) return vcvtq_f32_u32(vmovl_u16(vshr_n_u16(vld1_u16((const uint16_t *)row + i), 6)));
    uint32_t four;
    memcpy(&four, (const uint8_t *)row + i, 4);
    return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(four)))));
}

// Chroma row `r` brought to the luma columns x0 ..< x0 + w (bilinear at the sited positions): Cb to cb, Cr to cr.
static void chroma_row(const void *chroma, size_t stride, int r, const int deep, const int *at, const float *frac, int w,
                       float *cb, float *cr) {
    const char *row = (const char *)chroma + (size_t)r * stride;
    for (int i = 0; i < w; i++) {
        int a = at[2 * i], b = at[2 * i + 1];
        float f = frac[i];
        if (deep) {
            const uint16_t *p = (const uint16_t *)row;
            cb[i] = (float)(p[a] >> 6) + f * (float)((p[b] >> 6) - (p[a] >> 6));
            cr[i] = (float)(p[a + 1] >> 6) + f * (float)((p[b + 1] >> 6) - (p[a + 1] >> 6));
        } else {
            const uint8_t *p = (const uint8_t *)row;
            cb[i] = (float)p[a] + f * (float)(p[b] - p[a]);
            cr[i] = (float)p[a + 1] + f * (float)(p[b + 1] - p[a + 1]);
        }
    }
}

static inline void convert_rows(const void *luma, size_t lumaStride, const void *chroma, size_t chromaStride,
                                int chromaW, int chromaH, const int deep, const SourceColor *color, const float *toLinear,
                                int x0, int y0, int w, int h, float *planes) {
    const float steps = deep ? 1023.0f : 255.0f, s = deep ? 4.0f : 1.0f;
    const float yOffset = color->fullRange ? 0.0f : 16.0f * s, yScale = color->fullRange ? steps : 219.0f * s;
    const float cOffset = color->fullRange ? (deep ? 512.0f : 128.0f) : 128.0f * s, cScale = color->fullRange ? steps : 224.0f * s;
    const float kr = color->kr, kb = color->kb, kg = 1.0f - kr - kb;
    const size_t plane = (size_t)w * (size_t)h;

    // Per column: the two chroma samples around it and the weight of the second.
    int *at = malloc(sizeof(int) * 2 * (size_t)w);
    float *frac = malloc(sizeof(float) * (size_t)w);
    // Two chroma rows brought to luma columns, the rows around the current luma row; `held` are their row numbers.
    float *rows = malloc(sizeof(float) * 4 * (size_t)w);
    int held[2] = {-1, -1};
    for (int i = 0; i < w; i++) {
        float cx = ((float)(x0 + i) - color->chromaX) * 0.5f;
        int ix = (int)floorf(cx);
        at[2 * i] = 2 * clampi(ix, 0, chromaW - 1);
        at[2 * i + 1] = 2 * clampi(ix + 1, 0, chromaW - 1);
        frac[i] = cx - (float)ix;
    }
    const float32x4_t vYOffset = vdupq_n_f32(yOffset), vYScale = vdupq_n_f32(1.0f / yScale);
    const float32x4_t vCOffset = vdupq_n_f32(cOffset), vCScale = vdupq_n_f32(1.0f / cScale);
    const float32x4_t vKr = vdupq_n_f32(2.0f * (1.0f - kr)), vKb = vdupq_n_f32(2.0f * (1.0f - kb));
    const float32x4_t vGr = vdupq_n_f32(kr / kg), vGb = vdupq_n_f32(kb / kg), vGy = vdupq_n_f32(1.0f / kg);
    const float32x4_t zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f), tableScale = vdupq_n_f32((float)(TO_LINEAR_SIZE - 1));
    for (int j = 0; j < h; j++) {
        float cy = ((float)(y0 + j) - color->chromaY) * 0.5f;
        int iy = (int)floorf(cy);
        float fy = cy - (float)iy;
        int want[2] = {clampi(iy, 0, chromaH - 1), clampi(iy + 1, 0, chromaH - 1)};
        float *slot[2];
        for (int k = 0; k < 2; k++) {
            int use = held[0] == want[k] ? 0 : (held[1] == want[k] ? 1 : -1);
            if (use < 0) {
                // Reuse the slot the other wanted row does not sit in.
                use = (held[0] == want[1 - k]) ? 1 : 0;
                chroma_row(chroma, chromaStride, want[k], deep, at, frac, w, rows + 2 * (size_t)use * w, rows + (2 * (size_t)use + 1) * w);
                held[use] = want[k];
            }
            slot[k] = rows + 2 * (size_t)use * w;
        }
        const float *topCb = slot[0], *topCr = slot[0] + w, *botCb = slot[1], *botCr = slot[1] + w;
        const void *lumaRow = (const char *)luma + (size_t)(y0 + j) * lumaStride;
        const float32x4_t vfy = vdupq_n_f32(fy);
        for (int n = 0; n < w; n += 4) {
            int i = n + 4 <= w ? n : w - 4;  // the last group overlaps the one before
            float32x4_t t = vld1q_f32(topCb + i), cbv = vfmaq_f32(t, vsubq_f32(vld1q_f32(botCb + i), t), vfy);
            t = vld1q_f32(topCr + i);
            float32x4_t crv = vfmaq_f32(t, vsubq_f32(vld1q_f32(botCr + i), t), vfy);
            cbv = vmulq_f32(vsubq_f32(cbv, vCOffset), vCScale);
            crv = vmulq_f32(vsubq_f32(crv, vCOffset), vCScale);
            float32x4_t Y = vmulq_f32(vsubq_f32(codes(lumaRow, x0 + i, deep), vYOffset), vYScale);
            float32x4_t r = vfmaq_f32(Y, vKr, crv), b = vfmaq_f32(Y, vKb, cbv);
            float32x4_t g = vsubq_f32(vmulq_f32(Y, vGy), vfmaq_f32(vmulq_f32(vGb, b), vGr, r));
            float32x4_t rgb[3] = {r, g, b};
            for (int c = 0; c < 3; c++) {
                uint32x4_t index = vcvtq_u32_f32(vfmaq_f32(vdupq_n_f32(0.5f), vminq_f32(vmaxq_f32(rgb[c], zero), one), tableScale));
                float *out = planes + c * plane + (size_t)j * (size_t)w + i;
                out[0] = toLinear[vgetq_lane_u32(index, 0)];
                out[1] = toLinear[vgetq_lane_u32(index, 1)];
                out[2] = toLinear[vgetq_lane_u32(index, 2)];
                out[3] = toLinear[vgetq_lane_u32(index, 3)];
            }
        }
    }
    free(at);
    free(frac);
    free(rows);
}

void scale_convert(const void *luma, size_t lumaStride, const void *chroma, size_t chromaStride, int chromaW, int chromaH,
                   int deep, const SourceColor *color, const float *toLinear, int x0, int y0, int w, int h, float *planes) {
    if (deep) convert_rows(luma, lumaStride, chroma, chromaStride, chromaW, chromaH, 1, color, toLinear, x0, y0, w, h, planes);
    else convert_rows(luma, lumaStride, chroma, chromaStride, chromaW, chromaH, 0, color, toLinear, x0, y0, w, h, planes);
}

void scale_down(const float *in, int inW, int inH, float *out, int outH, int taps, const int *first, const float *weights) {
    for (int c = 0; c < 3; c++) {
        for (int o = 0; o < outH; o++) {
            float *dst = out + ((size_t)c * outH + o) * inW;
            for (int x = 0; x < inW; x++) dst[x] = 0.0f;
            for (int t = 0; t < taps; t++) {
                const float w = weights[(size_t)o * taps + t];
                const float *src = in + ((size_t)c * inH + clampi(first[o] + t, 0, inH - 1)) * inW;
                int x = 0;
                for (; x + 4 <= inW; x += 4) vst1q_f32(dst + x, vfmaq_n_f32(vld1q_f32(dst + x), vld1q_f32(src + x), w));
                for (; x < inW; x++) dst[x] += w * src[x];
            }
        }
    }
}

void scale_across(const float *in, int inW, int rows, float *out, int outW, int taps, const int *first, const float *weights,
                  const float *fromLinear) {
    for (int c = 0; c < 3; c++) {
        for (int row = 0; row < rows; row++) {
            const float *src = in + ((size_t)c * rows + row) * inW;
            float *dst = out + ((size_t)c * rows + row) * outW;
            for (int o = 0; o < outW; o++) {
                const float *w = weights + (size_t)o * taps;
                float sum = 0.0f;
                if (first[o] >= 0 && first[o] + taps <= inW) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int t = 0; t < taps; t += 4) acc = vfmaq_f32(acc, vld1q_f32(w + t), vld1q_f32(src + first[o] + t));
                    sum = vaddvq_f32(acc);
                } else {
                    for (int t = 0; t < taps; t++) sum += w[t] * src[clampi(first[o] + t, 0, inW - 1)];
                }
                dst[o] = interpolated(fromLinear, sum);
            }
        }
    }
}
