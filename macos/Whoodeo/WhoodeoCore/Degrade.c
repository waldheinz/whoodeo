#include "SourceReader.h"
#include "SourceQP.h"

#include <libavcodec/avcodec.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>

#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Training degradation on small windows: scaling, blur (with shape and edge boost), interlacing and noise on planar float RGB, then a real encode and
// decode. Every context belongs to one loader thread.

struct DegradeContext {
    struct SwsContext *scale;
    struct SwsContext *toYUV;
    struct SwsContext *toRGB;
    uint16_t *planes;
    size_t planesCount;
    uint8_t *packed;
    size_t packedBytes;
    uint8_t *qp;
    int qpCapacity;
    char error[256];
};

DegradeContext *degrade_new(void) {
    return calloc(1, sizeof(DegradeContext));
}

void degrade_free(DegradeContext *context) {
    if (context == NULL) return;
    sws_freeContext(context->scale);
    sws_freeContext(context->toYUV);
    sws_freeContext(context->toRGB);
    free(context->planes);
    free(context->packed);
    av_free(context->qp);
    free(context);
}

const char *degrade_error(const DegradeContext *context) {
    return context->error;
}

static int fail(DegradeContext *context, const char *text, int status) {
    if (status < 0) {
        char detail[128];
        av_strerror(status, detail, sizeof detail);
        snprintf(context->error, sizeof context->error, "%s: %s", text, detail);
    } else {
        snprintf(context->error, sizeof context->error, "%s", text);
    }
    return -1;
}

static void *grow(void *buffer, size_t *have, size_t want) {
    if (*have >= want) return buffer;
    void *grown = realloc(buffer, want);
    if (grown != NULL) *have = want;
    return grown;
}

// RGB24 <-> YUV420P around the encoder. Plain SWS_BILINEAR rounds with a downward bias, about -0.35/255 on the
// vectorised path (width a multiple of 16) and about -1.5/255 on the C path (any other width), so the degraded input
// came out darker than its target by an amount that depends on the window width. The full-chroma flags with exact
// rounding give a bias of 0 at every width.
#define YUV_FLAGS (SWS_BILINEAR | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT | SWS_FULL_CHR_H_INP)

// Intermediate 4:2:0 around the encoder and yadif is BT.709, limited range. RGB on
// either side is full range. The same coefficients go on the encoder, the pictures,
// and both swscale contexts, so a later reader does not have to guess from the size.
static void tag_limited_709(AVFrame *frame) {
    frame->colorspace = AVCOL_SPC_BT709;
    frame->color_primaries = AVCOL_PRI_BT709;
    frame->color_trc = AVCOL_TRC_BT709;
    frame->color_range = AVCOL_RANGE_MPEG;
}

static void set_yuv_details(struct SwsContext *sws, int yuv_to_rgb) {
    const int *c = sws_getCoefficients(SWS_CS_ITU709);
    if (yuv_to_rgb) sws_setColorspaceDetails(sws, c, 0, c, 1, 0, 1 << 16, 1 << 16);
    else sws_setColorspaceDetails(sws, c, 1, c, 0, 0, 1 << 16, 1 << 16);
}

static inline uint16_t to16(float v) {
    float s = v * 65535.0f + 0.5f;
    return (uint16_t)(s < 0 ? 0 : s > 65535.0f ? 65535 : s);
}

static inline uint8_t to8(float v) {
    float s = v * 255.0f + 0.5f;
    return (uint8_t)(s < 0 ? 0 : s > 255.0f ? 255 : s);
}

int degrade_scale(DegradeContext *context, const float *src, int width, int height, float *dst, int dstWidth, int dstHeight, int filter) {
    int flags = filter == DEGRADE_BILINEAR ? SWS_BILINEAR : filter == DEGRADE_LANCZOS ? SWS_LANCZOS
        : filter == DEGRADE_AREA ? SWS_AREA : SWS_BICUBIC;
    context->scale = sws_getCachedContext(context->scale, width, height, AV_PIX_FMT_GBRP16, dstWidth, dstHeight,
                                          AV_PIX_FMT_GBRP16, flags, NULL, NULL, NULL);
    if (context->scale == NULL) return fail(context, "Skalierung startet nicht", 0);
    size_t inPlane = (size_t)width * height, outPlane = (size_t)dstWidth * dstHeight;
    size_t want = (inPlane + outPlane) * 3 * sizeof(uint16_t);
    uint16_t *buffer = grow(context->planes, &context->planesCount, want);
    if (buffer == NULL) return fail(context, "Speicher für die Skalierung fehlt", 0);
    context->planes = buffer;
    uint16_t *in = buffer, *out = buffer + inPlane * 3;
    // GBRP order: G, B, R.
    static const int order[3] = { 1, 2, 0 };
    for (int p = 0; p < 3; p++) {
        const float *from = src + (size_t)order[p] * inPlane;
        uint16_t *to = in + (size_t)p * inPlane;
        for (size_t i = 0; i < inPlane; i++) to[i] = to16(from[i]);
    }
    const uint8_t *srcData[4] = { (uint8_t *)in, (uint8_t *)(in + inPlane), (uint8_t *)(in + 2 * inPlane), NULL };
    int srcStride[4] = { width * 2, width * 2, width * 2, 0 };
    uint8_t *dstData[4] = { (uint8_t *)out, (uint8_t *)(out + outPlane), (uint8_t *)(out + 2 * outPlane), NULL };
    int dstStride[4] = { dstWidth * 2, dstWidth * 2, dstWidth * 2, 0 };
    if (sws_scale(context->scale, srcData, srcStride, 0, height, dstData, dstStride) <= 0) {
        return fail(context, "Skalierung fehlgeschlagen", 0);
    }
    for (int p = 0; p < 3; p++) {
        const uint16_t *from = out + (size_t)p * outPlane;
        float *to = dst + (size_t)order[p] * outPlane;
        for (size_t i = 0; i < outPlane; i++) to[i] = (float)from[i] / 65535.0f;
    }
    return 0;
}

// M(f) = exp(-(f/fc)^p) * (1 + a * (1 - exp(-(f/fb)^2))) on the digital frequency axis, f in cycles per pixel.
static double mtf_at(double f, double fc, double p, double fb, double a) {
    return exp(-pow(f / fc, p)) * (1 + a * (1 - exp(-(f / fb) * (f / fb))));
}

static double mtf_peak(double fc, double p, double fb, double a, int bins, double top) {
    double mx = 0;
    for (int j = 0; j <= bins; j++) {
        double v = mtf_at(top * j / bins, fc, p, fb, a);
        if (v > mx) mx = v;
    }
    return mx;
}

// 1D kernel of the blur MTF. fc is set so the MTF50 of the low-pass part equals that of a Gaussian of `sigma`
// (f50 = sqrt(ln 2 / 2) / (pi * sigma)), fb = f50 / 2. The caller's `b` is the peak height max M(f) - 1 (the quantity
// measured on real video). a is found by bisection on the same frequency grid the taps use, so the discrete MTF's peak
// is 1+b (b <= 0 means a = 0). The taps are the inverse DTFT of M up to Nyquist, scaled to sum 1: the kernel is a digital
// filter whose MTF is M, and a requested peak stays in band even when a continuous optical peak would sit past Nyquist
// (small sigma). Cut where the taps stay below 1e-5 of the center (at most 16 sigma + 4, at least 64 so a mid-frequency
// boost has a tail). The caller frees it.
static float *mtf_kernel(float sigma, float p, float b, int *radius) {
    const int bins = 4096;
    const double f50 = sqrt(log(2.0) / 2) / (M_PI * sigma);
    const double fc = f50 / pow(log(2.0), 1.0 / p);
    const double fb = 0.5 * f50;
    const double top = 0.5;
    double a = 0;
    if (b > 0) {
        double lo = 0, hi = 1;
        while (mtf_peak(fc, p, fb, hi, bins, top) < 1 + b && hi < 1e6) hi *= 2;
        for (int i = 0; i < 60; i++) {
            double mid = 0.5 * (lo + hi);
            if (mtf_peak(fc, p, fb, mid, bins, top) < 1 + b) lo = mid;
            else hi = mid;
        }
        a = 0.5 * (lo + hi);
    }
    double *m = malloc(sizeof(double) * (bins + 1));
    int most = (int)ceilf(16 * sigma) + 4;
    if (most < 64) most = 64;
    double *taps = malloc(sizeof(double) * (size_t)(most + 1));
    if (m == NULL || taps == NULL) { free(m); free(taps); return NULL; }
    for (int j = 0; j <= bins; j++) {
        m[j] = mtf_at(top * j / bins, fc, p, fb, a);
        if (j == 0 || j == bins) m[j] *= 0.5;
    }
    for (int n = 0; n <= most; n++) {
        double acc = 0;
        for (int j = 0; j <= bins; j++) acc += m[j] * cos(2 * M_PI * (top * j / bins) * n);
        taps[n] = acc;
    }
    free(m);
    int r = most;
    while (r > 1 && fabs(taps[r]) < 1e-5 * fabs(taps[0])) r--;
    *radius = r;
    float *kernel = malloc(sizeof(float) * (size_t)(2 * r + 1));
    if (kernel == NULL) { free(taps); return NULL; }
    double sum = taps[0];
    for (int n = 1; n <= r; n++) sum += 2 * taps[n];
    for (int n = -r; n <= r; n++) kernel[n + r] = (float)(taps[n < 0 ? -n : n] / sum);
    free(taps);
    return kernel;
}

// Symmetric FIR over `n` outputs: out[x] = kernel[r] * c[x] + sum_k kernel[r + k] * (c[x + k * s] + c[x - k * s]).
// `s` is the distance between taps (1 along a row, the row length down a column), `c` points at the first output's
// center and has `r` taps of padding on both sides. Sixteen outputs share their taps in four vector registers.
static void fir(const float *c, ptrdiff_t s, float *out, int n, const float *kernel, int r) {
    int x = 0;
    for (; x + 16 <= n; x += 16) {
        const float *at = c + x;
        float32x4_t a0 = vmulq_n_f32(vld1q_f32(at), kernel[r]);
        float32x4_t a1 = vmulq_n_f32(vld1q_f32(at + 4), kernel[r]);
        float32x4_t a2 = vmulq_n_f32(vld1q_f32(at + 8), kernel[r]);
        float32x4_t a3 = vmulq_n_f32(vld1q_f32(at + 12), kernel[r]);
        for (int k = 1; k <= r; k++) {
            const float *hi = at + k * s, *lo = at - k * s;
            float w = kernel[r + k];
            a0 = vfmaq_n_f32(a0, vaddq_f32(vld1q_f32(hi), vld1q_f32(lo)), w);
            a1 = vfmaq_n_f32(a1, vaddq_f32(vld1q_f32(hi + 4), vld1q_f32(lo + 4)), w);
            a2 = vfmaq_n_f32(a2, vaddq_f32(vld1q_f32(hi + 8), vld1q_f32(lo + 8)), w);
            a3 = vfmaq_n_f32(a3, vaddq_f32(vld1q_f32(hi + 12), vld1q_f32(lo + 12)), w);
        }
        vst1q_f32(out + x, a0);
        vst1q_f32(out + x + 4, a1);
        vst1q_f32(out + x + 8, a2);
        vst1q_f32(out + x + 12, a3);
    }
    for (; x < n; x++) {
        const float *at = c + x;
        float acc = kernel[r] * at[0];
        for (int k = 1; k <= r; k++) acc += kernel[r + k] * (at[k * s] + at[-k * s]);
        out[x] = acc;
    }
}

// Separable blur of one plane in place, edges replicated. The kernel is symmetric. `row` holds width + 2 * radius
// floats, `pad` (height + 2 * radius) * width: the plane after the horizontal pass between `radius` copies of its
// first and last row, so neither pass has to clamp.
static void blur_plane(float *p, int width, int height, const float *kernel, int radius, float *row, float *pad) {
    for (int y = 0; y < height; y++) {
        const float *src = p + (size_t)y * width;
        for (int i = 0; i < radius; i++) {
            row[i] = src[0];
            row[radius + width + i] = src[width - 1];
        }
        memcpy(row + radius, src, sizeof(float) * (size_t)width);
        fir(row + radius, 1, pad + (size_t)(radius + y) * width, width, kernel, radius);
    }
    for (int i = 0; i < radius; i++) {
        memcpy(pad + (size_t)i * width, pad + (size_t)radius * width, sizeof(float) * (size_t)width);
        memcpy(pad + (size_t)(radius + height + i) * width, pad + (size_t)(radius + height - 1) * width, sizeof(float) * (size_t)width);
    }
    for (int y = 0; y < height; y++) fir(pad + (size_t)(radius + y) * width, width, p + (size_t)y * width, width, kernel, radius);
}

void degrade_blur(float *rgb, int count, int width, int height, float sigma, float p, float b) {
    if (sigma <= 0 || count < 1 || width < 1 || height < 1) return;
    int radius;
    float *kernel = mtf_kernel(sigma, p, b, &radius);
    float *row = malloc(sizeof(float) * ((size_t)width + 2 * (size_t)radius));
    float *pad = malloc(sizeof(float) * ((size_t)height + 2 * (size_t)radius) * (size_t)width);
    if (kernel != NULL && row != NULL && pad != NULL) {
        size_t plane = (size_t)width * height;
        for (int c = 0; c < 3 * count; c++) blur_plane(rgb + c * plane, width, height, kernel, radius, row, pad);
        // Ringing and boost overshoot; clipped to 0..1 like a real picture.
        for (size_t i = 0; i < 3 * plane * (size_t)count; i++) rgb[i] = rgb[i] < 0 ? 0 : rgb[i] > 1 ? 1 : rgb[i];
    }
    free(kernel);
    free(row);
    free(pad);
}

static uint64_t next_random(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void degrade_noise(float *rgb, int width, int height, float sigma, uint64_t seed) {
    if (sigma <= 0) return;
    uint64_t state = seed;
    size_t count = (size_t)width * height * 3;
    for (size_t i = 0; i < count; i += 2) {
        // Box-Muller: two normal samples from two uniform ones.
        double u1 = ((double)(next_random(&state) >> 11) + 1.0) / 9007199254740993.0;
        double u2 = (double)(next_random(&state) >> 11) / 9007199254740992.0;
        double r = sqrt(-2.0 * log(u1));
        rgb[i] += sigma * (float)(r * cos(2 * M_PI * u2));
        if (i + 1 < count) rgb[i + 1] += sigma * (float)(r * sin(2 * M_PI * u2));
    }
}

static int open_encoder(DegradeContext *context, const DegradeEncode *encode, int width, int height, AVCodecContext **out) {
    const char *name = encode->codec == DEGRADE_X264 ? "libx264" : encode->codec == DEGRADE_MPEG4 ? "mpeg4" : "mpeg2video";
    const AVCodec *codec = avcodec_find_encoder_by_name(name);
    if (codec == NULL) return fail(context, "Encoder fehlt in FFmpeg", 0);
    AVCodecContext *enc = avcodec_alloc_context3(codec);
    if (enc == NULL) return fail(context, "Encoder startet nicht", 0);
    enc->width = width;
    enc->height = height;
    enc->pix_fmt = AV_PIX_FMT_YUV420P;
    enc->colorspace = AVCOL_SPC_BT709;
    enc->color_primaries = AVCOL_PRI_BT709;
    enc->color_trc = AVCOL_TRC_BT709;
    enc->color_range = AVCOL_RANGE_MPEG;
    enc->time_base = (AVRational){ 1, 25 };
    enc->framerate = (AVRational){ 25, 1 };
    // Keyframes only where the caller forces them (`keyframe`), so the window sees I-pictures as often as the films do.
    enc->gop_size = 100000;
    enc->max_b_frames = encode->bframes;
    enc->thread_count = 1;
    char text[160];
    if (encode->codec == DEGRADE_X264) {
        av_opt_set(enc->priv_data, "preset", encode->preset != NULL ? encode->preset : "medium", 0);
        av_opt_set_double(enc->priv_data, "crf", encode->crf, 0);
        av_opt_set(enc->priv_data, "colorprim", "bt709", 0);
        av_opt_set(enc->priv_data, "transfer", "bt709", 0);
        av_opt_set(enc->priv_data, "colormatrix", "bt709", 0);
        av_opt_set(enc->priv_data, "range", "tv", 0);
        av_opt_set_int(enc->priv_data, "aq-mode", encode->aq > 0 ? 1 : 0, 0);
        if (encode->aq > 0) av_opt_set_double(enc->priv_data, "aq-strength", encode->aq, 0);
        int used = snprintf(text, sizeof text, encode->aq > 0 ? "scenecut=0" : "scenecut=0:mbtree=0");
        if (encode->iratio > 0) used += snprintf(text + used, sizeof text - used, ":ipratio=%.3f", encode->iratio);
        if (encode->bratio > 0) snprintf(text + used, sizeof text - used, ":pbratio=%.3f", encode->bratio);
        av_opt_set(enc->priv_data, "x264-params", text, 0);
    } else {
        // MPEG-2 and MPEG-4 share this rate-control path (qscale or bits per pixel).
        enc->qmin = 2;
        enc->qmax = 31;
        enc->i_quant_factor = encode->iratio > 0 ? (float)(1.0 / encode->iratio) : 0.8f;
        enc->b_quant_factor = encode->bratio > 0 ? (float)encode->bratio : 1.5f;
        enc->b_quant_offset = encode->bratio > 0 ? 0.0f : 1.0f;
        enc->mb_decision = FF_MB_DECISION_RD;
        av_opt_set_int(enc->priv_data, "sc_threshold", 1000000000, 0);
        if (encode->aq > 0) {
            av_opt_set(enc->priv_data, "mpv_flags", "+naq+qp_rd", 0);
            av_opt_set_double(enc, "lumi_mask", 0.08 * encode->aq, 0);
            av_opt_set_double(enc, "dark_mask", 0.05 * encode->aq, 0);
        }
        // MPEG-2 writes colour_description (BT.709 limited) in the sequence display extension.
        if (av_opt_find(enc->priv_data, "seq_disp_ext", NULL, 0, AV_OPT_SEARCH_CHILDREN)) {
            av_opt_set(enc->priv_data, "seq_disp_ext", "1", 0);
        }
        if (encode->qscale > 0) {
            enc->flags |= AV_CODEC_FLAG_QSCALE;
            enc->global_quality = (int)lround(FF_QP2LAMBDA * encode->qscale);
        } else {
            int64_t rate = (int64_t)llround(encode->bpp * width * height * 25);
            enc->bit_rate = rate < 8000 ? 8000 : rate;
        }
    }
    int status = avcodec_open2(enc, codec, NULL);
    if (status < 0) {
        avcodec_free_context(&enc);
        return fail(context, "Encoder startet nicht", status);
    }
    *out = enc;
    return 0;
}

static int open_decoder(DegradeContext *context, enum AVCodecID id, AVCodecContext **out) {
    const AVCodec *codec = avcodec_find_decoder(id);
    if (codec == NULL) return fail(context, "Decoder fehlt in FFmpeg", 0);
    AVCodecContext *dec = avcodec_alloc_context3(codec);
    if (dec == NULL) return fail(context, "Decoder startet nicht", 0);
    dec->thread_count = 1;
    dec->export_side_data |= AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS;
    int status = avcodec_open2(dec, codec, NULL);
    if (status < 0) {
        avcodec_free_context(&dec);
        return fail(context, "Decoder startet nicht", status);
    }
    *out = dec;
    return 0;
}

typedef struct {
    DegradeContext *context;
    AVCodecContext *dec;
    AVFrame *frame;
    int count;
    int width;
    int height;
    int got;
    float *out;
    uint8_t *qp;
    int mbWidth;
    int mbHeight;
    uint8_t *types;
} Sink;

// Takes every picture the decoder has ready: RGB to `out`, block QPs to `qp`.
static int drain(Sink *sink) {
    DegradeContext *context = sink->context;
    for (;;) {
        int status = avcodec_receive_frame(sink->dec, sink->frame);
        if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
        if (status < 0) return fail(context, "Decode fehlgeschlagen", status);
        AVFrame *frame = sink->frame;
        if (sink->got >= sink->count) {
            av_frame_unref(frame);
            return fail(context, "Decoder liefert mehr Bilder als kodiert", 0);
        }
        if (frame->width != sink->width || frame->height != sink->height || frame->format != AV_PIX_FMT_YUV420P) {
            av_frame_unref(frame);
            return fail(context, "Decoder liefert ein anderes Bildformat", 0);
        }
        int mbw = 0, mbh = 0;
        int qp = source_qp_from_frame(sink->dec->codec_id, frame, &context->qp, &context->qpCapacity, &mbw, &mbh);
        int type = source_type_from_frame(frame);
        if (type < 0) {
            av_frame_unref(frame);
            return fail(context, "decodiertes Bild ohne Frame-Typ", 0);
        }
        sink->types[sink->got] = (uint8_t)type;
        size_t blocks = (size_t)sink->mbWidth * sink->mbHeight;
        uint8_t *dst = sink->qp + (size_t)sink->got * blocks;
        if (qp == 1 && mbw == sink->mbWidth && mbh == sink->mbHeight) {
            memcpy(dst, context->qp, blocks);
        } else if (qp == -1 && sink->got > 0) {
            // The MPEG-4 decoder gives the last picture of a stream with B-frames out of its flush without
            // parameters. Its blocks are not known, so it takes the map of the picture before it.
            memcpy(dst, dst - blocks, blocks);
        } else {
            av_frame_unref(frame);
            return fail(context, "decodiertes Bild ohne Block-QPs", 0);
        }
        context->toRGB = sws_getCachedContext(context->toRGB, sink->width, sink->height, AV_PIX_FMT_YUV420P,
                                              sink->width, sink->height, AV_PIX_FMT_RGB24, YUV_FLAGS, NULL, NULL, NULL);
        if (context->toRGB != NULL) set_yuv_details(context->toRGB, 1);
        if (context->toRGB == NULL) {
            av_frame_unref(frame);
            return fail(context, "Farbwandlung startet nicht", 0);
        }
        uint8_t *planes[4] = { context->packed, NULL, NULL, NULL };
        int stride[4] = { sink->width * 3, 0, 0, 0 };
        sws_scale(context->toRGB, (const uint8_t *const *)frame->data, frame->linesize, 0, sink->height, planes, stride);
        av_frame_unref(frame);
        size_t plane = (size_t)sink->width * sink->height;
        float *rgb = sink->out + (size_t)sink->got * plane * 3;
        for (size_t i = 0; i < plane; i++) {
            rgb[i] = (float)context->packed[i * 3] / 255.0f;
            rgb[plane + i] = (float)context->packed[i * 3 + 1] / 255.0f;
            rgb[2 * plane + i] = (float)context->packed[i * 3 + 2] / 255.0f;
        }
        sink->got++;
    }
}

// Sends `packet` (NULL flushes) to the decoder and drains it.
static int pass(Sink *sink, AVPacket *packet) {
    int status = avcodec_send_packet(sink->dec, packet);
    if (status < 0 && status != AVERROR_EOF) return fail(sink->context, "Decoder nimmt das Paket nicht", status);
    return drain(sink);
}

// Optional elementary-stream dump of the next encodes (`degrade_set_dump`), for ffprobe checks.
static FILE *encode_dump;

void degrade_set_dump(const char *path) {
    if (encode_dump != NULL) {
        fclose(encode_dump);
        encode_dump = NULL;
    }
    if (path != NULL && path[0] != 0) {
        encode_dump = fopen(path, "wb");
        if (encode_dump == NULL) fprintf(stderr, "degrade_set_dump: %s lässt sich nicht schreiben\n", path);
    }
}

// Takes every packet the encoder has ready and hands it to the decoder.
static int forward(AVCodecContext *enc, AVPacket *packet, Sink *sink) {
    for (;;) {
        int status = avcodec_receive_packet(enc, packet);
        if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
        if (status < 0) return fail(sink->context, "Encode fehlgeschlagen", status);
        if (encode_dump != NULL && packet->size > 0) {
            fwrite(packet->data, 1, (size_t)packet->size, encode_dump);
        }
        status = pass(sink, packet);
        av_packet_unref(packet);
        if (status != 0) return status;
    }
}

// Takes every picture the filter graph has ready and converts it to RGB floats at `out` + got.
static int collect(DegradeContext *context, AVFilterContext *sink, AVFrame *frame, int width, int height, float *out, int *got, int capacity) {
    size_t plane = (size_t)width * height;
    for (;;) {
        int status = av_buffersink_get_frame(sink, frame);
        if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
        if (status < 0) return fail(context, "Filter liefert kein Bild", status);
        if (*got >= capacity || frame->width != width || frame->height != height || frame->format != AV_PIX_FMT_YUV420P) {
            av_frame_unref(frame);
            return fail(context, "Filter liefert mehr Bilder oder ein anderes Format als erwartet", 0);
        }
        uint8_t *planes[4] = { context->packed, NULL, NULL, NULL };
        int stride[4] = { width * 3, 0, 0, 0 };
        sws_scale(context->toRGB, (const uint8_t *const *)frame->data, frame->linesize, 0, height, planes, stride);
        av_frame_unref(frame);
        float *rgb = out + (size_t)*got * plane * 3;
        for (size_t i = 0; i < plane; i++) {
            rgb[i] = (float)context->packed[i * 3] / 255.0f;
            rgb[plane + i] = (float)context->packed[i * 3 + 1] / 255.0f;
            rgb[2 * plane + i] = (float)context->packed[i * 3 + 2] / 255.0f;
        }
        (*got)++;
    }
}

int degrade_interlace(DegradeContext *context, const float *frames, int count, int width, int height, float *out) {
    context->error[0] = 0;
    if (count < 2 || (count & 1) || width < 2 || height < 2 || (width & 1) || (height & 1)) {
        return fail(context, "Interlace braucht eine gerade Zahl Bilder mit gerader Breite und Höhe", 0);
    }
    size_t plane = (size_t)width * height;
    uint8_t *packed = grow(context->packed, &context->packedBytes, plane * 3);
    if (packed == NULL) return fail(context, "Bildpuffer fehlt", 0);
    context->packed = packed;
    context->toYUV = sws_getCachedContext(context->toYUV, width, height, AV_PIX_FMT_RGB24, width, height,
                                          AV_PIX_FMT_YUV420P, YUV_FLAGS, NULL, NULL, NULL);
    context->toRGB = sws_getCachedContext(context->toRGB, width, height, AV_PIX_FMT_YUV420P, width, height,
                                          AV_PIX_FMT_RGB24, YUV_FLAGS, NULL, NULL, NULL);
    if (context->toYUV == NULL || context->toRGB == NULL) return fail(context, "Farbwandlung startet nicht", 0);
    set_yuv_details(context->toYUV, 0);
    set_yuv_details(context->toRGB, 1);

    int status = -1;
    AVFilterGraph *graph = avfilter_graph_alloc();
    AVFilterContext *source = NULL, *sink = NULL;
    AVFilterInOut *inputs = NULL, *outputs = NULL;
    AVFrame *picture = av_frame_alloc();
    AVFrame *result = av_frame_alloc();
    if (graph == NULL || picture == NULL || result == NULL) {
        fail(context, "Speicher fehlt", 0);
        goto done;
    }
    graph->nb_threads = 1;
    // The filter chain: two pictures become the fields of one (the first the top field), and yadif
    // takes the first field of every woven picture and interpolates the other: half the rate.
    char args[160];
    snprintf(args, sizeof args, "video_size=%dx%d:pix_fmt=%d:time_base=1/25:pixel_aspect=1/1:colorspace=bt709:range=tv", width, height, AV_PIX_FMT_YUV420P);
    int made = avfilter_graph_create_filter(&source, avfilter_get_by_name("buffer"), "in", args, NULL, graph);
    if (made >= 0) made = avfilter_graph_create_filter(&sink, avfilter_get_by_name("buffersink"), "out", NULL, NULL, graph);
    if (made < 0) {
        fail(context, "Filtergraph startet nicht", made);
        goto done;
    }
    inputs = avfilter_inout_alloc();
    outputs = avfilter_inout_alloc();
    if (inputs == NULL || outputs == NULL) {
        fail(context, "Speicher fehlt", 0);
        goto done;
    }
    outputs->name = av_strdup("in");
    outputs->filter_ctx = source;
    outputs->pad_idx = 0;
    outputs->next = NULL;
    inputs->name = av_strdup("out");
    inputs->filter_ctx = sink;
    inputs->pad_idx = 0;
    inputs->next = NULL;
    made = avfilter_graph_parse_ptr(graph, "tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff", &inputs, &outputs, NULL);
    if (made >= 0) made = avfilter_graph_config(graph, NULL);
    if (made < 0) {
        fail(context, "Filtergraph passt nicht", made);
        goto done;
    }
    picture->format = AV_PIX_FMT_YUV420P;
    picture->width = width;
    picture->height = height;
    tag_limited_709(picture);
    if (av_frame_get_buffer(picture, 0) < 0) {
        fail(context, "Bildpuffer fehlt", 0);
        goto done;
    }
    int got = 0;
    for (int i = 0; i < count; i++) {
        const float *rgb = frames + (size_t)i * plane * 3;
        for (size_t p = 0; p < plane; p++) {
            packed[p * 3] = to8(rgb[p]);
            packed[p * 3 + 1] = to8(rgb[plane + p]);
            packed[p * 3 + 2] = to8(rgb[2 * plane + p]);
        }
        if (av_frame_make_writable(picture) < 0) {
            fail(context, "Bildpuffer fehlt", 0);
            goto done;
        }
        const uint8_t *src[4] = { packed, NULL, NULL, NULL };
        int srcStride[4] = { width * 3, 0, 0, 0 };
        sws_scale(context->toYUV, src, srcStride, 0, height, picture->data, picture->linesize);
        picture->pts = i;
        int sent = av_buffersrc_add_frame_flags(source, picture, AV_BUFFERSRC_FLAG_KEEP_REF);
        if (sent < 0) {
            fail(context, "Filter nimmt das Bild nicht", sent);
            goto done;
        }
        if (collect(context, sink, result, width, height, out, &got, count / 2) != 0) goto done;
    }
    int flushed = av_buffersrc_add_frame_flags(source, NULL, 0);
    if (flushed < 0) {
        fail(context, "Filter lässt sich nicht leeren", flushed);
        goto done;
    }
    if (collect(context, sink, result, width, height, out, &got, count / 2) != 0) goto done;
    if (got != count / 2) {
        snprintf(context->error, sizeof context->error, "%d Bilder in den Filter, %d heraus statt %d", count, got, count / 2);
        goto done;
    }
    status = 0;
done:
    avfilter_inout_free(&inputs);
    avfilter_inout_free(&outputs);
    av_frame_free(&picture);
    av_frame_free(&result);
    avfilter_graph_free(&graph);
    return status;
}

// Picture types (0 I, 1 P, 2 B) the MPEG encoders give the pictures of one encode, in display order: picture 0 is I, the
// pictures forced to I (`keyframe` + m·gop) are I, between two reference pictures (I/P) up to `bframes` B-pictures, and a
// trailing picture without a following reference is P. Checked against the decoded types for bframes 0…3 and several GOPs.
static int forced_key(const DegradeEncode *encode, int k) {
    return encode->keyframe >= 0 && k >= encode->keyframe && (k - encode->keyframe) % (encode->gop > 0 ? encode->gop : 1) == 0;
}

static void mpeg_picture_types(const DegradeEncode *encode, int count, uint8_t *types) {
    int maxb = encode->bframes;
    for (int i = 0; i < count; i++) types[i] = 1;
    types[0] = 0;
    int r = 0;
    while (r < count - 1) {
        int target = r + maxb + 1;
        int next = -1;
        for (int k = r + 1; k <= (target < count - 1 ? target : count - 1); k++) {
            if (forced_key(encode, k)) {
                next = k;
                break;
            }
        }
        if (next < 0) {
            if (target < count - 1) {
                next = target;
            } else if (count - 1 - r >= 2) {
                next = count - 1;
            } else {
                break;
            }
        }
        for (int k = r + 1; k < next; k++) types[k] = 2;
        types[next] = forced_key(encode, next) ? 0 : 1;
        r = next;
    }
}

int degrade_encode(DegradeContext *context, const DegradeEncode *encode, const float *frames, int count, int width, int height,
                   float *out, uint8_t *qp, int qpCapacity, uint8_t *types) {
    context->error[0] = 0;
    if (count < 1 || width < 2 || height < 2 || (width & 1) || (height & 1)) {
        return fail(context, "Encode braucht Bilder mit gerader Breite und Höhe", 0);
    }
    int mbWidth = (width + 15) / 16, mbHeight = (height + 15) / 16;
    if (qpCapacity < count * mbWidth * mbHeight) return fail(context, "QP-Puffer ist zu klein", 0);
    size_t plane = (size_t)width * height;
    uint8_t *packed = grow(context->packed, &context->packedBytes, plane * 3);
    if (packed == NULL) return fail(context, "Bildpuffer fehlt", 0);
    context->packed = packed;
    context->toYUV = sws_getCachedContext(context->toYUV, width, height, AV_PIX_FMT_RGB24, width, height,
                                          AV_PIX_FMT_YUV420P, YUV_FLAGS, NULL, NULL, NULL);
    if (context->toYUV == NULL) return fail(context, "Farbwandlung startet nicht", 0);
    set_yuv_details(context->toYUV, 0);

    AVCodecContext *enc = NULL;
    uint8_t *planned = NULL;
    Sink sink = { context, NULL, NULL, count, width, height, 0, out, qp, mbWidth, mbHeight, types };
    AVFrame *picture = av_frame_alloc();
    AVPacket *packet = av_packet_alloc();
    sink.frame = av_frame_alloc();
    int status = -1;
    if (picture == NULL || packet == NULL || sink.frame == NULL) {
        fail(context, "Speicher fehlt", 0);
        goto done;
    }
    if (open_encoder(context, encode, width, height, &enc) != 0) goto done;
    if (open_decoder(context, enc->codec_id, &sink.dec) != 0) goto done;
    picture->format = AV_PIX_FMT_YUV420P;
    picture->width = width;
    picture->height = height;
    tag_limited_709(picture);
    if (av_frame_get_buffer(picture, 0) < 0) {
        fail(context, "Bildpuffer fehlt", 0);
        goto done;
    }
    if (encode->qscale > 0 && encode->codec != DEGRADE_X264) {
        planned = malloc((size_t)count);
        if (planned == NULL) {
            fail(context, "Speicher fehlt", 0);
            goto done;
        }
        mpeg_picture_types(encode, count, planned);
    }
    for (int i = 0; i < count; i++) {
        const float *rgb = frames + (size_t)i * plane * 3;
        for (size_t p = 0; p < plane; p++) {
            packed[p * 3] = to8(rgb[p]);
            packed[p * 3 + 1] = to8(rgb[plane + p]);
            packed[p * 3 + 2] = to8(rgb[2 * plane + p]);
        }
        if (av_frame_make_writable(picture) < 0) {
            fail(context, "Bildpuffer fehlt", 0);
            goto done;
        }
        const uint8_t *src[4] = { packed, NULL, NULL, NULL };
        int srcStride[4] = { width * 3, 0, 0, 0 };
        sws_scale(context->toYUV, src, srcStride, 0, height, picture->data, picture->linesize);
        picture->pts = i;
        int key = encode->keyframe >= 0 && i >= encode->keyframe && (i - encode->keyframe) % (encode->gop > 0 ? encode->gop : 1) == 0;
        picture->pict_type = key ? AV_PICTURE_TYPE_I : AV_PICTURE_TYPE_NONE;
        // With AV_CODEC_FLAG_QSCALE the encoder takes the quantiser from the picture, not from global_quality, and skips the
        // I/B quantiser factors of the rate control; so the factors are applied here per picture type.
        if (planned != NULL) {
            double q = encode->qscale;
            if (planned[i] == 0 && encode->iratio > 0) q /= encode->iratio;
            if (planned[i] == 2 && encode->bratio > 0) q *= encode->bratio;
            picture->quality = (int)lround(FF_QP2LAMBDA * q);
        }
        int sent = avcodec_send_frame(enc, picture);
        if (sent < 0) {
            fail(context, "Encoder nimmt das Bild nicht", sent);
            goto done;
        }
        if (forward(enc, packet, &sink) != 0) goto done;
    }
    int flushed = avcodec_send_frame(enc, NULL);
    if (flushed < 0) {
        fail(context, "Encoder lässt sich nicht leeren", flushed);
        goto done;
    }
    if (forward(enc, packet, &sink) != 0) goto done;
    if (pass(&sink, NULL) != 0) goto done;
    if (sink.got != count) {
        snprintf(context->error, sizeof context->error, "%d Bilder kodiert, %d decodiert", count, sink.got);
        goto done;
    }
    status = 0;
done:
    free(planned);
    av_frame_free(&picture);
    av_packet_free(&packet);
    av_frame_free(&sink.frame);
    avcodec_free_context(&enc);
    avcodec_free_context(&sink.dec);
    return status;
}
