#pragma once

#include <stdint.h>
#include <CoreFoundation/CoreFoundation.h>
#include <CoreVideo/CoreVideo.h>

// Source pictures and audio via the local FFmpeg libraries.
// The Homebrew build this links is GPL. A later build can swap in an LGPL FFmpeg.

typedef struct SourceFile SourceFile;
typedef struct SourceAudio SourceAudio;

SourceFile *source_open(const char *path, char *error, int errorLength);
// Training path: no packet timeline scan. Frame times come from the stream
// frame rate and start_time; source_frame seeks backward and decodes forward.
SourceFile *source_open_fast(const char *path, char *error, int errorLength);
// Like source_open_fast, decoding through VideoToolbox: pictures stay on the media engine and come out as
// CVPixelBuffers (source_frame_pixels). A codec VideoToolbox cannot decode fails the open.
SourceFile *source_open_videotoolbox(const char *path, char *error, int errorLength);
// Sets the picture count after a fast open (catalog/DB is authoritative).
// Also corrects the frame rate when the container header still carries
// the master's rate, as 2/1 low files written with -fps_mode passthrough do.
int source_set_count(SourceFile *file, int count);
void source_close(SourceFile *file);
const char *source_error(const SourceFile *file);

int source_width(const SourceFile *file);
int source_height(const SourceFile *file);
int source_count(const SourceFile *file);
// Loader trace: pictures out of the decoder, seeks, and bytes read from the file since it was opened.
void source_stats(const SourceFile *file, int64_t *decoded, int64_t *seeks, int64_t *bytes);
int source_bits(const SourceFile *file);
// Mean rate for display: intervals over the time from first to last stamp. Frame times come from source_time.
double source_fps(const SourceFile *file);
// The file ends before its index or header says: the count stops at the last readable picture.
int source_clipped(const SourceFile *file);
// Pictures the container header claims, 0 when it names none.
int source_declared(const SourceFile *file);
// FFmpeg's short name of the picture codec, "h264", "mpeg4", "mpeg2video", and so on.
const char *source_codec(const SourceFile *file);
int source_time(const SourceFile *file, int index, int64_t *value, int32_t *timescale);

// Writes planar float RGB, R then G then B, each sample in 0..1.
// 8-bit sources use the 0..255 steps. Wider sources use the 0..65535 steps.
int source_frame(SourceFile *file, int index, float *rgb, int capacity, int *width, int *height);

// Like source_frame, but converts only the window x, y, width, height (x, y on the chroma grid, so even for 4:2:0).
// Writes width * height * 3 floats. Reads no block QPs.
int source_frame_crop(SourceFile *file, int index, int x, int y, int width, int height, float *rgb, int capacity);

// Transfer curves of the stream (see source_frame_pixels).
enum { SOURCE_TRANSFER_BT709 = 0, SOURCE_TRANSFER_SRGB = 1, SOURCE_TRANSFER_GAMMA22 = 2, SOURCE_TRANSFER_GAMMA28 = 3 };

// How to read the YCbCr codes of a picture: the matrix as Kr and Kb, the range, the transfer curve, and the position of
// the 4:2:0 chroma samples on the luma grid in luma pixels. All from the stream; untagged as source_frame reads it.
typedef struct SourceColor {
    float kr;
    float kb;
    int fullRange;
    int transfer;
    float chromaX;
    float chromaY;
} SourceColor;

// Picture `index` of a source_open_videotoolbox file as the decoder's CVPixelBuffer (biplanar 4:2:0, IOSurface
// backed), retained for the caller, with its colour description. NULL with source_error on failure.
CVPixelBufferRef source_frame_pixels(SourceFile *file, int index, SourceColor *color) CF_RETURNS_RETAINED;

// CPU scaling of a decoded picture (FrameScaler.swift). `toLinear` has 16384 entries over 0...1 (nearest), `fromLinear` 65536
// (interpolated). The region is at least 4 pixels wide, `taps` a multiple of 4 (the extra weights 0).
// scale_convert: the region x0, y0, w, h of a biplanar 4:2:0 picture (8 bit, or 10 bit at the top of 16) to linear RGB,
// three planes of w * h. scale_down: those planes scaled vertically to outH rows with `taps` weights per row, the first
// input row of output row o in first[o] (rows past the edge repeat it). scale_across: the same along the rows, then back
// through `fromLinear`, written as three planes of outW * rows.
void scale_convert(const void *luma, size_t lumaStride, const void *chroma, size_t chromaStride, int chromaW, int chromaH,
                   int deep, const SourceColor *color, const float *toLinear, int x0, int y0, int w, int h, float *planes);
void scale_down(const float *in, int inW, int inH, float *out, int outH, int taps, const int *first, const float *weights);
void scale_across(const float *in, int inW, int rows, float *out, int outW, int taps, const int *first, const float *weights,
                  const float *fromLinear);

// Block QPs of the picture source_frame decoded last: the H.264 luma QP of every 16x16 macroblock,
// row by row, (width+15)/16 by (height+15)/16 bytes. MPEG-4 and MPEG-1/2 quantiser scales come converted
// to the H.264 scale, 0..51. -1 with source_error when that picture has none (another codec, or a frame
// the decoder gave no parameters for).
int source_qp(SourceFile *file, uint8_t *qp, int capacity, int *mbWidth, int *mbHeight);
// Coding type of that picture: 0 I, 1 P, 2 B (see source_type_from_frame); -1 when it has no block QPs either.
int source_frame_type(const SourceFile *file);

// Writes 8-bit luma of every `step`-th sample in both directions, row by row, for cheap frame
// comparisons. width and height are those of the written grid. Reading in order does not seek.
int source_luma(SourceFile *file, int index, uint8_t *luma, int capacity, int step, int *width, int *height);

int source_audio_count(const SourceFile *file);
int source_audio_info(const SourceFile *file, int ordinal, int *channels, double *sampleRate, double *bitRate);

// Own demuxer, so an export can read audio while pictures are decoded.
// start and end are seconds. Samples at or after end are not returned.
SourceAudio *source_audio_begin(const char *path, int ordinal, double start, double end, char *error, int errorLength);
void source_audio_close(SourceAudio *audio);
int source_audio_channels(const SourceAudio *audio);
double source_audio_rate(const SourceAudio *audio);
// Interleaved signed 16-bit. Returns 0 with a chunk, 1 at the end, -1 on error.
int source_audio_read(SourceAudio *audio, int16_t *dst, int maxFrames, int *framesOut, double *ptsOut);
const char *source_audio_error(const SourceAudio *audio);

// On-the-fly degradation for training (Degrade.c). Pictures are planar float RGB in 0..1, R then G then B.
typedef struct DegradeContext DegradeContext;

enum { DEGRADE_X264 = 0, DEGRADE_MPEG4 = 1, DEGRADE_MPEG2 = 2 };
enum { DEGRADE_BICUBIC = 0, DEGRADE_BILINEAR = 1, DEGRADE_LANCZOS = 2, DEGRADE_AREA = 3 };

typedef struct {
    int codec;          // DEGRADE_X264, DEGRADE_MPEG4 or DEGRADE_MPEG2
    int keyframe;       // first picture forced to I besides picture 0, -1 none; then every `gop` pictures. The encoders
    int gop;            // place no keyframes and cut no scenes themselves.
    int bframes;        // B-frames in a row at most
    double iratio;      // qscale of P over I (x264 ipratio; MPEG i_quant_factor = 1 / iratio), 0 = encoder default
    double bratio;      // qscale of B over P (x264 pbratio; MPEG b_quant_factor, offset 0), 0 = encoder default
    double aq;          // adaptive quantisation: x264 aq-strength (0 = aq-mode 0 and no mb-tree); MPEG 0 = one quantiser per picture,
                        // above it naq and per-block RD quantiser with lumi_mask 0.08·aq and dark_mask 0.05·aq
    double crf;         // x264
    const char *preset; // x264 preset, "medium" when NULL
    double bpp;         // MPEG: bits per pixel per frame, used when qscale is 0
    double qscale;      // MPEG: fixed quantiser scale 1..31, 0 = rate control from bpp
} DegradeEncode;

DegradeContext *degrade_new(void);
void degrade_free(DegradeContext *context);
const char *degrade_error(const DegradeContext *context);

// Scales one picture with swscale (the same as ffmpeg's scale filter), via 16-bit planar RGB.
int degrade_scale(DegradeContext *context, const float *src, int width, int height, float *dst, int dstWidth, int dstHeight, int filter);
// Separable blur of `count` consecutive pictures in place, edges clamped, clipped to 0..1. Its MTF per axis is exp(-(f/fc)^p) * (1 + a * (1 - exp(-(f/fb)^2))):
// `sigma` is the Gaussian sigma with the same MTF50 (p 2 and a 0 is a Gaussian), `p` the shape (more is a steeper cut with
// ringing), `b` the peak of the MTF above 1 (max M(f) - 1); a is found from (sigma, p, b) by bisection, fb is half the MTF50 frequency.
void degrade_blur(float *rgb, int count, int width, int height, float sigma, float p, float b);
// Yadif deinterlacing: `count` (even) pictures are woven pairwise into interlaced pictures (the first of a pair is the top
// field) and deinterlaced with libavfilter's yadif (mode 0, tff) on 4:2:0. Writes count / 2 pictures to `out`: picture k
// is made from the input pictures 2k and 2k + 1 and its target is input picture 2k. See `DegradeConfig` for the rate.
int degrade_interlace(DegradeContext *context, const float *frames, int count, int width, int height, float *out);
// Adds Gaussian noise of `sigma` (0..1 scale) in place, independent per sample, from `seed`.
void degrade_noise(float *rgb, int width, int height, float sigma, uint64_t seed);
// Encodes `count` pictures of width x height (even) with a real encoder, decodes them again and writes all `count`
// decoded pictures to `out` (count * width * height * 3 floats) and their block QPs to `qp` (H.264 scale,
// count * mbWidth * mbHeight bytes, mbWidth = (width + 15) / 16).
int degrade_encode(DegradeContext *context, const DegradeEncode *encode, const float *frames, int count, int width, int height,
                   float *out, uint8_t *qp, int qpCapacity, uint8_t *types);
// Writes the elementary stream of later `degrade_encode` calls to `path`. NULL or empty closes the file.
void degrade_set_dump(const char *path);
