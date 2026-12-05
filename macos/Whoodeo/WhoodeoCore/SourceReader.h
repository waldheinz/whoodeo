#pragma once

#include <stdint.h>

// Source pictures and audio via the local FFmpeg libraries.
// The Homebrew build this links is GPL. A later build can swap in an LGPL FFmpeg.

typedef struct SourceFile SourceFile;
typedef struct SourceAudio SourceAudio;

SourceFile *source_open(const char *path, char *error, int errorLength);
// Training path: no packet timeline scan. Frame times come from the stream
// frame rate and start_time; source_frame seeks backward and decodes forward.
SourceFile *source_open_fast(const char *path, char *error, int errorLength);
// Sets the picture count after a fast open (catalog/DB is authoritative).
// Also corrects the frame rate when the container header still carries
// the master's rate, as 2/1 low files written with -fps_mode passthrough do.
int source_set_count(SourceFile *file, int count);
void source_close(SourceFile *file);
const char *source_error(const SourceFile *file);

int source_width(const SourceFile *file);
int source_height(const SourceFile *file);
int source_count(const SourceFile *file);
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

// Block QPs of the picture source_frame decoded last: the H.264 luma QP of every 16x16 macroblock,
// row by row, (width+15)/16 by (height+15)/16 bytes. MPEG-4 and MPEG-1/2 quantiser scales come converted
// to the H.264 scale, 0..51. -1 with source_error when that picture has none (another codec, or a frame
// the decoder gave no parameters for).
int source_qp(SourceFile *file, uint8_t *qp, int capacity, int *mbWidth, int *mbHeight);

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
