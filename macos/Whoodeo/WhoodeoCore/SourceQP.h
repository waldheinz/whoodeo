#pragma once

#include <libavcodec/avcodec.h>

// Block QPs of one decoded picture on the H.264 luma QP scale, one byte per 16x16 macroblock, row by row.
// H.264: base QP plus the block's delta. MPEG-4 Part 2 and MPEG-1/2 (the mpegvideo decoders) give the quantiser
// scale of every macroblock (base QP 0), in MPEG-2 units, which is twice the 1..31 qscale of MPEG-4. A step of
// about 2 * qscale against H.264's 0.625 * 2^(QP/6) makes QP = 10 + 6 * log2(qscale).
// `qp` grows as needed. Returns 1 with a map, 0 for a codec without block QPs, -1 when the picture of such a
// codec came without parameters, -2 when memory runs out. Needs AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS on the decoder.
// Coding type of a decoded picture: 0 intra (I, SI), 1 predicted (P, SP, MPEG-4 S), 2 bi-predicted (B, BI), -1 none.
// It is the decoder's pict_type of the picture itself, in display order, so it belongs to the same picture as its QPs.
int source_type_from_frame(const AVFrame *frame);
int source_qp_from_frame(enum AVCodecID id, const AVFrame *frame, uint8_t **qp, int *capacity, int *mbWidth, int *mbHeight);
