#include "SourceReader.h"
#include "SourceQP.h"

#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
#include <libavutil/video_enc_params.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Frame identity is the count of pictures decoded since the previous index
// keyframe. Packed MPEG-4 puts the neighboring picture's timestamp on the
// frame, so the decoder PTS is not the index.

struct SourceFile {
    AVFormatContext *fmt;
    // Loader trace (source_stats): pictures out of the decoder and seeks since open.
    int64_t statDecoded;
    int64_t statSeeks;
    AVCodecContext *dec;
    AVPacket *packet;
    AVFrame *frame;
    struct SwsContext *sws;
    int swsFormat;
    int swsWidth;
    int swsHeight;
    int swsBits;
    int swsMatrix;
    int swsRange;
    uint8_t *rgb;
    int rgbBytes;
    int64_t *pts;
    // Display time minus index time of the first picture. An MP4 with B-frames indexes decode
    // times, which run this far ahead of the stamps the decoder puts on the pictures.
    int64_t ptsDelay;
    uint8_t *key;
    int count;
    int video;
    int width;
    int height;
    int bits;
    double fps;
    AVRational timeBase;
    int nextIndex;
    int positioned;
    int inputEOF;
    int audioCount;
    int fast;
    int64_t startPts;
    AVRational frameRate;
    int clipped;
    AVFrame *held;
    int heldReady;
    // Delayed I/P so B-frames of a packed stream display first. Packed only.
    AVFrame *reorderHeld;
    int reorderReady;
    // mpeg4_unpack_bframes, so a packed DivX AVI yields one picture per packet
    // in display order after a seek, like a regular B-frame stream.
    AVBSFContext *bsf;
    AVPacket *bsfQueue[4];
    int bsfQueued;
    AVPacket *pending;
    // Packed MPEG-4 stores two pictures in one packet and an empty N_VOP next.
    // The index already has one slot per display picture; frame timestamps after
    // a seek are not a reliable display index, so position() counts from the key.
    int packed;
    // Block QPs of the picture source_frame decoded last, one byte per 16x16 macroblock.
    uint8_t *qp;
    int qpCapacity;
    int qpWidth;
    int qpHeight;
    int qpValid;
    // Its coding type (source_type_from_frame).
    int pictType;
    char error[512];
};

struct SourceAudio {
    AVFormatContext *fmt;
    AVCodecContext *dec;
    AVPacket *packet;
    AVFrame *frame;
    struct SwrContext *swr;
    int stream;
    int channels;
    int rate;
    int64_t startSample;
    int64_t endSample;
    int64_t nextSample;
    int inputEOF;
    int heldPacket;
    int finished;
    int16_t *pending;
    int pendingCount;
    int pendingPos;
    int64_t pendingSample;
    char error[512];
};

static void silence_logs(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    av_log_set_level(AV_LOG_QUIET);
}

static void set_error(char *error, int length, const char *text) {
    if (error == NULL || length <= 0) return;
    snprintf(error, (size_t)length, "%s", text);
}

static void set_status(char *error, int length, int status, const char *what) {
    char detail[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(status, detail, sizeof detail);
    if (error == NULL || length <= 0) return;
    snprintf(error, (size_t)length, "%s: %s", what, detail);
}

static int index_looks_packed(AVStream *stream) {
    int entries = avformat_index_get_entries_count(stream);
    int limit = entries < 400 ? entries : 400;
    if (limit < 20) return 0;
    int small = 0;
    for (int i = 0; i < limit; i++) {
        const AVIndexEntry *entry = avformat_index_get_entry(stream, i);
        if (entry != NULL && entry->size > 0 && entry->size <= 16) small++;
    }
    return small * 4 > limit;
}

static int grow_timeline(SourceFile *file, int count) {
    int64_t *pts = av_realloc(file->pts, (size_t)count * sizeof(int64_t));
    if (pts == NULL) return -1;
    file->pts = pts;
    uint8_t *key = av_realloc(file->key, (size_t)count);
    if (key == NULL) return -1;
    file->key = key;
    return 0;
}

// False when the index or packet points past the end of a truncated file.
static int data_in_file(const SourceFile *file, int64_t pos, int size) {
    if (file->fmt == NULL || file->fmt->pb == NULL) return 1;
    int64_t fileSize = avio_size(file->fmt->pb);
    if (fileSize <= 0 || pos < 0) return 1;
    if (pos >= fileSize) return 0;
    if (size > 0 && pos + (int64_t)size > fileSize) return 0;
    return 1;
}

// How far the stamps of decoded pictures lie behind the index times: the first video packet's
// display time minus its index time. Zero when the index holds display times.
static int64_t index_delay(SourceFile *file, AVStream *stream) {
    (void)stream;
    AVPacket *packet = av_packet_alloc();
    if (packet == NULL) return 0;
    int64_t delay = 0;
    while (av_read_frame(file->fmt, packet) >= 0) {
        if (packet->stream_index == file->video) {
            if (packet->pts != AV_NOPTS_VALUE && packet->pts >= file->pts[0]) delay = packet->pts - file->pts[0];
            av_packet_unref(packet);
            break;
        }
        av_packet_unref(packet);
    }
    av_packet_free(&packet);
    return delay;
}

static int timeline_from_index(SourceFile *file, AVStream *stream) {
    int entries = avformat_index_get_entries_count(stream);
    if (entries <= 0) return -1;
    if (grow_timeline(file, entries) != 0) return -1;
    int count = 0;
    int64_t previous = INT64_MIN;
    int backward = 0;
    int clipped = 0;
    for (int i = 0; i < entries; i++) {
        const AVIndexEntry *entry = avformat_index_get_entry(stream, i);
        if (entry == NULL) return -1;
        if (entry->flags & AVINDEX_DISCARD_FRAME) continue;
        // An MP4 moov can list samples whose bytes sit past a truncated mdat.
        if (!data_in_file(file, entry->pos, entry->size)) {
            clipped++;
            continue;
        }
        if (entry->timestamp < previous) backward++;
        previous = entry->timestamp;
        file->pts[count] = entry->timestamp;
        file->key[count] = (entry->flags & AVINDEX_KEYFRAME) ? 1 : 0;
        count++;
    }
    if (count == 0 || backward > 0) return -1;
    int64_t firstGap = count > 1 ? file->pts[1] - file->pts[0] : 1;
    if (firstGap <= 0) firstGap = 1;
    int big = 0;
    for (int i = 1; i < count; i++) {
        int64_t gap = file->pts[i] - file->pts[i - 1];
        if (gap > firstGap * 2 + firstGap / 2) big++;
    }
    // A keyframe-only index steps by a whole GOP. Read the packets instead.
    if (big * 2 > count) return -1;
    int64_t declared = stream->nb_frames;
    // A complete index on a truncated file is shorter than nb_frames / duration.
    // Keep it; falling back to a packet scan would only rediscover the same cut.
    if (!clipped && declared > 0 && count < declared) return -1;
    // Matroska often indexes only the keyframes it has seen so far, sometimes just
    // the first. When the index holds far fewer pictures than duration times rate,
    // read the packets instead.
    double seconds = stream->duration != AV_NOPTS_VALUE && stream->duration > 0
        ? (double)stream->duration * av_q2d(stream->time_base)
        : (file->fmt->duration > 0 ? (double)file->fmt->duration / AV_TIME_BASE : 0);
    double rate = av_q2d(av_guess_frame_rate(file->fmt, stream, NULL));
    if (!clipped && seconds > 0 && rate > 0 && count < 0.9 * seconds * rate) return -1;
    file->count = count;
    file->clipped = clipped > 0;
    file->packed = index_looks_packed(stream);
    file->ptsDelay = index_delay(file, stream);
    return 0;
}

typedef struct {
    int64_t pts;
    int32_t order;
    uint8_t key;
} Stamp;

static int stamp_compare(const void *left, const void *right) {
    const Stamp *a = left;
    const Stamp *b = right;
    if (a->pts < b->pts) return -1;
    if (a->pts > b->pts) return 1;
    if (a->order < b->order) return -1;
    if (a->order > b->order) return 1;
    return 0;
}

static int timeline_from_packets(SourceFile *file, AVStream *stream) {
    (void)stream;
    int capacity = 4096;
    Stamp *stamps = av_malloc((size_t)capacity * sizeof(Stamp));
    AVPacket *packet = av_packet_alloc();
    if (stamps == NULL || packet == NULL) {
        av_free(stamps);
        av_packet_free(&packet);
        return -1;
    }
    int count = 0;
    while (av_read_frame(file->fmt, packet) >= 0) {
        if (packet->stream_index != file->video) {
            av_packet_unref(packet);
            continue;
        }
        if (count == capacity) {
            capacity *= 2;
            Stamp *grown = av_realloc(stamps, (size_t)capacity * sizeof(Stamp));
            if (grown == NULL) {
                av_free(stamps);
                av_packet_free(&packet);
                return -1;
            }
            stamps = grown;
        }
        if ((packet->flags & AV_PKT_FLAG_CORRUPT)
            || !data_in_file(file, packet->pos, packet->size)) {
            file->clipped = 1;
            av_packet_unref(packet);
            continue;
        }
        stamps[count].pts = packet->pts == AV_NOPTS_VALUE ? packet->dts : packet->pts;
        stamps[count].order = count;
        stamps[count].key = (packet->flags & AV_PKT_FLAG_KEY) ? 1 : 0;
        if (packet->size > 0 && packet->size <= 16) file->packed++;
        count++;
        av_packet_unref(packet);
    }
    av_packet_free(&packet);
    if (count == 0) {
        av_free(stamps);
        return -1;
    }
    qsort(stamps, (size_t)count, sizeof(Stamp), stamp_compare);
    if (grow_timeline(file, count) != 0) {
        av_free(stamps);
        return -1;
    }
    for (int i = 0; i < count; i++) {
        file->pts[i] = stamps[i].pts;
        file->key[i] = stamps[i].key;
    }
    av_free(stamps);
    file->count = count;
    // Reuse packed as the tiny-packet count, then turn it into a flag.
    file->packed = count >= 20 && file->packed * 4 > count;
    return 0;
}

// VideoToolbox pictures only: a stream it cannot decode fails its first picture instead of switching decoders.
static enum AVPixelFormat pick_videotoolbox(AVCodecContext *dec, const enum AVPixelFormat *formats) {
    (void)dec;
    for (; *formats != AV_PIX_FMT_NONE; formats++) {
        if (*formats == AV_PIX_FMT_VIDEOTOOLBOX) return *formats;
    }
    return AV_PIX_FMT_NONE;
}

static int open_decoder(SourceFile *file, AVStream *stream, int hardware, char *error, int errorLength) {
    const AVCodec *codec = avcodec_find_decoder(stream->codecpar->codec_id);
    if (codec == NULL) {
        set_error(error, errorLength, "für dieses Bild gibt es keinen Decoder");
        return -1;
    }
    if (hardware) {
        int supported = 0;
        for (int i = 0;; i++) {
            const AVCodecHWConfig *config = avcodec_get_hw_config(codec, i);
            if (config == NULL) break;
            if (config->device_type == AV_HWDEVICE_TYPE_VIDEOTOOLBOX && (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) supported = 1;
        }
        if (!supported) {
            char text[128];
            snprintf(text, sizeof text, "VideoToolbox dekodiert %s nicht", codec->name);
            set_error(error, errorLength, text);
            return -1;
        }
    }
    file->dec = avcodec_alloc_context3(codec);
    if (file->dec == NULL) {
        set_error(error, errorLength, "Decoder startet nicht");
        return -1;
    }
    int status = avcodec_parameters_to_context(file->dec, stream->codecpar);
    if (status < 0) {
        set_status(error, errorLength, status, "Decoder startet nicht");
        return -1;
    }
    file->dec->pkt_timebase = stream->time_base;
    // One thread. Frame threading would add pictures the index count does not expect.
    file->dec->thread_count = 1;
    file->dec->export_side_data |= AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS;
    if (hardware) {
        status = av_hwdevice_ctx_create(&file->dec->hw_device_ctx, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, NULL, NULL, 0);
        if (status < 0) {
            set_status(error, errorLength, status, "VideoToolbox startet nicht");
            return -1;
        }
        file->dec->get_format = pick_videotoolbox;
    }
    if (file->packed) {
        // Coded order, then a one-frame I/P delay in decode_one, so a seek
        // emits the same display order as a sequential read.
        file->dec->flags |= AV_CODEC_FLAG_LOW_DELAY;
        file->dec->has_b_frames = 0;
    }
    status = avcodec_open2(file->dec, codec, NULL);
    if (status < 0) {
        set_status(error, errorLength, status, "Decoder startet nicht");
        return -1;
    }
    if (stream->codecpar->codec_id == AV_CODEC_ID_MPEG4) {
        const AVBitStreamFilter *filter = av_bsf_get_by_name("mpeg4_unpack_bframes");
        if (filter != NULL && av_bsf_alloc(filter, &file->bsf) == 0) {
            int copy = avcodec_parameters_copy(file->bsf->par_in, stream->codecpar);
            file->bsf->time_base_in = stream->time_base;
            if (copy < 0 || av_bsf_init(file->bsf) < 0) {
                av_bsf_free(&file->bsf);
            }
        }
    }
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(file->dec->pix_fmt);
    file->bits = desc != NULL && desc->comp[0].depth > 0 ? desc->comp[0].depth : 8;
    file->width = file->dec->width > 0 ? file->dec->width : stream->codecpar->width;
    file->height = file->dec->height > 0 ? file->dec->height : stream->codecpar->height;
    file->packet = av_packet_alloc();
    file->frame = av_frame_alloc();
    if (file->packet == NULL || file->frame == NULL) {
        set_error(error, errorLength, "Decoder startet nicht");
        return -1;
    }
    return 0;
}

static int arrive(SourceFile *file, int index);
static int clip_unreadable_tail(SourceFile *file);

SourceFile *source_open(const char *path, char *error, int errorLength) {
    silence_logs();
    SourceFile *file = av_mallocz(sizeof(SourceFile));
    if (file == NULL) {
        set_error(error, errorLength, "Film lässt sich nicht öffnen");
        return NULL;
    }
    file->video = -1;
    file->nextIndex = -1;
    int status = avformat_open_input(&file->fmt, path, NULL, NULL);
    if (status < 0) {
        set_status(error, errorLength, status, "Film lässt sich nicht öffnen");
        source_close(file);
        return NULL;
    }
    status = avformat_find_stream_info(file->fmt, NULL);
    if (status < 0) {
        set_status(error, errorLength, status, "Film lässt sich nicht öffnen");
        source_close(file);
        return NULL;
    }
    file->video = av_find_best_stream(file->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (file->video < 0) {
        set_error(error, errorLength, "kein Bild in der Datei");
        source_close(file);
        return NULL;
    }
    AVStream *stream = file->fmt->streams[file->video];
    file->timeBase = stream->time_base.num > 0 && stream->time_base.den > 0
        ? stream->time_base
        : (AVRational){1, 25};
    if (timeline_from_index(file, stream) != 0) {
        av_freep(&file->pts);
        av_freep(&file->key);
        file->count = 0;
        if (timeline_from_packets(file, stream) != 0) {
            set_error(error, errorLength, "keine Bilder in der Datei");
            source_close(file);
            return NULL;
        }
    }
    if (open_decoder(file, stream, 0, error, errorLength) != 0) {
        source_close(file);
        return NULL;
    }
    if (file->clipped && clip_unreadable_tail(file) != 0) {
        set_error(error, errorLength, "keine Bilder in der Datei");
        source_close(file);
        return NULL;
    }
    // The rate is a summary for display. Frame times are the stamps in `pts`, so a gap or a
    // variable rate never bends them: mean rate = intervals / time from first to last picture.
    int64_t span = file->count >= 2 ? file->pts[file->count - 1] - file->pts[0] : 0;
    if (span > 0) {
        file->fps = (double)(file->count - 1) / ((double)span * av_q2d(file->timeBase));
    } else {
        AVRational rate = av_guess_frame_rate(file->fmt, stream, NULL);
        file->fps = av_q2d(rate);
        if (!(file->fps > 0)) file->fps = 25;
    }
    for (unsigned i = 0; i < file->fmt->nb_streams; i++) {
        if (file->fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) file->audioCount++;
    }
    return file;
}


static SourceFile *open_fast(const char *path, int hardware, char *error, int errorLength) {
    silence_logs();
    SourceFile *file = av_mallocz(sizeof(SourceFile));
    if (file == NULL) {
        set_error(error, errorLength, "Film lässt sich nicht öffnen");
        return NULL;
    }
    file->video = -1;
    file->nextIndex = -1;
    file->fast = 1;
    int status = avformat_open_input(&file->fmt, path, NULL, NULL);
    if (status < 0) {
        set_status(error, errorLength, status, "Film lässt sich nicht öffnen");
        source_close(file);
        return NULL;
    }
    status = avformat_find_stream_info(file->fmt, NULL);
    if (status < 0) {
        set_status(error, errorLength, status, "Film lässt sich nicht öffnen");
        source_close(file);
        return NULL;
    }
    file->video = av_find_best_stream(file->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (file->video < 0) {
        set_error(error, errorLength, "kein Bild in der Datei");
        source_close(file);
        return NULL;
    }
    AVStream *stream = file->fmt->streams[file->video];
    file->timeBase = stream->time_base.num > 0 && stream->time_base.den > 0
        ? stream->time_base
        : (AVRational){1, 25};
    AVRational rate = stream->avg_frame_rate;
    if (rate.num <= 0 || rate.den <= 0) rate = stream->r_frame_rate;
    if (rate.num <= 0 || rate.den <= 0) rate = av_guess_frame_rate(file->fmt, stream, NULL);
    if (rate.num <= 0 || rate.den <= 0) rate = (AVRational){25, 1};
    file->frameRate = rate;
    file->fps = av_q2d(rate);
    if (!(file->fps > 0)) {
        file->frameRate = (AVRational){25, 1};
        file->fps = 25;
    }
    file->startPts = stream->start_time != AV_NOPTS_VALUE ? stream->start_time : 0;
    if (stream->nb_frames > 0) {
        file->count = (int)stream->nb_frames;
    } else {
        double seconds = 0;
        if (stream->duration != AV_NOPTS_VALUE && stream->duration > 0) {
            seconds = (double)stream->duration * av_q2d(stream->time_base);
        } else if (file->fmt->duration > 0) {
            seconds = (double)file->fmt->duration / AV_TIME_BASE;
        }
        if (seconds > 0 && file->fps > 0) {
            int frames = (int)llround(seconds * file->fps);
            file->count = frames > 0 ? frames : 0;
        }
    }
    if (open_decoder(file, stream, hardware, error, errorLength) != 0) {
        source_close(file);
        return NULL;
    }
    for (unsigned i = 0; i < file->fmt->nb_streams; i++) {
        if (file->fmt->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) file->audioCount++;
    }
    return file;
}

SourceFile *source_open_fast(const char *path, char *error, int errorLength) {
    return open_fast(path, 0, error, errorLength);
}

SourceFile *source_open_videotoolbox(const char *path, char *error, int errorLength) {
    return open_fast(path, 1, error, errorLength);
}

void source_close(SourceFile *file) {
    if (file == NULL) return;
    sws_freeContext(file->sws);
    av_free(file->qp);
    av_freep(&file->rgb);
    av_frame_free(&file->reorderHeld);
    av_frame_free(&file->held);
    av_frame_free(&file->frame);
    for (int i = 0; i < file->bsfQueued; i++) av_packet_free(&file->bsfQueue[i]);
    av_packet_free(&file->pending);
    av_bsf_free(&file->bsf);
    av_packet_free(&file->packet);
    avcodec_free_context(&file->dec);
    avformat_close_input(&file->fmt);
    av_freep(&file->pts);
    av_freep(&file->key);
    av_free(file);
}

const char *source_error(const SourceFile *file) {
    return file != NULL ? file->error : "Film fehlt";
}

int source_width(const SourceFile *file) { return file->width; }
int source_height(const SourceFile *file) { return file->height; }
int source_count(const SourceFile *file) { return file->count; }
int source_bits(const SourceFile *file) { return file->bits; }
double source_fps(const SourceFile *file) { return file->fps; }

int source_clipped(const SourceFile *file) { return file != NULL ? file->clipped : 0; }

int source_declared(const SourceFile *file) {
    if (file == NULL || file->fmt == NULL || file->video < 0) return 0;
    int64_t declared = file->fmt->streams[file->video]->nb_frames;
    return declared > 0 && declared < INT32_MAX ? (int)declared : 0;
}

const char *source_codec(const SourceFile *file) {
    if (file == NULL || file->fmt == NULL || file->video < 0) return "";
    return avcodec_get_name(file->fmt->streams[file->video]->codecpar->codec_id);
}

static int64_t fast_pts(const SourceFile *file, int index) {
    AVRational rate = file->frameRate;
    if (rate.num <= 0 || rate.den <= 0) rate = (AVRational){25, 1};
    return file->startPts + av_rescale_q((int64_t)index, av_inv_q(rate), file->timeBase);
}

int source_time(const SourceFile *file, int index, int64_t *value, int32_t *timescale) {
    if (index < 0 || index >= file->count) return -1;
    int64_t pts = file->fast || file->pts == NULL ? fast_pts(file, index) : file->pts[index];
    *value = pts * (int64_t)file->timeBase.num;
    *timescale = file->timeBase.den > 0 ? file->timeBase.den : 1;
    return 0;
}

// Container duration in seconds. Matroska often leaves the stream duration unset.
static double container_seconds(const SourceFile *file) {
    if (file == NULL || file->fmt == NULL) return 0;
    if (file->video >= 0) {
        AVStream *stream = file->fmt->streams[file->video];
        if (stream != NULL && stream->duration != AV_NOPTS_VALUE && stream->duration > 0) {
            return (double)stream->duration * av_q2d(stream->time_base);
        }
    }
    if (file->fmt->duration > 0) {
        return (double)file->fmt->duration / (double)AV_TIME_BASE;
    }
    return 0;
}

// The MKV header of a 2/1 low file often keeps the master's frame rate
// (`-fps_mode passthrough`). When the catalog has an authoritative frame
// count, pick the rational (header, header/2, or a standard rate such as
// 25/1) whose implied count is closest to that. A short packet-step would
// drift on 29.97 files, because Matroska rounds those to 33/34 ms.
static void snap_fast_rate(SourceFile *file, int count) {
    if (file == NULL || !file->fast || count < 1) return;
    double seconds = container_seconds(file);
    if (!(seconds > 0)) return;
    AVRational header = file->frameRate;
    if (header.num <= 0 || header.den <= 0) header = (AVRational){25, 1};

    AVRational raw[] = {
        header,
        av_mul_q(header, (AVRational){1, 2}),
        av_mul_q(header, (AVRational){1, 3}),
        {24, 1}, {25, 1}, {30, 1}, {50, 1}, {60, 1},
        {24000, 1001}, {30000, 1001}, {60000, 1001}, {120000, 1001},
    };
    AVRational best = header;
    double bestErr = 1e300;
    for (size_t i = 0; i < sizeof raw / sizeof raw[0]; i++) {
        int num = raw[i].num, den = raw[i].den;
        if (num <= 0 || den <= 0) continue;
        av_reduce(&num, &den, num, den, INT_MAX);
        AVRational cand = {num, den};
        double fps = av_q2d(cand);
        if (!(fps > 0)) continue;
        double err = fabs(seconds * fps - (double)count);
        if (err < bestErr) {
            bestErr = err;
            best = cand;
        }
    }
    // More than 2 % off is not a plausible rate; keep the header.
    if (bestErr > 0.02 * (double)count) return;
    file->frameRate = best;
    file->fps = av_q2d(best);
}

int source_set_count(SourceFile *file, int count) {
    if (file == NULL || !file->fast || count < 1) return -1;
    file->count = count;
    snap_fast_rate(file, count);
    return 0;
}

static void drop_held(SourceFile *file) {
    if (file->held != NULL) av_frame_unref(file->held);
    file->heldReady = 0;
    if (file->reorderHeld != NULL) av_frame_unref(file->reorderHeld);
    file->reorderReady = 0;
}

static void drop_bsf_queue(SourceFile *file) {
    for (int i = 0; i < file->bsfQueued; i++) av_packet_free(&file->bsfQueue[i]);
    file->bsfQueued = 0;
    if (file->pending != NULL) av_packet_unref(file->pending);
}

static int bsf_drain(SourceFile *file) {
    if (file->bsf == NULL) return 0;
    while (file->bsfQueued < 4) {
        AVPacket *pkt = av_packet_alloc();
        if (pkt == NULL) return AVERROR(ENOMEM);
        int status = av_bsf_receive_packet(file->bsf, pkt);
        if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) {
            av_packet_free(&pkt);
            return 0;
        }
        if (status < 0) {
            av_packet_free(&pkt);
            return status;
        }
        file->bsfQueue[file->bsfQueued++] = pkt;
    }
    return 0;
}

static int bsf_take(SourceFile *file, AVPacket *pkt) {
    if (file->bsf == NULL) return avcodec_send_packet(file->dec, pkt);
    int status = bsf_drain(file);
    if (status < 0) return status;
    status = av_bsf_send_packet(file->bsf, pkt);
    if (status == AVERROR(EAGAIN)) {
        status = bsf_drain(file);
        if (status < 0) return status;
        status = av_bsf_send_packet(file->bsf, pkt);
    }
    if (status < 0) return status;
    return bsf_drain(file);
}

static int read_video_packet(SourceFile *file) {
    if (file->pending != NULL && file->pending->size > 0) {
        av_packet_unref(file->packet);
        av_packet_move_ref(file->packet, file->pending);
        return 0;
    }
    for (;;) {
        int read = av_read_frame(file->fmt, file->packet);
        if (read == AVERROR_EOF) {
            file->inputEOF = 1;
            return AVERROR_EOF;
        }
        if (read < 0) return read;
        if (file->packet->stream_index == file->video) return 0;
        av_packet_unref(file->packet);
    }
}

static int feed_decoder(SourceFile *file) {
    if (file->bsfQueued > 0) {
        int status = avcodec_send_packet(file->dec, file->bsfQueue[0]);
        if (status == AVERROR(EAGAIN)) return status;
        av_packet_free(&file->bsfQueue[0]);
        for (int i = 1; i < file->bsfQueued; i++) file->bsfQueue[i - 1] = file->bsfQueue[i];
        file->bsfQueued--;
        return status;
    }
    if (file->inputEOF) {
        if (file->bsf != NULL) {
            int status = av_bsf_send_packet(file->bsf, NULL);
            if (status < 0 && status != AVERROR_EOF) return status;
            status = bsf_drain(file);
            if (status < 0) return status;
            if (file->bsfQueued > 0) return feed_decoder(file);
        }
        return avcodec_send_packet(file->dec, NULL);
    }
    int status = read_video_packet(file);
    if (status == AVERROR_EOF) return feed_decoder(file);
    if (status < 0) return status;
    int size = file->packet->size;
    int key = (file->packet->flags & AV_PKT_FLAG_KEY) ? 1 : 0;
    status = bsf_take(file, file->packet);
    av_packet_unref(file->packet);
    if (status < 0) return status;
    // Packed MPEG-4: the B-frame of a packed pair is only emitted after the
    // following empty N_VOP reaches the unpack filter. Pull that now so the
    // decoder sees both pictures together and can output them in display order.
    if (file->packed && file->bsf != NULL && !key && size > 16) {
        status = read_video_packet(file);
        if (status == 0) {
            if (file->packet->size <= 16 && !(file->packet->flags & AV_PKT_FLAG_KEY)) {
                status = bsf_take(file, file->packet);
                av_packet_unref(file->packet);
                if (status < 0) return status;
            } else {
                if (file->pending == NULL) file->pending = av_packet_alloc();
                if (file->pending == NULL) return AVERROR(ENOMEM);
                av_packet_unref(file->pending);
                av_packet_move_ref(file->pending, file->packet);
            }
        } else if (status != AVERROR_EOF) {
            return status;
        }
    }
    if (file->bsf != NULL) return feed_decoder(file);
    return 0;
}

static int64_t decoded_stamp(const AVFrame *frame) {
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE) return frame->best_effort_timestamp;
    if (frame->pts != AV_NOPTS_VALUE) return frame->pts;
    return frame->pkt_dts;
}

// Display index of a decoded picture when the stream stamps pictures with the
// same ticks as the timeline. Packed MPEG-4 often puts a neighbour's stamp on
// the frame, so callers must not trust this on a packed file.
static int display_index(const SourceFile *file, const AVFrame *frame) {
    int64_t ts = decoded_stamp(frame);
    if (ts == AV_NOPTS_VALUE) return -1;
    ts -= file->ptsDelay;
    if (file->pts != NULL && file->count > 0) {
        if (ts >= 0 && ts < file->count && file->pts[ts] == ts) return (int)ts;
        int lo = 0, hi = file->count - 1;
        while (lo <= hi) {
            int mid = lo + (hi - lo) / 2;
            if (file->pts[mid] == ts) return mid;
            if (file->pts[mid] < ts) lo = mid + 1;
            else hi = mid - 1;
        }
    }
    if (ts >= 0 && ts < file->count) return (int)ts;
    return -1;
}

static int decode_coded(SourceFile *file, AVFrame *frame) {
    if (file->heldReady && file->held != NULL) {
        av_frame_unref(frame);
        av_frame_move_ref(frame, file->held);
        file->heldReady = 0;
        return 0;
    }
    for (;;) {
        int got = avcodec_receive_frame(file->dec, frame);
        if (got == 0) {
            file->statDecoded++;
            return 0;
        }
        if (got != AVERROR(EAGAIN)) return got;
        int sent = feed_decoder(file);
        if (sent < 0 && sent != AVERROR(EAGAIN) && sent != AVERROR_EOF) return sent;
    }
}

// True once a packet is at or past the index time of the wanted keyframe.
// MP4 with B-frames indexes decode times, so either stamp may be the one that matches.
static int reaches(const AVPacket *packet, int64_t target) {
    if (packet->dts == AV_NOPTS_VALUE && packet->pts == AV_NOPTS_VALUE) return 1;
    return (packet->dts != AV_NOPTS_VALUE && packet->dts >= target)
        || (packet->pts != AV_NOPTS_VALUE && packet->pts >= target);
}

// Recreate the MPEG-4 decoder and unpacker so a GOP we just peeked at
// cannot leak residuals into an earlier GOP after we step back.
// Packed MPEG-4 after unpack: the decoder emits I, P, B (coded order).
// Hold each I/P until the next I/P; a B in between is shown first. That is
// the same display order as a sequential read from the start of the file.
static int decode_one(SourceFile *file, AVFrame *frame) {
    // A frame already in display order, stored by position() or position_fast().
    if (file->heldReady && file->held != NULL) {
        av_frame_unref(frame);
        av_frame_move_ref(frame, file->held);
        file->heldReady = 0;
        return 0;
    }
    if (!file->packed) return decode_coded(file, frame);
    for (;;) {
        int status = decode_coded(file, frame);
        if (status < 0) {
            if (file->reorderReady && (status == AVERROR_EOF || status == AVERROR(EPIPE))) {
                av_frame_unref(frame);
                av_frame_move_ref(frame, file->reorderHeld);
                file->reorderReady = 0;
                return 0;
            }
            return status;
        }
        if (frame->pict_type == AV_PICTURE_TYPE_B) return 0;
        if (file->reorderReady) {
            AVFrame *tmp = av_frame_alloc();
            if (tmp == NULL) return AVERROR(ENOMEM);
            av_frame_move_ref(tmp, frame);
            av_frame_move_ref(frame, file->reorderHeld);
            av_frame_move_ref(file->reorderHeld, tmp);
            av_frame_free(&tmp);
            return 0;
        }
        if (file->reorderHeld == NULL) {
            file->reorderHeld = av_frame_alloc();
            if (file->reorderHeld == NULL) return AVERROR(ENOMEM);
        }
        av_frame_unref(file->reorderHeld);
        av_frame_move_ref(file->reorderHeld, frame);
        file->reorderReady = 1;
    }
}

static int reset_mpeg_decoder(SourceFile *file) {
    if (file->fmt == NULL || file->video < 0) return AVERROR(EINVAL);
    AVStream *stream = file->fmt->streams[file->video];
    avcodec_free_context(&file->dec);
    drop_bsf_queue(file);
    av_bsf_free(&file->bsf);
    const AVCodec *codec = avcodec_find_decoder(stream->codecpar->codec_id);
    if (codec == NULL) return AVERROR_DECODER_NOT_FOUND;
    file->dec = avcodec_alloc_context3(codec);
    if (file->dec == NULL) return AVERROR(ENOMEM);
    int status = avcodec_parameters_to_context(file->dec, stream->codecpar);
    if (status < 0) return status;
    file->dec->pkt_timebase = stream->time_base;
    file->dec->thread_count = 1;
    file->dec->export_side_data |= AV_CODEC_EXPORT_DATA_VIDEO_ENC_PARAMS;
    if (file->packed) {
        file->dec->flags |= AV_CODEC_FLAG_LOW_DELAY;
        file->dec->has_b_frames = 0;
    }
    status = avcodec_open2(file->dec, codec, NULL);
    if (status < 0) return status;
    if (stream->codecpar->codec_id == AV_CODEC_ID_MPEG4) {
        const AVBitStreamFilter *filter = av_bsf_get_by_name("mpeg4_unpack_bframes");
        if (filter != NULL && av_bsf_alloc(filter, &file->bsf) == 0) {
            int copy = avcodec_parameters_copy(file->bsf->par_in, stream->codecpar);
            file->bsf->time_base_in = stream->time_base;
            if (copy < 0 || av_bsf_init(file->bsf) < 0) av_bsf_free(&file->bsf);
        }
    }
    return 0;
}

static int position(SourceFile *file, int index) {
    int key = index;
    while (key > 0 && file->key[key] == 0) key--;
    int status = av_seek_frame(file->fmt, file->video, file->pts[key], AVSEEK_FLAG_BACKWARD);
    if (status < 0) return status;
    avformat_flush(file->fmt);
    avcodec_flush_buffers(file->dec);
    if (file->bsf != NULL) av_bsf_flush(file->bsf);
    drop_bsf_queue(file);
    file->inputEOF = 0;
    drop_held(file);
    // A backward seek can land on the keyframe before the wanted one, a whole GOP early.
    // Skip packets until the wanted keyframe, or every frame after it is off by that GOP.
    for (;;) {
        status = av_read_frame(file->fmt, file->packet);
        if (status < 0) return status;
        if (file->packet->stream_index == file->video
            && (file->packet->flags & AV_PKT_FLAG_KEY)
            && reaches(file->packet, file->pts[key])) break;
        av_packet_unref(file->packet);
    }
    status = bsf_take(file, file->packet);
    av_packet_unref(file->packet);
    if (status < 0) return status;
    if (file->bsf != NULL) {
        status = feed_decoder(file);
        if (status < 0 && status != AVERROR(EAGAIN)) return status;
    }
    status = decode_one(file, file->frame);
    if (status < 0) return status;
    int shown = key;
    if (!file->packed) {
        int display = display_index(file, file->frame);
        if (display >= 0) shown = display;
    }
    if (shown > index && key > 0) {
        av_frame_unref(file->frame);
        int prev = key - 1;
        while (prev > 0 && file->key[prev] == 0) prev--;
        if (prev != key) {
            // The I-frame of this GOP displays after `index`; the picture still
            // belongs to the previous GOP. Restart from that key.
            key = prev;
            status = av_seek_frame(file->fmt, file->video, file->pts[key], AVSEEK_FLAG_BACKWARD);
            if (status < 0) return status;
            avformat_flush(file->fmt);
            status = reset_mpeg_decoder(file);
            if (status < 0) return status;
            file->inputEOF = 0;
            drop_held(file);
            for (;;) {
                status = av_read_frame(file->fmt, file->packet);
                if (status < 0) return status;
                if (file->packet->stream_index == file->video
                    && (file->packet->flags & AV_PKT_FLAG_KEY)
                    && reaches(file->packet, file->pts[key])) break;
                av_packet_unref(file->packet);
            }
            status = bsf_take(file, file->packet);
            av_packet_unref(file->packet);
            if (status < 0) return status;
            if (file->bsf != NULL) {
                status = feed_decoder(file);
                if (status < 0 && status != AVERROR(EAGAIN)) return status;
            }
            status = decode_one(file, file->frame);
            if (status < 0) return status;
            shown = key;
            if (!file->packed) {
                int display = display_index(file, file->frame);
                if (display >= 0) shown = display;
            }
        }
    }
    if (shown > index) shown = key;
    if (shown == index) {
        if (file->held == NULL) file->held = av_frame_alloc();
        if (file->held == NULL) {
            av_frame_unref(file->frame);
            return AVERROR(ENOMEM);
        }
        av_frame_unref(file->held);
        av_frame_move_ref(file->held, file->frame);
        file->heldReady = 1;
        file->nextIndex = index;
        file->positioned = 1;
        return 0;
    }
    av_frame_unref(file->frame);
    for (int i = 0; i < index - shown - 1; i++) {
        status = decode_one(file, file->frame);
        if (status < 0) return status;
        av_frame_unref(file->frame);
    }
    file->nextIndex = index;
    file->positioned = 1;
    return 0;
}

// swscale's own default is BT.601 whatever the stream says. The matrix comes from the stream: BT.709 and BT.601
// (BT.470BG and SMPTE 170M) as tagged, BT.2020 and SMPTE 240M too. Untagged pictures follow the size, as players do:
// BT.709 from 720 lines or 1280 columns up, BT.601 below. The range is the stream's (limited unless tagged full).
static int matrix_for(const AVFrame *frame) {
    switch (frame->colorspace) {
    case AVCOL_SPC_BT709: return SWS_CS_ITU709;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M: return SWS_CS_ITU601;
    case AVCOL_SPC_SMPTE240M: return SWS_CS_SMPTE240M;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL: return SWS_CS_BT2020;
    default: return frame->height >= 720 || frame->width >= 1280 ? SWS_CS_ITU709 : SWS_CS_ITU601;
    }
}

// Converts the window x, y, w, h of the picture (the whole picture when w or h is 0). A window that does not start
// at 0, 0 needs a planar format and a start on the chroma grid.
static int convert(SourceFile *file, const AVFrame *frame, int x, int y, int w, int h, float *rgb, int capacity, int *width, int *height) {
    if (w <= 0 || h <= 0) {
        x = 0;
        y = 0;
        w = frame->width;
        h = frame->height;
    }
    *width = w;
    *height = h;
    if (w <= 0 || h <= 0) return -1;
    if (x < 0 || y < 0 || x + w > frame->width || y + h > frame->height) {
        snprintf(file->error, sizeof file->error, "Ausschnitt %dx%d bei (%d, %d) liegt nicht im Bild %dx%d", w, h, x, y, frame->width, frame->height);
        return -1;
    }
    if (capacity < w * h * 3) {
        snprintf(file->error, sizeof file->error, "Bildpuffer ist zu klein");
        return -1;
    }
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get((enum AVPixelFormat)frame->format);
    const uint8_t *data[4] = { frame->data[0], frame->data[1], frame->data[2], frame->data[3] };
    if (x != 0 || y != 0) {
        if (desc == NULL || !(desc->flags & AV_PIX_FMT_FLAG_PLANAR)
            || (x & ((1 << desc->log2_chroma_w) - 1)) || (y & ((1 << desc->log2_chroma_h) - 1))) {
            snprintf(file->error, sizeof file->error, "Ausschnitt bei (%d, %d) passt nicht zum Pixelformat", x, y);
            return -1;
        }
        for (int c = 0; c < desc->nb_components; c++) {
            const AVComponentDescriptor *comp = &desc->comp[c];
            int chroma = (c == 1 || c == 2) && !(desc->flags & AV_PIX_FMT_FLAG_RGB);
            int sx = chroma ? x >> desc->log2_chroma_w : x;
            int sy = chroma ? y >> desc->log2_chroma_h : y;
            data[comp->plane] = frame->data[comp->plane] + (ptrdiff_t)sy * frame->linesize[comp->plane] + (ptrdiff_t)sx * comp->step;
        }
    }
    int bits = desc != NULL && desc->comp[0].depth > 8 ? 16 : 8;
    enum AVPixelFormat dest = bits > 8 ? AV_PIX_FMT_RGB48LE : AV_PIX_FMT_RGB24;
    int pixelBytes = bits > 8 ? 6 : 3;
    int matrix = matrix_for(frame);
    int range = frame->color_range == AVCOL_RANGE_JPEG ? 1 : 0;
    if (file->sws == NULL || file->swsFormat != frame->format || file->swsWidth != w || file->swsHeight != h || file->swsBits != bits
        || file->swsMatrix != matrix || file->swsRange != range) {
        sws_freeContext(file->sws);
        file->sws = sws_getContext(
            w, h, (enum AVPixelFormat)frame->format,
            w, h, dest,
            SWS_BILINEAR, NULL, NULL, NULL
        );
        file->swsFormat = frame->format;
        file->swsWidth = w;
        file->swsHeight = h;
        file->swsBits = bits;
        file->swsMatrix = matrix;
        file->swsRange = range;
        if (file->sws == NULL) {
            snprintf(file->error, sizeof file->error, "Farbwandlung startet nicht");
            return -1;
        }
        if (!(desc != NULL && (desc->flags & AV_PIX_FMT_FLAG_RGB))) {
            sws_setColorspaceDetails(file->sws, sws_getCoefficients(matrix), range, sws_getCoefficients(SWS_CS_DEFAULT), 1,
                                     0, 1 << 16, 1 << 16);
        }
    }
    int bytes = w * h * pixelBytes;
    if (file->rgbBytes < bytes) {
        uint8_t *grown = av_realloc(file->rgb, (size_t)bytes);
        if (grown == NULL) {
            snprintf(file->error, sizeof file->error, "Bildpuffer fehlt");
            return -1;
        }
        file->rgb = grown;
        file->rgbBytes = bytes;
    }
    uint8_t *planes[4] = { file->rgb, NULL, NULL, NULL };
    int stride[4] = { w * pixelBytes, 0, 0, 0 };
    sws_scale(file->sws, data, frame->linesize, 0, h, planes, stride);
    int plane = w * h;
    if (bits > 8) {
        const uint16_t *sample = (const uint16_t *)file->rgb;
        for (int i = 0; i < plane; i++) {
            rgb[i] = (float)sample[i * 3] / 65535.0f;
            rgb[plane + i] = (float)sample[i * 3 + 1] / 65535.0f;
            rgb[plane * 2 + i] = (float)sample[i * 3 + 2] / 65535.0f;
        }
    } else {
        const uint8_t *sample = file->rgb;
        for (int i = 0; i < plane; i++) {
            rgb[i] = (float)sample[i * 3] / 255.0f;
            rgb[plane + i] = (float)sample[i * 3 + 1] / 255.0f;
            rgb[plane * 2 + i] = (float)sample[i * 3 + 2] / 255.0f;
        }
    }
    return 0;
}

// Puts the decoder right before `index`. A short step forward decodes through instead of seeking,
// so a film that skips its repeated frames still reads in order.
static int64_t frame_pts(const AVFrame *frame) {
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE) return frame->best_effort_timestamp;
    if (frame->pts != AV_NOPTS_VALUE) return frame->pts;
    return frame->pkt_dts;
}

// Seek backward to the keyframe before the target PTS, then decode forward
// and keep the picture whose PTS is nearest the target. 2/1 files can be
// slightly VFR around an otherwise regular grid (fblend of a 59.94 master),
// so the first PTS at or past the target can be the neighbour.
static int position_fast(SourceFile *file, int index) {
    int64_t target = fast_pts(file, index);
    file->statSeeks++;
    int status = av_seek_frame(file->fmt, file->video, target, AVSEEK_FLAG_BACKWARD);
    if (status < 0) return status;
    avcodec_flush_buffers(file->dec);
    if (file->bsf != NULL) av_bsf_flush(file->bsf);
    drop_bsf_queue(file);
    file->inputEOF = 0;
    drop_held(file);
    AVFrame *prev = av_frame_alloc();
    if (prev == NULL) return AVERROR(ENOMEM);
    int havePrev = 0;
    for (;;) {
        status = decode_one(file, file->frame);
        if (status < 0) {
            // Past the last picture: use it if we have one.
            if (havePrev && (status == AVERROR_EOF || status == AVERROR(EPIPE))) {
                av_frame_unref(file->frame);
                av_frame_move_ref(file->frame, prev);
                av_frame_free(&prev);
                file->nextIndex = index;
                file->positioned = 1;
                return 0;
            }
            av_frame_free(&prev);
            return status;
        }
        int64_t pts = frame_pts(file->frame);
        if (pts == AV_NOPTS_VALUE || pts >= target) {
            if (havePrev && pts != AV_NOPTS_VALUE) {
                int64_t prevPts = frame_pts(prev);
                if (prevPts != AV_NOPTS_VALUE) {
                    int64_t toCur = pts - target;
                    int64_t toPrev = target - prevPts;
                    if (toPrev <= toCur) {
                        // Keep the overshot picture so a following sequential
                        // read (t, t+1) does not skip a frame.
                        if (file->held == NULL) {
                            file->held = av_frame_alloc();
                            if (file->held == NULL) {
                                av_frame_unref(file->frame);
                                av_frame_move_ref(file->frame, prev);
                                av_frame_free(&prev);
                                file->nextIndex = index;
                                file->positioned = 1;
                                return 0;
                            }
                        }
                        av_frame_unref(file->held);
                        av_frame_move_ref(file->held, file->frame);
                        file->heldReady = 1;
                        av_frame_move_ref(file->frame, prev);
                    }
                }
            }
            av_frame_free(&prev);
            file->nextIndex = index;
            file->positioned = 1;
            return 0;
        }
        av_frame_unref(prev);
        av_frame_move_ref(prev, file->frame);
        havePrev = 1;
    }
}

static int arrive(SourceFile *file, int index) {
    if (index < 0 || index >= file->count) {
        snprintf(file->error, sizeof file->error, "Bild %d fehlt", index);
        return -1;
    }
    // 100 covers a training window plus the gap of at most 60 frames between samples from one region.
    if (file->positioned && index > file->nextIndex && index - file->nextIndex <= 100) {
        while (file->nextIndex < index) {
            if (decode_one(file, file->frame) < 0) {
                file->positioned = 0;
                break;
            }
            av_frame_unref(file->frame);
            file->nextIndex++;
        }
    }
    if (!file->positioned || index != file->nextIndex) {
        int status = file->fast ? position_fast(file, index) : position(file, index);
        if (status < 0) {
            file->positioned = 0;
            snprintf(file->error, sizeof file->error, "Bild %d fehlt", index);
            return -1;
        }
        if (file->fast) return 0;
    }
    int status = decode_one(file, file->frame);
    if (status < 0) {
        file->positioned = 0;
        snprintf(file->error, sizeof file->error, "Bild %d fehlt", index);
        return -1;
    }
    return 0;
}

// Drop trailing pictures that the index kept but the decoder cannot produce,
// typically the last open GOP of a truncated file.
static int clip_unreadable_tail(SourceFile *file) {
    while (file->count > 0) {
        if (arrive(file, file->count - 1) == 0) {
            av_frame_unref(file->frame);
            file->positioned = 0;
            file->nextIndex = -1;
            return 0;
        }
        file->error[0] = '\0';
        file->count--;
        file->positioned = 0;
        file->nextIndex = -1;
    }
    return -1;
}

int source_type_from_frame(const AVFrame *frame) {
    switch (frame->pict_type) {
    case AV_PICTURE_TYPE_I: case AV_PICTURE_TYPE_SI: return 0;
    case AV_PICTURE_TYPE_P: case AV_PICTURE_TYPE_SP: case AV_PICTURE_TYPE_S: return 1;
    case AV_PICTURE_TYPE_B: case AV_PICTURE_TYPE_BI: return 2;
    default: return -1;
    }
}

int source_qp_from_frame(enum AVCodecID id, const AVFrame *frame, uint8_t **qp, int *capacity, int *mbWidth, int *mbHeight) {
    int mpeg = id == AV_CODEC_ID_MPEG4 || id == AV_CODEC_ID_MPEG2VIDEO || id == AV_CODEC_ID_MPEG1VIDEO
        || id == AV_CODEC_ID_MSMPEG4V1 || id == AV_CODEC_ID_MSMPEG4V2 || id == AV_CODEC_ID_MSMPEG4V3;
    if (id != AV_CODEC_ID_H264 && !mpeg) return 0;
    const AVFrameSideData *side = av_frame_get_side_data(frame, AV_FRAME_DATA_VIDEO_ENC_PARAMS);
    if (side == NULL || frame->width <= 0 || frame->height <= 0) return -1;
    const AVVideoEncParams *params = (const AVVideoEncParams *)side->data;
    if (mpeg != (params->type == AV_VIDEO_ENC_PARAMS_MPEG2)) return 0;
    int mbw = (frame->width + 15) / 16;
    int mbh = (frame->height + 15) / 16;
    int bytes = mbw * mbh;
    if (*capacity < bytes) {
        uint8_t *grown = av_realloc(*qp, (size_t)bytes);
        if (grown == NULL) return -2;
        *qp = grown;
        *capacity = bytes;
    }
    // Skipped blocks may be missing from the list; they keep the base QP.
    memset(*qp, mpeg ? 0 : params->qp < 0 ? 0 : params->qp > 255 ? 255 : params->qp, (size_t)bytes);
    for (unsigned i = 0; i < params->nb_blocks; i++) {
        const AVVideoBlockParams *block = av_video_enc_params_block(params, i);
        int x = block->src_x / 16, y = block->src_y / 16;
        if (x < 0 || y < 0 || x >= mbw || y >= mbh) continue;
        int value = params->qp + block->delta_qp;
        if (mpeg) value = (int)lround(10.0 + 6.0 * log2(fmax((double)value / 2.0, 1.0)));
        (*qp)[y * mbw + x] = (uint8_t)(value < 0 ? 0 : value > 51 ? 51 : value);
    }
    *mbWidth = mbw;
    *mbHeight = mbh;
    return 1;
}

// Keeps the block QPs of `frame` for source_qp, or marks the picture as having none.
// Returns 1 when a codec that gives block QPs delivered the picture without them (see source_frame), else 0.
static int capture_qp(SourceFile *file, const AVFrame *frame) {
    file->qpValid = 0;
    int status = source_qp_from_frame(file->dec->codec_id, frame, &file->qp, &file->qpCapacity, &file->qpWidth, &file->qpHeight);
    file->qpValid = status == 1;
    file->pictType = source_type_from_frame(frame);
    return status == -1;
}

int source_frame(SourceFile *file, int index, float *rgb, int capacity, int *width, int *height) {
    if (arrive(file, index) != 0) return -1;
    int bare = capture_qp(file, file->frame);
    int status = convert(file, file->frame, 0, 0, 0, 0, rgb, capacity, width, height);
    av_frame_unref(file->frame);
    if (status != 0) {
        file->positioned = 0;
        return -1;
    }
    file->nextIndex = index + 1;
    file->positioned = 1;
    if (bare && index > 0 && arrive(file, index - 1) == 0) {
        // The MPEG-4 decoder gives the last picture of a stream with B-frames out of its flush without
        // parameters. Its blocks are not known, so it takes the map of the picture before it.
        // The type stays the picture's own.
        int type = file->pictType;
        capture_qp(file, file->frame);
        file->pictType = type;
        av_frame_unref(file->frame);
        file->positioned = 0;
        file->nextIndex = -1;
    }
    return 0;
}

int source_frame_crop(SourceFile *file, int index, int x, int y, int width, int height, float *rgb, int capacity) {
    if (arrive(file, index) != 0) return -1;
    int w = 0, h = 0;
    int status = convert(file, file->frame, x, y, width, height, rgb, capacity, &w, &h);
    av_frame_unref(file->frame);
    if (status != 0) {
        file->positioned = 0;
        return -1;
    }
    file->nextIndex = index + 1;
    file->positioned = 1;
    return 0;
}

// The stream's transfer, read as matrix_for reads the matrix: untagged is the BT.709 curve (BT.601 has the same one).
// Curves without a plain inverse here (PQ, HLG, log, linear, SMPTE 240M) are refused.
static int transfer_for(const AVFrame *frame) {
    switch (frame->color_trc) {
    case AVCOL_TRC_UNSPECIFIED:
    case AVCOL_TRC_RESERVED0:
    case AVCOL_TRC_RESERVED:
    case AVCOL_TRC_BT709:
    case AVCOL_TRC_SMPTE170M:
    case AVCOL_TRC_BT2020_10:
    case AVCOL_TRC_BT2020_12: return SOURCE_TRANSFER_BT709;
    case AVCOL_TRC_IEC61966_2_1: return SOURCE_TRANSFER_SRGB;
    case AVCOL_TRC_GAMMA22: return SOURCE_TRANSFER_GAMMA22;
    case AVCOL_TRC_GAMMA28: return SOURCE_TRANSFER_GAMMA28;
    default: return -1;
    }
}

CVPixelBufferRef source_frame_pixels(SourceFile *file, int index, SourceColor *color) {
    if (arrive(file, index) != 0) return NULL;
    AVFrame *frame = file->frame;
    if (frame->format != AV_PIX_FMT_VIDEOTOOLBOX || frame->data[3] == NULL) {
        snprintf(file->error, sizeof file->error, "Bild %d kommt nicht aus VideoToolbox", index);
        av_frame_unref(frame);
        file->positioned = 0;
        return NULL;
    }
    int transfer = transfer_for(frame);
    if (transfer < 0) {
        const char *name = av_color_transfer_name(frame->color_trc);
        snprintf(file->error, sizeof file->error, "Transferfunktion %s wird nicht unterstützt", name != NULL ? name : "?");
        av_frame_unref(frame);
        file->positioned = 0;
        return NULL;
    }
    switch (matrix_for(frame)) {
    case SWS_CS_ITU601: color->kr = 0.299f; color->kb = 0.114f; break;
    case SWS_CS_SMPTE240M: color->kr = 0.212f; color->kb = 0.087f; break;
    case SWS_CS_BT2020: color->kr = 0.2627f; color->kb = 0.0593f; break;
    default: color->kr = 0.2126f; color->kb = 0.0722f; break;
    }
    color->fullRange = frame->color_range == AVCOL_RANGE_JPEG ? 1 : 0;
    color->transfer = transfer;
    // Where the chroma samples sit on the luma grid; untagged 4:2:0 is MPEG-2/H.264 "left".
    switch (frame->chroma_location) {
    case AVCHROMA_LOC_CENTER: color->chromaX = 0.5f; color->chromaY = 0.5f; break;
    case AVCHROMA_LOC_TOPLEFT: color->chromaX = 0.0f; color->chromaY = 0.0f; break;
    case AVCHROMA_LOC_TOP: color->chromaX = 0.5f; color->chromaY = 0.0f; break;
    case AVCHROMA_LOC_BOTTOMLEFT: color->chromaX = 0.0f; color->chromaY = 1.0f; break;
    case AVCHROMA_LOC_BOTTOM: color->chromaX = 0.5f; color->chromaY = 1.0f; break;
    default: color->chromaX = 0.0f; color->chromaY = 0.5f; break;
    }
    CVPixelBufferRef pixels = CVPixelBufferRetain((CVPixelBufferRef)frame->data[3]);
    av_frame_unref(frame);
    file->nextIndex = index + 1;
    file->positioned = 1;
    return pixels;
}

void source_stats(const SourceFile *file, int64_t *decoded, int64_t *seeks, int64_t *bytes) {
    *decoded = file->statDecoded;
    *seeks = file->statSeeks;
    *bytes = file->fmt != NULL && file->fmt->pb != NULL ? file->fmt->pb->bytes_read : 0;
}

int source_frame_type(const SourceFile *file) {
    return file->qpValid ? file->pictType : -1;
}

int source_qp(SourceFile *file, uint8_t *qp, int capacity, int *mbWidth, int *mbHeight) {
    if (!file->qpValid) {
        snprintf(file->error, sizeof file->error, "keine Block-QPs: nur H.264, MPEG-4 und MPEG-1/2 liefern sie");
        return -1;
    }
    *mbWidth = file->qpWidth;
    *mbHeight = file->qpHeight;
    int bytes = file->qpWidth * file->qpHeight;
    if (capacity < bytes) {
        snprintf(file->error, sizeof file->error, "QP-Puffer ist zu klein");
        return -1;
    }
    memcpy(qp, file->qp, (size_t)bytes);
    return 0;
}

int source_luma(SourceFile *file, int index, uint8_t *luma, int capacity, int step, int *width, int *height) {
    if (step < 1) step = 1;
    if (arrive(file, index) != 0) return -1;
    AVFrame *frame = file->frame;
    int w = frame->width;
    int h = frame->height;
    int gw = (w + step - 1) / step;
    int gh = (h + step - 1) / step;
    *width = gw;
    *height = gh;
    int status = 0;
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get((enum AVPixelFormat)frame->format);
    if (w <= 0 || h <= 0 || capacity < gw * gh) {
        snprintf(file->error, sizeof file->error, "Bildpuffer ist zu klein");
        status = -1;
    } else if (desc != NULL && !(desc->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BE))
               && desc->comp[0].plane == 0 && desc->comp[0].step == (desc->comp[0].depth > 8 ? 2 : 1)) {
        // Planar or semi-planar YUV: the first plane is luma.
        int depth = desc->comp[0].depth;
        int shift = depth > 8 ? depth - 8 : 0;
        int stride = frame->linesize[0];
        for (int y = 0; y < gh; y++) {
            const uint8_t *row = frame->data[0] + (size_t)(y * step) * stride;
            uint8_t *out = luma + y * gw;
            if (depth > 8) {
                const uint16_t *wide = (const uint16_t *)row;
                for (int x = 0; x < gw; x++) out[x] = (uint8_t)(wide[x * step] >> shift);
            } else {
                for (int x = 0; x < gw; x++) out[x] = row[x * step];
            }
        }
    } else {
        // Anything else through the RGB conversion, luma from Rec. 709 weights.
        float *rgb = av_malloc(sizeof(float) * (size_t)w * h * 3);
        int cw = 0, ch = 0;
        if (rgb == NULL || convert(file, frame, 0, 0, 0, 0, rgb, w * h * 3, &cw, &ch) != 0) {
            snprintf(file->error, sizeof file->error, "Bild %d fehlt", index);
            status = -1;
        } else {
            int plane = w * h;
            for (int y = 0; y < gh; y++) {
                for (int x = 0; x < gw; x++) {
                    int i = y * step * w + x * step;
                    float v = 0.2126f * rgb[i] + 0.7152f * rgb[plane + i] + 0.0722f * rgb[2 * plane + i];
                    luma[y * gw + x] = (uint8_t)lrintf(fminf(fmaxf(v, 0), 1) * 255);
                }
            }
        }
        av_free(rgb);
    }
    av_frame_unref(frame);
    if (status != 0) {
        file->positioned = 0;
        return -1;
    }
    file->nextIndex = index + 1;
    file->positioned = 1;
    return 0;
}

static AVStream *audio_stream(AVFormatContext *fmt, int ordinal) {
    int seen = 0;
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        if (fmt->streams[i]->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
        if (seen == ordinal) return fmt->streams[i];
        seen++;
    }
    return NULL;
}

int source_audio_count(const SourceFile *file) { return file->audioCount; }

int source_audio_info(const SourceFile *file, int ordinal, int *channels, double *sampleRate, double *bitRate) {
    AVStream *stream = audio_stream(file->fmt, ordinal);
    if (stream == NULL) return -1;
    int count = stream->codecpar->ch_layout.nb_channels;
    int rate = stream->codecpar->sample_rate;
    if (count <= 0 || rate <= 0) return -1;
    *channels = count;
    *sampleRate = rate;
    *bitRate = (double)stream->codecpar->bit_rate;
    return 0;
}

SourceAudio *source_audio_begin(const char *path, int ordinal, double start, double end, char *error, int errorLength) {
    silence_logs();
    SourceAudio *audio = av_mallocz(sizeof(SourceAudio));
    if (audio == NULL) {
        set_error(error, errorLength, "Ton lässt sich nicht öffnen");
        return NULL;
    }
    audio->stream = -1;
    int status = avformat_open_input(&audio->fmt, path, NULL, NULL);
    if (status < 0) {
        set_status(error, errorLength, status, "Ton lässt sich nicht öffnen");
        source_audio_close(audio);
        return NULL;
    }
    status = avformat_find_stream_info(audio->fmt, NULL);
    if (status < 0) {
        set_status(error, errorLength, status, "Ton lässt sich nicht öffnen");
        source_audio_close(audio);
        return NULL;
    }
    AVStream *stream = audio_stream(audio->fmt, ordinal);
    if (stream == NULL) {
        set_error(error, errorLength, "Tonspur fehlt");
        source_audio_close(audio);
        return NULL;
    }
    audio->stream = -1;
    for (unsigned i = 0; i < audio->fmt->nb_streams; i++) {
        if (audio->fmt->streams[i] == stream) audio->stream = (int)i;
    }
    if (audio->stream < 0) {
        set_error(error, errorLength, "Tonspur fehlt");
        source_audio_close(audio);
        return NULL;
    }
    const AVCodec *codec = avcodec_find_decoder(stream->codecpar->codec_id);
    if (codec == NULL) {
        set_error(error, errorLength, "für diesen Ton gibt es keinen Decoder");
        source_audio_close(audio);
        return NULL;
    }
    audio->dec = avcodec_alloc_context3(codec);
    if (audio->dec == NULL || avcodec_parameters_to_context(audio->dec, stream->codecpar) < 0) {
        set_error(error, errorLength, "Ton-Decoder startet nicht");
        source_audio_close(audio);
        return NULL;
    }
    audio->dec->pkt_timebase = stream->time_base;
    audio->dec->thread_count = 1;
    if (avcodec_open2(audio->dec, codec, NULL) < 0) {
        set_error(error, errorLength, "Ton-Decoder startet nicht");
        source_audio_close(audio);
        return NULL;
    }
    audio->channels = audio->dec->ch_layout.nb_channels;
    audio->rate = audio->dec->sample_rate;
    if (audio->channels <= 0 || audio->rate <= 0) {
        set_error(error, errorLength, "Tonformat fehlt");
        source_audio_close(audio);
        return NULL;
    }
    AVChannelLayout outLayout;
    av_channel_layout_default(&outLayout, audio->channels);
    status = swr_alloc_set_opts2(
        &audio->swr,
        &outLayout, AV_SAMPLE_FMT_S16, audio->rate,
        &audio->dec->ch_layout, audio->dec->sample_fmt, audio->dec->sample_rate,
        0, NULL
    );
    av_channel_layout_uninit(&outLayout);
    if (status < 0 || audio->swr == NULL || swr_init(audio->swr) < 0) {
        set_error(error, errorLength, "Tonwandlung startet nicht");
        source_audio_close(audio);
        return NULL;
    }
    audio->packet = av_packet_alloc();
    audio->frame = av_frame_alloc();
    if (audio->packet == NULL || audio->frame == NULL) {
        set_error(error, errorLength, "Ton-Decoder startet nicht");
        source_audio_close(audio);
        return NULL;
    }
    audio->startSample = (int64_t)llrint(start * audio->rate);
    audio->endSample = (int64_t)llrint(end * audio->rate);
    if (audio->endSample < audio->startSample) audio->endSample = audio->startSample;
    // Seek on the file's default stream, not on the audio stream: AVI with MP3 refuses an audio
    // seek and is left past its end. The seek lands on or before start in every stream, and the
    // sample trim below skips the rest. Containers without an index (e.g. FLV) refuse to seek:
    // the file was just opened, so decoding then starts at the beginning.
    if (start > 0 && av_seek_frame(audio->fmt, -1, (int64_t)llrint(start * AV_TIME_BASE), AVSEEK_FLAG_BACKWARD) >= 0) {
        avcodec_flush_buffers(audio->dec);
    }
    return audio;
}

void source_audio_close(SourceAudio *audio) {
    if (audio == NULL) return;
    swr_free(&audio->swr);
    av_freep(&audio->pending);
    av_frame_free(&audio->frame);
    av_packet_free(&audio->packet);
    avcodec_free_context(&audio->dec);
    avformat_close_input(&audio->fmt);
    av_free(audio);
}

int source_audio_channels(const SourceAudio *audio) { return audio->channels; }
double source_audio_rate(const SourceAudio *audio) { return audio->rate; }
const char *source_audio_error(const SourceAudio *audio) {
    return audio != NULL ? audio->error : "Ton fehlt";
}

// The first packets after a seek into packed MPEG audio are often not a
// complete frame. Skip those and keep going. A held packet stays until the
// decoder accepts it, because send can ask us to drain a frame first.
static int decode_audio(SourceAudio *audio) {
    int skipped = 0;
    int spins = 0;
    for (;;) {
        int got = avcodec_receive_frame(audio->dec, audio->frame);
        if (got == 0) return 0;
        if (got == AVERROR_EOF) return got;
        if (got != AVERROR(EAGAIN)) {
            av_frame_unref(audio->frame);
            if (got != AVERROR_INVALIDDATA || ++skipped > 256) return got;
        }
        if (audio->heldPacket) {
            int sent = avcodec_send_packet(audio->dec, audio->packet);
            if (sent == AVERROR(EAGAIN)) {
                if (++spins > 8) return sent;
                continue;
            }
            spins = 0;
            av_packet_unref(audio->packet);
            audio->heldPacket = 0;
            if (sent == AVERROR_INVALIDDATA) {
                if (++skipped > 256) return sent;
                continue;
            }
            if (sent < 0 && sent != AVERROR_EOF) return sent;
            skipped = 0;
            continue;
        }
        if (audio->inputEOF) {
            int sent = avcodec_send_packet(audio->dec, NULL);
            if (sent == AVERROR(EAGAIN)) continue;
            if (sent < 0 && sent != AVERROR_EOF) return sent;
            continue;
        }
        int read = av_read_frame(audio->fmt, audio->packet);
        if (read == AVERROR_EOF) {
            audio->inputEOF = 1;
            continue;
        }
        if (read < 0) return read;
        if (audio->packet->stream_index != audio->stream) {
            av_packet_unref(audio->packet);
            continue;
        }
        audio->heldPacket = 1;
    }
}

static int pull_audio(SourceAudio *audio) {
    if (audio->finished) return 1;
    int status = decode_audio(audio);
    if (status == AVERROR_EOF) {
        int delayed = swr_convert(audio->swr, NULL, 0, NULL, 0);
        (void)delayed;
        audio->finished = 1;
        av_frame_unref(audio->frame);
        return 1;
    }
    if (status < 0) {
        char detail[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(status, detail, sizeof detail);
        snprintf(audio->error, sizeof audio->error, "Ton bricht ab: %s", detail);
        return -1;
    }
    int64_t frameSample;
    if (audio->frame->pts != AV_NOPTS_VALUE) {
        AVRational base = audio->fmt->streams[audio->stream]->time_base;
        double seconds = audio->frame->pts * av_q2d(base);
        frameSample = (int64_t)llrint(seconds * audio->rate);
    } else {
        frameSample = audio->nextSample;
    }
    int outCap = swr_get_out_samples(audio->swr, audio->frame->nb_samples);
    if (outCap < audio->frame->nb_samples) outCap = audio->frame->nb_samples;
    int16_t *converted = av_malloc((size_t)outCap * (size_t)audio->channels * sizeof(int16_t));
    if (converted == NULL) {
        snprintf(audio->error, sizeof audio->error, "Tonpuffer fehlt");
        av_frame_unref(audio->frame);
        return -1;
    }
    uint8_t *planes[1] = { (uint8_t *)converted };
    int produced = swr_convert(
        audio->swr, planes, outCap,
        (const uint8_t **)audio->frame->extended_data, audio->frame->nb_samples
    );
    av_frame_unref(audio->frame);
    if (produced < 0) {
        av_free(converted);
        snprintf(audio->error, sizeof audio->error, "Tonwandlung bricht ab");
        return -1;
    }
    av_freep(&audio->pending);
    audio->pending = converted;
    audio->pendingCount = produced;
    audio->pendingPos = 0;
    audio->pendingSample = frameSample;
    audio->nextSample = frameSample + produced;
    while (audio->pendingPos < audio->pendingCount && audio->pendingSample < audio->startSample) {
        audio->pendingPos++;
        audio->pendingSample++;
    }
    if (audio->pendingSample >= audio->endSample) {
        audio->finished = 1;
        audio->pendingPos = audio->pendingCount;
        return 1;
    }
    return 0;
}

int source_audio_read(SourceAudio *audio, int16_t *dst, int maxFrames, int *framesOut, double *ptsOut) {
    int filled = 0;
    int64_t first = 0;
    while (filled < maxFrames) {
        if (audio->pendingPos >= audio->pendingCount) {
            int status = pull_audio(audio);
            if (status < 0) return -1;
            if (status > 0) break;
            // A frame wholly before start is trimmed away: pull the next one.
            if (audio->pendingPos >= audio->pendingCount) continue;
        }
        if (audio->pendingSample >= audio->endSample) {
            audio->finished = 1;
            break;
        }
        int available = audio->pendingCount - audio->pendingPos;
        int room = maxFrames - filled;
        int64_t untilEnd = audio->endSample - audio->pendingSample;
        int run = available < room ? available : room;
        if (untilEnd < run) run = (int)untilEnd;
        if (run <= 0) break;
        if (filled == 0) first = audio->pendingSample;
        memcpy(
            dst + (size_t)filled * (size_t)audio->channels,
            audio->pending + (size_t)audio->pendingPos * (size_t)audio->channels,
            (size_t)run * (size_t)audio->channels * sizeof(int16_t)
        );
        audio->pendingPos += run;
        audio->pendingSample += run;
        filled += run;
    }
    *framesOut = filled;
    if (filled == 0) return audio->error[0] != 0 ? -1 : 1;
    *ptsOut = (double)first / (double)audio->rate;
    return 0;
}
