import AudioToolbox
import CoreMedia
import Foundation

/// PCM from libav, one film file of its own so it does not share the picture decoder.
/// `start` and `end` are container seconds. Samples are stamped in container time minus `origin`:
/// the export keeps container time, the screen's clock starts at the first picture.
nonisolated final class AudioReader: @unchecked Sendable {
    private let audio: OpaquePointer
    private let channels: Int
    private let rate: Double
    private let offset: Int64
    private var done = false

    init(url: URL, track: AudioFacts, start: Double, end: Double, origin: Double = 0) throws {
        var message = [CChar](repeating: 0, count: 512)
        let opened = message.withUnsafeMutableBufferPointer { buffer in
            url.path.withCString {
                source_audio_begin($0, Int32(track.track), start, end, buffer.baseAddress, Int32(buffer.count))
            }
        }
        guard let opened else {
            let detail = String(cString: message)
            throw CLIError(detail.isEmpty ? "Ton lässt sich nicht öffnen" : detail)
        }
        audio = opened
        channels = Int(source_audio_channels(opened))
        rate = source_audio_rate(opened)
        offset = Int64((origin * rate).rounded())
    }

    deinit {
        source_audio_close(audio)
    }

    func next() throws -> CMReadySampleBuffer<CMSampleBuffer.DynamicContent>? {
        if done { return nil }
        let limit = 8192
        var samples = [Int16](repeating: 0, count: limit * channels)
        var frames: Int32 = 0
        var pts = 0.0
        let status = samples.withUnsafeMutableBufferPointer { buffer -> Int32 in
            guard let base = buffer.baseAddress else { return -1 }
            return source_audio_read(audio, base, Int32(limit), &frames, &pts)
        }
        if status < 0 { throw CLIError(String(cString: source_audio_error(audio))) }
        if status > 0 || frames == 0 {
            done = true
            return nil
        }
        return try Self.buffer(samples: samples, frames: Int(frames), channels: channels, rate: rate, pts: pts, offset: offset)
    }

    private static func buffer(
        samples: [Int16],
        frames: Int,
        channels: Int,
        rate: Double,
        pts: Double,
        offset: Int64
    ) throws -> CMReadySampleBuffer<CMSampleBuffer.DynamicContent> {
        var description = AudioStreamBasicDescription(
            mSampleRate: rate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            mBytesPerPacket: UInt32(channels * 2),
            mFramesPerPacket: 1,
            mBytesPerFrame: UInt32(channels * 2),
            mChannelsPerFrame: UInt32(channels),
            mBitsPerChannel: 16,
            mReserved: 0
        )
        var format: CMAudioFormatDescription?
        let made = CMAudioFormatDescriptionCreate(
            allocator: kCFAllocatorDefault,
            asbd: &description,
            layoutSize: 0,
            layout: nil,
            magicCookieSize: 0,
            magicCookie: nil,
            extensions: nil,
            formatDescriptionOut: &format
        )
        guard made == noErr, let format else { throw CLIError("Tonformat fehlt (\(made))") }
        let bytes = frames * channels * MemoryLayout<Int16>.size
        var block: CMBlockBuffer?
        var status = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault,
            memoryBlock: nil,
            blockLength: bytes,
            blockAllocator: kCFAllocatorDefault,
            customBlockSource: nil,
            offsetToData: 0,
            dataLength: bytes,
            flags: 0,
            blockBufferOut: &block
        )
        guard status == kCMBlockBufferNoErr, let block else { throw CLIError("Tonpuffer fehlt") }
        status = samples.withUnsafeBytes { raw in
            CMBlockBufferReplaceDataBytes(
                with: raw.baseAddress!,
                blockBuffer: block,
                offsetIntoDestination: 0,
                dataLength: bytes
            )
        }
        guard status == kCMBlockBufferNoErr else { throw CLIError("Tonpuffer fehlt") }
        let scale = CMTimeScale(max(1, rate.rounded()))
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: scale),
            presentationTimeStamp: CMTime(value: CMTimeValue((pts * rate).rounded()) - offset, timescale: scale),
            decodeTimeStamp: .invalid
        )
        var sample: CMSampleBuffer?
        status = CMSampleBufferCreate(
            allocator: kCFAllocatorDefault,
            dataBuffer: block,
            dataReady: true,
            makeDataReadyCallback: nil,
            refcon: nil,
            formatDescription: format,
            sampleCount: frames,
            sampleTimingEntryCount: 1,
            sampleTimingArray: &timing,
            sampleSizeEntryCount: 0,
            sampleSizeArray: nil,
            sampleBufferOut: &sample
        )
        guard status == noErr, let sample else { throw CLIError("Tonpuffer fehlt (\(status))") }
        return CMReadySampleBuffer<CMSampleBuffer.DynamicContent>(unsafeBuffer: sample)
    }
}
