import AVFoundation
import AudioToolbox
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

nonisolated enum Codec: String, CaseIterable, Identifiable {
    case hevc, prores, prores4444

    var id: String { rawValue }

    var title: String {
        switch self {
        case .hevc: "HEVC 10-bit"
        case .prores: "ProRes 422 HQ"
        case .prores4444: "ProRes 4444"
        }
    }

    /// The cache flavor whose frames this export can copy without encoding again.
    var cacheCodec: CacheCodec? {
        switch self {
        case .hevc: nil
        case .prores: .proRes422HQ
        case .prores4444: .proRes4444
        }
    }
}

nonisolated enum Export {
    /// Copy finished frames from the archive into a movie. Nothing is computed here: every frame
    /// of `range` must already be stored. Cached ProRes goes in as it is when the flavor matches
    /// and no grade has to be rendered in; any other pair is decoded and encoded again.
    static func write(
        film: Film,
        store: FrameStore,
        url: URL,
        codec: Codec,
        range: Range<Int>,
        grade: ColorGrade = .neutral,
        progress: @escaping (Int, Int) -> Void,
        cancelled: @escaping () -> Bool
    ) throws {
        if range.isEmpty { throw CLIError("der Bereich ist leer") }
        if store.count != film.facts.count { throw CLIError("Cache und Film passen nicht zusammen") }
        let missing = store.coverage().missing(from: range.lowerBound, until: range.upperBound)
        if missing > 0 { throw CLIError("Im Bereich fehlen noch \(missing) Bilder") }
        guard let size = store.dimensions() else { throw CLIError("Ausgabe ohne Größe") }
        if size.width % 2 != 0 || size.height % 2 != 0 {
            throw CLIError("Ausgabe \(size.width)×\(size.height) ist ungerade")
        }
        if url.exists { try FileManager.default.removeItem(at: url) }
        if codec.cacheCodec == store.codec, grade.isNeutral {
            try writePassthrough(
                film: film, store: store, url: url, range: range,
                progress: progress, cancelled: cancelled
            )
            return
        }
        try writeEncoded(
            film: film, store: store, url: url, codec: codec,
            width: size.width, height: size.height, range: range, grade: grade,
            progress: progress, cancelled: cancelled
        )
    }

    /// Encode the film after preprocessing, at source size, without a model or a frame cache.
    static func writeSource(
        film: Film,
        url: URL,
        codec: Codec,
        range: Range<Int>,
        grade: ColorGrade = .neutral,
        progress: @escaping (Int, Int) -> Void,
        cancelled: @escaping () -> Bool
    ) throws {
        if range.isEmpty { throw CLIError("der Bereich ist leer") }
        let width = film.facts.width
        let height = film.facts.height
        if width % 2 != 0 || height % 2 != 0 {
            throw CLIError("Ausgabe \(width)×\(height) ist ungerade")
        }
        if url.exists { try FileManager.default.removeItem(at: url) }
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings(codec, width: width, height: height, fps: film.facts.fps))
        guard writer.canAdd(video) else { throw CLIError("der Schreiber nimmt das Bild nicht an") }
        var attributes = CVPixelBufferCreationAttributes(
            pixelFormatType: CVPixelFormatType(rawValue: kCVPixelFormatType_64RGBALE),
            size: CVImageSize(width: width, height: height)
        )
        attributes.backing = .ioSurface
        let pictures = writer.inputPixelBufferReceiver(for: video, pixelBufferAttributes: attributes)
        let audioPipes = try audioInputs(film: film, writer: writer, range: range)
        try writer.start()
        writer.startSession(atSourceTime: film.time(for: range.lowerBound))
        let renderer = grade.isNeutral ? nil : GradeRenderer(grade)
        let pulse = Pulse()
        try commit(writer: writer, url: url, pulse: pulse, cancelled: cancelled) {
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    try await writeSourcePictures(
                        film: film, range: range,
                        width: width, height: height, renderer: renderer,
                        receiver: pictures, progress: progress,
                        pulse: pulse, cancelled: cancelled
                    )
                }
                for pipe in audioPipes {
                    let reader = pipe.reader
                    let receiver = pipe.receiver
                    group.addTask {
                        try await writeAudioSamples(
                            reader: reader, receiver: receiver,
                            pulse: pulse, cancelled: cancelled
                        )
                    }
                }
                try await group.waitForAll()
            }
        }
    }

    private static func writePassthrough(
        film: Film,
        store: FrameStore,
        url: URL,
        range: Range<Int>,
        progress: @escaping (Int, Int) -> Void,
        cancelled: @escaping () -> Bool
    ) throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: try store.videoFormat())
        guard writer.canAdd(video) else { throw CLIError("der Schreiber nimmt das Bild nicht an") }
        let pictures = writer.inputReceiver(for: video)
        let audioPipes = try audioInputs(film: film, writer: writer, range: range)
        try writer.start()
        writer.startSession(atSourceTime: film.time(for: range.lowerBound))
        let pulse = Pulse()
        try commit(writer: writer, url: url, pulse: pulse, cancelled: cancelled) {
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    try await writeCachedPictures(
                        film: film, store: store, range: range,
                        receiver: pictures, progress: progress,
                        pulse: pulse, cancelled: cancelled
                    )
                }
                for pipe in audioPipes {
                    let reader = pipe.reader
                    let receiver = pipe.receiver
                    group.addTask {
                        try await writeAudioSamples(
                            reader: reader, receiver: receiver,
                            pulse: pulse, cancelled: cancelled
                        )
                    }
                }
                try await group.waitForAll()
            }
        }
    }

    private static func writeEncoded(
        film: Film,
        store: FrameStore,
        url: URL,
        codec: Codec,
        width: Int,
        height: Int,
        range: Range<Int>,
        grade: ColorGrade,
        progress: @escaping (Int, Int) -> Void,
        cancelled: @escaping () -> Bool
    ) throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let video = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings(codec, width: width, height: height, fps: film.facts.fps))
        guard writer.canAdd(video) else { throw CLIError("der Schreiber nimmt das Bild nicht an") }
        // With a grade, Core Image writes 16-bit RGBA into the writer's pool; the encoder converts.
        // Without, the hardware decoder emits the cache format and the writer takes it as it is.
        let inputFormat: OSType = grade.isNeutral ? store.codec.pixelFormat : kCVPixelFormatType_64RGBALE
        var attributes = CVPixelBufferCreationAttributes(
            pixelFormatType: CVPixelFormatType(rawValue: inputFormat),
            size: CVImageSize(width: width, height: height)
        )
        attributes.backing = .ioSurface
        let pictures = writer.inputPixelBufferReceiver(for: video, pixelBufferAttributes: attributes)
        let audioPipes = try audioInputs(film: film, writer: writer, range: range)
        try writer.start()
        writer.startSession(atSourceTime: film.time(for: range.lowerBound))
        let renderer = grade.isNeutral ? nil : GradeRenderer(grade)
        let pulse = Pulse()
        try commit(writer: writer, url: url, pulse: pulse, cancelled: cancelled) {
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    try await writeEncodedPictures(
                        film: film, store: store, range: range, renderer: renderer,
                        receiver: pictures, progress: progress,
                        pulse: pulse, cancelled: cancelled
                    )
                }
                for pipe in audioPipes {
                    let reader = pipe.reader
                    let receiver = pipe.receiver
                    group.addTask {
                        try await writeAudioSamples(
                            reader: reader, receiver: receiver,
                            pulse: pulse, cancelled: cancelled
                        )
                    }
                }
                try await group.waitForAll()
            }
        }
    }

    /// The receiver suspends while its track runs ahead. Separate tasks let the other track continue.
    private static func commit(
        writer: AVAssetWriter,
        url: URL,
        pulse: Pulse,
        cancelled: () -> Bool,
        _ body: @escaping () async throws -> Void
    ) throws {
        do {
            try watch(writer: writer, pulse: pulse, cancelled: cancelled, body)
            try finish(writer)
        } catch {
            if writer.status == .writing { writer.cancelWriting() }
            try? FileManager.default.removeItem(at: url)
            throw error
        }
    }

    private static func watch(
        writer: AVAssetWriter,
        pulse: Pulse,
        cancelled: () -> Bool,
        _ body: @escaping () async throws -> Void
    ) throws {
        let done = DispatchSemaphore(value: 0)
        let failure = Failure()
        let task = Task {
            defer { done.signal() }
            do { try await body() }
            catch { failure.set(error) }
        }
        while done.wait(timeout: .now() + .milliseconds(50)) == .timedOut {
            let stop = cancelled()
            let stalled = pulse.idle() > 45
            if stop || stalled {
                task.cancel()
                if writer.status == .writing { writer.cancelWriting() }
                done.wait()
                throw CLIError(stop ? "abgebrochen" : "Export wartet auf den Schreiber")
            }
        }
        if let error = failure.get() { throw error }
    }

    private static func finish(_ writer: AVAssetWriter) throws {
        let finished = DispatchSemaphore(value: 0)
        writer.finishWriting { finished.signal() }
        finished.wait()
        if writer.status != .completed {
            throw writer.error ?? CLIError("Export unvollständig")
        }
    }

    /// Loads the next cache frames as raw bytes, sequentially and in large preads, so decode
    /// works from memory and the disk does not go idle.
    private final class FramePrefetch: @unchecked Sendable {
        private let cursor: FrameStore.Cursor
        private let range: Range<Int>
        private let lock = NSCondition()
        private var ready: [Int: Data] = [:]
        private var bytes = 0
        private var loaded: Int
        private var error: Error?
        private var stopped = false

        /// Keep about this much already-read data waiting for decode.
        private let ahead = 32 * 1024 * 1024
        /// One pread aims for this size when frames sit next to each other.
        private let chunk = 8 * 1024 * 1024

        init(store: FrameStore, range: Range<Int>) throws {
            self.cursor = try store.cursor()
            self.range = range
            self.loaded = range.lowerBound
            DispatchQueue(label: "Whoodeo.Export.Read", qos: .userInitiated).async { [weak self] in
                self?.run()
            }
        }

        func take(_ index: Int) throws -> Data {
            lock.lock()
            defer { lock.unlock() }
            while ready[index] == nil && error == nil && !stopped {
                lock.wait()
            }
            if let error { throw error }
            guard let data = ready.removeValue(forKey: index) else {
                throw CLIError("Bild \(index + 1) fehlt im Cache")
            }
            bytes -= data.count
            lock.signal()
            return data
        }

        func cancel() {
            lock.lock()
            stopped = true
            lock.broadcast()
            lock.unlock()
        }

        private func run() {
            while true {
                lock.lock()
                while !stopped && error == nil && loaded < range.upperBound && bytes >= ahead {
                    lock.wait()
                }
                if stopped || error != nil || loaded >= range.upperBound {
                    lock.unlock()
                    return
                }
                let start = loaded
                let end = range.upperBound
                lock.unlock()
                do {
                    let batch = try cursor.fill(from: start, until: end, upToBytes: chunk)
                    lock.lock()
                    defer { lock.unlock() }
                    if stopped { return }
                    if batch.isEmpty {
                        error = CLIError("Bild \(start + 1) fehlt im Cache")
                        lock.broadcast()
                        return
                    }
                    for (index, data) in batch {
                        ready[index] = data
                        bytes += data.count
                        if index + 1 > loaded { loaded = index + 1 }
                    }
                    lock.broadcast()
                } catch {
                    lock.lock()
                    self.error = error
                    lock.broadcast()
                    lock.unlock()
                    return
                }
            }
        }
    }

    @concurrent
    private static func writeCachedPictures(
        film: Film,
        store: FrameStore,
        range: Range<Int>,
        receiver: AVAssetWriterInput.SampleBufferReceiver,
        progress: (Int, Int) -> Void,
        pulse: Pulse,
        cancelled: () -> Bool
    ) async throws {
        let prefetch = try FramePrefetch(store: store, range: range)
        defer { prefetch.cancel() }
        let total = range.count
        var done = 0
        for index in range {
            try Task.checkCancellation()
            if cancelled() { throw CLIError("abgebrochen") }
            let time = film.time(for: index)
            let data = try prefetch.take(index)
            let sample = try autoreleasepool {
                try store.sampleBuffer(data, time: time, duration: film.duration(at: index))
            }
            try await receiver.append(CMReadySampleBuffer<CMSampleBuffer.DynamicContent>(unsafeBuffer: sample))
            done += 1
            pulse.tick()
            progress(done, total)
        }
        receiver.finish()
    }

    @concurrent
    private static func writeEncodedPictures(
        film: Film,
        store: FrameStore,
        range: Range<Int>,
        renderer: GradeRenderer?,
        receiver: AVAssetWriterInput.PixelBufferReceiver,
        progress: (Int, Int) -> Void,
        pulse: Pulse,
        cancelled: () -> Bool
    ) async throws {
        let total = range.count
        var done = 0
        // Core Image grades 16-bit RGBA, like the preview. The hardware decoder would
        // otherwise emit the cache's YUV and the grade would write black frames.
        let decodeFormat: OSType = renderer == nil ? store.codec.pixelFormat : kCVPixelFormatType_64RGBALE
        let decoder = CacheDecoder(pixelFormat: decodeFormat)
        let pool = receiver.pixelBufferPool
        if renderer != nil, pool == nil { throw CLIError("Export-Puffer fehlt") }

        let prefetch = try FramePrefetch(store: store, range: range)
        defer { prefetch.cancel() }

        func decode(_ index: Int) throws -> CVPixelBuffer {
            let data = try prefetch.take(index)
            let sample = try store.sampleBuffer(data, time: .zero, duration: .invalid)
            return try decoder.image(sample)
        }

        var upcoming: Task<CVPixelBuffer, Error>?
        for index in range {
            try Task.checkCancellation()
            if cancelled() { throw CLIError("abgebrochen") }
            let time = film.time(for: index)
            let cached = try await {
                if let upcoming { return try await upcoming.value }
                return try decode(index)
            }()
            let next = index + 1
            upcoming = range.contains(next) ? Task.detached { try decode(next) } : nil
            if let renderer, let pool {
                var output = try pool.makeMutablePixelBuffer()
                try output.withUnsafeBuffer { buffer in
                    try renderer.render(cached, to: buffer)
                }
                try await receiver.append(CVReadOnlyPixelBuffer(output), with: time)
            } else {
                try await receiver.append(CVReadOnlyPixelBuffer(unsafeBuffer: cached), with: time)
            }
            done += 1
            pulse.tick()
            progress(done, total)
        }
        receiver.finish()
    }

    @concurrent
    private static func writeSourcePictures(
        film: Film,
        range: Range<Int>,
        width: Int,
        height: Int,
        renderer: GradeRenderer?,
        receiver: AVAssetWriterInput.PixelBufferReceiver,
        progress: (Int, Int) -> Void,
        pulse: Pulse,
        cancelled: () -> Bool
    ) async throws {
        let total = range.count
        var done = 0
        let pool = receiver.pixelBufferPool
        if renderer != nil, pool == nil { throw CLIError("Export-Puffer fehlt") }
        for index in range {
            try Task.checkCancellation()
            if cancelled() { throw CLIError("abgebrochen") }
            let time = film.time(for: index)
            let decoded = try film.decode(at: index)
            let source = try ColorTransfer.tagged(decoded.rgb, width: width, height: height)
            if let renderer, let pool {
                var output = try pool.makeMutablePixelBuffer()
                try output.withUnsafeBuffer { buffer in
                    try renderer.render(source, to: buffer)
                }
                try await receiver.append(CVReadOnlyPixelBuffer(output), with: time)
            } else {
                try await receiver.append(CVReadOnlyPixelBuffer(unsafeBuffer: source), with: time)
            }
            done += 1
            pulse.tick()
            progress(done, total)
        }
        receiver.finish()
    }

    @concurrent
    private static func writeAudioSamples(
        reader: AudioReader,
        receiver: AVAssetWriterInput.SampleBufferReceiver,
        pulse: Pulse,
        cancelled: () -> Bool
    ) async throws {
        while true {
            try Task.checkCancellation()
            if cancelled() { throw CLIError("abgebrochen") }
            guard let sample = try reader.next() else { break }
            try await receiver.append(sample)
            pulse.tick()
        }
        receiver.finish()
    }

    private static func videoSettings(_ codec: Codec, width: Int, height: Int, fps: Double) -> [String: Any] {
        var compression: [String: Any] = [
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
            AVVideoExpectedSourceFrameRateKey: fps,
        ]
        let kind: AVVideoCodecType
        switch codec {
        case .hevc:
            kind = .hevc
            compression[AVVideoProfileLevelKey] = kVTProfileLevel_HEVC_Main10_AutoLevel
            compression[AVVideoAverageBitRateKey] = width * height * 4
        case .prores:
            kind = .proRes422HQ
        case .prores4444:
            kind = .proRes4444
        }
        return [
            AVVideoCodecKey: kind,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: compression,
        ]
    }

    private static func pixelFormat(_ codec: Codec) -> OSType {
        switch codec {
        case .hevc: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        case .prores: kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange
        case .prores4444: kCVPixelFormatType_4444AYpCbCr16
        }
    }

    static func pixelBufferPool(format: OSType, width: Int, height: Int) throws -> CVPixelBufferPool {
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: format,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
        ]
        let poolAttrs: [String: Any] = [kCVPixelBufferPoolMinimumBufferCountKey as String: 8]
        var pool: CVPixelBufferPool?
        let status = CVPixelBufferPoolCreate(
            kCFAllocatorDefault, poolAttrs as CFDictionary, attrs as CFDictionary, &pool
        )
        guard status == kCVReturnSuccess, let pool else {
            throw CLIError("Pixelpuffer \(width)×\(height) fehlt (\(status))")
        }
        return pool
    }

    private struct AudioPipe {
        var reader: AudioReader
        var receiver: AVAssetWriterInput.SampleBufferReceiver
    }

    /// PCM from libav, one film file of its own so it does not share the picture decoder.
    private final class AudioReader: @unchecked Sendable {
        private let audio: OpaquePointer
        private let channels: Int
        private let rate: Double
        private var done = false

        init(film: Film, track: AudioFacts, start: Double, end: Double) throws {
            var message = [CChar](repeating: 0, count: 512)
            let opened = message.withUnsafeMutableBufferPointer { buffer in
                film.facts.url.path.withCString {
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
            return try Self.buffer(samples: samples, frames: Int(frames), channels: channels, rate: rate, pts: pts)
        }

        private static func buffer(
            samples: [Int16],
            frames: Int,
            channels: Int,
            rate: Double,
            pts: Double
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
                presentationTimeStamp: CMTime(value: CMTimeValue((pts * rate).rounded()), timescale: scale),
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

    private final class Pulse: @unchecked Sendable {
        private let lock = NSLock()
        private var mark = Date()

        func tick() {
            lock.lock()
            mark = Date()
            lock.unlock()
        }

        func idle() -> TimeInterval {
            lock.lock()
            defer { lock.unlock() }
            return Date().timeIntervalSince(mark)
        }
    }

    private final class Failure: @unchecked Sendable {
        private let lock = NSLock()
        private var error: Error?

        func set(_ error: Error) {
            lock.lock()
            self.error = error
            lock.unlock()
        }

        func get() -> Error? {
            lock.lock()
            defer { lock.unlock() }
            return error
        }
    }

    private static func audioInputs(film: Film, writer: AVAssetWriter, range: Range<Int>) throws -> [AudioPipe] {
        let begin = film.time(for: range.lowerBound).seconds
        let end = film.time(for: range.upperBound).seconds
        var pipes: [AudioPipe] = []
        for facts in film.audio {
            let input = AVAssetWriterInput(mediaType: .audio, outputSettings: aacSettings(facts))
            guard writer.canAdd(input) else { throw CLIError("Audio passt nicht in den Film") }
            let receiver = writer.inputReceiver(for: input)
            let reader = try AudioReader(film: film, track: facts, start: begin, end: end)
            pipes.append(AudioPipe(reader: reader, receiver: receiver))
        }
        return pipes
    }

    private static func aacSettings(_ facts: AudioFacts) -> [String: Any] {
        let floor = facts.channels * 64_000
        let cap = facts.channels * 256_000
        let source = Int(facts.dataRate.rounded())
        let bitrate = min(cap, max(floor, source > 0 ? source : floor))
        return [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: facts.sampleRate,
            AVNumberOfChannelsKey: facts.channels,
            AVEncoderBitRateKey: bitrate,
        ]
    }
}

/// Where finished ranges are exported automatically. Nil means no automatic export.
nonisolated enum ExportSettings {
    static let folderKey = "exportFolder"
    static let changed = Notification.Name("WhoodeoExportSettingsChanged")

    static var folder: URL? {
        get {
            guard let path = UserDefaults.standard.string(forKey: folderKey), !path.isEmpty else { return nil }
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        set {
            if let newValue {
                UserDefaults.standard.set(newValue.standardizedFileURL.path, forKey: folderKey)
            } else {
                UserDefaults.standard.removeObject(forKey: folderKey)
            }
            NotificationCenter.default.post(name: changed, object: nil)
        }
    }
}

/// Everything one export needs. It reads the film through a reader of its own and the frames from
/// the archive, so it never touches an engine and the viewer stays free.
nonisolated struct ExportJob: @unchecked Sendable {
    var filmID: String
    var source: URL
    var map: FrameMap?
    var fields: Int
    /// The archive with the upscale. Nil writes the film at source size, without a model.
    var store: FrameStore?
    var url: URL
    var codec: Codec
    var range: Range<Int>
    var grade: ColorGrade
}

/// Writes exports one after another on a queue of its own, beside the engines.
nonisolated final class Exporter: @unchecked Sendable {
    private let queue = DispatchQueue(label: "whoodeo.export", qos: .utility)
    private let lock = NSLock()
    /// Jobs queued or running, by token, with their film.
    private var jobs: [UUID: String] = [:]
    private var stopped: Set<UUID> = []

    /// `progress` gets the done fraction, only when the whole percent changes.
    func run(_ job: ExportJob, progress: @escaping (Double) -> Void, done: @escaping (Result<Void, Error>) -> Void) {
        let token = UUID()
        lock.withLock { jobs[token] = job.filmID }
        queue.async {
            let cancelled = { self.lock.withLock { self.stopped.contains(token) } }
            var percent = -1
            let report = { (done: Int, total: Int) in
                let now = done * 100 / max(total, 1)
                guard now != percent else { return }
                percent = now
                progress(Double(done) / Double(max(total, 1)))
            }
            let result: Result<Void, Error>
            ComputeActivity.begin()
            do {
                if cancelled() { throw CLIError("abgebrochen") }
                let film = try Film.open(job.source, map: job.map, fields: job.fields)
                if let store = job.store {
                    try Export.write(
                        film: film, store: store, url: job.url, codec: job.codec, range: job.range,
                        grade: job.grade, progress: report, cancelled: cancelled
                    )
                } else {
                    try Export.writeSource(
                        film: film, url: job.url, codec: job.codec, range: job.range,
                        grade: job.grade, progress: report, cancelled: cancelled
                    )
                }
                result = .success(())
            } catch {
                result = .failure(error)
            }
            ComputeActivity.end()
            self.lock.withLock {
                self.jobs[token] = nil
                self.stopped.remove(token)
            }
            done(result)
        }
    }

    /// Stop the jobs of one film, or all of them.
    func cancel(filmID: String? = nil) {
        lock.withLock {
            for (token, id) in jobs where filmID == nil || id == filmID {
                stopped.insert(token)
            }
        }
    }

    /// Quit: cancel everything and wait until the queue is idle, at most `timeout` seconds.
    @discardableResult
    func shutdown(timeout: TimeInterval) -> Bool {
        cancel()
        let idle = DispatchSemaphore(value: 0)
        queue.async { idle.signal() }
        return idle.wait(timeout: .now() + timeout) == .success
    }
}

/// Decodes one cache frame to a chosen pixel format. `FrameStore.image` always returns 16-bit
/// RGBA for the preview; an export that encodes again asks for the format it actually needs.
private final class CacheDecoder: @unchecked Sendable {
    private var session: VTDecompressionSession?
    private let pixelFormat: OSType

    init(pixelFormat: OSType) {
        self.pixelFormat = pixelFormat
    }

    deinit {
        if let session {
            VTDecompressionSessionInvalidate(session)
        }
    }

    func image(_ sample: CMSampleBuffer) throws -> CVPixelBuffer {
        guard let format = CMSampleBufferGetFormatDescription(sample) else {
            throw CLIError("Cache hat noch kein Bildformat")
        }
        let session = try self.session(for: format)
        let decoded = Decoded()
        let gate = DispatchSemaphore(value: 0)
        let status = VTDecompressionSessionDecodeFrame(
            session, sampleBuffer: sample, flags: [], infoFlagsOut: nil
        ) { result, _, buffer, _, _ in
            decoded.status = result
            decoded.image = buffer
            gate.signal()
        }
        guard status == noErr else { throw CLIError("Cache liest ein Bild nicht (\(status))") }
        guard gate.wait(timeout: .now() + 30) == .success else {
            throw CLIError("Cache liest ein Bild nicht")
        }
        guard decoded.status == noErr, let image = decoded.image else {
            throw CLIError("Cache liest ein Bild nicht (\(decoded.status))")
        }
        guard CVPixelBufferGetPixelFormatType(image) == pixelFormat else {
            throw CLIError("Cache liefert ein unbekanntes Bildformat")
        }
        return image
    }

    private func session(for format: CMFormatDescription) throws -> VTDecompressionSession {
        if let session { return session }
        let attributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: NSNumber(value: pixelFormat),
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
        ]
        var session: VTDecompressionSession?
        let status = VTDecompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            formatDescription: format,
            decoderSpecification: nil,
            imageBufferAttributes: attributes as CFDictionary,
            outputCallback: nil,
            decompressionSessionOut: &session
        )
        guard status == noErr, let session else { throw CLIError("Decoder startet nicht (\(status))") }
        self.session = session
        return session
    }

    private final class Decoded: @unchecked Sendable {
        var status: OSStatus = noErr
        var image: CVPixelBuffer?
    }
}

/// Gamma RGB in, limited-range BT.709 YCbCr out. VideoToolbox keeps the 10 bits.
nonisolated final class ColorTransfer {
    private var session: VTPixelTransferSession?

    init() throws {
        var created: VTPixelTransferSession?
        let status = VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &created)
        guard status == noErr, let created else {
            throw CLIError("Farbwandlung startet nicht (\(status))")
        }
        session = created
        try set(kVTPixelTransferPropertyKey_DestinationColorPrimaries, kCVImageBufferColorPrimaries_ITU_R_709_2)
        try set(kVTPixelTransferPropertyKey_DestinationTransferFunction, kCVImageBufferTransferFunction_ITU_R_709_2)
        try set(kVTPixelTransferPropertyKey_DestinationYCbCrMatrix, kCVImageBufferYCbCrMatrix_ITU_R_709_2)
        try set(kVTPixelTransferPropertyKey_DownsamplingMode, kVTDownsamplingMode_Average)
    }

    deinit {
        if let session {
            VTPixelTransferSessionInvalidate(session)
        }
    }

    func convert(_ buffer: CVPixelBuffer, format: OSType, pool: CVPixelBufferPool?) throws -> CVPixelBuffer {
        guard let session else { throw CLIError("Farbwandlung ist beendet") }
        let destination = try Self.destination(
            width: CVPixelBufferGetWidth(buffer),
            height: CVPixelBufferGetHeight(buffer),
            format: format,
            pool: pool
        )
        let status = VTPixelTransferSessionTransferImage(session, from: buffer, to: destination)
        guard status == noErr else { throw CLIError("Farbwandlung (\(status))") }
        return destination
    }

    func convert(_ rgb: [Float], width: Int, height: Int, format: OSType, pool: CVPixelBufferPool?) throws -> CVPixelBuffer {
        guard let session else { throw CLIError("Farbwandlung ist beendet") }
        let source = try Self.tagged(rgb, width: width, height: height)
        let destination = try Self.destination(width: width, height: height, format: format, pool: pool)
        let status = VTPixelTransferSessionTransferImage(session, from: source, to: destination)
        guard status == noErr else { throw CLIError("Farbwandlung (\(status))") }
        return destination
    }

    /// 16-bit RGBA of planar floats, tagged BT.709 like the cache.
    static func tagged(_ rgb: [Float], width: Int, height: Int) throws -> CVPixelBuffer {
        let source = try Pixels.rgba16(rgb, width: width, height: height)
        CVBufferRemoveAttachment(source, kCVImageBufferCGColorSpaceKey)
        CVBufferSetAttachment(source, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(source, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        return source
    }

    private func set(_ key: CFString, _ value: CFString) throws {
        guard let session else { throw CLIError("Farbwandlung ist beendet") }
        let status = VTSessionSetProperty(session, key: key, value: value)
        guard status == noErr else { throw CLIError("Farbwandlung (\(status))") }
    }

    private static func destination(width: Int, height: Int, format: OSType, pool: CVPixelBufferPool?) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status: CVReturn
        if let pool {
            status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &buffer)
        } else {
            let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
            status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, format, attrs as CFDictionary, &buffer)
        }
        guard status == kCVReturnSuccess, let buffer else {
            throw CLIError("Pixelpuffer \(width)×\(height) fehlt (\(status))")
        }
        return buffer
    }
}

private nonisolated extension URL {
    var exists: Bool { FileManager.default.fileExists(atPath: path) }
}
