import CoreMedia
import Foundation

nonisolated struct FilmFacts: Sendable {
    var url: URL
    var width: Int
    var height: Int
    var count: Int
    /// Mean rate, for display. Playback and export follow `starts`, not this number.
    var fps: Double
    var bits: Int
    /// FFmpeg's name of the picture codec, empty when unknown.
    var codecName: String = ""
    /// Frames and rate of the file itself. `count` and `fps` are what the app sees after preprocessing.
    var sourceCount: Int = 0
    var sourceFps: Double = 0
    /// Time-map cycle in force, nil when every source frame is used.
    var cycle: Int?
    /// Short hash of the time plan in force, nil without one.
    var plan: String?
    /// Pictures the file header claims and whether the file ends before them.
    var declaredCount: Int = 0
    var clipped: Bool = false
    /// Start time of every picture the app sees, from zero, plus the end of the last one.
    /// So `count + 1` entries; a gap or a varying rate in the file shows up here as it is.
    var starts: [CMTime] = []

    /// What the codec condition of a latent_up with FiLM calls this film.
    var codec: SourceCodec { SourceCodec.detect(ffmpegName: codecName) }
}

nonisolated struct AudioFacts: Sendable {
    var channels: Int
    var sampleRate: Double
    var dataRate: Double
    /// Which audio stream this is, in the order libav lists them.
    var track: Int
}

nonisolated struct Decoded {
    var index: Int
    var time: CMTime
    var width: Int
    var height: Int
    var rgb: [Float]
    /// H.264 block QPs of the source picture, nil for other codecs and for pictures a time plan computes.
    var qp: QPMap? = nil
}

/// One film as the rest of the app sees it: indexes, times and pictures after preprocessing.
/// Without a frame map that is the file itself. With one, index `i` is source frame `map.raw[i]`,
/// timed evenly at the reduced rate over the same total length, so the sound stays in place.
nonisolated final class Film {
    /// The film after preprocessing, one picture per (kept) source frame.
    private var plain: FilmFacts
    /// Output pictures per source frame: 2 when the model splits a blend into both fields.
    /// Then index `i` is picture `i % fields` of frame `i / fields`, at twice the rate.
    private(set) var fields = 1 { didSet { clockCache = nil } }
    private var clockCache: [CMTime]?
    /// What the app sees: `plain` with `fields` pictures per frame.
    var facts: FilmFacts {
        var shown = plain
        if fields > 1 {
            shown.count *= fields
            shown.fps *= Double(fields)
        }
        shown.starts = clock()
        return shown
    }
    /// The file as it is.
    let source: FilmFacts
    let audio: [AudioFacts]
    /// Mean length of one source frame: first to last stamp over the intervals. It stands in only
    /// where a frame has no stamp of its own, after the last one and between the even steps of a time map.
    let sourceDuration: CMTime
    private(set) var map: FrameMap?
    private let reader: OpaquePointer
    private var held: [Int: Decoded] = [:]
    private var heldOrder: [Int] = []
    /// Reconstructed frames of a time plan by their index in the film the app sees.
    private var virtualHeld: [Int: Decoded] = [:]
    private var virtualOrder: [Int] = []
    /// S3 and S4 of a group come from the same five frames: both are kept by the first of them.
    private var pairHeld: [Int: (s3: [Float], s4: [Float])] = [:]
    private var pairOrder: [Int] = []
    /// Source frames held for repeated reads. A reconstruction reads five neighbors,
    /// a window of three of them up to seven.
    private static let heldLimit = 16

    @concurrent
    static func load(_ url: URL, map: FrameMap? = nil, fields: Int = 1) async throws -> Film {
        try open(url, map: map, fields: fields)
    }

    /// Opens the file on the calling thread. A map made for another frame count is ignored.
    static func open(_ url: URL, map: FrameMap? = nil, fields: Int = 1) throws -> Film {
        var message = [CChar](repeating: 0, count: 512)
        let opened = message.withUnsafeMutableBufferPointer { buffer in
            url.path.withCString { source_open($0, buffer.baseAddress, Int32(buffer.count)) }
        }
        guard let opened else {
            let detail = String(cString: message)
            throw CLIError(detail.isEmpty ? "kein Bild in \(url.lastPathComponent)" : detail)
        }
        let count = Int(source_count(opened))
        let width = Int(source_width(opened))
        let height = Int(source_height(opened))
        guard count > 0, width > 0, height > 0 else {
            source_close(opened)
            throw CLIError("keine Bilder in \(url.lastPathComponent)")
        }
        var audio: [AudioFacts] = []
        let tracks = Int(source_audio_count(opened))
        for track in 0..<tracks {
            var channels: Int32 = 0
            var rate = 0.0
            var bitRate = 0.0
            guard source_audio_info(opened, Int32(track), &channels, &rate, &bitRate) == 0 else { continue }
            audio.append(AudioFacts(
                channels: Int(channels),
                sampleRate: rate,
                dataRate: bitRate,
                track: track
            ))
        }
        let fps = source_fps(opened)
        let duration = Film.interval(opened, count: count, fps: fps)
        let facts = FilmFacts(
            url: url,
            width: width,
            height: height,
            count: count,
            fps: fps > 0 ? fps : 25,
            bits: Int(source_bits(opened)),
            codecName: String(cString: source_codec(opened)),
            sourceCount: count,
            sourceFps: fps > 0 ? fps : 25,
            declaredCount: Int(source_declared(opened)),
            clipped: source_clipped(opened) != 0
        )
        let film = Film(facts: facts, audio: audio, frameDuration: duration, reader: opened)
        film.apply(map)
        film.fields = max(fields, 1)
        return film
    }

    private static func interval(_ file: OpaquePointer, count: Int, fps: Double) -> CMTime {
        if count >= 2 {
            let span = CMTimeSubtract(stamp(count - 1, file), stamp(0, file))
            let steps = Int64(count - 1)
            let scale = Int64(span.timescale) * steps
            if span.seconds > 0, scale <= Int64(Int32.max) {
                return CMTime(value: span.value, timescale: Int32(scale))
            }
            if span.seconds > 0 { return CMTime(seconds: span.seconds / Double(steps), preferredTimescale: 600_000) }
        }
        return CMTime(seconds: 1 / (fps > 0 ? fps : 25), preferredTimescale: 600_000)
    }

    private static func stamp(_ index: Int, _ file: OpaquePointer) -> CMTime {
        var value: Int64 = 0
        var scale: Int32 = 1
        if source_time(file, Int32(index), &value, &scale) != 0 || scale <= 0 {
            return .zero
        }
        return CMTime(value: value, timescale: scale)
    }

    private init(
        facts: FilmFacts,
        audio: [AudioFacts],
        frameDuration: CMTime,
        reader: OpaquePointer
    ) {
        self.plain = facts
        self.source = facts
        self.audio = audio
        self.sourceDuration = frameDuration
        self.reader = reader
    }


    /// Switch how many output pictures stand for one frame (1, or 2 for both fields of a blend).
    func setFields(_ count: Int) {
        fields = max(count, 1)
    }

    /// Which picture of its frame index `i` is: 0, or 1 for the later field.
    func field(_ index: Int) -> Int { max(index, 0) % fields }

    /// The frame (after preprocessing) behind index `i`.
    private func frameIndex(_ index: Int) -> Int { max(index, 0) / fields }

    /// Length of one picture as the app sees it.
    var frameDuration: CMTime {
        fields > 1 ? Film.scaled(plainFrameDuration, by: 1, over: Int64(fields)) : plainFrameDuration
    }

    /// The source frame behind a picture of the app, clamped to the film.
    func sourceIndex(_ index: Int) -> Int { plainSourceIndex(frameIndex(index)) }

    func time(for index: Int) -> CMTime {
        guard fields > 1 else { return plainTime(for: index) }
        let frame = frameIndex(index)
        let start = plainTime(for: frame)
        let part = field(index)
        guard part > 0 else { return start }
        return CMTimeAdd(start, Film.scaled(plainDuration(at: frame), by: Int64(part), over: Int64(fields)))
    }

    /// Start of every picture from zero, and the end of the last: the film clock of the screen.
    /// Built from the stamps once per map and field setting.
    private func clock() -> [CMTime] {
        if let clockCache { return clockCache }
        let total = max(plain.count * fields, 0)
        let origin = time(for: 0)
        var starts: [CMTime] = []
        starts.reserveCapacity(total + 1)
        for index in 0...total { starts.append(CMTimeSubtract(time(for: index), origin)) }
        clockCache = starts
        return starts
    }

    func duration(at index: Int) -> CMTime {
        guard fields > 1 else { return plainDuration(at: index) }
        return Film.scaled(plainDuration(at: frameIndex(index)), by: 1, over: Int64(fields))
    }

    func frame(at index: Int) async throws -> Decoded {
        try decode(at: index)
    }

    /// Decodes on the calling thread. One film is not safe to share between threads.
    /// Both pictures of a frame show the same source frame.
    func decode(at index: Int) throws -> Decoded {
        guard fields > 1 else { return try plainDecode(at: index) }
        var decoded = try plainDecode(at: frameIndex(index))
        let clamped = min(max(index, 0), max(facts.count - 1, 0))
        decoded.index = clamped
        decoded.time = time(for: clamped)
        return decoded
    }

    /// Previous, current, next frame around the frame behind index `i`; with fields both
    /// pictures of a frame share one window. `frames` names the source frame of each plane.
    /// With `qp` the stack carries one more plane per frame after the color planes: its block QPs (QP/51),
    /// for a net with `qp_map`. A picture without them is an error, not a blank plane.
    func window(at index: Int, frames: Int, qp: Bool = false) async throws -> (stack: [Float], current: Decoded, frames: FrameKeys) {
        guard fields > 1 else { return try plainWindow(at: index, frames: frames, qp: qp) }
        var window = try plainWindow(at: frameIndex(index), frames: frames, qp: qp)
        let clamped = min(max(index, 0), max(facts.count - 1, 0))
        window.current.index = clamped
        window.current.time = time(for: clamped)
        return window
    }

    /// Switch the preprocessing. Nil shows every source frame again.
    func apply(_ next: FrameMap?) {
        clockCache = nil
        virtualHeld = [:]
        virtualOrder = []
        pairHeld = [:]
        pairOrder = []
        guard let next, next.rawCount == source.count, next.count > 0 else {
            map = nil
            plain = source
            return
        }
        map = next
        var logical = source
        logical.count = next.count
        logical.fps = next.fps(source: source.fps)
        logical.cycle = next.cycle
        logical.plan = next.plan
        plain = logical
    }

    /// Length of one frame after preprocessing.
    private var plainFrameDuration: CMTime {
        guard let map else { return sourceDuration }
        return CMTimeMultiplyByRatio(sourceDuration, multiplier: Int32(map.cycle), divisor: Int32(map.cycle - 1))
    }

    /// The source frame behind a frame of the app, clamped to the film.
    private func plainSourceIndex(_ index: Int) -> Int {
        let clamped = min(max(index, 0), max(plain.count - 1, 0))
        guard let map else { return clamped }
        return map.raw[clamped]
    }

    deinit {
        source_close(reader)
    }

    private func plainTime(for index: Int) -> CMTime {
        guard plain.count > 0 else { return .zero }
        if let map {
            // Even steps from the first source stamp: `cycle` source frames become `cycle - 1`.
            let start = Film.stamp(0, reader)
            return CMTimeAdd(start, Film.scaled(sourceDuration, by: Int64(max(index, 0)) * Int64(map.cycle), over: Int64(map.cycle - 1)))
        }
        if index < plain.count { return Film.stamp(max(index, 0), reader) }
        let last = Film.stamp(plain.count - 1, reader)
        let extra = index - (plain.count - 1)
        guard extra > 0, extra <= Int(Int32.max) else { return last }
        return CMTimeAdd(last, CMTimeMultiply(plainFrameDuration, multiplier: Int32(extra)))
    }

    /// `duration · multiplier / divisor` in 64 bits. CMTimeMultiplyByRatio takes 32-bit factors,
    /// so long films and fine timescales overflow it.
    static func scaled(_ duration: CMTime, by multiplier: Int64, over divisor: Int64) -> CMTime {
        guard divisor > 0, duration.timescale > 0 else { return .zero }
        let (value, overflow) = duration.value.multipliedReportingOverflow(by: multiplier)
        let scale = Int64(duration.timescale) * divisor
        if !overflow, scale <= Int64(Int32.max) {
            return CMTime(value: value, timescale: Int32(scale))
        }
        let seconds = Double(duration.value) * Double(multiplier) / (Double(duration.timescale) * Double(divisor))
        return CMTime(seconds: seconds, preferredTimescale: 90_000)
    }

    private func plainDuration(at index: Int) -> CMTime {
        if map != nil { return plainFrameDuration }
        guard index + 1 < plain.count else { return plainFrameDuration }
        let delta = CMTimeSubtract(plainTime(for: index + 1), plainTime(for: index))
        return delta.seconds > 0 ? delta : plainFrameDuration
    }

    /// Decodes on the calling thread. One film is not safe to share between threads.
    private func plainDecode(at index: Int) throws -> Decoded {
        let clamped = min(max(index, 0), max(plain.count - 1, 0))
        if let map, map.op(at: clamped) != 0 {
            return try decodeVirtual(clamped, map: map)
        }
        var decoded = try decodeSource(plainSourceIndex(clamped))
        decoded.index = clamped
        decoded.time = plainTime(for: clamped)
        return decoded
    }

    /// A frame the time plan computes from its source neighbors, held like the source frames.
    private func decodeVirtual(_ index: Int, map: FrameMap) throws -> Decoded {
        if let hit = virtualHeld[index] { return hit }
        let op = map.op(at: index)
        guard let first = TimeSolver.firstSource(main: map.raw[index], op: op) else {
            throw CLIError("Bild \(index + 1): unbekanntes Rezept \(op)")
        }
        let pair: (s3: [Float], s4: [Float])
        if let hit = pairHeld[first] {
            pair = hit
        } else {
            var planes: [[Float]] = []
            for offset in 0..<TimeSolver.inputs {
                planes.append(try decodeSource(first + offset).rgb)
            }
            pair = TimeSolver.reconstructPair(planes, width: plain.width, height: plain.height, params: map.solver)
            pairHeld[first] = pair
            pairOrder.append(first)
            while pairOrder.count > 2 { pairHeld.removeValue(forKey: pairOrder.removeFirst()) }
        }
        let rgb = op == TimeSolver.opS3 ? pair.s3 : pair.s4
        let decoded = Decoded(index: index, time: plainTime(for: index), width: plain.width, height: plain.height, rgb: rgb)
        virtualHeld[index] = decoded
        virtualOrder.append(index)
        while virtualOrder.count > 4 {
            virtualHeld.removeValue(forKey: virtualOrder.removeFirst())
        }
        return decoded
    }

    /// 8-bit luma of a source frame on a grid of every `step`-th pixel, for frame comparisons.
    /// Reading the frames in order never seeks.
    func luma(source index: Int, step: Int, into buffer: inout [UInt8]) throws -> (width: Int, height: Int) {
        let needed = ((plain.width + step - 1) / step) * ((plain.height + step - 1) / step)
        if buffer.count < needed { buffer = [UInt8](repeating: 0, count: needed) }
        var width: Int32 = 0
        var height: Int32 = 0
        let status = buffer.withUnsafeMutableBufferPointer { out -> Int32 in
            guard let base = out.baseAddress else { return -1 }
            return source_luma(reader, Int32(index), base, Int32(out.count), Int32(step), &width, &height)
        }
        guard status == 0 else { throw CLIError(String(cString: source_error(reader))) }
        return (Int(width), Int(height))
    }

    /// A source frame as the file holds it, for diagnosis. Ignores the map.
    func decodeRaw(source index: Int) throws -> Decoded { try decodeSource(index) }

    /// Time stamp of a source frame in the file.
    func sourceTime(_ index: Int) -> CMTime {
        Film.stamp(min(max(index, 0), max(source.count - 1, 0)), reader)
    }

    /// One frame of the file, by its own index. Held by that index, so a map change keeps the hold.
    private func decodeSource(_ index: Int) throws -> Decoded {
        let clamped = min(max(index, 0), max(source.count - 1, 0))
        if let hit = held[clamped] { return hit }
        let plane = plain.width * plain.height
        var rgb = [Float](repeating: 0, count: plane * 3)
        var width: Int32 = 0
        var height: Int32 = 0
        let status = rgb.withUnsafeMutableBufferPointer { buffer -> Int32 in
            guard let base = buffer.baseAddress else { return -1 }
            return source_frame(reader, Int32(clamped), base, Int32(buffer.count), &width, &height)
        }
        guard status == 0, width > 0, height > 0 else {
            throw CLIError(String(cString: source_error(reader)))
        }
        let pictureWidth = Int(width)
        let pictureHeight = Int(height)
        if pictureWidth != plain.width || pictureHeight != plain.height {
            throw CLIError("Bild \(clamped + 1) ist \(pictureWidth)×\(pictureHeight), der Film \(plain.width)×\(plain.height)")
        }
        let decoded = Decoded(
            index: clamped,
            time: Film.stamp(clamped, reader),
            width: pictureWidth,
            height: pictureHeight,
            rgb: rgb,
            qp: try? QPMap.read(from: reader)
        )
        remember(decoded)
        return decoded
    }

    /// Previous, current, next. The same edge repeat as `iter_reconstructions`.
    /// `frames` names the source frame of each plane (the edge repeats the first or last one).
    /// With a frame map the neighbors are the kept frames, so a repeat never stands in for one.
    private func plainWindow(at index: Int, frames: Int, qp: Bool) throws -> (stack: [Float], current: Decoded, frames: FrameKeys) {
        let radius = frames / 2
        var planes: [[Float]] = []
        var qpPlanes: [[Float]] = []
        var slots: [Int] = []
        var variants: [Int] = []
        var current: Decoded?
        for dt in -radius...radius {
            let slot = min(max(index + dt, 0), max(plain.count - 1, 0))
            let decoded = try plainDecode(at: slot)
            planes.append(decoded.rgb)
            if qp {
                guard let map = decoded.qp else {
                    throw CLIError("Bild \(slot + 1): keine H.264-Block-QPs. Ein Modell mit QP-Karte braucht H.264-Material ohne Zeitplan-Rekonstruktion.")
                }
                qpPlanes.append(map.plane(x: 0, y: 0, width: decoded.width, height: decoded.height))
            }
            slots.append(plainSourceIndex(slot))
            variants.append(map?.variant(at: slot) ?? 0)
            if dt == 0 { current = decoded }
        }
        guard let current else { throw CLIError("Bild \(index) fehlt") }
        return (Pixels.stack(planes + qpPlanes), current, FrameKeys(film: plain.url, slots: slots, variants: variants))
    }

    private func remember(_ decoded: Decoded) {
        if held[decoded.index] == nil { heldOrder.append(decoded.index) }
        held[decoded.index] = decoded
        while heldOrder.count > Film.heldLimit {
            held.removeValue(forKey: heldOrder.removeFirst())
        }
    }
}
