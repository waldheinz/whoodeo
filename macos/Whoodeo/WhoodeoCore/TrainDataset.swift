import Foundation
import MLX

/// One packed training example: `in_frames` low frames, the master at t, and the codec vector.
struct TrainSampleMeta: Sendable {
    var name: String
    /// Master frame of the (first) target (`high`).
    var frame: Int
    /// Center low frame of the input; equals `frame` for a 1/1 preset.
    var lowFrame: Int
    var rung: String
    var preset: String
    var codec: String
}

struct TrainSample {
    var low: MLXArray   // (1, h, w, 3·in_frames) in [0, 1]
    var high: MLXArray  // (out_frames, 2h, 2w, 3) in [0, 1], the targets of one window in order
    var condition: MLXArray // (1, condition_size)
    var unknown: Bool
    var meta: TrainSampleMeta
}

/// Reads orig/low clip pairs from the catalog database, cuts 3-frame crops, and
/// builds batches in the same [0, 1] NHWC layout as inference. A sample picks a
/// rung (uniform, or by `--rung-weights`), then a preset of that rung uniformly,
/// then a clip of that preset weighted by its frames.
final class TrainDataset {
    let split: String
    let config: TrainConfig
    private let root: URL
    private let rungGroups: [RungGroup]
    private let seed: UInt64
    private let unknownChance: Float
    private var syncCursor: TrainCursor?

    var count: Int { rungGroups.reduce(0) { $0 + $1.clipCount } }

    init(db: WhoodeoDB, split: String, config: TrainConfig, seed: UInt64, log: Bool = true) throws {
        guard let root = try db.datasetRoot() else {
            throw CLIError("kein dataset_root in der Datenbank")
        }
        self.root = root
        self.split = split
        self.config = config
        self.unknownChance = split == "train" ? config.codecUnknown : 0
        self.seed = seed &+ (split == "val" ? 1 : 0)
        let catalog = try db.trainingPairs(split: split, rungs: config.rungs, presets: config.presets)
        var kept: [TrainingPair] = []
        var skipped = 0
        for pair in catalog {
            // Rows exist only for finished files (make-low records after the rename), so no file check here.
            if let crop = config.cropSize, pair.width < crop || pair.height < crop {
                skipped += 1
                continue
            }
            if pair.frames < 1 || pair.frameCount < 1 || pair.frameRatioNum < 1 || pair.frameRatioDen < 1 {
                skipped += 1
                continue
            }
            // out-frames 2 needs ratio 2/1 (both master fields). out-frames 1 uses
            // masterIndex for any ratio, so 1/1 and 2/1 can share one run.
            // latent_up with 2/1 crashed in the compiled step, so only that is refused.
            if config.outFrames > 1, (pair.frameRatioNum, pair.frameRatioDen) != (config.outFrames, 1) {
                throw CLIError(
                    "out-frames \(config.outFrames) braucht Presets mit frame_ratio \(config.outFrames)/1 (ein Low-Bild aus \(config.outFrames) Master-Bildern); "
                        + "\(pair.preset) hat \(pair.frameRatioNum)/\(pair.frameRatioDen)"
                )
            }
            if !config.isSimple, (pair.frameRatioNum, pair.frameRatioDen) != (1, 1) {
                throw CLIError(
                    "arch \(config.arch) braucht Presets mit frame_ratio 1/1; "
                        + "\(pair.preset) hat \(pair.frameRatioNum)/\(pair.frameRatioDen). "
                        + "Für 2/1-Presets: --arch simple (out-frames 1, oder 2 zum Verdoppeln)"
                )
            }
            if pair.lowFrames < config.inFrames {
                skipped += 1
                continue
            }
            // Block QPs come from H.264, MPEG-4 and MPEG-1/2 only; a net with qp_map gets no stand-in for other codecs.
            if config.qpMap, !SourceCodec.detect(ffmpegName: pair.codec).givesQP {
                throw CLIError("qp-map braucht Lows aus H.264, MPEG-4 oder MPEG-2, \(pair.preset) ist \(pair.codec)")
            }
            kept.append(pair)
        }
        for pattern in config.presets where !kept.contains(where: { fnmatch(pattern, $0.preset, 0) == 0 }) {
            throw CLIError("Preset \(pattern) hat keine \(split)-Clips (whoodeo-train presets listet alle)")
        }
        if kept.isEmpty {
            let wanted = config.rungs.isEmpty ? "den Katalog" : "rungs \(config.rungs.joined(separator: ","))"
            throw CLIError("keine \(split)-Paare für \(wanted)")
        }
        self.rungGroups = Dictionary(grouping: kept, by: \.rung).keys.sorted(by: TrainDataset.rungOrder).map { rung in
            let pairs = kept.filter { $0.rung == rung }
            let presets = Dictionary(grouping: pairs, by: \.preset).keys.sorted().map { name in
                PresetGroup(pairs: pairs.filter { $0.preset == name })
            }
            return RungGroup(rung: rung, weight: config.rungWeight(rung), presets: presets)
        }
        if log {
            let presetCount = Set(kept.map(\.preset)).count
            fputs("dataset \(split): \(kept.count) Clips, \(rungGroups.count) Stufen, \(presetCount) Presets, \(skipped) übersprungen\n", stderr)
            let weightSum = rungGroups.reduce(0) { $0 + $1.weight }
            for group in rungGroups {
                let share = weightSum > 0 ? 100 * Double(group.weight) / Double(weightSum) : 0
                fputs(
                    "  Stufe \(group.rung): \(group.clipCount) Clips, \(group.presets.count) Presets, Gewicht \(group.weight) (\(String(format: "%.1f", share)) %)\n",
                    stderr
                )
            }
        }
    }

    /// Numeric rungs (480, 720, 1080) in size order; anything else after them, by name.
    static func rungOrder(_ a: String, _ b: String) -> Bool {
        switch (Int(a), Int(b)) {
        case let (x?, y?) where x != y: return x < y
        case (_?, nil): return true
        case (nil, _?): return false
        default: return a < b
        }
    }

    func makeCursor(seed: UInt64? = nil) -> TrainCursor {
        TrainCursor(
            root: root, rungGroups: rungGroups, config: config,
            unknownChance: unknownChance, split: split, seed: seed ?? self.seed
        )
    }

    func batch(_ size: Int) throws -> (low: MLXArray, high: MLXArray, condition: MLXArray) {
        if syncCursor == nil { syncCursor = makeCursor() }
        return try syncCursor!.batch(size)
    }

    /// First `count` samples from a fresh cursor, so the set is deterministic. `compact` runs as each is read.
    func previewSamples(_ count: Int, map: (TrainSample) -> TrainSample = { $0 }) throws -> [TrainSample] {
        try makeCursor().previewSamples(count, map: map)
    }

    /// The queue holds two batches per worker, so a few slow reads from the share (a cold seek
    /// into a master takes up to a second) do not drain it at once.
    func prefetcher(workers: Int, batch: Int) -> TrainPrefetcher {
        TrainPrefetcher(dataset: self, workers: workers, batchSize: batch, capacity: max(5, 2 * workers), seed: seed)
    }

    /// NHWC with the color of all frames first (3 channels each), then, with `qp`, one QP plane per frame.
    static func packLow(_ planes: [[Float]], qp: [[Float]]? = nil, width: Int, height: Int) -> [Float] {
        let plane = width * height
        let channels = 3 * planes.count + (qp?.count ?? 0)
        var out = [Float](repeating: 0, count: height * width * channels)
        for y in 0..<height {
            for x in 0..<width {
                let pix = y * width + x
                var channel = 0
                for frame in planes {
                    for c in 0..<3 {
                        out[(pix * channels) + channel] = frame[c * plane + pix]
                        channel += 1
                    }
                }
                for map in qp ?? [] {
                    out[(pix * channels) + channel] = map[pix]
                    channel += 1
                }
            }
        }
        return out
    }

    static func planarToNHWC(_ planar: [Float], width: Int, height: Int) -> [Float] {
        let plane = width * height
        var out = [Float](repeating: 0, count: plane * 3)
        for y in 0..<height {
            for x in 0..<width {
                let pix = y * width + x
                out[pix * 3 + 0] = planar[0 * plane + pix]
                out[pix * 3 + 1] = planar[1 * plane + pix]
                out[pix * 3 + 2] = planar[2 * plane + pix]
            }
        }
        return out
    }
}

/// One independent reader: own RNG and own FFmpeg handles (contexts are not thread-safe).
final class TrainCursor {
    private let root: URL
    private let rungGroups: [RungGroup]
    private let config: TrainConfig
    private let unknownChance: Float
    private let split: String
    private var rng: SplitMix64
    private var handles = LRUHandleCache(limit: 8)

    init(root: URL, rungGroups: [RungGroup], config: TrainConfig, unknownChance: Float, split: String, seed: UInt64) {
        self.root = root
        self.rungGroups = rungGroups
        self.config = config
        self.unknownChance = unknownChance
        self.split = split
        self.rng = SplitMix64(seed: seed)
    }

    func batch(_ size: Int) throws -> (low: MLXArray, high: MLXArray, condition: MLXArray) {
        var lows: [MLXArray] = []
        var highs: [MLXArray] = []
        var conds: [MLXArray] = []
        var attempts = 0
        while lows.count < size {
            attempts += 1
            if attempts > size * 20 {
                throw CLIError("keine gültigen \(split)-Crops gefunden")
            }
            guard let sample = try nextSample() else { continue }
            lows.append(sample.low)
            highs.append(sample.high)
            conds.append(sample.condition)
        }
        return (concatenated(lows, axis: 0), concatenated(highs, axis: 0), concatenated(conds, axis: 0))
    }

    func previewSamples(_ count: Int, map: (TrainSample) -> TrainSample = { $0 }) throws -> [TrainSample] {
        let want = max(count, 0)
        var out: [TrainSample] = []
        var attempts = 0
        while out.count < want {
            attempts += 1
            if attempts > max(want, 1) * 20 {
                throw CLIError("keine gültigen \(split)-Bilder für die Validierung")
            }
            guard let sample = try nextSample() else { continue }
            out.append(map(sample))
        }
        return out
    }

    private func nextSample() throws -> TrainSample? {
        let pair = pickPair()
        let origURL = root.appendingPathComponent(pair.origRelPath)
        let lowURL = root.appendingPathComponent(pair.lowRelPath)
        let orig = try handles.open(origURL, label: pair.origRelPath, frames: pair.frames)
        let low = try handles.open(lowURL, label: pair.lowRelPath, frames: pair.lowFrames, qp: config.qpMap)
        // Interior low frames only, so all neighbours L[t±radius] are real, and every target
        // M[target ..< target + outFrames] exists in the master. Low frame k of the clip
        // trains against master frame startFrame + k·num/den (2 outputs on 2/1: M[2k], M[2k+1]).
        let radius = config.inFrames / 2
        let masterCount = min(orig.count, pair.frames)
        let first: (Int) -> Int = { [config] t in
            config.outFrames > 1 ? pair.startFrame + t * pair.frameRatioNum : pair.masterIndex(lowIndex: t)
        }
        var lastLow = min(low.count, pair.lowFrames) - 1 - radius
        while lastLow >= radius, first(lastLow) + config.outFrames - 1 > masterCount - 1 { lastLow -= 1 }
        if lastLow < radius { return nil }
        let t = radius + Int(rng.next() % UInt64(lastLow - radius + 1))
        let target = first(t)
        let window = (-radius...radius).map { t + $0 }
        var ox = 0, oy = 0, cropW = orig.width, cropH = orig.height
        if let crop = config.cropSize {
            guard let origin = randomOrigin(width: orig.width, height: orig.height, crop: crop, rng: &rng) else {
                return nil
            }
            ox = origin.x
            oy = origin.y
            cropW = crop
            cropH = crop
        } else {
            cropW = orig.width - orig.width % 2
            cropH = orig.height - orig.height % 2
        }
        let lx = ox / 2, ly = oy / 2, lw = cropW / 2, lh = cropH / 2
        if low.width < lx + lw || low.height < ly + lh { return nil }
        // Sequential frames on the same low handle: one seek, then decode forward.
        let tLow = Date()
        // The QP plane is cut from the same window as the picture (blocks spread to pixels first, then cropped).
        var lowPlanes: [[Float]] = []
        var qpPlanes: [[Float]] = []
        for frame in window {
            let cut = try low.cropWithQP(frame: frame, x: lx, y: ly, width: lw, height: lh)
            lowPlanes.append(cut.rgb)
            if let qp = cut.qp { qpPlanes.append(qp) }
        }
        ValClock.decodeLow += Date().timeIntervalSince(tLow)
        let targets = (0..<config.outFrames).map { target + $0 }
        let tMaster = Date()
        let highNHWC = try targets.flatMap {
            TrainDataset.planarToNHWC(try orig.crop(frame: $0, x: ox, y: oy, width: cropW, height: cropH), width: cropW, height: cropH)
        }
        ValClock.decodeMaster += Date().timeIntervalSince(tMaster)
        let tPrep = Date()
        let lowNHWC = TrainDataset.packLow(lowPlanes, qp: config.qpMap ? qpPlanes : nil, width: lw, height: lh)
        let detected = SourceCodec.detect(ffmpegName: pair.codec)
        let unknown = unknownChance > 0 && rng.unit() < unknownChance
        let codec: SourceCodec = unknown ? .unknown : detected
        let vector = codec.vector(size: config.netConditionSize)
        let sample = TrainSample(
            low: MLXArray(lowNHWC, [1, lh, lw, (config.qpMap ? 4 : 3) * window.count]),
            high: MLXArray(highNHWC, [targets.count, cropH, cropW, 3]),
            condition: MLXArray(vector, [1, config.netConditionSize]),
            unknown: unknown,
            meta: TrainSampleMeta(
                name: pair.name, frame: target, lowFrame: t, rung: pair.rung, preset: pair.preset, codec: pair.codec
            )
        )
        ValClock.preprocess += Date().timeIntervalSince(tPrep)
        return sample
    }

    private func pickPair() -> TrainingPair {
        let rung = pickRung()
        let preset = rung.presets[Int(rng.next() % UInt64(rung.presets.count))]
        return preset.pick(rng.next())
    }

    private func pickRung() -> RungGroup {
        let total = rungGroups.reduce(0) { $0 + $1.weight }
        var rest = Int(rng.next() % UInt64(total))
        for group in rungGroups {
            if rest < group.weight { return group }
            rest -= group.weight
        }
        return rungGroups.last!
    }

    private func randomOrigin(width: Int, height: Int, crop: Int, rng: inout SplitMix64) -> (x: Int, y: Int)? {
        if width < crop || height < crop { return nil }
        let maxX = (width - crop) / 2
        let maxY = (height - crop) / 2
        let x = Int(rng.next() % UInt64(maxX + 1)) * 2
        let y = Int(rng.next() % UInt64(maxY + 1)) * 2
        return (x, y)
    }
}

/// The presets of one rung. A sample draws this rung by `weight`, then a preset uniformly.
struct RungGroup {
    let rung: String
    let weight: Int
    let presets: [PresetGroup]
    var clipCount: Int { presets.reduce(0) { $0 + $1.pairs.count } }
}

/// The clips of one preset; `pick` draws one weighted by its frame count.
struct PresetGroup {
    let pairs: [TrainingPair]
    private let ends: [Int]

    init(pairs: [TrainingPair]) {
        self.pairs = pairs
        var sum = 0
        ends = pairs.map { sum += $0.frameCount; return sum }
    }

    func pick(_ random: UInt64) -> TrainingPair {
        let r = Int(random % UInt64(ends.last!))
        var lo = 0, hi = ends.count - 1
        while lo < hi {
            let mid = (lo + hi) / 2
            if ends[mid] > r { hi = mid } else { lo = mid + 1 }
        }
        return pairs[lo]
    }
}

/// Bounded background batch queue. Each worker has its own FFmpeg cache and derived seed.
final class TrainPrefetcher: @unchecked Sendable {
    typealias Batch = (low: MLXArray, high: MLXArray, condition: MLXArray)

    private let lock = NSCondition()
    private var items: [Result<Batch, Error>] = []
    private let capacity: Int
    private var cancelled = false
    private var active = 0
    private var threads: [Thread] = []

    init(dataset: TrainDataset, workers: Int, batchSize: Int, capacity: Int, seed: UInt64) {
        self.capacity = max(capacity, 1)
        let count = max(workers, 1)
        active = count
        for index in 0..<count {
            let cursor = dataset.makeCursor(seed: seed &+ UInt64(index) &* 0x9E3779B97F4A7C15)
            let thread = Thread { [weak self] in
                self?.run(cursor: cursor, batchSize: batchSize)
            }
            thread.name = "whoodeo.prefetch.\(index)"
            thread.qualityOfService = .userInitiated
            threads.append(thread)
            thread.start()
        }
    }

    func next() throws -> Batch {
        lock.lock()
        defer { lock.unlock() }
        while items.isEmpty && !cancelled && active > 0 {
            lock.wait()
        }
        if let first = items.first {
            items.removeFirst()
            lock.broadcast()
            return try first.get()
        }
        if cancelled {
            throw CLIError("prefetch abgebrochen")
        }
        throw CLIError("prefetch leer")
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.broadcast()
        lock.unlock()
    }

    private func run(cursor: TrainCursor, batchSize: Int) {
        while true {
            lock.lock()
            if cancelled {
                active -= 1
                lock.broadcast()
                lock.unlock()
                return
            }
            while items.count >= capacity && !cancelled {
                lock.wait()
            }
            if cancelled {
                active -= 1
                lock.broadcast()
                lock.unlock()
                return
            }
            lock.unlock()
            let result: Result<Batch, Error>
            do {
                result = .success(try cursor.batch(batchSize))
            } catch {
                result = .failure(error)
            }
            lock.lock()
            if cancelled {
                active -= 1
                lock.broadcast()
                lock.unlock()
                return
            }
            items.append(result)
            if case .failure = result {
                cancelled = true
                active -= 1
                lock.broadcast()
                lock.unlock()
                return
            }
            lock.broadcast()
            lock.unlock()
        }
    }
}

/// Small LRU of open FFmpeg readers, so a batch does not reopen the same files.
final class LRUHandleCache {
    private let limit: Int
    private var order: [String] = []
    private var maps: [String: SourceHandle] = [:]

    init(limit: Int) { self.limit = limit }

    func open(_ url: URL, label: String? = nil, frames: Int? = nil, qp: Bool = false) throws -> SourceHandle {
        let key = url.path
        if let hit = maps[key] {
            order.removeAll { $0 == key }
            order.append(key)
            return hit
        }
        let handle = try SourceHandle(url: url, label: label, expectedCount: frames, qp: qp)
        maps[key] = handle
        order.append(key)
        while maps.count > limit, let oldest = order.first {
            order.removeFirst()
            maps[oldest]?.close()
            maps.removeValue(forKey: oldest)
        }
        return handle
    }

    deinit {
        for handle in maps.values { handle.close() }
    }
}

/// Thin wrapper around `source_open_fast` / `source_frame` for training.
final class SourceHandle {
    let url: URL
    /// What errors call the file: its path relative to the dataset root, else the full path.
    let label: String
    let width: Int
    let height: Int
    let count: Int
    private var reader: OpaquePointer?
    private var frames: [Int: [Float]] = [:]
    private var maps: [Int: QPMap] = [:]
    private var frameOrder: [Int] = []
    private let frameLimit = 6
    /// Also read the block QPs of every decoded picture (H.264, MPEG-4 and MPEG-2, else reading a picture throws).
    let qp: Bool

    init(url: URL, label: String? = nil, expectedCount: Int? = nil, qp: Bool = false) throws {
        self.url = url
        self.label = label ?? url.path
        self.qp = qp
        var message = [CChar](repeating: 0, count: 512)
        let opened = message.withUnsafeMutableBufferPointer { buffer in
            url.path.withCString { source_open_fast($0, buffer.baseAddress, Int32(buffer.count)) }
        }
        guard let opened else {
            let detail = String(cString: message)
            throw CLIError(detail.isEmpty ? "kein Bild in \(label)" : "\(label): \(detail)")
        }
        var count = Int(source_count(opened))
        if let expected = expectedCount, expected > 0 {
            _ = source_set_count(opened, Int32(expected))
            count = expected
        }
        let width = Int(source_width(opened))
        let height = Int(source_height(opened))
        guard count > 0, width > 0, height > 0 else {
            source_close(opened)
            throw CLIError("keine Bilder in \(label)")
        }
        self.reader = opened
        self.width = width
        self.height = height
        self.count = count
    }

    func crop(frame: Int, x: Int, y: Int, width cropW: Int, height cropH: Int) throws -> [Float] {
        try cropWithQP(frame: frame, x: x, y: y, width: cropW, height: cropH).rgb
    }

    /// The same window of the picture and, when this handle reads them, of its QP plane (QP/51 per pixel).
    func cropWithQP(frame: Int, x: Int, y: Int, width cropW: Int, height cropH: Int) throws -> (rgb: [Float], qp: [Float]?) {
        let rgb = try decode(frame)
        let qpPlane = maps[min(max(frame, 0), max(count - 1, 0))]?.plane(x: x, y: y, width: cropW, height: cropH)
        let plane = width * height
        var out = [Float](repeating: 0, count: cropW * cropH * 3)
        let outPlane = cropW * cropH
        for c in 0..<3 {
            for row in 0..<cropH {
                let src = c * plane + (y + row) * width + x
                let dst = c * outPlane + row * cropW
                out.replaceSubrange(dst ..< dst + cropW, with: rgb[src ..< src + cropW])
            }
        }
        return (out, qpPlane)
    }

    private func decode(_ index: Int) throws -> [Float] {
        let clamped = min(max(index, 0), max(count - 1, 0))
        if let hit = frames[clamped] { return hit }
        var rgb = [Float](repeating: 0, count: width * height * 3)
        var outW: Int32 = 0
        var outH: Int32 = 0
        guard let reader else { throw CLIError("Quelle schon geschlossen: \(label)") }
        let status = rgb.withUnsafeMutableBufferPointer { buffer -> Int32 in
            guard let base = buffer.baseAddress else { return -1 }
            return source_frame(reader, Int32(clamped), base, Int32(buffer.count), &outW, &outH)
        }
        guard status == 0, Int(outW) == width, Int(outH) == height else {
            throw CLIError("\(label): \(String(cString: source_error(reader)))")
        }
        if qp {
            do {
                maps[clamped] = try QPMap.read(from: reader)
            } catch {
                throw CLIError("\(label) Bild \(clamped): \(error)")
            }
        }
        frames[clamped] = rgb
        frameOrder.append(clamped)
        if frameOrder.count > frameLimit, let oldest = frameOrder.first {
            frameOrder.removeFirst()
            frames.removeValue(forKey: oldest)
            maps.removeValue(forKey: oldest)
        }
        return rgb
    }

    func close() {
        if let reader {
            source_close(reader)
            self.reader = nil
        }
        frames.removeAll()
        maps.removeAll()
    }

    deinit { close() }
}

/// Small reproducible RNG for dataset sampling (seed 42 by default).
struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    mutating func unit() -> Float {
        Float(next() >> 40) / Float(1 << 24)
    }
}
