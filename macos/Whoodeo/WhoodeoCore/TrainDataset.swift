import CoreVideo
import Foundation
import MLX

/// One packed training example: `in_frames` degraded frames, the target at t, and the condition vector (`FilmCondition`).
struct TrainSampleMeta: Sendable {
    var name: String
    /// Frame of the original that is the target.
    var frame: Int
    /// Height of the whole low picture the sample was cut from (the FiLM size input).
    var lowHeight: Int
    /// Recipe and drawn values, e.g. `x264 · bicubic · blur 0.81 p 2.90 b 0.050 · crf 21.4 · gop 37 bf 3`.
    var degrade: String
    var codec: SourceCodec
    /// What the net was told besides the codec and the size, see `DegradePlan.controls`.
    var controls: [FilmControl: Float]
}

struct TrainSample {
    var low: MLXArray   // (1, h, w, 3·in_frames [+ in_frames QP planes]) in [0, 1]
    var high: MLXArray  // (1, 2h, 2w, 3) in [0, 1]
    var condition: MLXArray // (1, condition_size)
    var meta: TrainSampleMeta
}

/// Samples stacked along the batch axis.
struct TrainBatch {
    var low: MLXArray
    var high: MLXArray
    var condition: MLXArray

    init(_ samples: [TrainSample]) {
        low = concatenated(samples.map(\.low), axis: 0)
        high = concatenated(samples.map(\.high), axis: 0)
        condition = concatenated(samples.map(\.condition), axis: 0)
    }
}

/// Reads windows of the originals (`SourceScan`: the video files under the dataset root) and degrades them on the fly
/// (`DegradeConfig`): the input and the target come from the same decoded window, so they line up by construction.
/// A sample picks a source weighted by its frames, a low height (`low_height`, log-uniform), scales the window of
/// the original down to twice that height, then runs a recipe drawn by weight.
final class TrainDataset {
    let split: String
    let config: TrainConfig
    let degrade: DegradeConfig
    let scanner: SourceScan
    private let pool: SourcePool
    private let seed: UInt64
    private var syncCursor: TrainCursor?

    var count: Int { pool.sources.count }

    /// One line when the catalog changed, else nil. Example: `Quellen: +12 (289)`.
    func changeLog(since previous: TrainDataset) -> String? {
        let after = Set(pool.sources.map(\.path)), before = Set(previous.pool.sources.map(\.path))
        guard after != before else { return nil }
        let delta = count - previous.count
        return "Quellen: \(delta > 0 ? "+" : "")\(delta) (\(count))"
    }

    /// The sources of `split` from a fresh scan. One scanner serves a whole run, so what it skipped or blocked is
    /// logged once. `runName` binds the val list (`Models/<run>/val.txt`); `writeVal` writes it at the start of a new run.
    init(scanner: SourceScan, split: String, config: TrainConfig, seed: UInt64, log: Bool = true, runName: String? = nil, writeVal: Bool = false) throws {
        if config.outFrames > 1 {
            throw CLIError("out-frames \(config.outFrames) braucht eine Stufe, die die Bildrate halbiert; die gibt es im Degradierungs-Baukasten noch nicht")
        }
        self.scanner = scanner
        self.split = split
        self.config = config
        let degrade = try DegradeConfig.load(path: config.degrade)
        self.degrade = degrade
        self.seed = seed &+ (split == "val" ? 1 : 0)
        let window = degrade.longestWindow(inFrames: config.inFrames)
        let heights = degrade.lowHeightRange
        let found = scanner.scan(minHeight: 2 * heights.last!, minFrames: window)
        if let runName {
            try scanner.bindVal(runName: runName, seed: config.seed, write: writeVal, from: found.map(\.path))
        }
        let kept = scanner.withSplit(found).filter { $0.split == split }
        if kept.isEmpty {
            if split == "val", let runName {
                throw CLIError("keine der Val-Quellen aus Models/\(runName)/val.txt ist noch vorhanden")
            }
            throw CLIError("keine \(split)-Quellen unter \(scanner.root.path)")
        }
        self.pool = SourcePool(sources: kept)
        if log {
            fputs("dataset \(split): \(kept.count) Quellen, Lowhöhe \(heights.first!)…\(heights.last!)\n", stderr)
            if split == "train" {
                let total = degrade.recipes.reduce(0) { $0 + ($1.weight ?? 1) }
                let recipes = degrade.recipes.map { "\($0.name) \(String(format: "%.0f", 100 * ($0.weight ?? 1) / total)) %" }
                fputs("  Rezepte: \(recipes.joined(separator: ", "))\n", stderr)
            }
        }
    }

    func makeCursor(seed: UInt64? = nil) -> TrainCursor {
        TrainCursor(
            scanner: scanner, pool: pool, degrade: degrade, config: config,
            seed: seed ?? self.seed
        )
    }

    /// A batch from the one cursor of the synchronous path (`workers` 0): its samples come from the same region.
    func batch(_ size: Int) throws -> TrainBatch {
        if syncCursor == nil { syncCursor = makeCursor() }
        return try TrainBatch((0..<size).map { _ in try syncCursor!.sample() })
    }

    /// `count` samples, sample i always from its own seed, so the set is the same in every validation of a run.
    /// Read by `readers` cursors in parallel; `map` runs one at a time as each is read.
    func previewSamples(_ count: Int, readers: Int, map: (TrainSample) -> TrainSample) throws -> [TrainSample] {
        let count = max(count, 0)
        let workers = min(max(readers, 1), max(count, 1))
        let lock = NSLock()
        var results = [Result<TrainSample, Error>?](repeating: nil, count: count)
        DispatchQueue.concurrentPerform(iterations: workers) { worker in
            let cursor = makeCursor()
            for index in stride(from: worker, to: count, by: workers) {
                let result = Result { try cursor.previewSample(index) }
                lock.lock()
                results[index] = result.map(map)
                lock.unlock()
            }
        }
        return try results.map { try $0!.get() }
    }

    /// The queues hold in all `max(5, 2 * workers)` batches of samples, so a few slow samples (a cold seek into an
    /// original) do not drain them at once.
    func prefetcher(workers: Int, batch: Int) -> TrainPrefetcher {
        TrainPrefetcher(dataset: self, workers: workers, batchSize: batch, capacity: max(5, 2 * workers), seed: seed)
    }

    /// NHWC with the color of all frames first (3 channels each), then the `coding` planes as they come (QP planes of every frame,
    /// then their type planes; see `SimpleSR.planes`).
    static func packLow(_ planes: [[Float]], coding: [[Float]] = [], width: Int, height: Int) -> [Float] {
        let plane = width * height
        let channels = 3 * planes.count + coding.count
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
                for map in coding {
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

    /// Planar RGB window x, y, width, height of picture `index` in a run of planar pictures of `fullWidth` x `fullHeight`.
    static func cut(_ pictures: UnsafeBufferPointer<Float>, index: Int, fullWidth: Int, fullHeight: Int,
                    x: Int, y: Int, width: Int, height: Int) -> [Float] {
        let plane = fullWidth * fullHeight
        let base = index * plane * 3
        var out = [Float](repeating: 0, count: width * height * 3)
        out.withUnsafeMutableBufferPointer { dst in
            for c in 0..<3 {
                for row in 0..<height {
                    let src = base + c * plane + (y + row) * fullWidth + x
                    let to = c * width * height + row * width
                    for column in 0..<width { dst[to + column] = pictures[src + column] }
                }
            }
        }
        return out
    }
}

/// One independent reader: own FFmpeg handles, scaler and degrade context (contexts are not thread-safe).
/// It holds one region of one file open and reads on from there; `sample()` is the next sample of that stretch.
final class TrainCursor {
    private let scanner: SourceScan
    private let pool: SourcePool
    private let degrade: DegradeConfig
    private let config: TrainConfig
    private let seed: UInt64
    private var rng: SplitMix64
    /// Each open VideoToolbox decoder keeps its own pool of 4K pictures in VTDecoderXPCService (about 150 MB),
    /// so a reader keeps one file open: the one of its region.
    private var handles = LRUHandleCache(limit: 1)
    /// Samples from one region before the reader picks a new source (weighted by frame count).
    private static let samplesPerRegion = 8
    /// After a window, the next start is at most this many frames later, so the reader stays sequential.
    private static let regionGap = 60
    private struct Region {
        var source: TrainingSource?
        var left = 0
        var next = -1
    }
    private var region = Region()
    /// Stage times of the sample being made (`LoaderTrace`).
    private var trace = LoaderTrace.Sample()
    private let context: OpaquePointer
    private let scaler = FrameScaler()

    init(scanner: SourceScan, pool: SourcePool, degrade: DegradeConfig, config: TrainConfig, seed: UInt64) {
        self.scanner = scanner
        self.pool = pool
        self.degrade = degrade
        self.config = config
        self.seed = seed
        self.rng = SplitMix64(seed: seed)
        self.context = degrade_new()
    }

    deinit { degrade_free(context) }

    /// The next sample of the region; when it is used up, at its end or its file is blocked, from a new source.
    func sample() throws -> TrainSample {
        while true {
            do {
                return try nextSample(rng: &rng)
            } catch let failure as SourceFailure {
                // The file is blocked until it changes; the next draw takes another one.
                scanner.block(failure.source, failure.error)
                drop(failure.source)
            }
        }
    }

    /// Val sample `index`, drawn from its own seed.
    func previewSample(_ index: Int) throws -> TrainSample {
        var own = SplitMix64(seed: seed ^ (UInt64(index + 1) &* 0xD1B54A32D192ED03))
        while true {
            do {
                return try nextSample(rng: &own, sequential: false)
            } catch let failure as SourceFailure {
                scanner.block(failure.source, failure.error)
                drop(failure.source)
            }
        }
    }

    private func nextSample(rng: inout SplitMix64, sequential: Bool = true) throws -> TrainSample {
        let t0 = LoaderTrace.now()
        trace = LoaderTrace.Sample()
        let (source, handle, plan, start, pre, length) = try openWindow(rng: &rng, sequential: sequential)
        trace.window = LoaderTrace.now() - t0
        let stats = handle.stats()
        let radius = config.inFrames / 2
        let ratio = plan.frameRatio

        // The target picture: twice a low height drawn log-uniform from `low_height` (even, so both sides of the whole
        // target are multiples of 4), the width in the original's aspect. The original is only ever scaled down.
        let heights = degrade.lowHeightRange.map { log(Double($0)) }
        let lowHeight = Int((exp(heights.first! + Double(rng.unit()) * (heights.last! - heights.first!)) / 2).rounded()) * 2
        let pictureH = 2 * lowHeight
        guard pictureH <= handle.height else {
            throw CLIError("\(source.path): \(handle.height) Zeilen, zu wenig für ein Ziel von \(pictureH)")
        }
        let pictureW = min(Int((Double(handle.width * pictureH) / Double(handle.height) / 4).rounded()) * 4, handle.width - handle.width % 4)

        // Target crop at an even origin; around it a margin per side (even, inside the picture) that is encoded too
        // and cut away afterwards. Width and height of the encoded half-size window stay even for 4:2:0.
        var ox = 0, oy = 0, cropW: Int, cropH: Int
        var left = 0, right = 0, top = 0, bottom = 0
        if let crop = config.cropSize {
            cropW = crop
            cropH = crop
            ox = Int(rng.next() % UInt64((pictureW - crop) / 2 + 1)) * 2
            oy = Int(rng.next() % UInt64((pictureH - crop) / 2 + 1)) * 2
            let margin = degrade.marginRange
            func side(_ room: Int) -> Int { min(Self.integer(margin, &rng) & ~1, room) }
            left = side(ox)
            right = side(pictureW - ox - crop)
            top = side(oy)
            bottom = side(pictureH - oy - crop)
            if (left + right) % 4 != 0 { if right >= 2 { right -= 2 } else { left -= 2 } }
            if (top + bottom) % 4 != 0 { if bottom >= 2 { bottom -= 2 } else { top -= 2 } }
        } else {
            cropW = pictureW
            cropH = pictureH
        }
        let fullW = cropW + left + right, fullH = cropH + top + bottom

        // The same window of the original, decoded by VideoToolbox and scaled down to the target on the CPU
        // (linear light, Lanczos3), picture by picture.
        let tSource = Date()
        let targetWindow = FrameScaler.Window(pictureWidth: pictureW, pictureHeight: pictureH, x: ox - left, y: oy - top, width: fullW, height: fullH)
        var pixels = [Float](repeating: 0, count: length * fullW * fullH * 3)
        for i in 0..<length {
            let picture: (pixels: CVPixelBuffer, color: SourceColor)
            let tDecode = LoaderTrace.now()
            do {
                picture = try handle.pixels(frame: start + i)
            } catch {
                throw SourceFailure(source: source, error: error)
            }
            let tScale = LoaderTrace.now()
            if i == 0 { trace.decodeFirst += tScale - tDecode } else { trace.decodeRest += tScale - tDecode }
            try pixels.withUnsafeMutableBufferPointer {
                try scaler.scale(picture.pixels, color: picture.color, window: targetWindow, into: $0.baseAddress! + i * fullW * fullH * 3)
            }
            trace.scale += LoaderTrace.now() - tScale
        }
        // Low picture k is made from target pictures k · ratio ..< (k + 1) · ratio, its target is the first of them.
        let target = (pre + radius) * ratio
        let highPlanar = pixels.withUnsafeBufferPointer {
            TrainDataset.cut($0, index: target, fullWidth: fullW, fullHeight: fullH, x: left, y: top, width: cropW, height: cropH)
        }
        ValClock.decodeSource += Date().timeIntervalSince(tSource)
        let after = handle.stats()
        trace.decoded = after.decoded - stats.decoded
        trace.seeks = after.seeks - stats.seeks
        trace.bytes = after.bytes - stats.bytes
        trace.frames = length

        let tDegrade = Date()
        var w = fullW, h = fullH
        var count = length
        for step in plan.steps {
            let tStep = LoaderTrace.now()
            defer { trace.add(step, LoaderTrace.now() - tStep) }
            switch step {
            case .blur(let sigma, let p, let b):
                pixels.withUnsafeMutableBufferPointer { buffer in
                    degrade_blur(buffer.baseAddress!, Int32(count), Int32(w), Int32(h), sigma, p, b)
                }
            case .noise(let sigma):
                let noiseSeed = rng.next()
                pixels.withUnsafeMutableBufferPointer { buffer in
                    for i in 0..<count {
                        degrade_noise(buffer.baseAddress! + i * w * h * 3, Int32(w), Int32(h), sigma, noiseSeed &+ UInt64(i))
                    }
                }
            case .scale(let filter):
                let sw = w / 2, sh = h / 2
                var scaled = [Float](repeating: 0, count: count * sw * sh * 3)
                var failed = false
                pixels.withUnsafeBufferPointer { src in
                    scaled.withUnsafeMutableBufferPointer { dst in
                        for i in 0..<count where !failed {
                            failed = degrade_scale(
                                context, src.baseAddress! + i * w * h * 3, Int32(w), Int32(h),
                                dst.baseAddress! + i * sw * sh * 3, Int32(sw), Int32(sh), filter
                            ) != 0
                        }
                    }
                }
                if failed { throw CLIError("\(source.path): \(String(cString: degrade_error(context)))") }
                pixels = scaled
                w = sw
                h = sh
            case .decimate(let factor):
                let kept = count / factor, size = w * h * 3
                var thinned = [Float](repeating: 0, count: kept * size)
                for i in 0..<kept {
                    thinned.replaceSubrange(i * size ..< (i + 1) * size, with: pixels[i * factor * size ..< (i * factor + 1) * size])
                }
                pixels = thinned
                count = kept
            case .interlace:
                var woven = [Float](repeating: 0, count: count / 2 * w * h * 3)
                let failed = pixels.withUnsafeBufferPointer { src in
                    woven.withUnsafeMutableBufferPointer { dst in
                        degrade_interlace(context, src.baseAddress!, Int32(count), Int32(w), Int32(h), dst.baseAddress!) != 0
                    }
                }
                if failed { throw CLIError("\(source.path): \(String(cString: degrade_error(context)))") }
                pixels = woven
                count /= 2
            }
        }
        let mbW = (w + 15) / 16, mbH = (h + 15) / 16
        var decoded = [Float](repeating: 0, count: count * w * h * 3)
        var qp = [UInt8](repeating: 0, count: count * mbW * mbH)
        var types = [UInt8](repeating: 0, count: count)
        let tEncode = LoaderTrace.now()
        let status = plan.preset.withCString { preset in
            var encode = plan.encode
            encode.preset = preset
            return degrade_encode(context, &encode, pixels, Int32(count), Int32(w), Int32(h), &decoded, &qp, Int32(qp.count), &types)
        }
        trace.encode = LoaderTrace.now() - tEncode
        if status != 0 {
            throw CLIError("\(source.path) ab Bild \(start) (\(plan.label)): \(String(cString: degrade_error(context)))")
        }
        let lx = left / 2, ly = top / 2, lw = cropW / 2, lh = cropH / 2
        let window = pre ..< pre + config.inFrames
        let lowPlanes = decoded.withUnsafeBufferPointer { buffer in
            window.map { TrainDataset.cut(buffer, index: $0, fullWidth: w, fullHeight: h, x: lx, y: ly, width: lw, height: lh) }
        }
        let maps = window.map { k in
            QPMap(mbWidth: mbW, mbHeight: mbH, values: Array(qp[k * mbW * mbH ..< (k + 1) * mbW * mbH]), type: Int(types[k]))
        }
        let codingPlanes = config.codingMap
            ? maps.map { $0.plane(x: lx, y: ly, width: lw, height: lh) } + maps.map { $0.typePlane(width: lw, height: lh) }
            : []
        ValClock.degrade += Date().timeIntervalSince(tDegrade)

        let tPrep = Date()
        let lowNHWC = TrainDataset.packLow(lowPlanes, coding: codingPlanes, width: lw, height: lh)
        let highNHWC = TrainDataset.planarToNHWC(highPlanar, width: cropW, height: cropH)
        let codec = plan.codec
        let sample = TrainSample(
            low: MLXArray(lowNHWC, [1, lh, lw, SimpleSR.planes(codingMap: config.codingMap) * config.inFrames]),
            high: MLXArray(highNHWC, [1, cropH, cropW, 3]),
            condition: MLXArray(
                Array(codec.vector(controls: plan.controls, lowHeight: lowHeight).prefix(config.netConditionSize)),
                [1, config.netConditionSize]
            ),
            meta: TrainSampleMeta(name: source.name, frame: start + target, lowHeight: lowHeight, degrade: plan.label, codec: plan.codec, controls: plan.controls)
        )
        ValClock.preprocess += Date().timeIntervalSince(tPrep)
        trace.total = LoaderTrace.now() - t0
        LoaderTrace.write(trace, val: !sequential, recipe: plan.label.split(separator: " ").first.map(String.init) ?? "", width: w, height: h)
        return sample
    }

    private static func integer(_ values: [Int], _ rng: inout SplitMix64) -> Int {
        values.count == 1 ? values[0] : values[0] + Int(rng.next() % UInt64(values[1] - values[0] + 1))
    }

    /// Opens a source and places the window. Training walks a short stretch of one file; validation
    /// (`sequential` false) draws each sample independently, so preview i stays bound to its own seed.
    private func openWindow(rng: inout SplitMix64, sequential: Bool) throws -> (TrainingSource, SourceHandle, DegradePlan, Int, Int, Int) {
        while true {
            let source: TrainingSource
            if sequential, region.left > 0, let kept = region.source, !scanner.isBlocked(kept) {
                source = kept
            } else {
                source = try pool.pick(rng.next(), skipping: scanner)
                if sequential { region = Region(source: source, left: Self.samplesPerRegion, next: -1) }
                trace.newRegion = true
            }
            let handle: SourceHandle
            let tOpen = LoaderTrace.now()
            defer { trace.open += LoaderTrace.now() - tOpen }
            do {
                handle = try handles.open(scanner.root.appendingPathComponent(source.path), label: source.path)
            } catch {
                if sequential { region = Region() }
                throw SourceFailure(source: source, error: error)
            }
            var plan = DegradePlan(recipe: pickRecipe(&rng), sourceFPS: handle.fps, rng: &rng)
            var pre = Self.integer(degrade.prerollRange, &rng)
            plan.placeKeyframes(pre: &pre, rng: &rng)
            let post = Self.integer(degrade.trailRange, &rng)
            // Low pictures pre + inFrames + post; a stage that changes the rate (`interlace`) makes each of them from
            // `ratio` target pictures, so the window holds that many more.
            let length = (pre + config.inFrames + post) * plan.frameRatio
            if source.frames < length {
                if sequential { region = Region() }
                throw SourceFailure(source: source, error: CLIError("\(source.path): zu kurz für \(length) Bilder"))
            }
            let start: Int
            if !sequential || region.next < 0 {
                start = Int(rng.next() % UInt64(source.frames - length + 1))
            } else {
                let gap = Int(rng.next() % UInt64(Self.regionGap + 1))
                let candidate = region.next + gap
                if candidate + length > source.frames {
                    region = Region()
                    continue
                }
                start = candidate
            }
            if sequential {
                region.left -= 1
                region.next = start + length
            }
            return (source, handle, plan, start, pre, length)
        }
    }

    private func drop(_ source: TrainingSource) {
        handles.drop(scanner.root.appendingPathComponent(source.path))
        if region.source?.path == source.path { region = Region() }
    }

    private func pickRecipe(_ rng: inout SplitMix64) -> DegradeConfig.Recipe {
        let total = degrade.recipes.reduce(0) { $0 + ($1.weight ?? 1) }
        var rest = Double(rng.unit()) * total
        for recipe in degrade.recipes {
            rest -= recipe.weight ?? 1
            if rest < 0 { return recipe }
        }
        return degrade.recipes.last!
    }
}

/// A source that failed to open or decode in the middle of a sample.
struct SourceFailure: Error {
    var source: TrainingSource
    var error: Error
}

/// The sources of a split; `pick` draws one weighted by its frames, leaving out the ones the scanner blocked since.
struct SourcePool {
    let sources: [TrainingSource]

    func pick(_ random: UInt64, skipping scanner: SourceScan) throws -> TrainingSource {
        let live = sources.filter { !scanner.isBlocked($0) }
        guard !live.isEmpty else { throw CLIError("alle Quellen sind gesperrt") }
        var r = Int(random % UInt64(live.reduce(0) { $0 + $1.frames }))
        for source in live {
            if r < source.frames { return source }
            r -= source.frames
        }
        return live.last!
    }
}

/// Bounded background sample queues, one per worker. Each worker has its own FFmpeg handles and derived seed and
/// makes single samples. `next()` builds a batch from samples of different workers, taken in turn, so one batch
/// is never several cuts from the same region. A worker only makes a sample while its queue has room, so each
/// sample taken starts one new one and the background load stays even.
final class TrainPrefetcher: @unchecked Sendable {
    private let lock = NSCondition()
    private var queues: [[TrainSample]]
    private let perWorker: Int
    private let batchSize: Int
    /// The worker the next batch starts looking at.
    private var turn = 0
    private var cancelled = false
    private var failure: Error?

    /// `capacity` is the number of batches the queues hold in all. There are at least `batchSize` workers, so a
    /// batch can always take its samples from different ones.
    init(dataset: TrainDataset, workers: Int, batchSize: Int, capacity: Int, seed: UInt64) {
        let count = max(workers, batchSize, 1)
        self.batchSize = batchSize
        queues = [[TrainSample]](repeating: [], count: count)
        perWorker = max((max(capacity, 1) * batchSize + count - 1) / count, 1)
        for index in 0..<count {
            let cursor = dataset.makeCursor(seed: SplitMix64.streamSeed(seed: seed, index: index))
            let thread = Thread { [weak self] in
                self?.run(index: index, cursor: cursor)
            }
            thread.name = "whoodeo.prefetch.\(index)"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
    }

    func next() throws -> TrainBatch {
        let samples = try take()
        return TrainBatch(samples)
    }

    private func take() throws -> [TrainSample] {
        lock.lock()
        defer { lock.unlock() }
        while failure == nil, !cancelled, queues.reduce(0, { $0 + ($1.isEmpty ? 0 : 1) }) < batchSize {
            lock.wait()
        }
        if let failure { throw failure }
        if cancelled { throw CLIError("prefetch abgebrochen") }
        var samples: [TrainSample] = []
        while samples.count < batchSize {
            if !queues[turn].isEmpty { samples.append(queues[turn].removeFirst()) }
            turn = (turn + 1) % queues.count
        }
        lock.broadcast()
        return samples
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.broadcast()
        lock.unlock()
    }

    private func run(index: Int, cursor: TrainCursor) {
        while true {
            lock.lock()
            while queues[index].count >= perWorker && !cancelled {
                lock.wait()
            }
            if cancelled {
                lock.unlock()
                return
            }
            lock.unlock()
            let result = Result { try cursor.sample() }
            lock.lock()
            defer { lock.unlock() }
            switch result {
            case .success(let sample):
                if cancelled { return }
                queues[index].append(sample)
                lock.broadcast()
            case .failure(let error):
                // A failed worker ends the run, as the next batch throws its error.
                if failure == nil { failure = error }
                cancelled = true
                lock.broadcast()
                return
            }
        }
    }
}

/// Small LRU of open FFmpeg readers, so a run of samples does not reopen the same file.
final class LRUHandleCache {
    private let limit: Int
    private var order: [String] = []
    private var maps: [String: SourceHandle] = [:]

    init(limit: Int) { self.limit = limit }

    /// Closes and forgets the handle of `url`, so the next sample from it opens the file again.
    func drop(_ url: URL) {
        maps.removeValue(forKey: url.path)?.close()
        order.removeAll { $0 == url.path }
    }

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

/// Thin wrapper around the FFmpeg reader: VideoToolbox pictures of the originals for training, or (with `qp`) whole
/// pictures with block QPs for qp-check, which only the software decoder gives.
final class SourceHandle {
    let url: URL
    /// What errors call the file: its path relative to the dataset root, else the full path.
    let label: String
    let width: Int
    let height: Int
    let count: Int
    /// Frame rate from the container header.
    var fps: Double { reader.map { source_fps($0) } ?? 0 }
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
            url.path.withCString {
                qp ? source_open_fast($0, buffer.baseAddress, Int32(buffer.count)) : source_open_videotoolbox($0, buffer.baseAddress, Int32(buffer.count))
            }
        }
        guard let opened else {
            let detail = String(cString: message)
            throw CLIError(detail.isEmpty ? "kein Bild in \(self.label)" : "\(self.label): \(detail)")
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
            throw CLIError("keine Bilder in \(self.label)")
        }
        self.reader = opened
        self.width = width
        self.height = height
        self.count = count
    }

    /// Pictures decoded, seeks and bytes read since open (`LoaderTrace`).
    func stats() -> (decoded: Int64, seeks: Int64, bytes: Int64) {
        guard let reader else { return (0, 0, 0) }
        var decoded: Int64 = 0, seeks: Int64 = 0, bytes: Int64 = 0
        source_stats(reader, &decoded, &seeks, &bytes)
        return (decoded, seeks, bytes)
    }

    /// Picture `frame` as VideoToolbox gave it, with the stream's colour description.
    func pixels(frame: Int) throws -> (pixels: CVPixelBuffer, color: SourceColor) {
        guard let reader else { throw CLIError("Quelle schon geschlossen: \(label)") }
        var color = SourceColor()
        guard let pixels = source_frame_pixels(reader, Int32(frame), &color) else {
            throw CLIError("\(label) Bild \(frame): \(String(cString: source_error(reader)))")
        }
        return (pixels, color)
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

    /// Seed of stream `index` (one prefetch worker). Derived by hashing, not by adding `index` multiples of
    /// 0x9E3779B97F4A7C15: `next()` advances the state by exactly that constant, so such a seed would make stream i
    /// stream 0 shifted by i draws. Samples consume a varying number of draws, so shifted streams catch up with each
    /// other, and once two streams meet they stay identical (the same sources, frames and degradations).
    static func streamSeed(seed: UInt64, index: Int) -> UInt64 {
        var mix = SplitMix64(seed: seed ^ (UInt64(index + 1) &* 0xD1B54A32D192ED03))
        return mix.next()
    }

    mutating func unit() -> Float {
        Float(next() >> 40) / Float(1 << 24)
    }
}


/// Per-sample stage times of the training loader. With `$WHOODEO_LOADER_TRACE` set to a file, every sample appends one
/// CSV line (thread, stage seconds, decoded pictures, seeks, bytes read); without it nothing is written.
enum LoaderTrace {
    struct Sample {
        var newRegion = false
        var window = 0.0, open = 0.0
        var decodeFirst = 0.0, decodeRest = 0.0, scale = 0.0
        var blur = 0.0, lowScale = 0.0, interlace = 0.0, otherDegrade = 0.0, encode = 0.0
        var total = 0.0
        var frames = 0
        var decoded: Int64 = 0, seeks: Int64 = 0, bytes: Int64 = 0

        mutating func add(_ step: DegradePlan.Step, _ seconds: Double) {
            switch step {
            case .blur: blur += seconds
            case .scale: lowScale += seconds
            case .interlace: interlace += seconds
            default: otherDegrade += seconds
            }
        }
    }

    static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    private static let lock = NSLock()
    private static let file: FileHandle? = {
        guard let path = ProcessInfo.processInfo.environment["WHOODEO_LOADER_TRACE"], !path.isEmpty else { return nil }
        FileManager.default.createFile(atPath: path, contents: Data(
            "end,thread,val,new_region,recipe,w,h,frames,decoded,seeks,bytes,window,open,decode_first,decode_rest,scale,blur,low_scale,interlace,other,encode,total\n".utf8
        ))
        return FileHandle(forWritingAtPath: path)
    }()

    static func write(_ s: Sample, val: Bool, recipe: String, width: Int, height: Int) {
        guard let file else { return }
        let thread = Thread.current.name ?? "?"
        let times = [s.window, s.open, s.decodeFirst, s.decodeRest, s.scale, s.blur, s.lowScale, s.interlace, s.otherDegrade, s.encode, s.total]
            .map { String(format: "%.4f", $0) }.joined(separator: ",")
        let line = String(format: "%.4f", now()) + ",\(thread),\(val ? 1 : 0),\(s.newRegion ? 1 : 0),\(recipe),\(width),\(height),\(s.frames),\(s.decoded),\(s.seeks),\(s.bytes),\(times)\n"
        lock.lock()
        file.seekToEndOfFile()
        file.write(Data(line.utf8))
        lock.unlock()
    }
}
