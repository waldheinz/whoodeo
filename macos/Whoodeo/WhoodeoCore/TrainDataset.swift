import Foundation
import MLX

/// One packed training example: `in_frames` degraded frames, the master at t, and the condition vector (codec, blur sigma).
struct TrainSampleMeta: Sendable {
    var name: String
    /// Frame of the master file that is the target.
    var frame: Int
    var rung: String
    /// Recipe and drawn values, e.g. `x264-blur · bicubic · blur 0.81 · crf 21.4 · gop 37 bf 3`.
    var degrade: String
    var codec: SourceCodec
    /// What the net was told besides the codec, see `DegradePlan.controls`.
    var controls: [FilmControl: Float]
}

struct TrainSample {
    var low: MLXArray   // (1, h, w, 3·in_frames [+ in_frames QP planes]) in [0, 1]
    var high: MLXArray  // (1, 2h, 2w, 3) in [0, 1]
    var condition: MLXArray // (1, condition_size)
    var unknown: Bool
    var meta: TrainSampleMeta
}

/// Reads master windows from the catalog and degrades them on the fly (`DegradeConfig`): the input and the
/// target come from the same decoded window, so they line up by construction. A sample picks a rung (by the
/// config's `rungs`), a master of that rung weighted by its frames, then a recipe by weight.
final class TrainDataset {
    let split: String
    let config: TrainConfig
    let degrade: DegradeConfig
    private let root: URL
    private let rungGroups: [RungGroup]
    private let seed: UInt64
    private let unknownChance: Float
    private var syncCursor: TrainCursor?

    var count: Int { rungGroups.reduce(0) { $0 + $1.masters.count } }
    var rungNames: [String] { rungGroups.map(\.rung) }
    var rungCounts: [(rung: String, count: Int)] { rungGroups.map { ($0.rung, $0.masters.count) } }

    /// One line when the catalog changed, else nil. Example: `Master: +12 (1080: 247)`.
    func changeLog(since previous: TrainDataset) -> String? {
        let before = Dictionary(uniqueKeysWithValues: previous.rungCounts.map { ($0.rung, $0.count) })
        let afterKeys = Set(rungGroups.flatMap { $0.masters.map(\.relPath) })
        let beforeKeys = Set(previous.rungGroups.flatMap { $0.masters.map(\.relPath) })
        guard afterKeys != beforeKeys else { return nil }
        let delta = count - previous.count
        let sign = delta > 0 ? "+" : ""
        let changed = rungCounts.filter { $0.count != before[$0.rung] }
        let listed = (changed.isEmpty ? rungCounts : changed).map { "\($0.rung): \($0.count)" }.joined(separator: ", ")
        return "Master: \(sign)\(delta) (\(listed))"
    }

    init(db: WhoodeoDB, split: String, config: TrainConfig, seed: UInt64, log: Bool = true) throws {
        guard let root = try db.datasetRoot() else {
            throw CLIError("kein dataset_root in der Datenbank")
        }
        if config.outFrames > 1 {
            throw CLIError("out-frames \(config.outFrames) braucht eine Stufe, die die Bildrate halbiert; die gibt es im Degradierungs-Baukasten noch nicht")
        }
        self.root = root
        self.split = split
        self.config = config
        let degrade = try DegradeConfig.load(path: config.degrade)
        self.degrade = degrade
        self.unknownChance = split == "train" ? config.codecUnknown : 0
        self.seed = seed &+ (split == "val" ? 1 : 0)
        let wanted = (degrade.rungs ?? [:]).filter { $0.value > 0 }.keys.sorted(by: TrainDataset.rungOrder)
        let catalog = try db.trainingMasters(split: split, rungs: wanted)
        let window = degrade.longestWindow(inFrames: config.inFrames)
        var kept: [TrainingMaster] = []
        var skipped = 0
        for master in catalog {
            let crop = config.cropSize ?? 4
            if master.width < crop || master.height < crop || master.frames < window {
                skipped += 1
                continue
            }
            kept.append(master)
        }
        for rung in wanted where !kept.contains(where: { $0.rung == rung }) {
            throw CLIError("Stufe \(rung) hat keine \(split)-Master")
        }
        if kept.isEmpty { throw CLIError("keine \(split)-Master im Katalog") }
        self.rungGroups = Dictionary(grouping: kept, by: \.rung).keys.sorted(by: TrainDataset.rungOrder).map { rung in
            RungGroup(rung: rung, weight: degrade.rungs?[rung] ?? 1, masters: kept.filter { $0.rung == rung })
        }
        if log {
            fputs("dataset \(split): \(kept.count) Master, \(rungGroups.count) Stufen, \(skipped) übersprungen (zu klein oder kürzer als \(window) Bilder)\n", stderr)
            let weightSum = rungGroups.reduce(0) { $0 + $1.weight }
            for group in rungGroups {
                let share = weightSum > 0 ? 100 * Double(group.weight) / Double(weightSum) : 0
                fputs("  Stufe \(group.rung): \(group.masters.count) Master, Gewicht \(group.weight) (\(String(format: "%.1f", share)) %)\n", stderr)
            }
            if split == "train" {
                let total = degrade.recipes.reduce(0) { $0 + ($1.weight ?? 1) }
                let recipes = degrade.recipes.map { "\($0.name) \(String(format: "%.0f", 100 * ($0.weight ?? 1) / total)) %" }
                fputs("  Rezepte: \(recipes.joined(separator: ", "))\n", stderr)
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
            root: root, rungGroups: rungGroups, degrade: degrade, config: config,
            unknownChance: unknownChance, seed: seed ?? self.seed
        )
    }

    func batch(_ size: Int) throws -> (low: MLXArray, high: MLXArray, condition: MLXArray) {
        if syncCursor == nil { syncCursor = makeCursor() }
        return try syncCursor!.batch(size)
    }

    /// `count` samples, sample i always from its own seed, so the set is the same in every validation of a run.
    /// `map` runs as each is read.
    func previewSamples(_ count: Int, map: (TrainSample) -> TrainSample = { $0 }) throws -> [TrainSample] {
        try makeCursor().previewSamples(count, map: map)
    }

    /// The queue holds two batches per worker, so a few slow samples (a cold seek into a 1080 master) do not drain it at once.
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

/// One independent reader: own FFmpeg handles and degrade context (contexts are not thread-safe).
final class TrainCursor {
    private let root: URL
    private let rungGroups: [RungGroup]
    private let degrade: DegradeConfig
    private let config: TrainConfig
    private let unknownChance: Float
    private let seed: UInt64
    private var rng: SplitMix64
    private var handles = LRUHandleCache(limit: 8)
    private let context: OpaquePointer

    init(root: URL, rungGroups: [RungGroup], degrade: DegradeConfig, config: TrainConfig, unknownChance: Float, seed: UInt64) {
        self.root = root
        self.rungGroups = rungGroups
        self.degrade = degrade
        self.config = config
        self.unknownChance = unknownChance
        self.seed = seed
        self.rng = SplitMix64(seed: seed)
        self.context = degrade_new()
    }

    deinit { degrade_free(context) }

    func batch(_ size: Int) throws -> (low: MLXArray, high: MLXArray, condition: MLXArray) {
        var lows: [MLXArray] = []
        var highs: [MLXArray] = []
        var conds: [MLXArray] = []
        for _ in 0..<size {
            let sample = try nextSample(rng: &rng)
            lows.append(sample.low)
            highs.append(sample.high)
            conds.append(sample.condition)
        }
        return (concatenated(lows, axis: 0), concatenated(highs, axis: 0), concatenated(conds, axis: 0))
    }

    func previewSamples(_ count: Int, map: (TrainSample) -> TrainSample = { $0 }) throws -> [TrainSample] {
        try (0 ..< max(count, 0)).map { index in
            var own = SplitMix64(seed: seed ^ (UInt64(index + 1) &* 0xD1B54A32D192ED03))
            return map(try nextSample(rng: &own))
        }
    }

    private func nextSample(rng: inout SplitMix64) throws -> TrainSample {
        let master = pickMaster(&rng)
        let handle = try handles.open(root.appendingPathComponent(master.relPath), label: master.relPath, frames: master.frames)
        let plan = DegradePlan(recipe: pickRecipe(&rng), masterFPS: handle.fps, rng: &rng)
        let radius = config.inFrames / 2
        let pre = Self.integer(degrade.prerollRange, &rng)
        let post = Self.integer(degrade.trailRange, &rng)
        // Low pictures pre + inFrames + post; a stage that changes the rate (`interlace`) makes each of them from
        // `ratio` master pictures, so the window holds that many more.
        let lowLength = pre + config.inFrames + post
        let ratio = plan.frameRatio
        let length = lowLength * ratio
        let start = Int(rng.next() % UInt64(master.frames - length + 1))

        // Target crop at an even origin; around it a margin per side (even, inside the picture) that is encoded too
        // and cut away afterwards. Width and height of the encoded half-size window stay even for 4:2:0.
        var ox = 0, oy = 0, cropW: Int, cropH: Int
        var left = 0, right = 0, top = 0, bottom = 0
        if let crop = config.cropSize {
            cropW = crop
            cropH = crop
            ox = Int(rng.next() % UInt64((handle.width - crop) / 2 + 1)) * 2
            oy = Int(rng.next() % UInt64((handle.height - crop) / 2 + 1)) * 2
            let margin = degrade.marginRange
            func side(_ room: Int) -> Int { min(Self.integer(margin, &rng) & ~1, room) }
            left = side(ox)
            right = side(handle.width - ox - crop)
            top = side(oy)
            bottom = side(handle.height - oy - crop)
            if (left + right) % 4 != 0 { if right >= 2 { right -= 2 } else { left -= 2 } }
            if (top + bottom) % 4 != 0 { if bottom >= 2 { bottom -= 2 } else { top -= 2 } }
        } else {
            cropW = handle.width - handle.width % 4
            cropH = handle.height - handle.height % 4
        }
        let fullW = cropW + left + right, fullH = cropH + top + bottom

        let tMaster = Date()
        var pixels = [Float](repeating: 0, count: length * fullW * fullH * 3)
        try pixels.withUnsafeMutableBufferPointer { buffer in
            for i in 0..<length {
                try handle.readCrop(
                    frame: start + i, x: ox - left, y: oy - top, width: fullW, height: fullH,
                    into: buffer.baseAddress! + i * fullW * fullH * 3
                )
            }
        }
        // Low picture k is made from master pictures k · ratio ..< (k + 1) · ratio, its target is the first of them.
        let target = (pre + radius) * ratio
        let highPlanar = pixels.withUnsafeBufferPointer {
            TrainDataset.cut($0, index: target, fullWidth: fullW, fullHeight: fullH, x: left, y: top, width: cropW, height: cropH)
        }
        ValClock.decodeMaster += Date().timeIntervalSince(tMaster)

        let tDegrade = Date()
        var w = fullW, h = fullH
        var count = length
        for step in plan.steps {
            switch step {
            case .blur(let sigma):
                pixels.withUnsafeMutableBufferPointer { buffer in
                    for i in 0..<count { degrade_blur(buffer.baseAddress! + i * w * h * 3, Int32(w), Int32(h), sigma) }
                }
            case .sharpen(let radius, let amount):
                pixels.withUnsafeMutableBufferPointer { buffer in
                    for i in 0..<count { degrade_sharpen(buffer.baseAddress! + i * w * h * 3, Int32(w), Int32(h), radius, amount) }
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
                if failed { throw CLIError("\(master.relPath): \(String(cString: degrade_error(context)))") }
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
                if failed { throw CLIError("\(master.relPath): \(String(cString: degrade_error(context)))") }
                pixels = woven
                count /= 2
            }
        }
        let mbW = (w + 15) / 16, mbH = (h + 15) / 16
        var decoded = [Float](repeating: 0, count: count * w * h * 3)
        var qp = [UInt8](repeating: 0, count: count * mbW * mbH)
        let status = plan.preset.withCString { preset in
            var encode = plan.encode
            encode.preset = preset
            return degrade_encode(context, &encode, pixels, Int32(count), Int32(w), Int32(h), &decoded, &qp, Int32(qp.count))
        }
        if status != 0 {
            throw CLIError("\(master.relPath) ab Bild \(start) (\(plan.label)): \(String(cString: degrade_error(context)))")
        }
        let lx = left / 2, ly = top / 2, lw = cropW / 2, lh = cropH / 2
        let window = pre ..< pre + config.inFrames
        let lowPlanes = decoded.withUnsafeBufferPointer { buffer in
            window.map { TrainDataset.cut(buffer, index: $0, fullWidth: w, fullHeight: h, x: lx, y: ly, width: lw, height: lh) }
        }
        let qpPlanes = config.qpMap
            ? window.map { k in
                QPMap(mbWidth: mbW, mbHeight: mbH, values: Array(qp[k * mbW * mbH ..< (k + 1) * mbW * mbH]))
                    .plane(x: lx, y: ly, width: lw, height: lh)
            }
            : nil
        ValClock.degrade += Date().timeIntervalSince(tDegrade)

        let tPrep = Date()
        let lowNHWC = TrainDataset.packLow(lowPlanes, qp: qpPlanes, width: lw, height: lh)
        let highNHWC = TrainDataset.planarToNHWC(highPlanar, width: cropW, height: cropH)
        let unknown = unknownChance > 0 && rng.unit() < unknownChance
        let codec: SourceCodec = unknown ? .unknown : plan.codec
        let sample = TrainSample(
            low: MLXArray(lowNHWC, [1, lh, lw, (config.qpMap ? 4 : 3) * config.inFrames]),
            high: MLXArray(highNHWC, [1, cropH, cropW, 3]),
            condition: MLXArray(codec.vector(size: config.netConditionSize, controls: plan.controls), [1, config.netConditionSize]),
            unknown: unknown,
            meta: TrainSampleMeta(name: master.name, frame: start + target, rung: master.rung, degrade: plan.label, codec: plan.codec, controls: plan.controls)
        )
        ValClock.preprocess += Date().timeIntervalSince(tPrep)
        return sample
    }

    private static func integer(_ values: [Int], _ rng: inout SplitMix64) -> Int {
        values.count == 1 ? values[0] : values[0] + Int(rng.next() % UInt64(values[1] - values[0] + 1))
    }

    private func pickMaster(_ rng: inout SplitMix64) -> TrainingMaster {
        let total = rungGroups.reduce(0) { $0 + $1.weight }
        var rest = Int(rng.next() % UInt64(total))
        var group = rungGroups.last!
        for candidate in rungGroups {
            if rest < candidate.weight {
                group = candidate
                break
            }
            rest -= candidate.weight
        }
        return group.pick(rng.next())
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

/// The masters of one rung. A sample draws this rung by `weight`, then `pick` draws a master weighted by its frames.
struct RungGroup {
    let rung: String
    let weight: Int
    let masters: [TrainingMaster]
    private let ends: [Int]

    init(rung: String, weight: Int, masters: [TrainingMaster]) {
        self.rung = rung
        self.weight = weight
        self.masters = masters
        var sum = 0
        ends = masters.map { sum += $0.frames; return sum }
    }

    func pick(_ random: UInt64) -> TrainingMaster {
        let r = Int(random % UInt64(ends.last!))
        var lo = 0, hi = ends.count - 1
        while lo < hi {
            let mid = (lo + hi) / 2
            if ends[mid] > r { hi = mid } else { lo = mid + 1 }
        }
        return masters[lo]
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

/// Thin wrapper around `source_open_fast` / `source_frame`: master windows for training, whole pictures with QPs for qp-check.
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

    /// Planar RGB of the window x, y, width, height of `frame` into `rgb` (width · height · 3 floats), without the cache.
    func readCrop(frame: Int, x: Int, y: Int, width cropW: Int, height cropH: Int, into rgb: UnsafeMutablePointer<Float>) throws {
        guard let reader else { throw CLIError("Quelle schon geschlossen: \(label)") }
        let status = source_frame_crop(reader, Int32(frame), Int32(x), Int32(y), Int32(cropW), Int32(cropH), rgb, Int32(cropW * cropH * 3))
        guard status == 0 else { throw CLIError("\(label) Bild \(frame): \(String(cString: source_error(reader)))") }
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
