import CryptoKit
import Foundation
import os

// MARK: Choice

/// How the app uses the time plan of a film: off shows the file as it is and keeps the plan.
/// On follows the plan. "Automatisch einstellen" measures the film and turns this on.
nonisolated enum TimingMode: String, Codable, CaseIterable, Identifiable, Sendable {
    case off, on

    var id: String { rawValue }

    var title: String {
        switch self {
        case .off: "Aus"
        case .on: "An"
        }
    }

    init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        switch raw {
        case Self.off.rawValue, "aus": self = .off
        case Self.on.rawValue, "an", "auto", "duplicates", "manual": self = .on
        default:
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Unbekannte Zeitstruktur „\(raw)“."))
        }
    }

    static func parse(_ text: String) -> TimingMode? {
        switch text.lowercased() {
        case "off", "aus", "none": .off
        case "on", "an": .on
        default: nil
        }
    }
}

/// A correction of the plan for a stretch of source frames `from ..< to`.
nonisolated struct TimeOverride: Codable, Hashable, Sendable {
    var from: Int
    var to: Int
    /// Show the originals there, nothing is reconstructed.
    var original: Bool = false
    /// Mixing groups there start at this phase (source frame modulo 6).
    var phase: Int?

    func covers(_ frame: Int) -> Bool { frame >= from && frame < to }
}

// MARK: Features

/// What the analysis pass measures per source frame, on luma of about 320 pixels width (0…255).
nonisolated struct TimeFeatures: Sendable {
    /// Frames of the file as the reader counts them.
    var count: Int
    /// Frames the header claims, 0 when it names none.
    var declared: Int
    /// Frame rate of the file.
    var fps: Double = 0
    /// The reader stopped its count at the last readable frame.
    var clipped: Bool
    /// First frame that did not decode, nil when all did.
    var failedAt: Int?
    /// Mean |Y(t) − Y(t−1)|, infinite for the first frame.
    var d: [Float]
    /// Mean |O2 − 2·O3 + 2·O4 − 2·O5 + O6| with O2 = frame t; infinite near the end.
    /// Zero where the frames t+1, t+2, t+3 are 50/50 mixes of their neighbors' sources (type A).
    var r: [Float]
    /// Mean squared gradient: which of a few frames is the sharpest.
    var sharp: [Float]

    /// Frames up to the first one that did not decode.
    var usable: Int { min(count, failedAt ?? count) }
}

nonisolated enum TimeAnalysis {
    static let fileName = "timefeat.bin"
    private static let magic: UInt32 = 0x3146_5457 // "WTF1"
    static let version: UInt32 = 1
    private static let header = 32

    /// Decodes every frame once, in parallel stretches like the decimate scan.
    static func scan(
        url: URL,
        progress: @escaping @Sendable (Double) -> Void,
        cancelled: @escaping @Sendable () -> Bool
    ) throws -> TimeFeatures {
        let probe = try Film.open(url)
        let count = probe.source.count
        let width = probe.source.width
        let height = probe.source.height
        let declared = probe.source.declaredCount
        let clipped = probe.source.clipped
        let step = max(1, width / 320)
        let gw = width / step
        let gh = height / step
        let parts = max(1, min(8, ProcessInfo.processInfo.activeProcessorCount / 2, count / 1000))
        let out = Columns(count: count)
        let done = OSAllocatedUnfairLock(initialState: 0)
        let failure = OSAllocatedUnfairLock<Error?>(initialState: nil)
        let broken = OSAllocatedUnfairLock<Int?>(initialState: nil)
        DispatchQueue.concurrentPerform(iterations: parts) { part in
            let lower = count * part / parts
            let upper = count * (part + 1) / parts
            do {
                let film = try Film.open(url)
                var full = [UInt8]()
                var ring = [[Float]](repeating: [Float](repeating: 0, count: gw * gh), count: 5)
                let first = max(0, lower - 1)
                let last = min(count, upper + 4)
                var counted = 0
                for frame in first..<last {
                    if frame % 64 == 0 {
                        if cancelled() { throw CancellationError() }
                        if failure.withLock({ $0 != nil }) { return }
                    }
                    if let bad = broken.withLock({ $0 }), frame >= bad { break }
                    do {
                        _ = try film.luma(source: frame, step: 1, into: &full)
                    } catch {
                        broken.withLock { $0 = min($0 ?? frame, frame) }
                        break
                    }
                    let slot = frame % 5
                    shrink(full, width: width, step: step, into: &ring[slot], gw: gw, gh: gh)
                    if frame >= lower && frame < upper {
                        out.sharp[frame] = sharpness(ring[slot], gw, gh)
                        out.d[frame] = frame > first ? meanDifference(ring[slot], ring[(frame - 1) % 5]) : .infinity
                        counted += 1
                    }
                    let start = frame - 4
                    if start >= lower && start < upper {
                        out.r[start] = mixResidual(ring, start: start)
                    }
                    if counted == 500 {
                        counted = 0
                        let total = done.withLock { value -> Int in
                            value += 500
                            return value
                        }
                        progress(Double(total) / Double(count))
                    }
                }
            } catch {
                failure.withLock { if $0 == nil { $0 = error } }
            }
        }
        if let error = failure.withLock({ $0 }) { throw error }
        progress(1)
        let failedAt = broken.withLock { $0 }
        var features = TimeFeatures(
            count: count, declared: declared, fps: probe.source.fps, clipped: clipped, failedAt: failedAt,
            d: out.values(out.d), r: out.values(out.r), sharp: out.values(out.sharp)
        )
        if let failedAt {
            for frame in max(0, failedAt - 4)..<count { features.r[frame] = .infinity }
        }
        return features
    }

    /// Box mean over `step × step` pixels.
    private static func shrink(_ full: [UInt8], width: Int, step: Int, into out: inout [Float], gw: Int, gh: Int) {
        let scale = 1 / Float(step * step)
        full.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for y in 0..<gh {
                    for x in 0..<gw {
                        var sum = 0
                        for dy in 0..<step {
                            let row = (y * step + dy) * width + x * step
                            for dx in 0..<step { sum += Int(src[row + dx]) }
                        }
                        dst[y * gw + x] = Float(sum) * scale
                    }
                }
            }
        }
    }

    private static func meanDifference(_ a: [Float], _ b: [Float]) -> Float {
        var sum: Float = 0
        for i in a.indices { sum += abs(a[i] - b[i]) }
        return sum / Float(max(a.count, 1))
    }

    private static func mixResidual(_ ring: [[Float]], start: Int) -> Float {
        let o2 = ring[start % 5], o3 = ring[(start + 1) % 5], o4 = ring[(start + 2) % 5]
        let o5 = ring[(start + 3) % 5], o6 = ring[(start + 4) % 5]
        var sum: Float = 0
        for i in o2.indices {
            sum += abs(o2[i] - 2 * o3[i] + 2 * o4[i] - 2 * o5[i] + o6[i])
        }
        return sum / Float(max(o2.count, 1))
    }

    private static func sharpness(_ a: [Float], _ w: Int, _ h: Int) -> Float {
        guard w > 1, h > 1 else { return 0 }
        var sum: Float = 0
        for y in 0..<(h - 1) {
            for x in 0..<(w - 1) {
                let i = y * w + x
                let gx = a[i + 1] - a[i]
                let gy = a[i + w] - a[i]
                sum += gx * gx + gy * gy
            }
        }
        return sum / Float((w - 1) * (h - 1))
    }

    // MARK: Cache

    private static func file(filmID: String) -> URL {
        FrameStore.cacheRoot.appendingPathComponent(filmID, isDirectory: true).appendingPathComponent(fileName)
    }

    static func cached(filmID: String, count: Int? = nil) -> TimeFeatures? {
        guard let data = try? Data(contentsOf: file(filmID: filmID)), data.count >= header else { return nil }
        let word = { (at: Int) in data.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: UInt32.self)) } }
        guard word(0) == magic, word(4) == version else { return nil }
        let stored = Int(word(8))
        guard data.count == header + stored * 12 else { return nil }
        if let count, count != stored { return nil }
        let failed = Int(Int32(bitPattern: word(16)))
        let column = { (index: Int) -> [Float] in
            var values = [Float](repeating: 0, count: stored)
            values.withUnsafeMutableBytes { out in
                data.withUnsafeBytes { raw in
                    let start = header + index * stored * 4
                    out.copyMemory(from: UnsafeRawBufferPointer(rebasing: raw[start..<(start + stored * 4)]))
                }
            }
            return values
        }
        let fps = data.withUnsafeBytes { Double(bitPattern: UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: 24, as: UInt64.self))) }
        return TimeFeatures(
            count: stored, declared: Int(word(12)), fps: fps, clipped: word(20) != 0,
            failedAt: failed >= 0 ? failed : nil,
            d: column(0), r: column(1), sharp: column(2)
        )
    }

    static func store(_ features: TimeFeatures, filmID: String) throws {
        _ = try CacheSettings.availableRoot()
        let url = file(filmID: filmID)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var data = Data(capacity: header + features.count * 12)
        for word in [magic, version, UInt32(features.count), UInt32(features.declared),
                     UInt32(bitPattern: Int32(features.failedAt ?? -1)), features.clipped ? 1 : 0] {
            withUnsafeBytes(of: word.littleEndian) { data.append(contentsOf: $0) }
        }
        withUnsafeBytes(of: features.fps.bitPattern.littleEndian) { data.append(contentsOf: $0) }
        for column in [features.d, features.r, features.sharp] {
            column.withUnsafeBytes { data.append(contentsOf: $0) }
        }
        try data.write(to: url, options: .atomic)
    }

    /// Three feature columns written from several threads, each to its own stretch.
    nonisolated private final class Columns: @unchecked Sendable {
        let d: UnsafeMutableBufferPointer<Float>
        let r: UnsafeMutableBufferPointer<Float>
        let sharp: UnsafeMutableBufferPointer<Float>

        init(count: Int) {
            d = .allocate(capacity: count)
            r = .allocate(capacity: count)
            sharp = .allocate(capacity: count)
            d.initialize(repeating: .infinity)
            r.initialize(repeating: .infinity)
            sharp.initialize(repeating: 0)
        }

        deinit {
            d.deallocate()
            r.deallocate()
            sharp.deallocate()
        }

        func values(_ column: UnsafeMutableBufferPointer<Float>) -> [Float] { Array(column) }
    }
}

// MARK: Plan

/// A stretch of the film with one way of reading it.
nonisolated struct TimeSegment: Codable, Equatable, Hashable, Sendable, Identifiable {
    enum Kind: String, Codable, Sendable {
        /// Type A mixes, reconstructed.
        case blend = "mischA"
        /// One of every six source frames is a copy and is dropped.
        case repeat6 = "takt6"
        /// One of every five source frames is a copy and is dropped.
        case repeat5 = "takt5"
        /// No pattern the planner applies: the sharpest frames that keep the rate.
        case original

        var title: String {
            switch self {
            case .blend: "Mischbilder A"
            case .repeat6: "Doppelte Bilder (6er-Takt)"
            case .repeat5: "Doppelte Bilder (5er-Takt)"
            case .original: "Original"
            }
        }

        /// Source frames per group, nil for originals.
        var cycle: Int? {
            switch self {
            case .blend, .repeat6: 6
            case .repeat5: 5
            case .original: nil
            }
        }
    }

    /// Source frames `from ..< to`.
    var from: Int
    var to: Int
    var kind: Kind
    /// Blend: group start modulo 6. Repeat: offset of the copied frame in the group. Nil for originals.
    var phase: Int?
    /// 0…1 from how clearly the stretch stands out.
    var confidence: Double
    /// An override set this stretch.
    var forced: Bool

    var id: Int { from }
}

/// What the planner made of a film: which groups are reconstructed or have a copy dropped.
nonisolated struct TimePlan: Codable, Equatable, Sendable {
    static let currentVersion = 3

    var version: Int
    /// Frames of the file and how many of them decode.
    var count: Int
    var usable: Int
    var declared: Int
    var sourceFps: Double
    /// Source frames per output cycle; `cycle - 1` frames are shown. 0 when nothing is applied.
    var cycle: Int
    /// Starts (O0) of the type A groups, for the solver.
    var groups: [Int]
    /// Starts of repeat groups; the copy at `start + phase` is dropped.
    var repeats: [Int]
    var segments: [TimeSegment]
    /// Share of the readable frames inside applied (non-original) groups.
    var coverage: Double
    /// Mean confidence of the applied stretches, weighted by length.
    var confidence: Double
    /// Phase changes between neighboring applied stretches of the same kind.
    var jumps: Int
    /// The pattern is clear enough to follow.
    var accepted: Bool
    var note: String
    var hash: String
    /// What the solver measured on this film. Part of the hash, so a refit never reuses older pictures.
    var solver: SolverParams = .standard

    /// The film is cut short: fewer frames decode than the header claims.
    var truncated: Bool { declared > usable || usable < count }
}

nonisolated enum TimePlanner {
    /// One way to read a run of source frames as a group. Later patterns (type B, pulldown)
    /// are another entry with the same shape.
    struct Recipe: Sendable {
        var kind: TimeSegment.Kind
        var source: Int
        var output: Int
    }

    static let recipes: [Recipe] = [
        Recipe(kind: .blend, source: 6, output: 5),
        Recipe(kind: .repeat6, source: 6, output: 5),
        Recipe(kind: .repeat5, source: 5, output: 4),
    ]

    struct Parameters {
        /// Cost of a frame outside a group, in units of the local noise level L.
        var gapCost: Double = 2.0
        /// Type A when the residual is at most this share of the motion across the group
        /// (measured: type A 0.14…0.25, a ramp mix 0.30…0.39, as medians over ±25 groups).
        var maxRatio: Double = 0.27
        /// 6→5 from type A when this share of the film is in mixing groups.
        var minCoverage: Double = 0.2
        /// Applied stretches shorter than this many groups go back to the originals.
        var minRun: Int = 4
        /// Gaps up to this many frames inside a pattern are phase jumps, longer ones original stretches.
        var maxJump: Int = 12
        /// Below this mean luma difference (0…255) two frames count as the same picture with codec noise.
        var noiseFloor: Float = 1.0
        /// The copy must differ at most half as much as the next-closest pair of its group.
        var clearRatio: Float = 0.5
        /// A cadence needs this many clear groups before it counts at all.
        var minClear: Int = 20
        /// A cadence needs this share of clear groups to keep the same phase from group to group.
        var minSteady: Double = 0.7
    }

    static let fileName = "timeplan.json"

    /// A placed group: `start ..< start + cycle`, of one recipe.
    fileprivate struct Placement {
        var start: Int
        var kind: TimeSegment.Kind
        var phase: Int
        var confidence: Double
        var ratio: Double
        var forced: Bool
    }

    /// Picks one output rate for the film, then places every recipe of that rate.
    /// Automatic (and the button) apply only clear stretches; `force` is the CLI override
    /// that takes weak evidence too. Overrides always apply.
    static func solve(
        _ features: TimeFeatures,
        fps: Double,
        overrides: [TimeOverride] = [],
        force: Bool = false,
        solver: SolverParams = .standard,
        parameters: Parameters = Parameters()
    ) -> TimePlan {
        let n = features.usable
        let rg = residuals(features, length: 6, count: n)
        let level = localLevel(rg)
        let allowed = allowedStarts(n: n, overrides: overrides)
        let forcedBlend = forcedBlendStarts(n: n, overrides: overrides)
        let rate30 = isBroadcast30(fps)

        let blendPlaced = validateBlend(
            place(
                features, n: n, recipes: recipes.filter { $0.kind == .blend },
                allowed: allowed, forcedBlend: forcedBlend, level: level, parameters: parameters
            ),
            features: features, residuals: rg, n: n, parameters: parameters
        )
        let blendCoverage = n > 0 ? Double(blendPlaced.count * 6) / Double(n) : 0
        let blendClear = blendCoverage >= parameters.minCoverage && blendPlaced.count >= 100
        let found6 = detectCycle(features.d, cycle: 6, parameters: parameters)
        let found5 = detectCycle(features.d, cycle: 5, parameters: parameters)

        struct Candidate {
            var cycle: Int
            var strength: Double
            var fromRepeat: Bool
        }
        var candidates: [Candidate] = []
        if rate30 || force {
            let s6Repeat = found6.map { $0.share * $0.score } ?? 0
            let s6 = max(blendClear ? blendCoverage : 0, s6Repeat)
            if blendClear || found6 != nil || (force && !blendPlaced.isEmpty) {
                candidates.append(Candidate(
                    cycle: 6,
                    strength: s6,
                    fromRepeat: found6 != nil
                ))
            }
            if let found5 {
                candidates.append(Candidate(cycle: 5, strength: found5.share * found5.score, fromRepeat: true))
            } else if force, let weak = detectCycle(features.d, cycle: 5, parameters: parameters, relaxed: true) {
                candidates.append(Candidate(cycle: 5, strength: weak.share * weak.score, fromRepeat: true))
            }
        }

        var notes: [String] = []
        if !rate30 { notes.append("Erkennung nur bei 30 fps") }

        let chosen: Candidate?
        if candidates.isEmpty {
            chosen = nil
        } else if candidates.count == 1 {
            chosen = candidates[0]
        } else {
            let best = candidates.max { $0.strength < $1.strength }!
            let other = candidates.first { $0.cycle != best.cycle }!
            notes.append("\(other.cycle)er- und \(best.cycle)er-Takt möglich, \(best.cycle)er übernommen (klarer)")
            chosen = best
        }

        var placed: [Placement] = []
        if let chosen {
            let active = recipes.filter { $0.source == chosen.cycle }
            placed = place(
                features, n: n, recipes: active,
                allowed: allowed, forcedBlend: forcedBlend, level: level, parameters: parameters
            )
            placed = validateBlend(placed, features: features, residuals: rg, n: n, parameters: parameters)
            placed = validateRepeats(placed, parameters: parameters)
            if chosen.fromRepeat {
                placed = fillRepeats(
                    placed, diffs: features.d, n: n, cycle: chosen.cycle,
                    allowed: allowed, parameters: parameters
                )
                placed = validateRepeats(placed, parameters: parameters)
            }
        }

        var cursor = 0
        var segments: [TimeSegment] = []
        var jumps = 0
        func forced(_ from: Int, _ to: Int) -> Bool {
            overrides.contains { $0.from < to && $0.to > from }
        }
        var index = 0
        let sorted = placed.sorted { $0.start < $1.start }
        while index < sorted.count {
            let first = sorted[index]
            let cycle = first.kind.cycle!
            var end = index
            while end + 1 < sorted.count,
                  sorted[end + 1].kind == first.kind,
                  sorted[end + 1].phase == first.phase,
                  sorted[end + 1].start == sorted[end].start + cycle {
                end += 1
            }
            let from = first.start
            let to = sorted[end].start + cycle
            let gap = from - cursor
            var segmentFrom = from
            if gap > 0 {
                if gap <= parameters.maxJump, let last = segments.indices.last,
                   segments[last].kind == first.kind {
                    segmentFrom = cursor
                    jumps += 1
                } else {
                    segments.append(TimeSegment(from: cursor, to: from, kind: .original, phase: nil, confidence: 0, forced: forced(cursor, from)))
                }
            }
            let values = sorted[index...end].map(\.confidence)
            segments.append(TimeSegment(
                from: segmentFrom, to: to, kind: first.kind, phase: first.phase,
                confidence: median(Array(values)),
                forced: forced(segmentFrom, to) || sorted[index...end].contains(where: \.forced)
            ))
            cursor = to
            index = end + 1
        }
        if cursor < n {
            segments.append(TimeSegment(from: cursor, to: n, kind: .original, phase: nil, confidence: 0, forced: forced(cursor, n)))
        }

        let applied = segments.filter { $0.kind != .original }
        let appliedFrames = applied.reduce(0) { $0 + $1.to - $1.from }
        let coverage = n > 0 ? Double(appliedFrames) / Double(n) : 0
        let meanConfidence = appliedFrames > 0
            ? applied.reduce(0.0) { $0 + $1.confidence * Double($1.to - $1.from) } / Double(appliedFrames)
            : 0
        let blendStarts = sorted.filter { $0.kind == .blend }.map(\.start)
        let accepted = chosen != nil && !sorted.isEmpty
        let cycle = accepted ? chosen!.cycle : 0

        if sorted.isEmpty {
            if notes.isEmpty || rate30 { notes.append("kein Muster erkannt") }
        } else {
            notes.append(contentsOf: summary(segments: segments, coverage: coverage, confidence: meanConfidence, n: n))
            if accepted, coverage < 0.95 { notes.append("Rest Original") }
        }
        if features.declared > n || features.failedAt != nil {
            notes.append("Datei endet nach Bild \(n)" + (features.declared > n ? " (laut Kopf \(features.declared))" : ""))
        }
        let repeatStarts = sorted.filter { $0.kind == .repeat6 || $0.kind == .repeat5 }.map(\.start)
        var plan = TimePlan(
            version: TimePlan.currentVersion, count: features.count, usable: n, declared: features.declared,
            sourceFps: fps, cycle: cycle, groups: blendStarts, repeats: repeatStarts, segments: segments,
            coverage: coverage, confidence: meanConfidence, jumps: jumps,
            accepted: accepted, note: notes.joined(separator: " · "), hash: "", solver: solver
        )
        plan.hash = hash(of: plan)
        return plan
    }

    private static func summary(segments: [TimeSegment], coverage: Double, confidence: Double, n: Int) -> [String] {
        guard n > 0 else { return [] }
        var parts: [String] = []
        func share(_ kind: TimeSegment.Kind) -> Int {
            let frames = segments.filter { $0.kind == kind }.reduce(0) { $0 + $1.to - $1.from }
            return Int((Double(frames) / Double(n) * 100).rounded())
        }
        let blend = share(.blend)
        let r6 = share(.repeat6)
        let r5 = share(.repeat5)
        if blend > 0 { parts.append("Mischmuster A in \(blend) % des Films") }
        if r6 > 0 { parts.append("6er-Takt (doppelte Bilder) in \(r6) %") }
        if r5 > 0 { parts.append("5er-Takt (doppelte Bilder) in \(r5) %") }
        if !parts.isEmpty {
            parts.append("Zuversicht \(Int((confidence * 100).rounded())) %")
        }
        return parts
    }

    // MARK: Placement

    private static func residuals(_ features: TimeFeatures, length: Int, count n: Int) -> [Double] {
        var rg = [Double](repeating: .infinity, count: max(n, 0))
        // Type A residual is stored at O2 = start + 2, and only defined for 6-frame groups.
        if length == 6 {
            for start in 0..<n where start + 6 < n {
                let value = features.r[start + 2]
                if value.isFinite { rg[start] = Double(value) }
            }
        }
        return rg
    }

    private static func allowedStarts(n: Int, overrides: [TimeOverride]) -> [Bool] {
        var allowed = [Bool](repeating: true, count: n)
        for override in overrides {
            for start in max(0, override.from - 6)..<min(n, override.to) {
                if override.original {
                    if start + 6 >= override.from { allowed[start] = false }
                } else if let phase = override.phase, override.covers(start) {
                    if start % 6 != ((phase % 6) + 6) % 6 { allowed[start] = false }
                }
            }
        }
        return allowed
    }

    private static func forcedBlendStarts(n: Int, overrides: [TimeOverride]) -> [Bool] {
        var forced = [Bool](repeating: false, count: n)
        for override in overrides {
            guard let phase = override.phase, !override.original else { continue }
            for start in 0..<n where override.covers(start) && start % 6 == ((phase % 6) + 6) % 6 {
                forced[start] = true
            }
        }
        return forced
    }

    /// Viterbi over recipe starts: a group costs what the recipe says, a frame outside one costs
    /// `gapCost · L`. Phases follow from where the cheapest chain puts its groups.
    private static func place(
        _ features: TimeFeatures,
        n: Int,
        recipes: [Recipe],
        allowed: [Bool],
        forcedBlend: [Bool],
        level: [Double],
        parameters: Parameters
    ) -> [Placement] {
        guard n > 0, !recipes.isEmpty else { return [] }
        let rg = residuals(features, length: 6, count: n)
        var best = [Double](repeating: .infinity, count: n + 1)
        var back = [Int32](repeating: 0, count: n + 1)
        var used = [UInt8](repeating: 0, count: n + 1)
        best[0] = 0
        for t in 0..<n where best[t].isFinite {
            for (index, recipe) in recipes.enumerated() where t + recipe.source <= n {
                guard let cost = cost(
                    recipe, features: features, start: t, residual: rg[t],
                    level: level[t], allowed: allowed[t], forcedBlend: forcedBlend[t],
                    parameters: parameters
                ) else { continue }
                let next = t + recipe.source
                let total = best[t] + cost
                if total < best[next] {
                    best[next] = total
                    back[next] = Int32(t)
                    used[next] = UInt8(index + 1)
                }
            }
            let gap = best[t] + parameters.gapCost * level[t]
            if gap < best[t + 1] {
                best[t + 1] = gap
                back[t + 1] = Int32(t)
                used[t + 1] = 0
            }
        }
        var placed: [Placement] = []
        var t = n
        while t > 0 {
            let previous = Int(back[t])
            let recipeIndex = Int(used[t])
            if recipeIndex > 0 {
                let recipe = recipes[recipeIndex - 1]
                let phase = phase(recipe, features: features, start: previous)
                let confidence = confidence(recipe, features: features, start: previous, residual: rg[previous], parameters: parameters)
                placed.append(Placement(
                    start: previous, kind: recipe.kind, phase: phase,
                    confidence: confidence, ratio: recipe.kind == .blend && previous + 6 < n && rg[previous].isFinite
                        ? motionRatio(features, start: previous, residual: rg[previous]) ?? .nan
                        : .nan,
                    forced: recipe.kind == .blend && forcedBlend[previous]
                ))
            }
            t = previous
        }
        placed.reverse()
        return placed
    }

    private static func cost(
        _ recipe: Recipe,
        features: TimeFeatures,
        start: Int,
        residual: Double,
        level: Double,
        allowed: Bool,
        forcedBlend: Bool,
        parameters: Parameters
    ) -> Double? {
        switch recipe.kind {
        case .blend:
            guard allowed, residual.isFinite else { return nil }
            return residual
        case .repeat6, .repeat5:
            guard start + recipe.source <= features.usable else { return nil }
            // A type A window belongs to the blend recipe, even when a still looks like a copy.
            if recipe.source == 6, residual.isFinite, residual <= parameters.maxRatio * max(motion(features, start: start), 1) {
                return nil
            }
            guard clearPhase(features.d, start: start, cycle: recipe.source, parameters: parameters) != nil else {
                return nil
            }
            return parameters.gapCost * level * 0.5
        case .original:
            return nil
        }
    }

    private static func phase(_ recipe: Recipe, features: TimeFeatures, start: Int) -> Int {
        switch recipe.kind {
        case .blend:
            return start % 6
        case .repeat6, .repeat5:
            return clearPhase(features.d, start: start, cycle: recipe.source, parameters: Parameters()) ?? 0
        case .original:
            return 0
        }
    }

    private static func confidence(
        _ recipe: Recipe,
        features: TimeFeatures,
        start: Int,
        residual: Double,
        parameters: Parameters
    ) -> Double {
        switch recipe.kind {
        case .blend:
            if let ratio = motionRatio(features, start: start, residual: residual), !ratio.isNaN {
                return min(max((0.30 - ratio) / 0.15, 0), 1)
            }
            return 0.5
        case .repeat6, .repeat5:
            return repeatConfidence(features.d, start: start, cycle: recipe.source, parameters: parameters)
        case .original:
            return 0
        }
    }

    /// Is it really type A? There the residual of the right phase is codec noise and does not
    /// grow with motion; with other mixes (a ramp, field blends) it does. Stretches without
    /// motion take the decision of the nearest stretch with motion in the same chain.
    private static func validateBlend(
        _ placed: [Placement],
        features: TimeFeatures,
        residuals rg: [Double],
        n: Int,
        parameters: Parameters
    ) -> [Placement] {
        let kept = placed
        let blendIndex = placed.indices.filter { placed[$0].kind == .blend }
        guard !blendIndex.isEmpty else { return placed }
        let motionFloor = 6.0
        var ratio = [Double](repeating: .nan, count: blendIndex.count)
        for (i, index) in blendIndex.enumerated() {
            let start = placed[index].start
            if placed[index].forced {
                ratio[i] = 0
                continue
            }
            if start < rg.count, let value = motionRatio(features, start: start, residual: rg[start]),
               motion(features, start: start) > motionFloor {
                ratio[i] = value
            }
        }
        var smooth = [Double](repeating: .nan, count: blendIndex.count)
        for i in blendIndex.indices {
            let window = ratio[max(0, i - 25)...min(blendIndex.count - 1, i + 25)].filter { !$0.isNaN }
            if window.count >= 5 { smooth[i] = median(Array(window)) }
        }
        var filled = smooth
        var lastSeen: Double?
        for i in blendIndex.indices {
            if i > 0, placed[blendIndex[i]].start - placed[blendIndex[i - 1]].start - 6 > parameters.maxJump { lastSeen = nil }
            if smooth[i].isNaN { if let lastSeen { filled[i] = lastSeen } } else { lastSeen = smooth[i] }
        }
        lastSeen = nil
        for i in blendIndex.indices.reversed() {
            if i + 1 < blendIndex.count, placed[blendIndex[i + 1]].start - placed[blendIndex[i]].start - 6 > parameters.maxJump { lastSeen = nil }
            if smooth[i].isNaN {
                if let lastSeen, filled[i].isNaN || lastSeen > filled[i] { filled[i] = lastSeen }
            } else {
                lastSeen = smooth[i]
            }
        }
        var keepBlend = [Bool](repeating: false, count: blendIndex.count)
        for i in blendIndex.indices {
            keepBlend[i] = placed[blendIndex[i]].forced || (!filled[i].isNaN && filled[i] <= parameters.maxRatio)
        }
        var first = 0
        while first < blendIndex.count {
            guard keepBlend[first] else {
                first += 1
                continue
            }
            var last = first
            while last + 1 < blendIndex.count, keepBlend[last + 1],
                  placed[blendIndex[last + 1]].start - placed[blendIndex[last]].start - 6 <= parameters.maxJump {
                last += 1
            }
            if last - first + 1 < parameters.minRun,
               !(first...last).contains(where: { placed[blendIndex[$0]].forced }) {
                for k in first...last { keepBlend[k] = false }
            }
            first = last + 1
        }
        var drop = Set<Int>()
        for (i, index) in blendIndex.enumerated() where !keepBlend[i] {
            drop.insert(index)
        }
        return kept.enumerated().compactMap { drop.contains($0.offset) ? nil : $0.element }
    }

    private static func validateRepeats(_ placed: [Placement], parameters: Parameters) -> [Placement] {
        var keep = [Bool](repeating: true, count: placed.count)
        var first = 0
        while first < placed.count {
            guard placed[first].kind == .repeat6 || placed[first].kind == .repeat5 else {
                first += 1
                continue
            }
            let kind = placed[first].kind
            let cycle = kind.cycle!
            var last = first
            while last + 1 < placed.count, placed[last + 1].kind == kind,
                  placed[last + 1].start - placed[last].start - cycle <= parameters.maxJump {
                last += 1
            }
            if last - first + 1 < parameters.minRun {
                for k in first...last { keep[k] = false }
            }
            first = last + 1
        }
        return zip(placed, keep).compactMap { $1 ? $0 : nil }
    }

    /// When a global cadence chose the rate, fill still stretches between repeat groups
    /// (and at the ends) with the inherited copy position, like the old decimate map.
    /// Stretches with motion and no clear copy stay original, as do overlaps with type A.
    private static func fillRepeats(
        _ placed: [Placement],
        diffs: [Float],
        n: Int,
        cycle: Int,
        allowed: [Bool],
        parameters: Parameters
    ) -> [Placement] {
        let kind: TimeSegment.Kind = cycle == 5 ? .repeat5 : .repeat6
        var taken = [Bool](repeating: false, count: n)
        for item in placed {
            let length = item.kind.cycle ?? 0
            for frame in item.start..<min(item.start + length, n) { taken[frame] = true }
        }
        var phase: Int?
        var extra: [Placement] = []
        var block = 0
        let blocks = n / cycle
        while block < blocks {
            let start = block * cycle
            if (0..<cycle).contains(where: { taken[start + $0] }) {
                if let existing = placed.first(where: { $0.start == start && ($0.kind == .repeat6 || $0.kind == .repeat5) }) {
                    phase = existing.phase
                } else {
                    phase = nil
                }
                block += 1
                continue
            }
            if !allowed[start] {
                phase = nil
                block += 1
                continue
            }
            if let clear = clearPhase(diffs, start: start, cycle: cycle, parameters: parameters) {
                phase = clear
                extra.append(Placement(
                    start: start, kind: kind, phase: clear,
                    confidence: repeatConfidence(diffs, start: start, cycle: cycle, parameters: parameters),
                    ratio: .nan, forced: false
                ))
            } else if let phase, stillBlock(diffs, start: start, cycle: cycle, parameters: parameters) {
                extra.append(Placement(
                    start: start, kind: kind, phase: phase,
                    confidence: 0.5, ratio: .nan, forced: false
                ))
            } else {
                phase = nil
            }
            block += 1
        }
        // Remainder shorter than a cycle: ignore.
        var byStart: [Int: Placement] = [:]
        for item in placed { byStart[item.start] = item }
        for item in extra where byStart[item.start] == nil { byStart[item.start] = item }
        return byStart.values.sorted { $0.start < $1.start }
    }

    // MARK: Cadence

    private static func isBroadcast30(_ fps: Double) -> Bool {
        abs(fps - 30) < 0.1 || abs(fps - 30_000.0 / 1001) < 0.1
    }

    private struct CycleScore {
        var cycle: Int
        var score: Double
        var clear: Int
        var blocks: Int
        var share: Double { blocks > 0 ? Double(clear) / Double(blocks) : 0 }
    }

    /// The cycle of the copies, when a real cadence keeps its position from block to block.
    /// A wrong cycle length makes the position drift.
    private static func detectCycle(
        _ diffs: [Float],
        cycle: Int,
        parameters: Parameters,
        relaxed: Bool = false
    ) -> CycleScore? {
        var clear = 0
        var steady = 0
        var last: Int?
        let blocks = diffs.count / cycle
        for block in 0..<blocks {
            guard let phase = clearPhase(diffs, start: block * cycle, cycle: cycle, parameters: parameters) else { continue }
            clear += 1
            if phase == last { steady += 1 }
            last = phase
        }
        let need = relaxed ? max(4, parameters.minClear / 5) : parameters.minClear
        let steadyMin = relaxed ? 0.5 : parameters.minSteady
        guard clear >= need, clear > 1 else { return nil }
        let score = Double(steady) / Double(clear - 1)
        guard score >= steadyMin else { return nil }
        return CycleScore(cycle: cycle, score: score, clear: clear, blocks: blocks)
    }

    /// The position of the copy in a group, when it stands out from the motion around it.
    private static func clearPhase(
        _ diffs: [Float],
        start: Int,
        cycle: Int,
        parameters: Parameters
    ) -> Int? {
        guard start + cycle <= diffs.count else { return nil }
        var first = Float.infinity
        var second = Float.infinity
        var phase = 0
        for offset in 0..<cycle {
            let value = diffs[start + offset]
            if value < first {
                second = first
                first = value
                phase = offset
            } else if value < second {
                second = value
            }
        }
        guard second.isFinite, second >= parameters.noiseFloor, first <= parameters.clearRatio * second else { return nil }
        return phase
    }

    private static func stillBlock(_ diffs: [Float], start: Int, cycle: Int, parameters: Parameters) -> Bool {
        guard start + cycle <= diffs.count else { return false }
        var high = 0
        for offset in 0..<cycle {
            let value = diffs[start + offset]
            if value.isFinite, value >= parameters.noiseFloor { high += 1 }
        }
        return high == 0
    }

    private static func repeatConfidence(_ diffs: [Float], start: Int, cycle: Int, parameters: Parameters) -> Double {
        guard start + cycle <= diffs.count else { return 0.5 }
        var first = Float.infinity
        var second = Float.infinity
        for offset in 0..<cycle {
            let value = diffs[start + offset]
            if value < first {
                second = first
                first = value
            } else if value < second {
                second = value
            }
        }
        guard second.isFinite, second > 0 else { return 0.5 }
        return min(max(1 - Double(first / second), 0), 1)
    }

    private static func motion(_ features: TimeFeatures, start: Int) -> Double {
        var sum = 0.0
        for k in 3...6 where start + k < features.usable {
            let value = Double(features.d[start + k])
            if value.isFinite { sum += value }
        }
        return sum
    }

    private static func motionRatio(_ features: TimeFeatures, start: Int, residual: Double) -> Double? {
        guard residual.isFinite else { return nil }
        let move = motion(features, start: start)
        guard move > 0 else { return nil }
        return residual / move
    }

    /// The 12th percentile of the group residuals within ±150 frames, every 10 frames, at least 0.3.
    static func localLevel(_ rg: [Double]) -> [Double] {
        let n = rg.count
        var level = [Double](repeating: 0.3, count: n)
        var k = 0
        while k < n {
            let window = rg[max(0, k - 150)..<min(n, k + 150)].filter { $0.isFinite }.sorted()
            var value = 0.3
            if !window.isEmpty {
                let position = 0.12 * Double(window.count - 1)
                let low = Int(position)
                let high = min(low + 1, window.count - 1)
                value = window[low] + (window[high] - window[low]) * (position - Double(low))
            }
            for i in k..<min(n, k + 10) { level[i] = max(value, 0.3) }
            k += 10
        }
        return level
    }

    private static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
    }

    private static func hash(of plan: TimePlan) -> String {
        var data = Data()
        var words = [plan.version, plan.count, plan.usable, plan.cycle]
        for segment in plan.segments {
            words.append(contentsOf: [segment.from, segment.to, kindCode(segment.kind), segment.phase ?? -1])
        }
        words.append(-1)
        words.append(contentsOf: plan.groups)
        words.append(-1)
        words.append(contentsOf: plan.repeats)
        words.append(-1)
        words.append(contentsOf: plan.solver.hashWords)
        for value in words {
            withUnsafeBytes(of: Int64(value).littleEndian) { data.append(contentsOf: $0) }
        }
        return SHA256.hash(data: data).prefix(4).map { String(format: "%02x", $0) }.joined()
    }

    private static func kindCode(_ kind: TimeSegment.Kind) -> Int {
        switch kind {
        case .blend: 1
        case .repeat6: 2
        case .repeat5: 3
        case .original: 0
        }
    }

    /// Output frames up to source frame `e`: `output` of every `source`, rounded half to even like Python.
    static func target(_ e: Int, source: Int = 6, output: Int = 5) -> Int {
        guard source > 0 else { return 0 }
        let whole = e * output / source
        let rest = e * output % source
        let half = (source + 1) / 2
        return rest > source / 2 || (rest == half && whole % 2 == 1) ? whole + 1 : whole
    }

    /// Bumped when the frame layout of the map changes, so the frame cache keeps no older numbering.
    /// 4: recipes include duplicate cadences; the hash includes every group kind; each group still
    /// gives exactly `cycle - 1` frames.
    static let layout = 4

    /// The film the app sees. Type A groups emit O0, O1, O2, S3, S4; repeat groups drop the copy;
    /// elsewhere the sharpest `cycle - 1` of every `cycle` originals, with rounding taken up there.
    static func map(_ plan: TimePlan, sharp: [Float]) -> TimeMap {
        let n = plan.usable
        let cycle = plan.cycle > 1 ? plan.cycle : 6
        let output = cycle - 1
        var action = [UInt8](repeating: 0, count: max(n, 0))
        var phaseAt = [UInt8](repeating: 0, count: max(n, 0))
        for start in plan.groups where start + 6 <= n {
            action[start] = 1
        }
        var phaseByStart: [Int: Int] = [:]
        for segment in plan.segments where segment.kind == .repeat6 || segment.kind == .repeat5 {
            if let phase = segment.phase {
                for start in plan.repeats where start >= segment.from && start + (segment.kind.cycle ?? cycle) <= min(segment.to, n) {
                    phaseByStart[start] = phase
                }
            }
        }
        for start in plan.repeats where start + cycle <= n && action[start] == 0 {
            action[start] = 2
            phaseAt[start] = UInt8(phaseByStart[start] ?? 0)
        }

        var raw: [Int] = []
        var ops: [UInt8] = []
        raw.reserveCapacity(target(plan.count, source: cycle, output: output) + 8)
        ops.reserveCapacity(target(plan.count, source: cycle, output: output) + 8)
        func emit(_ frame: Int, _ op: UInt8) {
            raw.append(frame)
            ops.append(op)
        }
        var t = 0
        while t < n {
            if action[t] == 1 {
                let outs: [(Int, UInt8)] = [(t, 0), (t + 1, 0), (t + 2, 0), (t + 3, TimeSolver.opS3), (t + 5, TimeSolver.opS4)]
                for out in outs { emit(out.0, out.1) }
                t += 6
                continue
            }
            if action[t] == 2 {
                let length = cycle
                let drop = Int(phaseAt[t])
                for offset in 0..<length where offset != drop && t + offset < n {
                    emit(t + offset, 0)
                }
                t += length
                continue
            }
            var end = t
            while end < n, action[end] == 0 { end += 1 }
            var chunk = t
            while chunk < end {
                let chunkEnd = min(chunk + cycle, end)
                let need = target(chunkEnd, source: cycle, output: output) - raw.count
                if need > 0 {
                    let frames = Array(chunk..<chunkEnd)
                    let picked = frames.sorted { (sharp.indices.contains($0) ? sharp[$0] : 0) > (sharp.indices.contains($1) ? sharp[$1] : 0) }
                        .prefix(min(need, frames.count)).sorted()
                    for frame in picked { emit(frame, 0) }
                    if need > picked.count { for _ in 0..<(need - picked.count) { emit(chunkEnd - 1, 0) } }
                }
                chunk = chunkEnd
            }
            t = end
        }
        let need = target(plan.count, source: cycle, output: output) - raw.count
        if need > 0 { for _ in 0..<need { emit(max(n - 1, 0), 0) } }
        let reconstructs = ops.contains { $0 != 0 }
        return TimeMap(rawCount: plan.count, cycle: cycle, raw: raw, ops: reconstructs ? ops : [], plan: plan.hash, solver: plan.solver)
    }

    // MARK: Cache

    private static func file(filmID: String) -> URL {
        FrameStore.cacheRoot.appendingPathComponent(filmID, isDirectory: true).appendingPathComponent(fileName)
    }

    static func store(_ plan: TimePlan, filmID: String) throws {
        _ = try CacheSettings.availableRoot()
        let url = file(filmID: filmID)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(plan).write(to: url, options: .atomic)
    }

    static func cachedURL(filmID: String) -> URL { file(filmID: filmID) }
}
