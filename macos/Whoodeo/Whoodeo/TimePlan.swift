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

    /// Frames up to the first one that did not decode.
    var usable: Int { min(count, failedAt ?? count) }
}

nonisolated enum TimeAnalysis {
    static let fileName = "timefeat.bin"
    private static let magic: UInt32 = 0x3146_5457 // "WTF1"
    /// 2: one column (d). Version 1 files held two more columns; their first column is the same.
    static let version: UInt32 = 2
    private static let header = 32

    /// Decodes every frame once, in parallel stretches.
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
        let out = UnsafeMutableBufferPointer<Float>.allocate(capacity: count)
        out.initialize(repeating: .infinity)
        defer { out.deallocate() }
        let column = SendableColumn(out)
        let done = OSAllocatedUnfairLock(initialState: 0)
        let failure = OSAllocatedUnfairLock<Error?>(initialState: nil)
        let broken = OSAllocatedUnfairLock<Int?>(initialState: nil)
        DispatchQueue.concurrentPerform(iterations: parts) { part in
            let lower = count * part / parts
            let upper = count * (part + 1) / parts
            do {
                let film = try Film.open(url)
                var full = [UInt8]()
                var previous = [Float](repeating: 0, count: gw * gh)
                var current = [Float](repeating: 0, count: gw * gh)
                let first = max(0, lower - 1)
                var counted = 0
                for frame in first..<upper {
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
                    shrink(full, width: width, step: step, into: &current, gw: gw, gh: gh)
                    if frame >= lower {
                        column.values[frame] = frame > first ? meanDifference(current, previous) : .infinity
                        counted += 1
                        if counted == 500 {
                            counted = 0
                            let total = done.withLock { value -> Int in
                                value += 500
                                return value
                            }
                            progress(Double(total) / Double(count))
                        }
                    }
                    swap(&previous, &current)
                }
            } catch {
                failure.withLock { if $0 == nil { $0 = error } }
            }
        }
        if let error = failure.withLock({ $0 }) { throw error }
        progress(1)
        return TimeFeatures(
            count: count, declared: declared, fps: probe.source.fps, clipped: clipped,
            failedAt: broken.withLock { $0 }, d: Array(out)
        )
    }

    /// The output buffer, written from several threads each to its own stretch.
    private struct SendableColumn: @unchecked Sendable {
        let values: UnsafeMutableBufferPointer<Float>
        init(_ values: UnsafeMutableBufferPointer<Float>) { self.values = values }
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

    // MARK: Cache

    private static func file(filmID: String) -> URL {
        FrameStore.cacheRoot.appendingPathComponent(filmID, isDirectory: true).appendingPathComponent(fileName)
    }

    static func cached(filmID: String, count: Int? = nil) -> TimeFeatures? {
        guard let data = try? Data(contentsOf: file(filmID: filmID)), data.count >= header else { return nil }
        let word = { (at: Int) in data.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: UInt32.self)) } }
        let stored = Int(word(8))
        let columns = word(4) == 1 ? 3 : 1
        guard word(0) == magic, word(4) == 1 || word(4) == version, data.count == header + stored * 4 * columns else { return nil }
        if let count, count != stored { return nil }
        let failed = Int(Int32(bitPattern: word(16)))
        var d = [Float](repeating: 0, count: stored)
        d.withUnsafeMutableBytes { out in
            data.withUnsafeBytes { raw in
                out.copyMemory(from: UnsafeRawBufferPointer(rebasing: raw[header..<(header + stored * 4)]))
            }
        }
        let fps = data.withUnsafeBytes { Double(bitPattern: UInt64(littleEndian: $0.loadUnaligned(fromByteOffset: 24, as: UInt64.self))) }
        return TimeFeatures(
            count: stored, declared: Int(word(12)), fps: fps, clipped: word(20) != 0,
            failedAt: failed >= 0 ? failed : nil, d: d
        )
    }

    static func store(_ features: TimeFeatures, filmID: String) throws {
        _ = try CacheSettings.availableRoot()
        let url = file(filmID: filmID)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var data = Data(capacity: header + features.count * 4)
        for word in [magic, version, UInt32(features.count), UInt32(features.declared),
                     UInt32(bitPattern: Int32(features.failedAt ?? -1)), features.clipped ? 1 : 0] {
            withUnsafeBytes(of: word.littleEndian) { data.append(contentsOf: $0) }
        }
        withUnsafeBytes(of: features.fps.bitPattern.littleEndian) { data.append(contentsOf: $0) }
        features.d.withUnsafeBytes { data.append(contentsOf: $0) }
        try data.write(to: url, options: .atomic)
    }
}

// MARK: Plan

/// What the planner made of a film: which source frames are dropped so that one of every `cycle`
/// is gone, preferably the copies of a repeat cadence.
nonisolated struct TimePlan: Codable, Equatable, Sendable {
    static let currentVersion = 4

    var version: Int
    /// Frames of the file and how many of them decode.
    var count: Int
    var usable: Int
    var declared: Int
    var sourceFps: Double
    /// Source frames per output cycle; `cycle - 1` frames are shown. 0 when nothing is applied.
    var cycle: Int
    /// Dropped source frames, ascending.
    var drops: [Int]
    /// The part of `drops` that are copies of the frame before; the rest only keeps the rate (`extras`).
    var copies: Int
    /// Dropped frames that are no copy: the rate asked for one where the film shows none.
    var extras: [Int]
    /// The pattern is clear enough to follow.
    var accepted: Bool
    var note: String
    var hash: String

    /// The film is cut short: fewer frames decode than the header claims.
    var truncated: Bool { declared > usable || usable < count }
}

nonisolated enum TimePlanner {
    struct Parameters {
        /// A frame is a copy when it differs at most this share from the smaller step next to it.
        var copyRatio: Float = 0.3
        /// …and that step is at least this (mean luma difference 0…255): below it the picture hardly
        /// moves, a copy cannot be told from codec noise.
        /// Measured: copies 0.02…0.15 (99 % below 0.13), moving steps mostly well above 1.
        var motionFloor: Float = 0.5
        /// A cadence needs this many copies, this share of them exactly one cycle after the one before.
        var minCopies: Int = 20
        var minSteady: Double = 0.7
        /// A copy may go this many frames before the rate asks for it; the rate may lag this far
        /// before a frame is dropped that is no copy.
        var window: Int = 6
    }

    static let fileName = "timeplan.json"

    /// Output frames up to source frame `e`: `output` of every `source`, rounded half to even like Python.
    static func target(_ e: Int, source: Int = 6, output: Int = 5) -> Int {
        guard source > 0 else { return 0 }
        let whole = e * output / source
        let rest = e * output % source
        let half = (source + 1) / 2
        return rest > source / 2 || (rest == half && whole % 2 == 1) ? whole + 1 : whole
    }

    /// Copies: frames equal to the one before while the steps around them move.
    static func copies(_ d: [Float], usable n: Int, parameters: Parameters) -> [Bool] {
        var copy = [Bool](repeating: false, count: max(n, 0))
        guard n > 2 else { return copy }
        for t in 1..<n {
            let value = d[t]
            guard value.isFinite else { continue }
            var around = Float.infinity
            if t >= 2, d[t - 1].isFinite { around = min(around, d[t - 1]) }
            if t + 1 < n, d[t + 1].isFinite { around = min(around, d[t + 1]) }
            if around.isFinite, around >= parameters.motionFloor, value <= parameters.copyRatio * around {
                copy[t] = true
            }
        }
        return copy
    }

    /// The cycle of the copies (6 or 5), when one of them is the usual distance between neighbors.
    private static func detectCycle(_ copy: [Bool], parameters: Parameters) -> Int? {
        var gaps: [Int: Int] = [:]
        var last: Int?
        var total = 0
        for (t, flag) in copy.enumerated() where flag {
            if let last { gaps[t - last, default: 0] += 1 }
            last = t
            total += 1
        }
        guard total >= parameters.minCopies else { return nil }
        return [6, 5].filter { Double(gaps[$0] ?? 0) / Double(total - 1) >= parameters.minSteady }
            .max { (gaps[$0] ?? 0) < (gaps[$1] ?? 0) }
    }

    /// Plans a film: when its copies keep a steady distance of 6 (or 5) frames, drops every copy as the
    /// rate `cycle - 1` of `cycle` allows, and where the film has none where the rate asks for one the
    /// frame that differs least from the one before. So the rate stays constant, a copy is never kept
    /// for another frame, and the picture count follows `target`.
    static func solve(_ features: TimeFeatures, fps: Double, parameters: Parameters = Parameters()) -> TimePlan {
        let n = features.usable
        let copy = copies(features.d, usable: n, parameters: parameters)
        var notes: [String] = []
        var drops: [Int] = []
        var extras: [Int] = []
        var cycle = 0
        if let found = detectCycle(copy, parameters: parameters) {
            cycle = found
            let d = features.d
            let output = cycle - 1
            let allowed = { (t: Int) in t >= 0 ? (t + 1) - target(t + 1, source: cycle, output: output) : 0 }
            var dropped = [Bool](repeating: false, count: n)
            var count = 0
            for t in 1..<max(n, 1) {
                if copy[t] && count < allowed(min(t + parameters.window, n - 1)) {
                    dropped[t] = true
                    count += 1
                } else if count < allowed(t - parameters.window) {
                    var smallest = true
                    for u in t..<min(t + parameters.window, n) where d[u] < d[t] { smallest = false; break }
                    if smallest {
                        dropped[t] = true
                        count += 1
                    }
                }
            }
            // The rate owes the last drops: take them from the last frames, least change first.
            var tail = n - 1
            while count < allowed(n - 1), tail > 0 {
                let window = max(1, tail - parameters.window + 1)...tail
                if let pick = window.filter({ !dropped[$0] }).min(by: { d[$0] < d[$1] }) {
                    dropped[pick] = true
                    count += 1
                }
                tail = window.lowerBound - 1
            }
            for t in 0..<n where dropped[t] {
                drops.append(t)
                if !copy[t] { extras.append(t) }
            }
            let share = Double(drops.count - extras.count) / Double(max(n, 1)) * 100
            notes.append("\(cycle)er-Takt: \(drops.count - extras.count) doppelte Bilder verworfen (\(share.formatted(.number.precision(.fractionLength(1)))) % der Bilder)")
            if !extras.isEmpty { notes.append("\(extras.count) Bilder ohne Dublette für die gleichbleibende Rate") }
        } else {
            notes.append("kein Muster erkannt")
        }
        if features.declared > n || features.failedAt != nil {
            notes.append("Datei endet nach Bild \(n)" + (features.declared > n ? " (laut Kopf \(features.declared))" : ""))
        }
        var plan = TimePlan(
            version: TimePlan.currentVersion, count: features.count, usable: n, declared: features.declared,
            sourceFps: fps, cycle: cycle, drops: drops, copies: drops.count - extras.count, extras: extras,
            accepted: cycle > 0 && !drops.isEmpty, note: notes.joined(separator: " · "), hash: ""
        )
        plan.hash = hash(of: plan)
        return plan
    }

    private static func hash(of plan: TimePlan) -> String {
        var data = Data()
        for value in [plan.version, plan.count, plan.usable, plan.cycle] + plan.drops {
            withUnsafeBytes(of: Int64(value).littleEndian) { data.append(contentsOf: $0) }
        }
        return SHA256.hash(data: data).prefix(4).map { String(format: "%02x", $0) }.joined()
    }

    /// Bumped when the frame layout of the map changes, so the frame cache keeps no older numbering.
    /// 5: copies are dropped by their own position; the rate is still `cycle - 1` of `cycle`.
    static let layout = 5

    /// The film the app sees: every readable source frame except the dropped ones, timed evenly at
    /// `cycle - 1` of `cycle` over the same length. Frames past the readable end repeat the last one.
    static func map(_ plan: TimePlan) -> TimeMap {
        let cycle = plan.cycle > 1 ? plan.cycle : 6
        var raw: [Int] = []
        raw.reserveCapacity(plan.usable)
        var next = 0
        for t in 0..<max(plan.usable, 0) {
            if next < plan.drops.count, plan.drops[next] == t {
                next += 1
            } else {
                raw.append(t)
            }
        }
        let need = target(plan.count, source: cycle, output: cycle - 1) - raw.count
        if need > 0 { for _ in 0..<need { raw.append(max(plan.usable - 1, 0)) } }
        return TimeMap(rawCount: plan.count, cycle: cycle, raw: raw, plan: plan.hash)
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
