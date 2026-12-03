import Foundation

/// `whoodeo-train audit`: checks that a low frame lines up in time with the master frames the loader pairs it with.
/// Same catalog rows, same `SourceHandle` decoding and the same index rule as `TrainCursor`. For each sample the
/// low frame is compared with the master shifted by −3…+3 master frames, downscaled to the low size. The best
/// shift should be 0; when the best and second best are close the sample is counted as unclear.
enum TrainAudit {
    struct Result {
        var preset: String
        var best: Int
        var clear: Bool
        var edge: String
        var margin: Double
        var detail: String
    }

    static func run(_ args: [String]) throws {
        var flags = FlagParser(args)
        let perPreset = flags.int("per-preset") ?? 8
        let split = flags.string("split") ?? "train"
        let pattern = flags.string("presets").map { TrainConfig.intList($0) } ?? []
        let seed = flags.uint64("seed") ?? 7
        let rungs = flags.string("rungs").map { TrainConfig.intList($0) } ?? []
        let range = 3
        let db = try WhoodeoDB.openDefault()
        guard let root = try db.datasetRoot() else { throw CLIError("kein dataset_root in der Datenbank") }
        let pairs = try db.trainingPairs(split: split, rungs: rungs, presets: pattern)
            .filter { $0.frames > 0 && $0.frameCount > 0 && $0.lowFrames >= 5 }
        if let path = flags.string("low") {
            let stride = flags.int("stride") ?? 100
            for pair in pairs where pair.lowRelPath == path {
                var t = 2
                while t < pair.lowFrames - 2 {
                    var rng = SplitMix64(seed: 0)
                    if let r = try sample(pair, root: root, edge: "at:\(t)", range: range, rng: &rng) {
                        print("\(r.detail) best=\(r.best) margin=\(String(format: "%.2f", r.margin))")
                    }
                    t += stride
                }
            }
            return
        }
        let byPreset = Dictionary(grouping: pairs, by: \.preset)
        var rng = SplitMix64(seed: seed)
        var results: [Result] = []
        for preset in byPreset.keys.sorted() {
            let group = byPreset[preset]!
            for n in 0..<perPreset {
                let pair = group[Int(rng.next() % UInt64(group.count))]
                // A third at the first usable low frame, a third at the last, the rest anywhere.
                let edge = n % 3 == 0 ? "start" : (n % 3 == 1 ? "end" : "mid")
                do {
                    if let r = try sample(pair, root: root, edge: edge, range: range, rng: &rng) {
                        results.append(r)
                        let mark = r.clear ? "" : " (unklar)"
                        fputs("\(preset) \(pair.split) \(edge) \(pair.lowRelPath) \(r.detail) best=\(r.best) margin=\(String(format: "%.2f", r.margin)) dB\(mark)\n", stderr)
                    }
                } catch {
                    fputs("\(preset): \(error.localizedDescription)\n", stderr)
                }
            }
        }
        report(results, range: range)
    }

    private static func sample(_ pair: TrainingPair, root: URL, edge: String, range: Int, rng: inout SplitMix64) throws -> Result? {
        let orig = try SourceHandle(url: root.appendingPathComponent(pair.origRelPath), expectedCount: pair.frames)
        let low = try SourceHandle(url: root.appendingPathComponent(pair.lowRelPath), expectedCount: pair.lowFrames)
        defer { orig.close(); low.close() }
        let outFrames = pair.frameRatioNum == 2 && pair.frameRatioDen == 1 ? 2 : 1
        let radius = 2
        let first: (Int) -> Int = { t in outFrames > 1 ? pair.startFrame + t * pair.frameRatioNum : pair.masterIndex(lowIndex: t) }
        let masterCount = min(orig.count, pair.frames)
        var lastLow = min(low.count, pair.lowFrames) - 1 - radius
        while lastLow >= radius, first(lastLow) + outFrames - 1 > masterCount - 1 { lastLow -= 1 }
        guard lastLow >= radius else { return nil }
        let t: Int
        switch edge {
        case "start": t = radius
        case "end": t = lastLow
        case let at where at.hasPrefix("at:"): t = min(Int(at.dropFirst(3))!, lastLow)
        default: t = radius + Int(rng.next() % UInt64(lastLow - radius + 1))
        }
        let target = first(t)
        let w = low.width - low.width % 2, h = low.height - low.height % 2
        guard orig.width >= 2 * w, orig.height >= 2 * h else { return nil }
        let lowLuma = reduce(luma(try low.crop(frame: t, x: 0, y: 0, width: w, height: h), w, h), w, h)
        var masters: [Int: [Float]] = [:]
        func master(_ k: Int) throws -> [Float]? {
            guard k >= 0, k < masterCount else { return nil }
            if let hit = masters[k] { return hit }
            let full = luma(try orig.crop(frame: k, x: 0, y: 0, width: 2 * w, height: 2 * h), 2 * w, 2 * h)
            let small = reduce(reduce(full, 2 * w, 2 * h), w, h)
            masters[k] = small
            return small
        }
        func psnr(_ refs: [[Float]]) -> Double {
            var mse = 0.0
            for i in lowLuma.indices {
                let d = Double(lowLuma[i] - refs.reduce(Float(0)) { $0 + $1[i] } / Float(refs.count))
                mse += d * d
            }
            return 10 * log10(1 / max(mse / Double(lowLuma.count), 1e-12))
        }
        // Candidates: single master frames and, for 2/1 presets, averages of neighbouring pairs, since blend and
        // comb mix both frames while yadif keeps the first one. A candidate's shift is how far it lies outside the
        // master frames the loader pairs with the low frame (target..<target+outFrames).
        var scores: [(shift: Int, psnr: Double)] = []
        for j in (target - range)...(target + outFrames - 1 + range) {
            guard let m = try master(j) else { continue }
            let shift = j < target ? j - target : max(j - (target + outFrames - 1), 0)
            scores.append((shift, psnr([m])))
            if outFrames > 1, let next = try master(j + 1) {
                scores.append((j - target, psnr([m, next])))
            }
        }
        // Best per shift, then the margin to the best other shift.
        let perShift = Dictionary(grouping: scores, by: \.shift).mapValues { $0.map(\.psnr).max()! }
        guard perShift.count >= 2 else { return nil }
        let sorted = perShift.sorted { $0.value > $1.value }
        let margin = sorted[0].value - sorted[1].value
        let psnrs = perShift.sorted { $0.key < $1.key }.map { "\($0.key):\(String(format: "%.1f", $0.value))" }.joined(separator: " ")
        let detail = "start=\(pair.startFrame) count=\(pair.frameCount) low=\(low.count)/\(pair.lowFrames) master=\(orig.count)/\(pair.frames) t=\(t) target=\(target) [\(psnrs)]"
        return Result(preset: pair.preset, best: sorted[0].key, clear: margin >= 0.5, edge: edge, margin: margin, detail: detail)
    }

    private static func luma(_ planar: [Float], _ w: Int, _ h: Int) -> [Float] {
        let n = w * h
        return (0..<n).map { 0.2126 * planar[$0] + 0.7152 * planar[n + $0] + 0.0722 * planar[2 * n + $0] }
    }

    /// 2×2 box average.
    private static func reduce(_ plane: [Float], _ w: Int, _ h: Int) -> [Float] {
        let ow = w / 2, oh = h / 2
        var out = [Float](repeating: 0, count: ow * oh)
        for y in 0..<oh {
            for x in 0..<ow {
                let a = (2 * y) * w + 2 * x
                out[y * ow + x] = (plane[a] + plane[a + 1] + plane[a + w] + plane[a + w + 1]) / 4
            }
        }
        return out
    }

    private static func report(_ results: [Result], range: Int) {
        func line(_ name: String, _ rs: [Result]) {
            let clear = rs.filter(\.clear)
            let zero = clear.filter { $0.best == 0 }.count
            let off = clear.filter { $0.best != 0 }
            let dist = Dictionary(grouping: off, by: \.best).sorted { $0.key < $1.key }
                .map { "\($0.key > 0 ? "+" : "")\($0.key):\($0.value.count)" }.joined(separator: " ")
            let pct = { (n: Int) in rs.isEmpty ? "-" : String(format: "%3.0f %%", 100 * Double(n) / Double(rs.count)) }
            print("\(name.padding(toLength: 26, withPad: " ", startingAt: 0)) \(String(format: "%4d", rs.count))  0: \(pct(zero))  ≠0: \(pct(off.count)) [\(dist)]  unklar: \(pct(rs.count - clear.count))")
        }
        print("Preset                        n  Versatz 0      ≠0 (Verteilung)     unklar")
        for preset in Set(results.map(\.preset)).sorted() {
            line(preset, results.filter { $0.preset == preset })
        }
        line("gesamt", results)
        for edge in ["start", "mid", "end"] { line("  Position \(edge)", results.filter { $0.edge == edge }) }
    }
}
