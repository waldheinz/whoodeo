import Foundation

/// `coding-stats --file <video> [--starts a,b,... | --at 0.1,0.5] [--count n] [--seek n] [--fast]`: reads pictures in order through the app's reader
/// (`source_open`, the path `Film` decodes with; `--fast` opens without the packet scan, for files on a slow share; `--at` gives the
/// starts as fractions of the length) and prints per picture its coding type and the mean and spatial std of its
/// block QPs (H.264 scale). `--seek n` then reads n of those pictures again in random order through a second reader and
/// counts mismatches of type or QP map, so a seek gives the same coding data as reading in order.
enum CodingStats {
    static func run(_ args: [String]) throws {
        var flags = FlagParser(args)
        guard let file = flags.string("file") else { throw CLIError("coding-stats --file <video> [--starts a,b] [--count n] [--seek n]") }
        let count = flags.int("count") ?? 300
        let fixed = flags.string("starts").map { $0.split(separator: ",").compactMap { Int($0) } }
        let fractions = flags.string("at").map { $0.split(separator: ",").compactMap { Double($0) } }
        let seeks = flags.int("seek") ?? 0
        let fast = flags.flag("fast")
        try flags.finish()
        let path = (file as NSString).expandingTildeInPath
        let reader = try open(path, fast: fast)
        defer { source_close(reader) }
        let width = Int(source_width(reader)), height = Int(source_height(reader)), total = Int(source_count(reader))
        let starts = fixed ?? fractions.map { $0.map { Int($0 * Double(total)) } } ?? [0]
        print("codec \(String(cString: source_codec(reader))) \(width)x\(height) bilder \(total) fps \(String(format: "%.3f", source_fps(reader)))")
        var rgb = [Float](repeating: 0, count: width * height * 3)
        var seen: [Int: QPMap] = [:]
        for start in starts where start < total {
            print("abschnitt \(start)")
            for index in start ..< min(start + count, total) {
                let map = try read(reader, index, &rgb)
                seen[index] = map
                let values = map.values.map(Double.init)
                let mean = values.reduce(0, +) / Double(values.count)
                let std = (values.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(values.count)).squareRoot()
                print(String(format: "%d %@ %.2f %.2f", index, QPMap.typeNames[map.type], mean, std))
            }
        }
        guard seeks > 0, !seen.isEmpty else { return }
        let other = try open(path, fast: fast)
        defer { source_close(other) }
        var rng = SplitMix64(seed: 1)
        let keys = seen.keys.sorted()
        var typeMiss = 0, qpMiss = 0
        for _ in 0 ..< seeks {
            let index = keys[Int(rng.next() % UInt64(keys.count))]
            let map = try read(other, index, &rgb)
            if map.type != seen[index]!.type { typeMiss += 1 }
            if map.values != seen[index]!.values { qpMiss += 1 }
        }
        print("sprung \(seeks) typ-abweichung \(typeMiss) qp-abweichung \(qpMiss)")
    }

    private static func open(_ path: String, fast: Bool) throws -> OpaquePointer {
        var message = [CChar](repeating: 0, count: 512)
        let opened = message.withUnsafeMutableBufferPointer { buffer in
            path.withCString {
                fast ? source_open_fast($0, buffer.baseAddress, Int32(buffer.count)) : source_open($0, buffer.baseAddress, Int32(buffer.count))
            }
        }
        guard let opened else { throw CLIError("lässt sich nicht öffnen: \(String(cString: message))") }
        return opened
    }

    private static func read(_ reader: OpaquePointer, _ index: Int, _ rgb: inout [Float]) throws -> QPMap {
        var w: Int32 = 0, h: Int32 = 0
        let status = rgb.withUnsafeMutableBufferPointer { source_frame(reader, Int32(index), $0.baseAddress, Int32($0.count), &w, &h) }
        guard status == 0 else { throw CLIError("Bild \(index): \(String(cString: source_error(reader)))") }
        do { return try QPMap.read(from: reader) } catch { throw CLIError("Bild \(index): \(error)") }
    }
}
