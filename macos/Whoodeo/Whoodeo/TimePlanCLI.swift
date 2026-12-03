import CoreMedia
import Foundation
import os

/// `--timeplan`: the time plan without the window.
nonisolated extension CLI {
    static let timePlanUsage = """
    Whoodeo --timeplan video [--rescan] [--json] [--check start count]

    --timeplan measures the time structure of a film (or reuses the app's measurement), solves the
    plan (the copies of a repeat cadence are dropped, 5 of 6 frames stay), writes timeplan.json into the film's cache
    and prints what the pipeline panel would show. --check decodes `count` pictures of the planned film
    from output picture `start` (0-based) and counts identical neighbors in them, next to the same
    stretch of the unplanned film: what is left should only be stills. `--decimate` is an alias of `--timeplan`.
    """

    static func timePlan(_ args: [String]) throws {
        var rest = args
        func flag(_ name: String) -> Bool {
            guard let at = rest.firstIndex(of: name) else { return false }
            rest.remove(at: at)
            return true
        }
        let rescan = flag("--rescan")
        let json = flag("--json")
        var check: (start: Int, count: Int)?
        if let at = rest.firstIndex(of: "--check") {
            guard at + 2 < rest.count, let start = Int(rest[at + 1]), let count = Int(rest[at + 2]), start >= 0, count > 1 else {
                throw CLIError(timePlanUsage)
            }
            check = (start, count)
            rest.removeSubrange(at...(at + 2))
        }
        guard rest.count == 1 else { throw CLIError(timePlanUsage) }
        let url = URL(fileURLWithPath: (rest[0] as NSString).expandingTildeInPath).standardizedFileURL
        let entry = FilmLibrary.load().films.first { $0.path == url.path }
        guard entry != nil || FileManager.default.fileExists(atPath: url.path) else { throw CLIError("Die Datei fehlt.") }
        let id = entry?.id ?? FrameStore.filmDigest(of: url)
        let film = try Film.open(url)
        let started = CFAbsoluteTimeGetCurrent()
        let features: TimeFeatures
        if !rescan, let cached = TimeAnalysis.cached(filmID: id, count: film.source.count) {
            features = cached
            fputs("Messung aus dem Cache\n", stdout)
        } else {
            let last = OSAllocatedUnfairLock(initialState: -1)
            features = try TimeAnalysis.scan(url: url, progress: { fraction in
                let percent = Int(fraction * 100)
                let report = last.withLock { value -> Bool in
                    guard percent / 10 != value / 10 else { return false }
                    value = percent
                    return true
                }
                if report { fputs("  \(percent) %\n", stderr) }
            }, cancelled: { false })
            try TimeAnalysis.store(features, filmID: id)
            let seconds = CFAbsoluteTimeGetCurrent() - started
            fputs(String(format: "Messung %d Bilder in %.1f s (%.0f Bilder/s)\n", features.count, seconds, Double(features.count) / seconds), stdout)
        }
        let solveStart = CFAbsoluteTimeGetCurrent()
        let plan = TimePlanner.solve(features, fps: film.source.fps)
        try TimePlanner.store(plan, filmID: id)
        let map = TimePlanner.map(plan)
        fputs("Datei: \(features.count) Bilder lesbar \(features.usable), laut Kopf \(features.declared)\n", stdout)
        fputs(String(format: "Plan %@ in %.0f ms: %@\n", plan.hash, (CFAbsoluteTimeGetCurrent() - solveStart) * 1000, plan.note), stdout)
        let rate = { (fps: Double) in fps.formatted(.number.precision(.fractionLength(0...3))) }
        if plan.accepted {
            fputs("übernommen: \(features.count) → \(map.count) Bilder, \(rate(film.source.fps)) → \(rate(map.fps(source: film.source.fps))) fps, Cache-Tag \(map.cacheTag)\n", stdout)
        } else {
            fputs("nicht übernommen: der Film bleibt, wie er ist\n", stdout)
        }
        if let check, plan.accepted {
            film.apply(map)
            try checkNeighbors(film, start: check.start, count: check.count)
        } else if check != nil {
            fputs("Kein Plan angenommen, nichts zu prüfen.\n", stdout)
        }
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            fputs(String(decoding: try encoder.encode(plan), as: UTF8.self) + "\n", stdout)
        }
    }

    /// Identical neighbors among `count` pictures from `start`: mean |Δ| of every 4th sample of the
    /// decoded pictures, below 0.4/255. "einzeln" ones sit between moving neighbors, the rest are stills.
    private static func checkNeighbors(_ film: Film, start: Int, count: Int) throws {
        guard let map = film.map else { return }
        let last = min(start + count, map.count) - 1
        guard last > start else { throw CLIError("Zu wenige Bilder ab \(start).") }
        func steps(_ pictures: ClosedRange<Int>, source: Bool) throws -> [Float] {
            var out: [Float] = []
            var previous: [Float]?
            for index in pictures {
                let picture = source ? try film.decodeRaw(source: index).rgb : try film.decode(at: index).rgb
                if let previous {
                    var sum: Float = 0
                    var n = 0
                    var i = 0
                    while i < picture.count {
                        sum += abs(picture[i] - previous[i])
                        n += 1
                        i += 4
                    }
                    out.append(sum / Float(max(n, 1)) * 255)
                }
                previous = picture
            }
            return out
        }
        func report(_ title: String, _ d: [Float]) {
            var identical = 0
            var single = 0
            for (i, value) in d.enumerated() where value < 0.4 {
                identical += 1
                let before = i > 0 ? d[i - 1] : .infinity
                let after = i + 1 < d.count ? d[i + 1] : .infinity
                if min(before, after) >= 1 { single += 1 }
            }
            fputs("\(title): \(d.count + 1) Bilder, \(identical) identische Nachbarpaare, davon \(single) einzeln zwischen bewegten\n", stdout)
        }
        report("Plan ", try steps(start...last, source: false))
        report("Quelle", try steps(map.raw[start]...map.raw[last], source: true))
    }
}
