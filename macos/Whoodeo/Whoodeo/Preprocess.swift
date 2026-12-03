/// What happens to the decoded film before the upscaler. Stored per film; every stage is off by default.
/// A new stage is one more field here plus its part of the frame map or the picture, and a cache tag.
/// Engine, export and model only ever see the film the stages make.
nonisolated struct PreprocessConfig: Codable, Hashable, Sendable {
    /// Whether the time plan (identical pictures dropped) is applied. Off shows the file as it is and keeps the plan.
    var timing: TimingMode = .off

    static let none = PreprocessConfig()

    init(timing: TimingMode = .off) {
        self.timing = timing
    }

    /// Missing keys keep their default. A list from before time plans that dropped repeats,
    /// or one that used Automatisch / Manuell / Nur doppelte Bilder, reads as "An".
    /// Corrections of older plans are ignored.
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        if let timing = try values.decodeIfPresent(TimingMode.self, forKey: .timing) {
            self.timing = timing
        } else if let decimate = try values.decodeIfPresent(String.self, forKey: .decimate), decimate != "off" {
            self.timing = .on
        } else {
            self.timing = .off
        }
    }

    func encode(to encoder: Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(timing, forKey: .timing)
    }

    /// A time plan is wanted (shown through the map when the plan is accepted).
    var plansTime: Bool { timing == .on }

    private enum CodingKeys: String, CodingKey {
        case timing, decimate
    }
}

/// The old name: a map of kept source frames is a time map.
typealias FrameMap = TimeMap

/// Which source frames make the film the app sees. Index `i` is source frame `raw[i]`; the plan
/// drops one source frame of every `cycle`, a copy of its predecessor where there is one.
/// Frames are timed evenly: `cycle` source frames become `cycle - 1`.
nonisolated struct TimeMap: Equatable, Sendable {
    /// Frames of the file the map was made for.
    let rawCount: Int
    /// Source frames per cycle; one of them is dropped.
    let cycle: Int
    let raw: [Int]
    /// Short hash of the time plan the map follows.
    let plan: String

    var count: Int { raw.count }

    /// Suffix of the frame cache, so a film without its copies never shares an archive
    /// with the plain one, and another plan never with this one.
    var cacheTag: String { "dup\(TimePlanner.layout)-\(plan)" }

    func fps(source: Double) -> Double {
        source * Double(cycle - 1) / Double(cycle)
    }

    /// The kept frame at or after a source frame.
    func index(forSource source: Int) -> Int {
        var low = 0
        var high = raw.count
        while low < high {
            let mid = (low + high) / 2
            if raw[mid] < source { low = mid + 1 } else { high = mid }
        }
        return min(low, max(raw.count - 1, 0))
    }
}
