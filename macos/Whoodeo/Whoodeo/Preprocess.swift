import Foundation

/// What happens to the decoded film before the upscaler. Stored per film; every stage is off by default.
/// A new stage is one more field here plus its part of the frame map or the picture, and a cache tag.
/// Engine, export and model only ever see the film the stages make.
nonisolated struct PreprocessConfig: Codable, Hashable, Sendable {
    /// Whether the time plan is applied. Off shows the file as it is and keeps the plan.
    var timing: TimingMode = .off
    /// Corrections of the time plan for stretches of the film.
    var overrides: [TimeOverride] = []

    static let none = PreprocessConfig()

    init(timing: TimingMode = .off, overrides: [TimeOverride] = []) {
        self.timing = timing
        self.overrides = overrides
    }

    /// Missing keys keep their default. A list from before time plans that dropped repeats,
    /// or one that used Automatisch / Manuell / Nur doppelte Bilder, reads as "An".
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        if let timing = try values.decodeIfPresent(TimingMode.self, forKey: .timing) {
            self.timing = timing
        } else if let decimate = try values.decodeIfPresent(String.self, forKey: .decimate), decimate != "off" {
            self.timing = .on
        } else {
            self.timing = .off
        }
        overrides = (try? values.decodeIfPresent([TimeOverride].self, forKey: .overrides)) ?? []
    }

    func encode(to encoder: Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(timing, forKey: .timing)
        if !overrides.isEmpty {
            try values.encode(overrides, forKey: .overrides)
        }
    }

    /// A time plan is wanted (shown through the map when the plan is accepted).
    var plansTime: Bool { timing == .on }

    private enum CodingKeys: String, CodingKey {
        case timing, overrides, decimate
    }
}

/// The old name: a map of kept source frames is a time map whose frames are all copies.
typealias FrameMap = TimeMap

/// Which source frames make the film the app sees. Index `i` is source frame `raw[i]`,
/// or, where `ops` says so, a frame the time solver computes around it. Frames are timed
/// evenly: `cycle` source frames become `cycle - 1`.
nonisolated struct TimeMap: Equatable, Sendable {
    /// Frames of the file the map was made for.
    let rawCount: Int
    /// Source frames per cycle; one of them is dropped.
    let cycle: Int
    let raw: [Int]
    /// Per frame: 0 shows `raw[i]`, otherwise a TimeSolver recipe. Empty when every frame is a copy.
    let ops: [UInt8]
    /// Short hash of the time plan the map follows, nil for a plain decimate map.
    let plan: String?
    /// What the solver reconstructs with. Already part of `plan`'s hash.
    let solver: SolverParams

    init(rawCount: Int, cycle: Int, raw: [Int], ops: [UInt8] = [], plan: String? = nil, solver: SolverParams = .standard) {
        self.rawCount = rawCount
        self.cycle = cycle
        self.raw = raw
        self.ops = ops
        self.plan = plan
        self.solver = solver
    }

    var count: Int { raw.count }

    /// Suffix of the frame cache, so a decimated or reconstructed film never shares an archive
    /// with the plain one, and another plan never with this one.
    /// Includes the solver version, so a new reconstruction never reads an older archive.
    var cacheTag: String { plan.map { "tp\(TimeSolver.version)m\(TimePlanner.layout)-\($0)" } ?? "dec\(cycle)" }

    func op(at index: Int) -> UInt8 {
        ops.indices.contains(index) ? ops[index] : 0
    }

    /// What the model's feature reuse keys a frame by besides its source frame: 0 for a copy,
    /// otherwise the recipe and the plan, so features of one plan never stand in for another's.
    func variant(at index: Int) -> Int {
        let op = Int(op(at: index))
        guard op != 0 else { return 0 }
        let seed = plan.flatMap { Int($0.prefix(6), radix: 16) } ?? 0
        return seed << 4 | op
    }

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
