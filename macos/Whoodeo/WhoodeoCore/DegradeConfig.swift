import Foundation

/// The degradation toolbox of a training run, read from a JSON file (`--degrade`). Every sample draws the height of
/// its whole low picture from `low_height` (log-uniform; the target is twice that, scaled down from the original), a
/// recipe by `weight`, then concrete values from the ranges of the recipe's stages, in order.
///
///     {
///       "low_height": [240, 720],
///       "margin": [32, 64], "preroll": [0, 12], "trail": [0, 2],
///       "recipes": [
///         {"name": "x264-blur", "weight": 1, "stages": [
///           {"type": "scale", "filter": ["bicubic"]},
///           {"type": "blur", "sigma": {"normal": [0.6, 0.4], "clip": [0, 1.6]},
///            "p": {"lognormal": [2.75, 0.45], "clip": [1.5, 8]}, "b": {"halfnormal": 0.08, "clip": [0, 0.2]}},
///           {"type": "x264", "crf": [18, 26], "preset": "medium", "gop": {"choice": [12, 30, 300], "weights": [1, 4, 2]},
///            "bframes": {"choice": [0, 2, 3]}, "iratio": {"lognormal": [1.4, 0.15], "clip": [1, 2]}, "bratio": …, "aq": …}
///         ]}
///       ]
///     }
///
/// Ranges are `[low, high]` or `[value]`, drawn uniform. A drawn value (`Draw`) may also be a distribution:
/// `{"normal": [mean, sd]}`, `{"lognormal": [median, sd of the log]}` or `{"halfnormal": sd}` (the size of a normal
/// around 0), each with `"clip": [low, high]`, or `{"choice": [values], "weights": [...]}` (weights optional, equal by default), the measured values of the films as the core
/// and values beyond them as the edges with small weights. `"jitter": j` adds a uniform offset in [-j, j] to the drawn value.
/// `crf`, `bpp` and `qscale` are Draws too.
/// The encoder stages copy the coding structure of real films (configs/README: measured per codec): `gop` is the distance of
/// I-pictures (the window lands at a uniform phase of it, `DegradePlan.placeKeyframes`), `bframes` the most B-pictures in a row,
/// `iratio` the quantiser of P over I and `bratio` of B over P (x264 ipratio/pbratio, MPEG i_quant_factor = 1/iratio and
/// b_quant_factor), `aq` the adaptive quantisation (x264 aq-strength, 0 also turns mb-tree off: one QP per picture; MPEG naq
/// with masks scaled by it, 0 one quantiser per picture). Integers (`gop`, `bframes`) are rounded draws.
/// Stages run in the given order on the target window (with its margin); `scale` halves it (the net upscales 2×)
/// and comes exactly once, the encoder (`x264`, `mpeg4` or `mpeg2`) is last. `blur` (at most once) always runs: its
/// MTF is exp(−(f/fc)^p) · (1 + a·(1 − exp(−(f/fb)²))) (`degrade_blur`), `sigma` the Gaussian sigma with the same
/// MTF50 in pixels at that point of the chain, `p` the shape, `b` the peak of the MTF above 1 (max M(f) − 1; a is
/// found by bisection); the three are the FiLM controls and stay within their ranges (`FilmControl.range`). `noise` (sigma on the 0..1 scale)
/// takes `chance`, the probability that it runs at all (default 1).
struct DegradeConfig: Codable, Equatable, Sendable {
    /// Height of the whole low picture, `[from, to]`, drawn log-uniform per sample.
    var low_height: [Int]
    /// Spatial margin per side in target pixels, drawn per side, so the block grid moves against the content.
    var margin: [Int]?
    /// Frames encoded before the input window, so its pictures are P and B frames too.
    var preroll: [Int]?
    /// Frames encoded after the input window.
    var trail: [Int]?
    var recipes: [Recipe]

    struct Recipe: Codable, Equatable, Sendable {
        var name: String
        var weight: Double?
        var stages: [Stage]

        /// Target pictures behind one low picture: the product of the stages' rates.
        var frameRatio: Int { stages.reduce(1) { $0 * DegradeConfig.frameRatio(of: $1) } }
    }

    /// Input pictures per output picture of a stage: `decimate` keeps one of `factor`, `interlace` weaves two into one
    /// (50i to 25p). Both are the same thing for the window: low picture k is made from target pictures from k · ratio on.
    static func frameRatio(of stage: Stage) -> Int {
        switch stage.type {
        case "decimate": stage.factor ?? 2
        case "interlace": 2
        default: 1
        }
    }

    struct Stage: Codable, Equatable, Sendable {
        var type: String
        var chance: Double?
        var sigma: Draw?
        /// `blur`: shape of the MTF.
        var p: Draw?
        /// `blur`: peak of the MTF above 1 (max M(f) − 1).
        var b: Draw?
        /// `decimate`: keep every `factor`-th picture (default 2).
        var factor: Int?
        /// `decimate` and `interlace`: only for originals with at least this frame rate, else the stage is skipped
        /// (a 30 fps original is not halved again).
        var min_fps: Double?
        var filter: [String]?
        var crf: Draw?
        var preset: String?
        var bpp: Draw?
        var qscale: Draw?
        var gop: Draw?
        var bframes: Draw?
        var iratio: Draw?
        var bratio: Draw?
        var aq: Draw?
    }

    static let encoders = ["x264", "mpeg4", "mpeg2"]
    static let filters: [String: Int32] = [
        "bicubic": Int32(DEGRADE_BICUBIC), "bilinear": Int32(DEGRADE_BILINEAR),
        "lanczos": Int32(DEGRADE_LANCZOS), "area": Int32(DEGRADE_AREA),
    ]
    private static let stageKeys: [String: Set<String>] = [
        "scale": ["filter"],
        "blur": ["sigma", "p", "b"],
        "noise": ["chance", "sigma"],
        "interlace": ["min_fps"],
        "decimate": ["factor", "min_fps"],
        "x264": ["crf", "preset", "gop", "bframes", "iratio", "bratio", "aq"],
        "mpeg4": ["bpp", "qscale", "gop", "bframes", "iratio", "bratio", "aq"],
        "mpeg2": ["bpp", "qscale", "gop", "bframes", "iratio", "bratio", "aq"],
    ]

    var lowHeightRange: [Int] { low_height }
    var marginRange: [Int] { margin ?? [32, 64] }
    var prerollRange: [Int] { preroll ?? [0, 12] }
    var trailRange: [Int] { trail ?? [0, 2] }
    /// Most frames one sample encodes.
    func longestWindow(inFrames: Int) -> Int {
        (prerollRange.last! + inFrames + trailRange.last!) * recipes.map(\.frameRatio).max()!
    }

    static func load(path: String) throws -> DegradeConfig {
        if path.isEmpty {
            throw CLIError("Degradierung fehlt (Lauf-Config mit einem Objekt „degrade“)")
        }
        let url = URL(fileURLWithPath: path)
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw CLIError("Degradierungs-Konfig \(path) lässt sich nicht lesen: \(error.localizedDescription)")
        }
        return try load(data: data, path: path)
    }

    static func load(data: Data, path: String) throws -> DegradeConfig {
        // The degradation toolbox is the object "degrade" of a run config (`whoodeo-train train <config.json>`).
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let inline = root["degrade"] as? [String: Any] else {
            throw CLIError("\(path) ist keine Lauf-Config mit einem Objekt „degrade“")
        }
        let degradeData = try JSONSerialization.data(withJSONObject: inline)
        try checkKeys(degradeData, path: path)
        let config: DegradeConfig
        do { config = try JSONDecoder().decode(DegradeConfig.self, from: degradeData) } catch {
            throw CLIError("Degradierungs-Konfig \(path): \(error)")
        }
        try config.validate()
        return config
    }

    /// Unknown keys are an error, so a typo does not silently switch a stage off.
    private static func checkKeys(_ data: Data, path: String) throws {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CLIError("Degradierungs-Konfig \(path) ist kein JSON-Objekt")
        }
        func check(_ object: [String: Any], _ allowed: Set<String>, _ place: String) throws {
            let unknown = Set(object.keys).subtracting(allowed)
            if !unknown.isEmpty {
                throw CLIError("Degradierungs-Konfig \(path): unbekannter Schlüssel \(unknown.sorted().joined(separator: ", ")) in \(place)")
            }
        }
        try check(root, ["low_height", "margin", "preroll", "trail", "recipes"], "der Wurzel")
        for recipe in root["recipes"] as? [[String: Any]] ?? [] {
            let name = recipe["name"] as? String ?? "?"
            try check(recipe, ["name", "weight", "stages"], "Rezept \(name)")
            for stage in recipe["stages"] as? [[String: Any]] ?? [] {
                let type = stage["type"] as? String ?? "?"
                guard let keys = stageKeys[type] else {
                    throw CLIError("Degradierungs-Konfig \(path): Rezept \(name) hat die unbekannte Stufe „\(type)“ (\(stageKeys.keys.sorted().joined(separator: ", ")))")
                }
                try check(stage, keys.union(["type"]), "Stufe \(type) von Rezept \(name)")
                for key in keys {
                    if let draw = stage[key] as? [String: Any] {
                        try check(draw, ["uniform", "normal", "lognormal", "halfnormal", "clip", "choice", "weights", "jitter", "loguniform", "zero"], "\(type).\(key) von Rezept \(name)")
                    }
                }
            }
        }
    }

    func validate() throws {
        func range<T: Comparable>(_ values: [T]?, _ what: String, _ recipe: String, low: T) throws {
            guard let values else { throw CLIError("Rezept \(recipe): \(what) fehlt") }
            guard (1...2).contains(values.count), values.first! <= values.last!, values.first! >= low else {
                throw CLIError("Rezept \(recipe): \(what) muss [von, bis] oder [wert] sein, ab \(low)")
            }
        }
        try range(marginRange, "margin", "-", low: 0)
        try range(prerollRange, "preroll", "-", low: 0)
        try range(trailRange, "trail", "-", low: 0)
        try range(low_height, "low_height", "-", low: 16)
        if recipes.isEmpty { throw CLIError("Degradierungs-Konfig ohne Rezepte") }
        if Set(recipes.map(\.name)).count != recipes.count { throw CLIError("Rezept-Namen sind doppelt") }
        for recipe in recipes {
            let name = recipe.name
            if let weight = recipe.weight, !(weight > 0) { throw CLIError("Rezept \(name): weight muss größer als 0 sein") }
            if recipe.stages.filter({ $0.type == "scale" }).count != 1 {
                throw CLIError("Rezept \(name): braucht genau eine scale-Stufe (das Netz skaliert 2×)")
            }
            guard let last = recipe.stages.last, Self.encoders.contains(last.type),
                  recipe.stages.filter({ Self.encoders.contains($0.type) }).count == 1
            else { throw CLIError("Rezept \(name): die letzte Stufe muss der einzige Encoder sein (x264, mpeg4, mpeg2)") }
            for stage in recipe.stages {
                if let chance = stage.chance, !(0...1).contains(chance) {
                    throw CLIError("Rezept \(name): chance muss zwischen 0 und 1 liegen")
                }
                switch stage.type {
                case "scale":
                    let names = stage.filter ?? ["bicubic"]
                    if names.isEmpty || names.contains(where: { Self.filters[$0] == nil }) {
                        throw CLIError("Rezept \(name): filter aus \(Self.filters.keys.sorted().joined(separator: ", "))")
                    }
                case "blur":
                    if recipe.stages.filter({ $0.type == "blur" }).count > 1 {
                        throw CLIError("Rezept \(name): blur kommt höchstens einmal vor")
                    }
                    for (key, draw, control) in [("sigma", stage.sigma, FilmControl.sharpness), ("p", stage.p, .shape), ("b", stage.b, .boost)] {
                        guard let draw else { throw CLIError("Rezept \(name): blur.\(key) fehlt") }
                        let bounds = try draw.bounds("blur.\(key)", name)
                        guard Float(bounds.lowerBound) >= control.range.lowerBound, Float(bounds.upperBound) <= control.range.upperBound else {
                            throw CLIError("Rezept \(name): blur.\(key) reicht von \(bounds.lowerBound) bis \(bounds.upperBound), der FiLM-Bereich ist \(control.range.lowerBound) bis \(control.range.upperBound)")
                        }
                    }
                case "noise":
                    guard let draw = stage.sigma else { throw CLIError("Rezept \(name): noise.sigma fehlt") }
                    if try draw.bounds("noise.sigma", name).lowerBound < 0 { throw CLIError("Rezept \(name): noise.sigma ist negativ") }
                case "decimate":
                    if (stage.factor ?? 2) < 2 { throw CLIError("Rezept \(name): decimate braucht factor ab 2") }
                    if let minFps = stage.min_fps, minFps < 0 { throw CLIError("Rezept \(name): min_fps ist negativ") }
                case "interlace":
                    if let minFps = stage.min_fps, minFps < 0 { throw CLIError("Rezept \(name): min_fps ist negativ") }
                    if recipe.stages.filter({ $0.type == "interlace" }).count > 1 {
                        throw CLIError("Rezept \(name): interlace kommt höchstens einmal vor")
                    }
                    if recipe.stages.firstIndex(where: { $0.type == "scale" })! > recipe.stages.firstIndex(where: { $0.type == "interlace" })! {
                        throw CLIError("Rezept \(name): interlace läuft nach scale")
                    }
                case "x264":
                    guard let crf = stage.crf else { throw CLIError("Rezept \(name): x264.crf fehlt") }
                    if try crf.bounds("x264.crf", name).lowerBound < 0 { throw CLIError("Rezept \(name): x264.crf ist negativ") }
                    try Self.validateCoding(stage, name)
                default:
                    if (stage.bpp == nil) == (stage.qscale == nil) {
                        throw CLIError("Rezept \(name): \(stage.type) braucht entweder bpp (Ratecontrol) oder qscale (fest)")
                    }
                    if let bpp = stage.bpp, try bpp.bounds("\(stage.type).bpp", name).lowerBound < 0.001 {
                        throw CLIError("Rezept \(name): \(stage.type).bpp ab 0.001")
                    }
                    if let qscale = stage.qscale, try qscale.bounds("\(stage.type).qscale", name).lowerBound < 1 {
                        throw CLIError("Rezept \(name): \(stage.type).qscale ab 1")
                    }
                    try Self.validateCoding(stage, name)
                }
            }
        }
    }

    /// The coding structure of an encoder stage: `gop` and `bframes` are needed, the quantiser ratios and `aq` are optional
    /// (missing: the encoder's own default).
    private static func validateCoding(_ stage: Stage, _ name: String) throws {
        guard let gop = stage.gop, let bframes = stage.bframes else { throw CLIError("Rezept \(name): \(stage.type) braucht gop und bframes") }
        if try gop.bounds("\(stage.type).gop", name).lowerBound < 1 { throw CLIError("Rezept \(name): \(stage.type).gop ab 1") }
        if try bframes.bounds("\(stage.type).bframes", name).lowerBound < 0 { throw CLIError("Rezept \(name): \(stage.type).bframes ab 0") }
        for (key, draw, low) in [("iratio", stage.iratio, 0.1), ("bratio", stage.bratio, 0.1), ("aq", stage.aq, 0.0)] {
            guard let draw else { continue }
            if try draw.bounds("\(stage.type).\(key)", name).lowerBound < low { throw CLIError("Rezept \(name): \(stage.type).\(key) ab \(low)") }
        }
    }

    /// Copies the run config file unchanged to `Models/<run>/config.json` so the run keeps what it trains with; returns that path.
    static func install(path: String, runName: String) throws -> String {
        _ = try load(path: path)
        let folder = WhoodeoPaths.modelsDirectory.appendingPathComponent(runName, isDirectory: true)
        let target = TrainRunConfig.url(runName: runName)
        let source = URL(fileURLWithPath: path).standardizedFileURL
        if source.path == target.standardizedFileURL.path { return target.path }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let data = try Data(contentsOf: source)
        try data.write(to: target, options: .atomic)
        return target.path
    }
}

/// The values one sample drew from a recipe.
struct DegradePlan {
    enum Step {
        case scale(filter: Int32)
        case blur(sigma: Float, p: Float, b: Float)
        case noise(sigma: Float)
        /// Weaves pairs of pictures into interlaced ones and deinterlaces them with yadif: the rate halves.
        case interlace
        /// Keeps every `factor`-th picture.
        case decimate(factor: Int)

        /// Input pictures per output picture.
        var frameRatio: Int {
            switch self {
            case .interlace: 2
            case .decimate(let factor): factor
            default: 1
            }
        }
    }

    var recipe: String
    var steps: [Step]
    /// Target pictures per low picture: the product of the rates of the steps that run. Low picture k belongs to target
    /// picture k · ratio, and its window needs that many pictures per low one.
    var frameRatio: Int
    var codec: SourceCodec
    /// What the net is told about the low besides the codec (`FilmControl`): sigma, p and b of the blur stage.
    /// Empty (all neutral) without one; a noise stage does not count.
    var controls: [FilmControl: Float]
    var encode: DegradeEncode
    var preset: String
    var label: String
    /// Distance of I-pictures this sample copies (`placeKeyframes`).
    var gop: Int

    /// `sourceFPS` is the frame rate of the original: a stage with `min_fps` above it does not run.
    init(recipe: DegradeConfig.Recipe, sourceFPS: Double, rng: inout SplitMix64) {
        func uniform(_ values: [Double]) -> Double {
            values.count == 1 ? values[0] : values[0] + Double(rng.unit()) * (values[1] - values[0])
        }
        func integer(_ values: [Int]) -> Int {
            values.count == 1 ? values[0] : values[0] + Int(rng.next() % UInt64(values[1] - values[0] + 1))
        }
        self.recipe = recipe.name
        var steps: [Step] = []
        var parts: [String] = [recipe.name]
        var encode = DegradeEncode()
        var codec: SourceCodec?
        var preset = "medium"
        var gop = 1
        var controls: [FilmControl: Float] = [:]
        for stage in recipe.stages {
            if let minFps = stage.min_fps, sourceFPS < minFps { continue }
            switch stage.type {
            case "decimate":
                steps.append(.decimate(factor: stage.factor ?? 2))
                parts.append("1/\(stage.factor ?? 2)")
            case "scale":
                let names = stage.filter ?? ["bicubic"]
                let name = names[Int(rng.next() % UInt64(names.count))]
                steps.append(.scale(filter: DegradeConfig.filters[name]!))
                parts.append(name)
            case "interlace":
                steps.append(.interlace)
                parts.append("yadif")
            case "blur":
                let sigma = Float(stage.sigma!.draw(&rng)), p = Float(stage.p!.draw(&rng)), b = Float(stage.b!.draw(&rng))
                steps.append(.blur(sigma: sigma, p: p, b: b))
                controls = [.sharpness: sigma, .shape: p, .boost: b]
                parts.append(String(format: "blur %.2f p %.2f b %.3f", sigma, p, b))
            case "noise":
                let sigma = stage.sigma!.draw(&rng)
                guard Double(rng.unit()) < (stage.chance ?? 1) else { continue }
                steps.append(.noise(sigma: Float(sigma)))
                parts.append(String(format: "noise %.2f", sigma))
            default:
                gop = max(1, Int(stage.gop!.draw(&rng).rounded()))
                encode.gop = Int32(gop)
                encode.keyframe = -1
                encode.bframes = Int32(max(0, Int(stage.bframes!.draw(&rng).rounded())))
                encode.iratio = stage.iratio?.draw(&rng) ?? 0
                encode.bratio = stage.bratio?.draw(&rng) ?? 0
                encode.aq = stage.aq?.draw(&rng) ?? (stage.type == "x264" ? 1 : 0)
                if stage.type == "x264" {
                    codec = .h264
                    encode.codec = Int32(DEGRADE_X264)
                    encode.crf = stage.crf!.draw(&rng)
                    preset = stage.preset ?? "medium"
                    parts.append(String(format: "crf %.1f", encode.crf))
                } else {
                    codec = stage.type == "mpeg4" ? .mpeg4 : .mpeg2
                    encode.codec = Int32(stage.type == "mpeg4" ? DEGRADE_MPEG4 : DEGRADE_MPEG2)
                    if let bpp = stage.bpp {
                        encode.bpp = bpp.draw(&rng)
                        parts.append(String(format: "bpp %.3f", encode.bpp))
                    } else {
                        encode.qscale = stage.qscale!.draw(&rng)
                        parts.append(String(format: "q %.1f", encode.qscale))
                    }
                }
                parts.append(String(format: "gop %d bf %d i %.2f b %.2f aq %.2f", gop, encode.bframes, encode.iratio, encode.bratio, encode.aq))
            }
        }
        self.steps = steps
        self.frameRatio = steps.reduce(1) { $0 * $1.frameRatio }
        self.controls = controls
        // Every validated recipe ends in its only encoder, so the plan always has a codec.
        guard let codec else { preconditionFailure("Rezept ohne Encoder") }
        self.codec = codec
        self.encode = encode
        self.preset = preset
        self.label = parts.joined(separator: " · ")
        self.gop = gop
    }

    /// Puts the window at a uniform phase of the I-picture distance: the encode starts with an I-picture (picture 0), so the
    /// next one is forced where the phase puts it, `k` pictures into the window (`k` from 0 to gop − 1), and every `gop` after it.
    /// A window that must not start with an I-picture gets at least one picture of preroll. `pre` counts low pictures.
    mutating func placeKeyframes(pre: inout Int, rng: inout SplitMix64) {
        let phase = Int(rng.next() % UInt64(gop))
        let k = (gop - phase) % gop
        if pre == 0 && k != 0 { pre = 1 }
        encode.keyframe = pre + k == 0 ? -1 : Int32(pre + k)
        encode.gop = Int32(gop)
    }
}

/// A value a stage draws per sample: uniform in `[low, high]` (or fixed `[value]`), log-uniform in `[low, high]`
/// (`{"loguniform": [low, high]}`), or a normal, log-normal or half-normal
/// distribution clipped to `clip`. `{"uniform": [low, high], "zero": 0.5}` is 0 in half of the draws, else uniform. In JSON an array is the uniform range, an object the distribution.
struct Draw: Codable, Equatable, Sendable {
    var uniform: [Double]?
    /// Mean and standard deviation.
    var normal: [Double]?
    /// Median and standard deviation of the natural log.
    var lognormal: [Double]?
    /// Standard deviation of the normal whose size is drawn.
    var halfnormal: Double?
    var clip: [Double]?
    /// Values drawn with `weights` (equal when missing).
    var choice: [Double]?
    var weights: [Double]?
    /// Uniform offset in `[-jitter, jitter]` added to every drawn value (the measured values are the core, the jitter fills between them).
    var jitter: Double?
    /// Log-uniform in `[low, high]`.
    var loguniform: [Double]?
    /// Share of draws that are 0 before the distribution above is drawn.
    var zero: Double?

    private enum CodingKeys: String, CodingKey { case uniform, normal, lognormal, halfnormal, clip, choice, weights, jitter, loguniform, zero }

    init(from decoder: Decoder) throws {
        if let values = try? decoder.singleValueContainer().decode([Double].self) {
            uniform = values
            return
        }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        normal = try c.decodeIfPresent([Double].self, forKey: .normal)
        lognormal = try c.decodeIfPresent([Double].self, forKey: .lognormal)
        halfnormal = try c.decodeIfPresent(Double.self, forKey: .halfnormal)
        clip = try c.decodeIfPresent([Double].self, forKey: .clip)
        choice = try c.decodeIfPresent([Double].self, forKey: .choice)
        weights = try c.decodeIfPresent([Double].self, forKey: .weights)
        jitter = try c.decodeIfPresent(Double.self, forKey: .jitter)
        loguniform = try c.decodeIfPresent([Double].self, forKey: .loguniform)
        zero = try c.decodeIfPresent(Double.self, forKey: .zero)
        if let object = try c.decodeIfPresent([Double].self, forKey: .uniform) { uniform = object }
    }

    func encode(to encoder: Encoder) throws {
        if let uniform, zero == nil {
            var c = encoder.singleValueContainer()
            try c.encode(uniform)
            return
        }
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(normal, forKey: .normal)
        try c.encodeIfPresent(lognormal, forKey: .lognormal)
        try c.encodeIfPresent(halfnormal, forKey: .halfnormal)
        try c.encodeIfPresent(clip, forKey: .clip)
        try c.encodeIfPresent(choice, forKey: .choice)
        try c.encodeIfPresent(weights, forKey: .weights)
        try c.encodeIfPresent(jitter, forKey: .jitter)
        try c.encodeIfPresent(loguniform, forKey: .loguniform)
        try c.encodeIfPresent(zero, forKey: .zero)
        try c.encodeIfPresent(uniform, forKey: .uniform)
    }

    /// The smallest and largest value it can draw; checks the shape of the description.
    func bounds(_ what: String, _ recipe: String) throws -> ClosedRange<Double> {
        if let loguniform {
            guard loguniform.count == 2, loguniform[0] > 0, loguniform[0] <= loguniform[1],
                  normal == nil, lognormal == nil, halfnormal == nil, clip == nil, choice == nil, uniform == nil else {
                throw CLIError("Rezept \(recipe): \(what).loguniform ist [von > 0, bis] und steht allein")
            }
            return loguniform[0]...loguniform[1]
        }
        if let uniform {
            guard (1...2).contains(uniform.count), uniform.first! <= uniform.last! else {
                throw CLIError("Rezept \(recipe): \(what) muss [von, bis] oder [wert] sein")
            }
            return uniform.first!...uniform.last!
        }
        if let choice {
            guard !choice.isEmpty, normal == nil, lognormal == nil, halfnormal == nil, clip == nil else {
                throw CLIError("Rezept \(recipe): \(what).choice braucht Werte und steht allein (nur mit weights)")
            }
            if let weights, weights.count != choice.count || weights.contains(where: { !($0 >= 0) }) || !(weights.reduce(0, +) > 0) {
                throw CLIError("Rezept \(recipe): \(what).weights braucht so viele Gewichte ≥ 0 wie Werte")
            }
            return choice.min()!...choice.max()!
        }
        let kinds = [normal != nil, lognormal != nil, halfnormal != nil].filter { $0 }.count
        guard kinds == 1 else { throw CLIError("Rezept \(recipe): \(what) braucht genau eins von normal, lognormal, halfnormal, choice") }
        if let normal, normal.count != 2 || !(normal[1] >= 0) { throw CLIError("Rezept \(recipe): \(what).normal ist [mittel, streuung]") }
        if let lognormal, lognormal.count != 2 || !(lognormal[0] > 0) || !(lognormal[1] >= 0) {
            throw CLIError("Rezept \(recipe): \(what).lognormal ist [median > 0, streuung]")
        }
        if let halfnormal, !(halfnormal >= 0) { throw CLIError("Rezept \(recipe): \(what).halfnormal ist die Streuung") }
        guard let clip, clip.count == 2, clip[0] <= clip[1] else { throw CLIError("Rezept \(recipe): \(what) braucht clip [von, bis]") }
        return clip[0]...clip[1]
    }

    func draw(_ rng: inout SplitMix64) -> Double {
        if let zero, zero > 0, Double(rng.unit()) < zero { return 0 }
        guard let jitter, jitter > 0 else { return drawn(&rng) }
        return drawn(&rng) + (2 * Double(rng.unit()) - 1) * jitter
    }

    private func drawn(_ rng: inout SplitMix64) -> Double {
        if let loguniform {
            return exp(log(loguniform[0]) + Double(rng.unit()) * log(loguniform[1] / loguniform[0]))
        }
        if let uniform {
            return uniform.count == 1 ? uniform[0] : uniform[0] + Double(rng.unit()) * (uniform[1] - uniform[0])
        }
        if let choice {
            let weights = weights ?? choice.map { _ in 1 }
            var left = Double(rng.unit()) * weights.reduce(0, +)
            for (value, weight) in zip(choice, weights) {
                left -= weight
                if left < 0 { return value }
            }
            return choice.last!
        }
        // Box-Muller from two uniform draws.
        let u1 = 1 - Double(rng.unit()), u2 = Double(rng.unit())
        let z = (-2 * log(u1)).squareRoot() * cos(2 * Double.pi * u2)
        let value: Double
        if let normal {
            value = normal[0] + normal[1] * z
        } else if let lognormal {
            value = lognormal[0] * exp(lognormal[1] * z)
        } else {
            value = abs(halfnormal! * z)
        }
        return min(max(value, clip![0]), clip![1])
    }
}
