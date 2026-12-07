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
///           {"type": "x264", "crf": [18, 26], "preset": "medium", "gop": [12, 250], "bframes": [0, 3]}
///         ]}
///       ]
///     }
///
/// Ranges are `[low, high]` or `[value]`, drawn uniform. A drawn value (`Draw`) may also be a distribution:
/// `{"normal": [mean, sd]}`, `{"lognormal": [median, sd of the log]}` or `{"halfnormal": sd}` (the size of a normal
/// around 0), each with `"clip": [low, high]`.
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
        var crf: [Double]?
        var preset: String?
        var bpp: [Double]?
        var qscale: [Double]?
        var gop: [Int]?
        var bframes: [Int]?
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
        "x264": ["crf", "preset", "gop", "bframes"],
        "mpeg4": ["bpp", "qscale", "gop", "bframes"],
        "mpeg2": ["bpp", "qscale", "gop", "bframes"],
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
            throw CLIError("--degrade <datei> fehlt (Beispiel im Repo: configs/degrade-default.json)")
        }
        let url = URL(fileURLWithPath: path)
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw CLIError("Degradierungs-Konfig \(path) lässt sich nicht lesen: \(error.localizedDescription)")
        }
        try checkKeys(data, path: path)
        let config: DegradeConfig
        do { config = try JSONDecoder().decode(DegradeConfig.self, from: data) } catch {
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
                        try check(draw, ["normal", "lognormal", "halfnormal", "clip"], "\(type).\(key) von Rezept \(name)")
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
                    try range(stage.crf, "x264.crf", name, low: 0)
                    try range(stage.gop, "x264.gop", name, low: 1)
                    try range(stage.bframes, "x264.bframes", name, low: 0)
                default:
                    if (stage.bpp == nil) == (stage.qscale == nil) {
                        throw CLIError("Rezept \(name): \(stage.type) braucht entweder bpp (Ratecontrol) oder qscale (fest)")
                    }
                    if stage.bpp != nil { try range(stage.bpp, "\(stage.type).bpp", name, low: 0.001) }
                    if stage.qscale != nil { try range(stage.qscale, "\(stage.type).qscale", name, low: 1) }
                    try range(stage.gop, "\(stage.type).gop", name, low: 1)
                    try range(stage.bframes, "\(stage.type).bframes", name, low: 0)
                }
            }
        }
    }

    /// Copies the file to `Models/<run>/degrade.json` so the run keeps what it trained with; returns that path.
    /// The run's own copy (resume without `--degrade`) stays as it is.
    static func install(path: String, runName: String) throws -> String {
        _ = try load(path: path)
        let folder = WhoodeoPaths.modelsDirectory.appendingPathComponent(runName, isDirectory: true)
        let target = folder.appendingPathComponent("degrade.json")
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
        var codec = SourceCodec.unknown
        var preset = "medium"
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
                encode.gop = Int32(integer(stage.gop!))
                encode.bframes = Int32(integer(stage.bframes!))
                if stage.type == "x264" {
                    codec = .h264
                    encode.codec = Int32(DEGRADE_X264)
                    encode.crf = uniform(stage.crf!)
                    preset = stage.preset ?? "medium"
                    parts.append(String(format: "crf %.1f", encode.crf))
                } else {
                    codec = stage.type == "mpeg4" ? .mpeg4 : .mpeg2
                    encode.codec = Int32(stage.type == "mpeg4" ? DEGRADE_MPEG4 : DEGRADE_MPEG2)
                    if let bpp = stage.bpp {
                        encode.bpp = uniform(bpp)
                        parts.append(String(format: "bpp %.3f", encode.bpp))
                    } else {
                        encode.qscale = uniform(stage.qscale!)
                        parts.append(String(format: "q %.1f", encode.qscale))
                    }
                }
                parts.append("gop \(encode.gop) bf \(encode.bframes)")
            }
        }
        self.steps = steps
        self.frameRatio = steps.reduce(1) { $0 * $1.frameRatio }
        self.controls = controls
        self.codec = codec
        self.encode = encode
        self.preset = preset
        self.label = parts.joined(separator: " · ")
    }
}

/// A value a stage draws per sample: uniform in `[low, high]` (or fixed `[value]`), or a normal, log-normal or half-normal
/// distribution clipped to `clip`. In JSON an array is the uniform range, an object the distribution.
struct Draw: Codable, Equatable, Sendable {
    var uniform: [Double]?
    /// Mean and standard deviation.
    var normal: [Double]?
    /// Median and standard deviation of the natural log.
    var lognormal: [Double]?
    /// Standard deviation of the normal whose size is drawn.
    var halfnormal: Double?
    var clip: [Double]?

    private enum CodingKeys: String, CodingKey { case normal, lognormal, halfnormal, clip }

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
    }

    func encode(to encoder: Encoder) throws {
        if let uniform {
            var c = encoder.singleValueContainer()
            try c.encode(uniform)
            return
        }
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(normal, forKey: .normal)
        try c.encodeIfPresent(lognormal, forKey: .lognormal)
        try c.encodeIfPresent(halfnormal, forKey: .halfnormal)
        try c.encodeIfPresent(clip, forKey: .clip)
    }

    /// The smallest and largest value it can draw; checks the shape of the description.
    func bounds(_ what: String, _ recipe: String) throws -> ClosedRange<Double> {
        if let uniform {
            guard (1...2).contains(uniform.count), uniform.first! <= uniform.last! else {
                throw CLIError("Rezept \(recipe): \(what) muss [von, bis] oder [wert] sein")
            }
            return uniform.first!...uniform.last!
        }
        let kinds = [normal != nil, lognormal != nil, halfnormal != nil].filter { $0 }.count
        guard kinds == 1 else { throw CLIError("Rezept \(recipe): \(what) braucht genau eins von normal, lognormal, halfnormal") }
        if let normal, normal.count != 2 || !(normal[1] >= 0) { throw CLIError("Rezept \(recipe): \(what).normal ist [mittel, streuung]") }
        if let lognormal, lognormal.count != 2 || !(lognormal[0] > 0) || !(lognormal[1] >= 0) {
            throw CLIError("Rezept \(recipe): \(what).lognormal ist [median > 0, streuung]")
        }
        if let halfnormal, !(halfnormal >= 0) { throw CLIError("Rezept \(recipe): \(what).halfnormal ist die Streuung") }
        guard let clip, clip.count == 2, clip[0] <= clip[1] else { throw CLIError("Rezept \(recipe): \(what) braucht clip [von, bis]") }
        return clip[0]...clip[1]
    }

    func draw(_ rng: inout SplitMix64) -> Double {
        if let uniform {
            return uniform.count == 1 ? uniform[0] : uniform[0] + Double(rng.unit()) * (uniform[1] - uniform[0])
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
