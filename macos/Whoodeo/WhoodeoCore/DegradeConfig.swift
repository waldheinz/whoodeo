import Foundation

/// The degradation toolbox of a training run, read from a JSON file (`--degrade`). Every sample draws a rung by
/// `rungs`, a recipe by `weight`, then concrete values from the ranges of the recipe's stages, in order.
///
///     {
///       "rungs": {"480": 1, "720": 1, "1080": 1},
///       "margin": [32, 64], "preroll": [0, 12], "trail": [0, 2],
///       "recipes": [
///         {"name": "x264-blur", "weight": 1, "stages": [
///           {"type": "scale", "filter": ["bicubic"]},
///           {"type": "blur", "sigma": [0, 2]},
///           {"type": "sharpen", "radius": [0, 3], "amount": [0, 0.75]},
///           {"type": "x264", "crf": [18, 26], "preset": "medium", "gop": [12, 250], "bframes": [0, 3]}
///         ]}
///       ]
///     }
///
/// Ranges are `[low, high]` or `[value]`. `blur.sigma` and `sharpen.radius` are drawn as
/// `low + (high - low) · u²` (u uniform in 0..1), so small values come more often; the other ranges are uniform.
/// Stages run in the given order on the master window (with its margin); `scale` halves it (the net upscales 2×)
/// and comes exactly once, the encoder (`x264`, `mpeg4` or `mpeg2`) is last. `blur` (sigma in pixels at that point
/// of the chain) and `sharpen` (unsharp mask on luma, `radius` is its Gaussian sigma in pixels, `amount` the
/// strength: edge enhancement with halos) always run. `noise` (sigma on the 0..1 scale) takes `chance`, the
/// probability that it runs at all (default 1).
struct DegradeConfig: Codable, Equatable, Sendable {
    /// Sampling weight per rung. Missing: every rung of the catalog, weight 1.
    var rungs: [String: Int]?
    /// Spatial margin per side in master pixels, drawn per side, so the block grid moves against the content.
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

        /// Master pictures behind one low picture: the product of the stages' rates.
        var frameRatio: Int { stages.reduce(1) { $0 * DegradeConfig.frameRatio(of: $1) } }
    }

    /// Input pictures per output picture of a stage: `decimate` keeps one of `factor`, `interlace` weaves two into one
    /// (50i to 25p). Both are the same thing for the window: low picture k is made from master pictures from k · ratio on.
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
        var sigma: [Double]?
        var radius: [Double]?
        var amount: [Double]?
        /// `decimate`: keep every `factor`-th picture (default 2).
        var factor: Int?
        /// `decimate` and `interlace`: only for masters with at least this frame rate, else the stage is skipped
        /// (a 30 fps master is not halved again).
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
        "blur": ["sigma"],
        "noise": ["chance", "sigma"],
        "sharpen": ["radius", "amount"],
        "interlace": ["min_fps"],
        "decimate": ["factor", "min_fps"],
        "x264": ["crf", "preset", "gop", "bframes"],
        "mpeg4": ["bpp", "qscale", "gop", "bframes"],
        "mpeg2": ["bpp", "qscale", "gop", "bframes"],
    ]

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
        try check(root, ["rungs", "margin", "preroll", "trail", "recipes"], "der Wurzel")
        for recipe in root["recipes"] as? [[String: Any]] ?? [] {
            let name = recipe["name"] as? String ?? "?"
            try check(recipe, ["name", "weight", "stages"], "Rezept \(name)")
            for stage in recipe["stages"] as? [[String: Any]] ?? [] {
                let type = stage["type"] as? String ?? "?"
                guard let keys = stageKeys[type] else {
                    throw CLIError("Degradierungs-Konfig \(path): Rezept \(name) hat die unbekannte Stufe „\(type)“ (\(stageKeys.keys.sorted().joined(separator: ", ")))")
                }
                try check(stage, keys.union(["type"]), "Stufe \(type) von Rezept \(name)")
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
        for (rung, weight) in rungs ?? [:] where weight < 0 {
            throw CLIError("Stufe \(rung): Gewicht \(weight) ist negativ")
        }
        if let rungs, !rungs.values.contains(where: { $0 > 0 }) {
            throw CLIError("rungs: mindestens eine Stufe braucht ein Gewicht größer als 0")
        }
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
                case "blur", "noise":
                    try range(stage.sigma, "\(stage.type).sigma", name, low: 0)
                    if stage.type == "blur", let high = stage.sigma?.last, high > Double(FilmControl.sharpness.maximum) {
                        throw CLIError("Rezept \(name): blur.sigma reicht bis \(high), das FiLM-Maximum ist \(FilmControl.sharpness.maximum)")
                    }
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
                case "sharpen":
                    try range(stage.radius, "sharpen.radius", name, low: 0)
                    try range(stage.amount, "sharpen.amount", name, low: 0)
                    if let high = stage.amount?.last, high > Double(FilmControl.halo.maximum) {
                        throw CLIError("Rezept \(name): sharpen.amount reicht bis \(high), das FiLM-Maximum ist \(FilmControl.halo.maximum)")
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
        case blur(sigma: Float)
        case noise(sigma: Float)
        case sharpen(radius: Float, amount: Float)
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
    /// Master pictures per low picture: the product of the rates of the steps that run. Low picture k belongs to master
    /// picture k · ratio, and its window needs that many pictures per low one.
    var frameRatio: Int
    var codec: SourceCodec
    /// What the net is told about the low besides the codec (`FilmControl`): sharpness is the blur sigma that was applied,
    /// halo the sharpen amount. 0 without that stage; a noise stage does not count. Several blurs add up
    /// as Gaussians do (root of the sum of squares), several sharpens add their amounts.
    var controls: [FilmControl: Float]
    var encode: DegradeEncode
    var preset: String
    var label: String

    /// `masterFPS` is the frame rate of the master: a stage with `min_fps` above it does not run.
    init(recipe: DegradeConfig.Recipe, masterFPS: Double, rng: inout SplitMix64) {
        func uniform(_ values: [Double]) -> Double {
            values.count == 1 ? values[0] : values[0] + Double(rng.unit()) * (values[1] - values[0])
        }
        /// Small values more often: x = lo + (hi - lo) · u².
        func quadratic(_ values: [Double]) -> Double {
            if values.count == 1 { return values[0] }
            let u = Double(rng.unit())
            return values[0] + u * u * (values[1] - values[0])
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
        for stage in recipe.stages {
            if let minFps = stage.min_fps, masterFPS < minFps { continue }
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
            case "sharpen":
                let radius = quadratic(stage.radius!)
                let amount = uniform(stage.amount!)
                steps.append(.sharpen(radius: Float(radius), amount: Float(amount)))
                parts.append(String(format: "sharpen %.1f/%.2f", radius, amount))
            case "blur", "noise":
                let sigma = stage.type == "blur" ? quadratic(stage.sigma!) : uniform(stage.sigma!)
                if stage.type == "noise" {
                    guard Double(rng.unit()) < (stage.chance ?? 1) else { continue }
                }
                steps.append(stage.type == "blur" ? .blur(sigma: Float(sigma)) : .noise(sigma: Float(sigma)))
                parts.append(String(format: "%@ %.2f", stage.type, sigma))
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
        var sigmaSquares: Float = 0, amount: Float = 0
        for step in steps {
            switch step {
            case .blur(let sigma): sigmaSquares += sigma * sigma
            case .sharpen(_, let value): amount += value
            default: break
            }
        }
        self.controls = [.sharpness: sigmaSquares.squareRoot(), .halo: amount]
        self.codec = codec
        self.encode = encode
        self.preset = preset
        self.label = parts.joined(separator: " · ")
    }
}
