import Foundation
import MLX

/// `whoodeo-train qp-check --degrade <datei>`: draws training samples the way the loader makes them (window of the original scaled to the target,
/// degradation, encode, decode) and checks the QP plane lines up with the picture. Prints the drawn recipe, the
/// shape and the QP range of every sample, and writes `NN-low.png` (center input frame), `NN-target.png` (the target
/// crop it trains against), `NN-qp.png` (QP plane, blue is low, red is high) and `NN-overlay.png` to `--out`.
/// `--plans n` only draws n plans (no video) and prints how blur sigma, p and b are spread.
/// `--recipe a,b` keeps only those recipe names (the first part of the plan label). `--dump-encode <file>` writes
/// the elementary stream of the encodes to `file`, so ffprobe can read the codec and colour tags.
/// `--file <video> --frame N` instead reads one frame of a file whole and a window of it, and checks that the window's
/// QP plane is the same cut of the full plane; the sum of the full plane (QP/51 · 51) is for comparing with other tools.
/// With `--model <dir>` (a `.mlxmodel` with coding_map) it also runs the net and prints how much the output changes
/// when the QP planes are set to a constant, so a net that ignores them shows 0.
enum TrainQPCheck {
    static func run(_ args: [String]) throws {
        var flags = FlagParser(args)
        let count = flags.int("count") ?? 4
        let crop = flags.int("crop") ?? 256
        let seed = flags.uint64("seed") ?? 7
        let split = flags.string("split") ?? "train"
        var degrade = flags.string("degrade") ?? ""
        let out = flags.string("out").map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        let modelPath = flags.string("model")
        let file = flags.string("file")
        let frame = flags.int("frame") ?? 0
        let random = flags.int("random")
        let plans = flags.int("plans")
        let recipeFlag = flags.string("recipe")
        let dumpEncode = flags.string("dump-encode")
        try flags.finish()
        if let plans {
            try printDrawnPlans(path: degrade, count: plans, seed: seed)
            return
        }
        if let file {
            try checkFile(URL(fileURLWithPath: (file as NSString).expandingTildeInPath), frame: frame, random: random)
            return
        }
        var config = TrainConfig(name: "qp-check")
        config.arch = SimpleSR.arch
        config.codingMap = true
        config.cropSize = crop == 0 ? nil : crop
        if let recipeFlag {
            let wanted = Set(recipeFlag.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty })
            var toolbox = try DegradeConfig.load(path: degrade)
            toolbox.recipes = toolbox.recipes.filter { wanted.contains($0.name) }
            if toolbox.recipes.isEmpty {
                throw CLIError("--recipe: keines der Rezepte \(wanted.sorted().joined(separator: ", ")) steht in \(degrade)")
            }
            let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("whoodeo-qp-check-degrade.json")
            let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(toolbox))
            try JSONSerialization.data(withJSONObject: ["degrade": encoded]).write(to: tmp, options: .atomic)
            degrade = tmp.path
        }
        try TrainParameterSpec.spec(key: "degrade")!.write(&config, degrade)
        config = try config.validated()
        let net = try modelPath.map { try loadUpscaleNet(url: URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath)) }
        let db = try WhoodeoDB.openDefault()
        let data = try TrainDataset(scanner: db.sourceScan(), split: split, config: config, seed: seed)
        if let dumpEncode {
            dumpEncode.withCString { degrade_set_dump($0) }
        }
        defer { if dumpEncode != nil { degrade_set_dump(nil) } }
        // One cursor, one sample after another, so a dumped stream holds whole encodes.
        let cursor = data.makeCursor()
        let samples = try (0 ..< count).map { try cursor.previewSample($0) }
        if let out { try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true) }
        let f = config.inFrames
        var biases: [Float] = []
        var seen: [(String, SourceCodec)] = []
        for (index, sample) in samples.enumerated() {
            let low = sample.low
            eval(low)
            let height = low.dim(1), width = low.dim(2), channels = low.dim(3)
            let values = low.asArray(Float.self)
            let finite = values.allSatisfy { $0.isFinite }
            var line = "Low \(sample.meta.lowHeight)p \(sample.meta.degrade) \(width)x\(height)x\(channels)"
            let controls = TrainQPCheck.controlValues(sample)
            line += " | Codec \(sample.meta.codec.title)"
            line += " | FiLM " + FilmControl.allCases.map { String(format: "%@ %.2f", $0.title, controls[$0] ?? 0) }.joined(separator: ", ")
            let condition = sample.condition.asArray(Float.self)
            line += " | Bedingung " + condition.map { String(format: "%.2f", $0) }.joined(separator: " ") + " (\(condition.count) Werte)"
            let bias = Self.inputMinusTarget(low: values, width: width, height: height, channels: channels, frames: f, high: sample.high)
            biases.append(bias)
            seen.append((Self.recipeName(sample), sample.meta.codec))
            line += String(format: " | Eingang-Ziel %+.2f/255", bias)
            line += finite ? "" : " NICHT ENDLICH"
            for frame in 0..<f {
                let channel = 3 * f + frame
                var lo = Float.infinity, hi = -Float.infinity, sum: Float = 0
                for pix in 0..<(width * height) {
                    let v = values[pix * channels + channel]
                    lo = min(lo, v); hi = max(hi, v); sum += v
                }
                let type = Int((values[(4 * f + frame)] * 2).rounded())
                let mean = sum / Float(width * height)
                var square: Float = 0
                for pix in 0..<(width * height) { square += (values[pix * channels + channel] - mean) * (values[pix * channels + channel] - mean) }
                line += String(format: " | %@%d QP %.0f..%.0f (mittel %.2f std %.2f)", QPMap.typeNames[type], frame, lo * 51, hi * 51, mean * 51, (square / Float(width * height)).squareRoot() * 51)
            }
            if let net {
                let constant = MLX.concatenated(
                    [low[0..., 0..., 0..., 0 ..< 3 * f], MLXArray.full([1, height, width, f], values: MLXArray(Float(0.5))), low[0..., 0..., 0..., (4 * f)...]], axis: 3
                )
                let a = net.forward(low, condition: sample.condition, latent: false, pixels: true).rgb!
                let b = net.forward(constant, condition: sample.condition, latent: false, pixels: true).rgb!
                let change = abs(a - b).mean()
                let size = abs(a).mean()
                eval(change, size)
                line += String(format: " | Ausgabe %dx%d, Änderung bei konstanter Karte %.6f (Betrag %.3f)", a.dim(2), a.dim(1), change.item(Float.self), size.item(Float.self))
                if !a.asArray(Float.self).allSatisfy({ $0.isFinite }) { line += " AUSGABE NICHT ENDLICH" }
            }
            print(line)
            guard let out else { continue }
            let plane = width * height
            let center = 3 * (f / 2)
            var color = [Float](repeating: 0, count: plane * 3)
            var heat = [Float](repeating: 0, count: plane * 3)
            var overlay = [Float](repeating: 0, count: plane * 3)
            for pix in 0..<plane {
                let t = min(max((values[pix * channels + 3 * f + f / 2] * 51 - 6) / 36, 0), 1)
                let rgb = [t, 1 - abs(2 * t - 1), 1 - t]
                for c in 0..<3 {
                    let v = values[pix * channels + center + c]
                    color[c * plane + pix] = v
                    heat[c * plane + pix] = rgb[c]
                    overlay[c * plane + pix] = 0.55 * v + 0.45 * rgb[c]
                }
            }
            let high = sample.high
            eval(high)
            let target = TrainQPCheck.planar(high.asArray(Float.self), width: high.dim(2), height: high.dim(1))
            guard let targetImage = PlaygroundImage.image(planar: target, width: high.dim(2), height: high.dim(1)) else {
                throw CLIError("Bild \(index) lässt sich nicht schreiben")
            }
            try PlaygroundImage.savePNG(targetImage, to: out.appendingPathComponent(String(format: "%02d-target.png", index)))
            for (name, planar) in [("low", color), ("qp", heat), ("overlay", overlay)] {
                guard let image = PlaygroundImage.image(planar: planar, width: width, height: height) else {
                    throw CLIError("Bild \(index) lässt sich nicht schreiben")
                }
                try PlaygroundImage.savePNG(image, to: out.appendingPathComponent(String(format: "%02d-%@.png", index, name)))
            }
        }
        printControls(samples)
        printLowHeights(samples)
        if !biases.isEmpty {
            let mean = biases.reduce(0, +) / Float(biases.count)
            let varSum = biases.reduce(0) { $0 + ($1 - mean) * ($1 - mean) }
            let std = sqrt(varSum / Float(biases.count))
            print(String(format: "Eingang minus Ziel über %d Samples: %+.2f ± %.2f/255", biases.count, mean, std))
            var groups: [String: Int] = [:]
            for (recipe, codec) in seen {
                groups["\(recipe) · \(codec.title)", default: 0] += 1
            }
            print("Abdeckung: " + groups.keys.sorted().map { "\($0) \(groups[$0]!)" }.joined(separator: ", "))
        }
    }

    /// Low heights of the samples: range, median and a histogram in 8 bins on the log scale of 240...720.
    private static func printLowHeights(_ samples: [TrainSample]) {
        let heights = samples.map(\.meta.lowHeight).sorted()
        guard let low = heights.first, let high = heights.last else { return }
        var bins = [Int](repeating: 0, count: 8)
        for h in heights {
            let t = log(Double(h) / 240) / log(3.0)
            bins[min(max(Int(t * 8), 0), 7)] += 1
        }
        let lengths = Set(samples.map { $0.condition.dim(1) }).sorted().map(String.init).joined(separator: ", ")
        print("Lowhöhe über \(heights.count) Samples: \(low)…\(high), Median \(heights[heights.count / 2]); 8 log-Stufen 240…720: \(bins.map(String.init).joined(separator: " ")); Bedingung \(lengths) Werte")
    }

    /// First part of the plan label, the recipe name.
    private static func recipeName(_ sample: TrainSample) -> String {
        String(sample.meta.degrade.split(separator: "·", maxSplits: 1, omittingEmptySubsequences: true).first ?? "").trimmingCharacters(in: .whitespaces)
    }

    /// Mean of the centre low RGB minus the mean of the target, in steps of 1/255.
    private static func inputMinusTarget(low: [Float], width: Int, height: Int, channels: Int, frames: Int, high: MLXArray) -> Float {
        eval(high)
        let highValues = high.asArray(Float.self)
        let center = 3 * (frames / 2)
        var lowSum: Float = 0
        let lowN = width * height * 3
        for pix in 0 ..< (width * height) {
            for c in 0..<3 { lowSum += low[pix * channels + center + c] }
        }
        let highSum = highValues.reduce(0, +)
        let highN = max(highValues.count, 1)
        return (lowSum / Float(lowN) - highSum / Float(highN)) * 255
    }

    /// The control values in the sample's condition vector (`FilmControl.physical(slot:)`).
    private static func controlValues(_ sample: TrainSample) -> [FilmControl: Float] {
        let slots = sample.condition.asArray(Float.self)
        return Dictionary(uniqueKeysWithValues: FilmControl.allCases.map { ($0, $0.physical(slot: slots[$0.slot])) })
    }

    /// How each control is spread over the samples: share at its neutral value, mean, and a histogram over its range in eight steps.
    private static func printControls(_ samples: [TrainSample]) {
        let all = samples.map(controlValues)
        for control in FilmControl.allCases {
            let values = all.map { $0[control] ?? control.neutral }
            let low = control.range.lowerBound, span = control.range.upperBound - low
            var bins = [Int](repeating: 0, count: 8)
            for value in values { bins[min(max(Int((value - low) / span * 8), 0), 7)] += 1 }
            let neutral = values.filter { abs($0 - control.neutral) < 1e-4 }.count
            let n = Float(max(values.count, 1))
            print(String(format: "%@ über %d Samples: neutral bei %.1f %%, mittel %.2f, max %.2f; Verteilung %.2f bis %.2f in 8 Stufen: %@", control.title, values.count, 100 * Float(neutral) / n, values.reduce(0, +) / n, values.max() ?? 0, low, control.range.upperBound, bins.map(String.init).joined(separator: " ")))
        }
    }

    /// NHWC RGB of one picture to planar.
    private static func planar(_ nhwc: [Float], width: Int, height: Int) -> [Float] {
        let plane = width * height
        var out = [Float](repeating: 0, count: plane * 3)
        for pix in 0..<plane {
            for c in 0..<3 { out[c * plane + pix] = nhwc[pix * 3 + c] }
        }
        return out
    }

    /// Draws plans from `--degrade` without reading video, and prints how blur sigma, p and b are spread.
    private static func printDrawnPlans(path: String, count: Int, seed: UInt64) throws {
        guard count > 0 else { throw CLIError("--plans braucht eine Zahl größer als 0") }
        let config = try DegradeConfig.load(path: path)
        var rng = SplitMix64(seed: seed)
        var sigmas: [Float] = []
        var shapes: [Float] = []
        var boosts: [Float] = []
        var codecs: [SourceCodec: Int] = [:]
        var recipes: [String: Int] = [:]
        let total = config.recipes.reduce(0) { $0 + ($1.weight ?? 1) }
        for _ in 0..<count {
            var rest = Double(rng.unit()) * total
            var recipe = config.recipes[0]
            for candidate in config.recipes {
                rest -= candidate.weight ?? 1
                if rest < 0 { recipe = candidate; break }
            }
            let plan = DegradePlan(recipe: recipe, sourceFPS: 24, rng: &rng)
            codecs[plan.codec, default: 0] += 1
            recipes[recipe.name, default: 0] += 1
            for step in plan.steps {
                switch step {
                case .blur(let sigma, let p, let b):
                    sigmas.append(sigma)
                    shapes.append(p)
                    boosts.append(b)
                default: break
                }
            }
        }
        func describe(_ name: String, _ values: [Float], control: FilmControl) {
            let low = control.range.lowerBound, high = control.range.upperBound
            let sorted = values.sorted()
            let n = max(sorted.count, 1)
            func pct(_ p: Double) -> Float {
                guard !sorted.isEmpty else { return 0 }
                let i = min(Int((p / 100) * Double(sorted.count - 1)), sorted.count - 1)
                return sorted[i]
            }
            var bins = [Int](repeating: 0, count: 10)
            for value in values { bins[min(max(Int((value - low) / (high - low) * 10), 0), 9)] += 1 }
            let mean = values.reduce(0, +) / Float(n)
            let below: [(String, Float)] = control == .shape ? [("2", 2), ("2.75", 2.75), ("4", 4)] : control == .boost ? [("0.01", 0.01), ("0.05", 0.05), ("0.1", 0.1)] : [("0.1", 0.1), ("0.5", 0.5), ("1", 1)]
            let shares = below.map { label, limit in
                String(format: "<%@ %.1f %%", label, 100 * Float(values.filter { $0 < limit }.count) / Float(n))
            }.joined(separator: ", ")
            print(String(
                format: "%@ über %d Ziehungen: mittel %.3f, p10 %.3f, p25 %.3f, p50 %.3f, p75 %.3f, p90 %.3f, max %.3f; %@; 10 Stufen %.2f bis %.2f: %@",
                name, values.count, mean, pct(10), pct(25), pct(50), pct(75), pct(90), sorted.last ?? 0, shares, low, high,
                bins.map(String.init).joined(separator: " ")
            ))
        }
        describe("blur.sigma", sigmas, control: .sharpness)
        describe("blur.p", shapes, control: .shape)
        describe("blur.b", boosts, control: .boost)
        print("Rezepte über \(count) Pläne: " + config.recipes.map {
            String(format: "%@ %.1f %%", $0.name, 100 * Double(recipes[$0.name] ?? 0) / Double(count))
        }.joined(separator: ", "))
        print("Codec der Bedingung über \(count) Pläne: " + SourceCodec.allCases.map {
            String(format: "%@ %.1f %%", $0.title, 100 * Double(codecs[$0] ?? 0) / Double(count))
        }.joined(separator: ", "))
        for control in FilmControl.allCases {
            let r = control.grid
            let tags = r.map { value in InferenceSettings.cacheTag(codec: nil, controls: [control: value]) ?? "0" }
            print("\(control.title)-Regler: " + zip(r, tags).map { t, tag in
                String(format: "r=%.2f → %.3f %@", t, control.physical(slider: t), tag)
            }.joined(separator: ", "))
        }
    }

    private static func checkFile(_ url: URL, frame: Int, random: Int?) throws {
        let handle = try SourceHandle(url: url, qp: true)
        if let random {
            // Random access the way the loader reads (a seek per picture): names every picture without QPs.
            var rng = SplitMix64(seed: UInt64(frame) &+ 1)
            var missing = 0
            for _ in 0 ..< random {
                let index = Int(rng.next() % UInt64(handle.count))
                do { _ = try handle.cropWithQP(frame: index, x: 0, y: 0, width: 16, height: 16) } catch {
                    missing += 1
                    print("FEHLT \(error)")
                }
            }
            print("\(random) zufällige Bilder, \(missing) ohne QPs")
            return
        }
        let w = handle.width, h = handle.height
        let full = try handle.cropWithQP(frame: frame, x: 0, y: 0, width: w, height: h)
        guard let plane = full.qp else { throw CLIError("keine QP-Ebene") }
        let sum = plane.reduce(0) { $0 + Double($1) * 51 }
        print("\(w)x\(h) Bild \(frame): QP-Summe \(Int(sum.rounded())) mittel \(String(format: "%.3f", sum / Double(w * h)))")
        // QP range of the next frames (H.264 scale), to see the codec's scale and whether it varies across the picture.
        for index in frame ..< min(frame + 12, handle.count) {
            guard let values = try handle.cropWithQP(frame: index, x: 0, y: 0, width: w, height: h).qp else { continue }
            let qp = values.map { $0 * 51 }
            print(String(format: "  Bild %d: QP %.0f..%.0f mittel %.1f", index, qp.min() ?? 0, qp.max() ?? 0, qp.reduce(0, +) / Float(qp.count)))
        }
        let x = 38, y = 22, cw = min(100, w - x), ch = min(60, h - y)
        let part = try handle.cropWithQP(frame: frame, x: x, y: y, width: cw, height: ch)
        guard let cut = part.qp else { throw CLIError("keine QP-Ebene") }
        var same = true
        for row in 0..<ch {
            for column in 0..<cw where cut[row * cw + column] != plane[(y + row) * w + x + column] { same = false }
        }
        print("Ausschnitt \(cw)x\(ch) bei (\(x), \(y)): \(same ? "gleich dem Schnitt der ganzen Ebene" : "ABWEICHUNG")")
    }
}
