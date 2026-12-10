import Foundation
import MLX

/// `whoodeo-train net-bench [--width 960] [--height 544] [--runs 20] [--variants] [net options]`: times the compiled
/// app forward of a `simple` net (`SimpleSR.predict`, fp16, with the clip and the read-back) on one low picture of
/// width × height, random input, no files. The net shape comes from the same options as `start` (`--in-frames`,
/// `--blocks`, `--levels`, `--frame-blocks`, …). `--variants` also times the same net with fewer blocks in the
/// extractor, in the first U-Net level and at full size, to see where the time goes. `--check` instead runs a film of
/// random pictures (with QP and frame type when the net has the coding map) once sliding and once every picture anew and
/// prints the largest difference (0 = bit-identical), then how much the output moves when one frame's QP plane or type
/// changes, so a coding input that does not reach the net shows 0 (`--model <dir>` a trained `.mlxmodel` instead of a fresh
/// net, whose zero tail would hide every input).
enum NetBench {
    static func run(_ args: [String]) throws {
        var flags = FlagParser(args)
        let width = flags.int("width") ?? 960
        let height = flags.int("height") ?? 544
        let runs = flags.int("runs") ?? 20
        let variants = flags.flag("variants")
        let check = flags.flag("check")
        let model = flags.string("model")
        var config = TrainConfig(name: "net-bench")
        try TrainCLI.applyParameters(&flags, to: &config)
        try flags.finish()
        config = try config.validated()
        guard config.isSimple else { throw CLIError("net-bench kennt nur simple") }
        if check {
            let url = model.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
            try checkSliding(config, model: url, width: width, height: height, runs: runs)
            return
        }

        var cases: [(String, TrainConfig)] = [("Netz", config)]
        if variants {
            func with(_ name: String, _ change: (inout TrainConfig) -> Void) {
                var copy = config
                change(&copy)
                cases.append((name, copy))
            }
            with("Extraktor ohne Blöcke") { $0.frameBlocks = 0 }
            with("U-Net-Ebene ohne Blöcke") { c in c.levels = c.levels.map { .init(channels: $0.channels, blocks: 0) } }
            if let first = config.levels.first, first.blocks > 1 {
                for blocks in [first.blocks - 1, first.blocks - 2] where blocks >= 1 {
                    with("U-Net-Ebene 1 mit \(blocks) Blöcken") { c in c.levels[0] = .init(channels: first.channels, blocks: blocks) }
                }
            }
            with("ohne U-Net") { $0.levels = [] }
            with("Volle Auflösung ohne Blöcke") { $0.midBlocks = 0 }
        }

        let condition = (0..<FilmCondition.size).map { _ in Float(0.1) }
        var base = 0.0
        for (name, shape) in cases {
            let cfg = TrainModel.simpleConfig(shape, step: 0, compute: "float16")
            let weights = SimpleSR.initialWeights(cfg)
            let net = SimpleSR(config: cfg, weights: weights, dtype: .float16)
            let count = net.p.values.reduce(0) { $0 + $1.size }
            let planes = SimpleSR.planes(codingMap: cfg.coding_map == true) * cfg.in_frames
            let stack = (0 ..< planes * width * height).map { _ in Float.random(in: 0...1) }
            let values = cfg.condition_size.map { _ in condition } ?? []
            for _ in 0..<3 { _ = net.predict(stack: stack, width: width, height: height, condition: values, frames: nil) }
            var times: [Double] = []
            for _ in 0..<runs {
                let start = CFAbsoluteTimeGetCurrent()
                _ = net.predict(stack: stack, width: width, height: height, condition: values, frames: nil)
                times.append((CFAbsoluteTimeGetCurrent() - start) * 1000)
            }
            times.sort()
            if name == "Netz" {
                // A run over a film: each output moves the window by one frame, so only the new frame goes through the extractor.
                let film = URL(fileURLWithPath: "/net-bench")
                var slides: [Double] = []
                for step in 0 ..< runs + 3 {
                    let slots = (0 ..< cfg.in_frames).map { step + $0 }
                    let start = CFAbsoluteTimeGetCurrent()
                    _ = net.predict(stack: stack, width: width, height: height, condition: values, frames: FrameKeys(film: film, slots: slots))
                    if step >= 3 { slides.append((CFAbsoluteTimeGetCurrent() - start) * 1000) }
                }
                slides.sort()
                print(String(
                    format: "Netz gleitend: %.1f ms (min %.1f, max %.1f; %d Läufe) · Puffer %.0f MB",
                    slides[slides.count / 2], slides[0], slides[slides.count - 1], runs, Double(net.heldBytes) / 1e6
                ))
            }
            let median = times[times.count / 2]
            if base == 0 { base = median }
            print(String(
                format: "%@: %.1f ms (min %.1f, max %.1f; %d Läufe) · %@ Bilder %@ · %.3f M Parameter%@",
                name, median, times[0], times[times.count - 1], runs, String(cfg.in_frames), shape.simpleShape,
                Double(count) / 1e6, name == "Netz" ? " · jedes Bild neu" : String(format: " · %+.1f ms gegen das Netz", median - base)
            ))
        }
    }

    /// Sliding against every picture anew on a film of random pictures, and the effect of QP and frame type.
    private static func checkSliding(_ shape: TrainConfig, model: URL?, width: Int, height: Int, runs: Int) throws {
        let net: SimpleSR
        if let model {
            guard let loaded = try loadUpscaleNet(url: model) as? SimpleSR else { throw CLIError("--model: kein simple-Modell") }
            net = loaded
        } else {
            let cfg = TrainModel.simpleConfig(shape, step: 0, compute: "float16")
            net = SimpleSR(config: cfg, weights: SimpleSR.initialWeights(cfg), dtype: .float16)
        }
        let cfg = net.config
        let f = cfg.in_frames, plane = width * height
        let coding = cfg.coding_map == true
        let values = cfg.condition_size.map { _ in (0..<FilmCondition.size).map { _ in Float(0.1) } } ?? []
        // Per picture: RGB, then QP (16×16 blocks) and type (I/P/B as 0, 0.5, 1).
        let pictures = (0 ..< runs + f).map { index -> [[Float]] in
            var planes = (0..<3).map { _ in (0..<plane).map { _ in Float.random(in: 0...1) } }
            if coding {
                let blocks = (0 ..< ((width + 15) / 16) * ((height + 15) / 16)).map { _ in Float.random(in: 0.3...0.7) }
                planes.append((0..<plane).map { blocks[($0 / width / 16) * ((width + 15) / 16) + ($0 % width) / 16] })
                planes.append([Float](repeating: Float(index % 3) / 2, count: plane))
            }
            return planes
        }
        func stack(_ window: [[[Float]]]) -> [Float] {
            var out = window.flatMap { $0[0] + $0[1] + $0[2] }
            if coding {
                out += window.flatMap { $0[3] }
                out += window.flatMap { $0[4] }
            }
            return out
        }
        let film = URL(fileURLWithPath: "/net-bench-check")
        var largest: Float = 0
        for step in 0 ..< runs {
            let window = Array(pictures[step ..< step + f])
            let slid = net.predict(stack: stack(window), width: width, height: height, condition: values,
                                   frames: FrameKeys(film: film, slots: (0..<f).map { step + $0 }))
            let fresh = net.predict(stack: stack(window), width: width, height: height, condition: values, frames: nil)
            largest = max(largest, zip(slid, fresh).map { abs($0 - $1) }.max() ?? 0)
        }
        print(String(format: "gleitend gegen jedes Bild neu über %d Fenster: größte Differenz %g", runs, largest))
        guard coding else { return }
        let window = Array(pictures[0 ..< f])
        let base = net.predict(stack: stack(window), width: width, height: height, condition: values, frames: nil)
        for slot in [0, f / 2] {
            var qp = window, type = window
            qp[slot][3] = qp[slot][3].map { $0 + 0.1 }
            type[slot][4] = [Float](repeating: type[slot][4][0] == 0 ? 1 : 0, count: plane)
            for (what, changed) in [("QP +5", qp), ("Frame-Typ", type)] {
                let out = net.predict(stack: stack(changed), width: width, height: height, condition: values, frames: nil)
                let change = zip(out, base).map { abs($0 - $1) }.reduce(0, +) / Float(out.count)
                print(String(format: "Bild %d %@ geändert: Ausgabe ändert sich im Mittel um %g", slot, what, change))
            }
        }
    }
}
