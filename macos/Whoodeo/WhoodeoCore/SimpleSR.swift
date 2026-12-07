import Foundation
import MLX

/// What training, validation and the app need from an upscaling network.
nonisolated protocol UpscaleNet: AnyObject {
    var p: [String: MLXArray] { get }
    var dtype: DType { get }
    var inFrames: Int { get }
    /// Output pictures per window: 1, or 2 for both fields of a 50i blend (earlier first).
    var outFrames: Int { get }
    /// Length of the codec condition vector, 0 when the net has none.
    var conditionSize: Int { get }
    func replaceWeights(_ weights: [String: MLXArray])
    /// The same net with its weights in `dtype`, e.g. fp16 as the app runs it.
    func converted(to dtype: DType) -> UpscaleNet
    /// `low` (B, H, W, 3·inFrames) in [0, 1], 4·inFrames for a net with `qp_map` (QP planes after the color). `z` is the normalized latent in fp32 when the net has one
    /// and `latent` is set; `rgb` is (B·outFrames, 2H, 2W, 3) in fp32, unclipped, when `pixels` is set.
    /// The outputs of one window follow each other in the batch axis.
    func forward(_ low: MLXArray, condition: MLXArray, latent: Bool, pixels: Bool) -> (z: MLXArray?, rgb: MLXArray?)
    /// Planar 3·inFrames × H × W in (4·inFrames with `qp_map`), planar outFrames × 3 × 2H × 2W out.
    func predict(stack: [Float], width: Int, height: Int, condition: [Float], frames: FrameKeys?) -> [Float]
}

/// Reads `config.json` of a `.mlxmodel` and opens the matching network.
nonisolated func loadUpscaleNet(url: URL) throws -> UpscaleNet {
    let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
    let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    try FilmCondition.require(object?["condition_size"] as? Int)
    if object?["arch"] as? String == SimpleSR.arch {
        return try SimpleSR(url: url)
    }
    return try MLXAlignModel(url: url)
}

/// Plain pixel super-resolution: no VAE, no flow. The low frames are stacked in the channels
/// (early fusion), or each first goes through a small shared extractor, `frame_channels` wide
/// with `frame_blocks` residual blocks, and its features are stacked instead (late fusion). A 3×3
/// stem goes to `channels`. Optional U-Net `levels`: each halves the size with a stride-2 3×3 conv
/// and SiLU and runs its residual blocks; on the way back a 1×1 conv and pixel shuffle add it to
/// the features one level up. Then `blocks` residual blocks (conv, SiLU, conv, skip) at full size,
/// a 3×3 conv to outFrames·3·2² channels, pixel shuffle to 2× per output picture, plus the
/// bilinearly upscaled center frame for each. With 2 outputs the net yields both fields of a blend.
/// A size that does not divide by 2^levels is edge-padded and the output cropped back.
/// With `qp_map` the extractor of each frame gets a fourth input plane: the frame's block QPs (QP/51).
/// With `condition_size` the condition vector (codec one-hot, blur controls, height) goes through a small MLP (`film.inner`, SiLU, `film.middle`, SiLU, `film.outer`) to a gamma and
/// beta per channel of every residual block (extractor, U-Net levels, full size) and each block's output becomes
/// x·(1 + gamma) + beta, as in latent_up. `film.outer` starts at zero, so FiLM is the identity at first.
/// Without levels and extractor this is exactly the original early-fusion net.
nonisolated final class SimpleSR: UpscaleNet {
    struct Config: Codable {
        var arch: String = SimpleSR.arch
        var step: Int?
        /// "silu". Missing (a model from before the SiLU switch) cannot be loaded: it was trained with ReLU.
        var activation: String? = SimpleSR.activation
        var in_frames: Int
        var channels: Int
        var blocks: Int
        var compute: String?
        /// Missing in packages from before the field split: one output.
        var out_frames: Int?
        /// U-Net levels below full size, outermost first; missing or empty: none.
        var levels: [Level]? = nil
        /// Shared per-frame extractor (late fusion); missing or 0: the frames go stacked into the stem.
        var frame_channels: Int? = nil
        var frame_blocks: Int? = nil
        /// The input holds one QP plane per frame after the 3·in_frames color planes (extractor input 4 wide); missing: none.
        var qp_map: Bool? = nil
        /// Length of the codec vector behind the FiLM of every residual block (`condition` is "codec"); missing or 0: no FiLM.
        var condition_size: Int? = nil
        var condition: String? = nil
        /// The `FilmControl`s (by name) the net was trained with, each in its slot of the condition vector; missing: none.
        var controls: [String]? = nil
    }

    struct Level: Codable, Equatable, Sendable {
        var channels: Int
        var blocks: Int

        /// `128x4`: 128 channels, 4 blocks.
        var text: String { "\(channels)x\(blocks)" }

        init(channels: Int, blocks: Int) {
            self.channels = channels
            self.blocks = blocks
        }

        init?(text: String) {
            let parts = text.lowercased().split(separator: "x")
            guard parts.count == 2, let c = Int(parts[0]), let b = Int(parts[1]), c >= 1, b >= 0 else { return nil }
            self.init(channels: c, blocks: b)
        }
    }

    static let arch = "simple"
    static let activation = "silu"
    static let scale = 2

    let config: Config
    let dtype: DType
    private(set) var p: [String: MLXArray]
    /// Compiled forward for app inference, one function per input size.
    /// `forward` / `callAsFunction` stay eager so the compiled training step can nest them.
    private var compiledPredict: [FrameSize: (MLXArray, MLXArray) -> MLXArray] = [:]

    var inFrames: Int { config.in_frames }
    var outFrames: Int { config.out_frames ?? 1 }
    var conditionSize: Int { config.condition_size ?? 0 }
    private var levels: [Level] { config.levels ?? [] }
    private var frameChannels: Int { config.frame_channels ?? 0 }
    var qpMap: Bool { config.qp_map ?? false }

    init(url: URL) throws {
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        config = try JSONDecoder().decode(Config.self, from: data)
        try Self.requireCurrent(config)
        let precision = ProcessInfo.processInfo.environment["WHOODEO_MLX_PRECISION"] ?? config.compute ?? "float16"
        let dtype: DType = precision == "float32" ? .float32 : .float16
        self.dtype = dtype
        let stored = try loadArrays(url: url.appendingPathComponent("model.safetensors"))
        p = stored.mapValues { $0.asType(dtype) }
        eval(Array(p.values))
    }

    /// Models of the ReLU generation have the same weight names but compute something else, so they are refused;
    /// so are nets whose condition lacks the picture size (`FilmCondition`).
    static func requireCurrent(_ config: Config) throws {
        guard config.activation == activation else {
            throw CLIError("Dieses Modell ist mit ReLU trainiert (alte Architektur) und lässt sich nicht mehr laden.")
        }
        try FilmCondition.require(config.condition_size)
    }

    init(config: Config, weights: [String: MLXArray], dtype: DType) {
        self.config = config
        self.dtype = dtype
        p = weights.mapValues { $0.asType(dtype) }
        eval(Array(p.values))
    }

    /// Fresh weights, PyTorch-style uniform init. The second conv of each block and the
    /// output conv start at zero, so the untrained net is exactly the upscaled center frame.
    static func initialWeights(_ c: Config) -> [String: MLXArray] {
        var w: [String: MLXArray] = [:]
        let fc = c.frame_channels ?? 0
        if fc > 0 {
            TrainModel.addConv("frame.stem", out: fc, inCh: c.qp_map == true ? 4 : 3, into: &w)
            for index in 0..<(c.frame_blocks ?? 0) {
                TrainModel.addResidual("frame.blocks.\(index)", channels: fc, into: &w)
            }
        }
        TrainModel.addConv("stem", out: c.channels, inCh: (fc > 0 ? fc : 3) * c.in_frames, into: &w)
        var width = c.channels
        for (level, l) in (c.levels ?? []).enumerated() {
            let name = "levels.\(level)"
            TrainModel.addConv(name + ".down", out: l.channels, inCh: width, into: &w)
            for index in 0..<l.blocks {
                TrainModel.addResidual(name + ".blocks.\(index)", channels: l.channels, into: &w)
            }
            TrainModel.addConv(name + ".up", out: 4 * width, inCh: l.channels, into: &w, kernel: 1)
            width = l.channels
        }
        for index in 0..<c.blocks {
            TrainModel.addResidual("blocks.\(index)", channels: c.channels, into: &w)
        }
        TrainModel.addConv("tail", out: (c.out_frames ?? 1) * 3 * scale * scale, inCh: c.channels, into: &w, zero: true)
        if let size = c.condition_size, size > 0 {
            TrainModel.addLinear("film.inner", out: TrainModel.filmHidden, inCh: size, into: &w, zero: false)
            TrainModel.addLinear("film.middle", out: TrainModel.filmHidden, inCh: TrainModel.filmHidden, into: &w, zero: false)
            TrainModel.addLinear("film.outer", out: 2 * filmWidths(c).reduce(0, +), inCh: TrainModel.filmHidden, into: &w, zero: true)
        }
        return w
    }

    /// Channels of every residual block in the order the forward pass runs them: extractor, levels, full size.
    static func filmWidths(_ c: Config) -> [Int] {
        var widths: [Int] = []
        if let fc = c.frame_channels, fc > 0 { widths += Array(repeating: fc, count: c.frame_blocks ?? 0) }
        for l in c.levels ?? [] { widths += Array(repeating: l.channels, count: l.blocks) }
        return widths + Array(repeating: c.channels, count: c.blocks)
    }

    func replaceWeights(_ weights: [String: MLXArray]) {
        p = weights
        compiledPredict = [:]
    }

    func converted(to dtype: DType) -> UpscaleNet {
        SimpleSR(config: config, weights: p, dtype: dtype)
    }

    /// 3×3 or 1×1 conv (size from the weight), same padding.
    private func conv(_ name: String, _ x: MLXArray, stride: Int = 1) -> MLXArray {
        guard let weight = p[name + ".weight"], let bias = p[name + ".bias"] else {
            fatalError("SimpleSR: \(name) fehlt")
        }
        return conv2d(x, weight, stride: .init(stride), padding: .init(weight.dim(1) / 2)) + bias
    }

    private func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

    private func residual(_ name: String, _ x: MLXArray) -> MLXArray {
        x + conv(name + ".conv2", silu(conv(name + ".conv1", x)))
    }

    /// (gamma, beta) per residual block, each (B, 1, 1, width), from the codec vector (B, condition_size).
    private func film(_ condition: MLXArray) -> [(MLXArray, MLXArray)] {
        guard let innerW = p["film.inner.weight"], let innerB = p["film.inner.bias"],
              let middleW = p["film.middle.weight"], let middleB = p["film.middle.bias"],
              let outerW = p["film.outer.weight"], let outerB = p["film.outer.bias"]
        else { fatalError("SimpleSR: film fehlt") }
        let first = silu(matmul(condition.asType(dtype), innerW.T) + innerB)
        let hidden = silu(matmul(first, middleW.T) + middleB)
        let out = matmul(hidden, outerW.T) + outerB
        let b = condition.dim(0)
        var pairs: [(MLXArray, MLXArray)] = []
        var start = 0
        for width in Self.filmWidths(config) {
            let gamma = out[0..., start ..< start + width].reshaped([b, 1, 1, width])
            let beta = out[0..., (start + width) ..< (start + 2 * width)].reshaped([b, 1, 1, width])
            pairs.append((gamma, beta))
            start += 2 * width
        }
        return pairs
    }

    /// (B, H, W, 4·C) -> (B, 2H, 2W, C).
    private static func shuffleUp(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3) / 4
        return x.reshaped([b, h, w, 2, 2, c]).transposed(0, 1, 3, 2, 4, 5).reshaped([b, 2 * h, 2 * w, c])
    }

    /// (B, H, W, n·3·s²) -> (B·n, s·H, s·W, 3), the n pictures of a window next to each other.
    private static func pixelShuffle(_ x: MLXArray, pictures n: Int) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), s = scale
        return x.reshaped([b, h, w, n, s, s, 3]).transposed(0, 3, 1, 4, 2, 5, 6).reshaped([b * n, h * s, w * s, 3])
    }

    /// `low` (B, H, W, 3·inFrames) in [0, 1], with `qp_map` 4·inFrames: the color of all frames, then
    /// their QP planes -> (B·outFrames, 2H, 2W, 3) in fp32, unclipped.
    func callAsFunction(_ input: MLXArray, condition: MLXArray? = nil) -> MLXArray {
        var pairs: ArraySlice<(MLXArray, MLXArray)> = []
        if conditionSize > 0 {
            guard let condition, condition.dim(1) == conditionSize else {
                fatalError("SimpleSR: das Modell braucht den Codec-Vektor (\(conditionSize) Werte)")
            }
            pairs = ArraySlice(film(condition))
        }
        /// A residual block, then its FiLM. `copies` repeats the per-sample pair for a batch of that many pictures per sample.
        func block(_ name: String, _ x: MLXArray, copies: Int = 1) -> MLXArray {
            let y = self.residual(name, x)
            guard let (gamma, beta) = pairs.popFirst() else { return y }
            if copies == 1 { return y * (1 + gamma) + beta }
            return y * (1 + repeated(gamma, count: copies, axis: 0)) + repeated(beta, count: copies, axis: 0)
        }
        var low = input.asType(.float32)
        var qp: MLXArray?
        if qpMap {
            let colors = 3 * config.in_frames
            precondition(low.dim(3) == colors + config.in_frames, "SimpleSR: qp_map braucht \(colors + config.in_frames) Kanäle, nicht \(low.dim(3))")
            qp = low[0..., 0..., 0..., colors...]
            low = low[0..., 0..., 0..., 0 ..< colors]
        }
        let height = low.dim(1), width = low.dim(2)
        let multiple = 1 << levels.count
        let padH = (multiple - height % multiple) % multiple, padW = (multiple - width % multiple) % multiple
        var x = low.asType(dtype)
        var qpPlanes = qp?.asType(dtype)
        if padH > 0 || padW > 0 {
            let widths: [IntOrPair] = [0, .init((0, padH)), .init((0, padW)), 0]
            x = padded(x, widths: widths, mode: .edge)
            if let planes = qpPlanes { qpPlanes = padded(planes, widths: widths, mode: .edge) }
        }
        if frameChannels > 0 {
            let b = x.dim(0), h = x.dim(1), w = x.dim(2), f = config.in_frames
            var colored = x.reshaped([b, h, w, f, 3])
            if let planes = qpPlanes {
                colored = concatenated([colored, planes.reshaped([b, h, w, f, 1])], axis: 4)
            }
            let inputChannels = colored.dim(4)
            var frames = colored.transposed(0, 3, 1, 2, 4).reshaped([b * f, h, w, inputChannels])
            frames = conv("frame.stem", frames)
            for index in 0..<(config.frame_blocks ?? 0) {
                frames = block("frame.blocks.\(index)", frames, copies: f)
            }
            x = frames.reshaped([b, f, h, w, frameChannels]).transposed(0, 2, 3, 1, 4).reshaped([b, h, w, f * frameChannels])
        }
        x = conv("stem", x)
        var skips: [MLXArray] = []
        for (level, l) in levels.enumerated() {
            skips.append(x)
            x = silu(conv("levels.\(level).down", x, stride: 2))
            for index in 0..<l.blocks {
                x = block("levels.\(level).blocks.\(index)", x)
            }
        }
        for level in levels.indices.reversed() {
            x = skips[level] + Self.shuffleUp(conv("levels.\(level).up", x))
        }
        for index in 0..<config.blocks {
            x = block("blocks.\(index)", x)
        }
        if padH > 0 || padW > 0 {
            x = x[0..., 0 ..< height, 0 ..< width, 0...]
        }
        let n = outFrames
        let residual = Self.pixelShuffle(conv("tail", x), pictures: n).asType(.float32)
        let c = 3 * (config.in_frames / 2)
        let center = low[0..., 0..., 0..., c ..< c + 3]
        var base = MLXAlignModel.resizeBilinear(center, Self.scale * low.dim(1), Self.scale * low.dim(2), alignCorners: false)
        if n > 1 {
            let b = base.dim(0), h = base.dim(1), w = base.dim(2)
            base = broadcast(expandedDimensions(base, axis: 1), to: [b, n, h, w, 3]).reshaped([b * n, h, w, 3])
        }
        return base + residual
    }

    func forward(_ low: MLXArray, condition: MLXArray, latent: Bool, pixels: Bool) -> (z: MLXArray?, rgb: MLXArray?) {
        (nil, self(low, condition: condition))
    }

    func predict(stack: [Float], width: Int, height: Int, condition: [Float], frames: FrameKeys?) -> [Float] {
        let planes = (qpMap ? 4 : 3) * config.in_frames
        let low = MLXArray(stack, [1, planes, height, width]).transposed(0, 2, 3, 1)
        let key = FrameSize(width: width, height: height)
        let run: (MLXArray, MLXArray) -> MLXArray
        if let held = compiledPredict[key] {
            run = held
        } else {
            let compiled = compile { (low: MLXArray, condition: MLXArray) in
                // Planar layout, laid out in memory on the GPU: reading it back is one memcpy.
                clip(self(low, condition: condition), min: Float(0), max: Float(1)).transposed(0, 3, 1, 2).contiguous()
            }
            compiledPredict[key] = compiled
            run = compiled
        }
        return run(low, MLXArray(condition, [1, conditionSize])).asArray(Float.self)
    }
}
