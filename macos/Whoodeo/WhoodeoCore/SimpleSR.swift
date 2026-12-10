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
    /// `low` (B, H, W, 3·inFrames) in [0, 1], 5·inFrames for a net with `coding_map` (after the color the QP planes, then the type planes). `z` is the normalized latent in fp32 when the net has one
    /// and `latent` is set; `rgb` is (B·outFrames, 2H, 2W, 3) in fp32, unclipped, when `pixels` is set.
    /// The outputs of one window follow each other in the batch axis.
    func forward(_ low: MLXArray, condition: MLXArray, latent: Bool, pixels: Bool) -> (z: MLXArray?, rgb: MLXArray?)
    /// Planar 3·inFrames × H × W in (5·inFrames with `coding_map`, see `SimpleSR.planes`), planar outFrames × 3 × 2H × 2W out.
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
/// With `coding_map` every frame also brings how it was coded: its block QPs (QP/51, constant over each 16×16 block) and its
/// type (I/P/B). The extractor sees only the color; the four coding channels (QP and the type one-hot, constant over the picture)
/// are put next to that frame's features where the frames are mixed, at the stem, so it can weigh each frame by them. The stem is then
/// the 3×3 conv over the features of all frames plus a 1×1 conv (`coding`) over their coding channels: a concatenation whose coding
/// part has a 1×1 kernel (the QP is constant over 16×16 blocks, the type over the picture). One 3×3 conv over 5·68 channels runs at
/// less than half the speed of the one over 5·64 on the GPU (MLX/Metal), the split costs about 1 %.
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
        var coding_map: Bool? = nil
        /// Models of the previous generation fed the block QPs into the extractor; they cannot be loaded.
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
    /// App inference runs in two compiled parts per input size: one picture (+ condition) -> its features (`extract`),
    /// and the features of a window + condition -> the output (`fuse`). `forward` / `callAsFunction` stay eager
    /// (both parts in one go) so the compiled training step can nest them.
    private var compiledExtract: [FrameSize: ([MLXArray]) -> [MLXArray]] = [:]
    private var compiledFuse: [FrameSize: ([MLXArray]) -> [MLXArray]] = [:]
    /// What stays on the GPU of a frame between windows: its features and its picture (the center one is the base of the output).
    private struct Held {
        var features: MLXArray
        var picture: MLXArray
    }
    /// The frames of the last window by `FrameKey`, so the next window of a run only computes its new frame.
    /// Another condition, size, film position or net just misses, and each call keeps only its own window.
    private var held: [FrameKey: Held] = [:]

    var inFrames: Int { config.in_frames }
    var outFrames: Int { config.out_frames ?? 1 }
    var conditionSize: Int { config.condition_size ?? 0 }
    private var levels: [Level] { config.levels ?? [] }
    private var frameChannels: Int { config.frame_channels ?? 0 }
    var codingMap: Bool { config.coding_map ?? false }
    /// Planes per frame in the input: color, and with `coding_map` the QP plane (QP/51) and the type plane (I 0, P 0.5, B 1).
    static func planes(codingMap: Bool) -> Int { codingMap ? 5 : 3 }
    /// Channels per frame the coding adds at the mix: QP and the one-hot of I, P, B.
    static let codingChannels = 4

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
        if config.qp_map == true {
            throw CLIError("Dieses Modell gibt die QP-Karte in den Extraktor (alte Architektur) und lässt sich nicht mehr laden.")
        }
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
            TrainModel.addConv("frame.stem", out: fc, inCh: 3, into: &w)
            for index in 0..<(c.frame_blocks ?? 0) {
                TrainModel.addResidual("frame.blocks.\(index)", channels: fc, into: &w)
            }
        }
        TrainModel.addConv("stem", out: c.channels, inCh: (fc > 0 ? fc : 3) * c.in_frames, into: &w)
        if c.coding_map == true {
            TrainModel.addConv("coding", out: c.channels, inCh: codingChannels * c.in_frames, into: &w, kernel: 1)
        }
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
        compiledExtract = [:]
        compiledFuse = [:]
        held = [:]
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

    private var extractorBlocks: Int { frameChannels > 0 ? config.frame_blocks ?? 0 : 0 }

    private func filmPairs(_ condition: MLXArray?) -> ArraySlice<(MLXArray, MLXArray)> {
        guard conditionSize > 0 else { return [] }
        guard let condition, condition.dim(1) == conditionSize else {
            fatalError("SimpleSR: das Modell braucht den Codec-Vektor (\(conditionSize) Werte)")
        }
        return ArraySlice(film(condition))
    }

    /// A residual block, then its FiLM from `pairs`. `copies` repeats the per-sample pair for a batch of that many pictures per sample.
    private func block(_ name: String, _ x: MLXArray, _ pairs: inout ArraySlice<(MLXArray, MLXArray)>, copies: Int = 1) -> MLXArray {
        let y = residual(name, x)
        guard let (gamma, beta) = pairs.popFirst() else { return y }
        if copies == 1 { return y * (1 + gamma) + beta }
        return y * (1 + repeated(gamma, count: copies, axis: 0)) + repeated(beta, count: copies, axis: 0)
    }

    /// The part that looks at one picture at a time: `pictures` (N, H, W, 3), with `coding_map` (N, H, W, 5) (color, QP plane, type plane) in the
    /// net's dtype, edge-padded to a multiple of 2^levels; the color goes through stem and blocks of the extractor with the first FiLM pairs
    /// (without an extractor the padded color is its own feature). With `coding_map` the QP plane and the one-hot of the type follow the features.
    private func extract(_ pictures: MLXArray, _ pairs: inout ArraySlice<(MLXArray, MLXArray)>, copies: Int) -> MLXArray {
        let multiple = 1 << levels.count
        let height = pictures.dim(1), width = pictures.dim(2)
        let padH = (multiple - height % multiple) % multiple, padW = (multiple - width % multiple) % multiple
        var all = pictures
        if padH > 0 || padW > 0 {
            all = padded(all, widths: [0, .init((0, padH)), .init((0, padW)), 0], mode: .edge)
        }
        var x = all[0..., 0..., 0..., 0 ..< 3]
        if frameChannels > 0 {
            x = conv("frame.stem", x)
            for index in 0..<extractorBlocks {
                x = block("frame.blocks.\(index)", x, &pairs, copies: copies)
            }
        }
        guard codingMap else { return x }
        // Type plane 0, 0.5, 1 -> one-hot I, P, B.
        let type = 2 * all[0..., 0..., 0..., 4 ..< 5]
        let oneHot = (0..<3).map { 1 - minimum(abs(type - Float($0)), 1) }
        return concatenated([x, all[0..., 0..., 0..., 3 ..< 4]] + oneHot, axis: 3)
    }

    /// The rest: `features` (B, H', W', inFrames·C) of the frames next to each other in the channels (each frame's coding channels
    /// last), `center` (B, H, W, 3) fp32, the unpadded center frame -> (B·outFrames, 2H, 2W, 3) in fp32, unclipped. `pairs` are those
    /// left after the extractor.
    private func fuse(_ features: MLXArray, center: MLXArray, _ pairs: inout ArraySlice<(MLXArray, MLXArray)>) -> MLXArray {
        let height = center.dim(1), width = center.dim(2)
        var x: MLXArray
        if codingMap {
            let f = config.in_frames, b = features.dim(0), h = features.dim(1), w = features.dim(2)
            let per = features.dim(3) / f, own = per - Self.codingChannels
            let framed = features.reshaped([b, h, w, f, per])
            x = conv("stem", framed[0..., 0..., 0..., 0..., 0 ..< own].reshaped([b, h, w, f * own]))
                + conv("coding", framed[0..., 0..., 0..., 0..., own...].reshaped([b, h, w, f * Self.codingChannels]))
        } else {
            x = conv("stem", features)
        }
        var skips: [MLXArray] = []
        for (level, l) in levels.enumerated() {
            skips.append(x)
            x = silu(conv("levels.\(level).down", x, stride: 2))
            for index in 0..<l.blocks {
                x = block("levels.\(level).blocks.\(index)", x, &pairs)
            }
        }
        for level in levels.indices.reversed() {
            x = skips[level] + Self.shuffleUp(conv("levels.\(level).up", x))
        }
        for index in 0..<config.blocks {
            x = block("blocks.\(index)", x, &pairs)
        }
        if x.dim(1) != height || x.dim(2) != width {
            x = x[0..., 0 ..< height, 0 ..< width, 0...]
        }
        let n = outFrames
        let residual = Self.pixelShuffle(conv("tail", x), pictures: n).asType(.float32)
        var base = MLXAlignModel.resizeBilinear(center, Self.scale * height, Self.scale * width, alignCorners: false)
        if n > 1 {
            let b = base.dim(0), h = base.dim(1), w = base.dim(2)
            base = broadcast(expandedDimensions(base, axis: 1), to: [b, n, h, w, 3]).reshaped([b * n, h, w, 3])
        }
        return base + residual
    }

    /// `low` (B, H, W, 3·inFrames) in [0, 1], with `coding_map` 5·inFrames: the color of all frames, then their QP planes, then
    /// their type planes -> (B·outFrames, 2H, 2W, 3) in fp32, unclipped.
    func callAsFunction(_ input: MLXArray, condition: MLXArray? = nil) -> MLXArray {
        var pairs = filmPairs(condition)
        let f = config.in_frames, colors = 3 * f
        let all = input.asType(.float32)
        precondition(all.dim(3) == Self.planes(codingMap: codingMap) * f, "SimpleSR: braucht \(Self.planes(codingMap: codingMap) * f) Kanäle, nicht \(all.dim(3))")
        let low = all[0..., 0..., 0..., 0 ..< colors]
        let b = low.dim(0), h = low.dim(1), w = low.dim(2)
        var parts = [low.asType(dtype).reshaped([b, h, w, f, 3])]
        if codingMap {
            parts.append(all[0..., 0..., 0..., colors ..< colors + f].asType(dtype).reshaped([b, h, w, f, 1]))
            parts.append(all[0..., 0..., 0..., (colors + f)...].asType(dtype).reshaped([b, h, w, f, 1]))
        }
        let framed = concatenated(parts, axis: 4)
        let pictures = framed.transposed(0, 3, 1, 2, 4).reshaped([b * f, h, w, framed.dim(4)])
        let features = extract(pictures, &pairs, copies: f)
        let hp = features.dim(1), wp = features.dim(2), fc = features.dim(3)
        let stacked = features.reshaped([b, f, hp, wp, fc]).transposed(0, 2, 3, 1, 4).reshaped([b, hp, wp, f * fc])
        let c = 3 * (f / 2)
        return fuse(stacked, center: low[0..., 0..., 0..., c ..< c + 3], &pairs)
    }

    func forward(_ low: MLXArray, condition: MLXArray, latent: Bool, pixels: Bool) -> (z: MLXArray?, rgb: MLXArray?) {
        (nil, self(low, condition: condition))
    }

    /// Copies `count` floats of `stack` from `start` to the GPU.
    private static func upload(_ stack: [Float], _ start: Int, _ count: Int, _ shape: [Int]) -> MLXArray {
        stack.withUnsafeBufferPointer { MLXArray(UnsafeBufferPointer(rebasing: $0[start ..< start + count]), shape) }
    }

    /// With `frames` only the frames of the window the previous call did not have go through the extractor and to the GPU;
    /// the others come from `held`, so a run over a film does one frame per output. Without `frames` every frame is new.
    func predict(stack: [Float], width: Int, height: Int, condition: [Float], frames: FrameKeys?) -> [Float] {
        let f = config.in_frames
        let plane = width * height
        let size = FrameSize(width: width, height: height)
        let extractor: ([MLXArray]) -> [MLXArray]
        if let made = compiledExtract[size] {
            extractor = made
        } else {
            // (picture NCHW fp32 with its coding planes, condition) -> (features with the coding channels, color picture NHWC fp32)
            extractor = compile { (inputs: [MLXArray]) in
                let picture = inputs[0].transposed(0, 2, 3, 1)
                var pairs = self.filmPairs(inputs[1])
                let features = self.extract(picture.asType(self.dtype), &pairs, copies: 1)
                return [features, picture[0..., 0..., 0..., 0 ..< 3]]
            }
            compiledExtract[size] = extractor
        }
        let fuser: ([MLXArray]) -> [MLXArray]
        if let made = compiledFuse[size] {
            fuser = made
        } else {
            // (condition, center picture, features of every frame) -> picture in planar layout, laid out in memory on the GPU: reading it back is one memcpy
            fuser = compile { (inputs: [MLXArray]) in
                var pairs = self.filmPairs(inputs[0])
                pairs.removeFirst(self.extractorBlocks)
                let features = concatenated(Array(inputs[2...]), axis: 3)
                let out = self.fuse(features, center: inputs[1], &pairs)
                return [clip(out, min: Float(0), max: Float(1)).transposed(0, 3, 1, 2).contiguous()]
            }
            compiledFuse[size] = fuser
        }
        let cond = MLXArray(condition, [1, conditionSize])
        let keys = frames?.keys(width: width, height: height, condition: condition)
        var next: [FrameKey: Held] = [:]
        var window: [Held] = []
        for slot in 0..<f {
            let key = keys?[slot]
            if let key, let have = next[key] ?? held[key] {
                next[key] = have
                window.append(have)
                continue
            }
            var picture = Self.upload(stack, 3 * slot * plane, 3 * plane, [1, 3, height, width])
            if codingMap {
                let qp = Self.upload(stack, (3 * f + slot) * plane, plane, [1, 1, height, width])
                let type = Self.upload(stack, (4 * f + slot) * plane, plane, [1, 1, height, width])
                picture = concatenated([picture, qp, type], axis: 1)
            }
            let made = extractor([picture, cond])
            eval(made)
            let new = Held(features: made[0], picture: made[1])
            if let key { next[key] = new }
            window.append(new)
        }
        let out = fuser([cond, window[f / 2].picture] + window.map(\.features))[0]
        let values = out.asArray(Float.self)
        held = next
        return values
    }

    /// Bytes the held features and pictures take on the GPU.
    var heldBytes: Int { held.values.reduce(0) { $0 + $1.features.nbytes + $1.picture.nbytes } }
}
