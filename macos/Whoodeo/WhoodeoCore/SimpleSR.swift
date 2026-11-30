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
    /// `low` (B, H, W, 3·inFrames) in [0, 1]. `z` is the normalized latent in fp32 when the net has one
    /// and `latent` is set; `rgb` is (B·outFrames, 2H, 2W, 3) in fp32, unclipped, when `pixels` is set.
    /// The outputs of one window follow each other in the batch axis.
    func forward(_ low: MLXArray, condition: MLXArray, latent: Bool, pixels: Bool) -> (z: MLXArray?, rgb: MLXArray?)
    /// Planar 3·inFrames × H × W in, planar outFrames × 3 × 2H × 2W out.
    func predict(stack: [Float], width: Int, height: Int, condition: [Float], frames: FrameKeys?) -> [Float]
}

/// Reads `config.json` of a `.mlxmodel` and opens the matching network.
nonisolated func loadUpscaleNet(url: URL) throws -> UpscaleNet {
    let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
    let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    if object?["arch"] as? String == SimpleSR.arch {
        return try SimpleSR(url: url)
    }
    return try MLXAlignModel(url: url)
}

/// Plain early-fusion super-resolution: no VAE, no flow. The low frames are stacked in the
/// channels, a 3×3 stem goes to `channels`, `blocks` residual blocks (conv, ReLU, conv, skip),
/// a 3×3 conv to outFrames·3·2² channels, pixel shuffle to 2× per output picture, plus the
/// bilinearly upscaled center frame for each. With 2 outputs the net yields both fields of a blend.
/// The net learns everything about motion from the stacked frames itself.
nonisolated final class SimpleSR: UpscaleNet {
    struct Config: Codable {
        var arch: String = SimpleSR.arch
        var step: Int?
        var in_frames: Int
        var channels: Int
        var blocks: Int
        var compute: String?
        /// Missing in packages from before the field split: one output.
        var out_frames: Int?
    }

    static let arch = "simple"
    static let scale = 2

    let config: Config
    let dtype: DType
    private(set) var p: [String: MLXArray]

    var inFrames: Int { config.in_frames }
    var outFrames: Int { config.out_frames ?? 1 }
    var conditionSize: Int { 0 }

    init(url: URL) throws {
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        config = try JSONDecoder().decode(Config.self, from: data)
        let precision = ProcessInfo.processInfo.environment["WHOODEO_MLX_PRECISION"] ?? config.compute ?? "float16"
        let dtype: DType = precision == "float32" ? .float32 : .float16
        self.dtype = dtype
        let stored = try loadArrays(url: url.appendingPathComponent("model.safetensors"))
        p = stored.mapValues { $0.asType(dtype) }
        eval(Array(p.values))
        Memory.cacheLimit = 12 << 30
    }

    init(config: Config, weights: [String: MLXArray], dtype: DType) {
        self.config = config
        self.dtype = dtype
        p = weights.mapValues { $0.asType(dtype) }
        eval(Array(p.values))
    }

    /// Fresh weights, PyTorch-style uniform init. The second conv of each block and the
    /// output conv start at zero, so the untrained net is exactly the upscaled center frame.
    static func initialWeights(inFrames: Int, outFrames: Int, channels: Int, blocks: Int) -> [String: MLXArray] {
        var w: [String: MLXArray] = [:]
        TrainModel.addConv("stem", out: channels, inCh: 3 * inFrames, into: &w)
        for index in 0..<blocks {
            TrainModel.addResidual("blocks.\(index)", channels: channels, into: &w)
        }
        TrainModel.addConv("tail", out: outFrames * 3 * scale * scale, inCh: channels, into: &w, zero: true)
        return w
    }

    func replaceWeights(_ weights: [String: MLXArray]) {
        p = weights
    }

    private func conv(_ name: String, _ x: MLXArray) -> MLXArray {
        guard let weight = p[name + ".weight"], let bias = p[name + ".bias"] else {
            fatalError("SimpleSR: \(name) fehlt")
        }
        return conv2d(x, weight, padding: 1) + bias
    }

    /// (B, H, W, n·3·s²) -> (B·n, s·H, s·W, 3), the n pictures of a window next to each other.
    private static func pixelShuffle(_ x: MLXArray, pictures n: Int) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), s = scale
        return x.reshaped([b, h, w, n, s, s, 3]).transposed(0, 3, 1, 4, 2, 5, 6).reshaped([b * n, h * s, w * s, 3])
    }

    /// `low` (B, H, W, 3·inFrames) in [0, 1] -> (B·outFrames, 2H, 2W, 3) in fp32, unclipped.
    func callAsFunction(_ low: MLXArray) -> MLXArray {
        let low = low.asType(.float32)
        var x = conv("stem", low.asType(dtype))
        for index in 0..<config.blocks {
            let name = "blocks.\(index)"
            x = x + conv(name + ".conv2", maximum(conv(name + ".conv1", x), Float(0)))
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
        (nil, self(low))
    }

    func predict(stack: [Float], width: Int, height: Int, condition: [Float], frames: FrameKeys?) -> [Float] {
        let low = MLXArray(stack, [1, 3 * config.in_frames, height, width]).transposed(0, 2, 3, 1)
        let out = clip(self(low), min: Float(0), max: Float(1)).transposed(0, 3, 1, 2)
        return out.asArray(Float.self)
    }
}
