import Foundation
import MLX

/// Patch discriminator for the GAN fine-tune (`w_gan`). Training only: it is saved next to the checkpoint
/// (`step-NNNNNN.disc.safetensors`) and never becomes part of the exported model.
/// High-pass input (see `highPass`), then
/// 3×3 conv, three 4×4 stride-2 convs, two 3×3 convs to one logit per output patch of about 60 px,
/// LeakyReLU 0.2. The inner convs carry spectral norm (one power iteration per D step) and no bias, first and
/// last stay plain, as in the Real-ESRGAN discriminator. AdamW β 0.5/0.99. Loss: the non-saturating logistic
/// GAN on the logits.
nonisolated final class PatchDiscriminator: Updatable {
    struct Layer {
        var name: String
        var out: Int
        var inCh: Int
        var kernel: Int
        var stride: Int
        var spectral: Bool
    }

    static let layers: [Layer] = [
        Layer(name: "d0", out: 64, inCh: 3, kernel: 3, stride: 1, spectral: false),
        Layer(name: "d1", out: 128, inCh: 64, kernel: 4, stride: 2, spectral: true),
        Layer(name: "d2", out: 256, inCh: 128, kernel: 4, stride: 2, spectral: true),
        Layer(name: "d3", out: 256, inCh: 256, kernel: 4, stride: 2, spectral: true),
        Layer(name: "d4", out: 256, inCh: 256, kernel: 3, stride: 1, spectral: true),
        Layer(name: "d5", out: 1, inCh: 256, kernel: 3, stride: 1, spectral: false),
    ]

    /// D sees only the high frequencies: picture minus 5×5 Gaussian blur (σ 1, valid, so 2 px less per side),
    /// times `highPassGain`. The masters are soft (neighbor pixels differ by about 0.02 RMS) and the model
    /// output differs from them by about as much, mostly in fine texture. On the full picture that difference
    /// drowns in the content and D stayed at chance (d_loss 1.386, d_real = d_fake); color and structure are
    /// the anchor losses' job anyway. The gain brings texture amplitudes of 0.01–0.05 to the order of 0.1–0.5.
    static let highPassGain: Float = 10

    static func highPass(_ x: MLXArray) -> MLXArray {
        let c = gaussian.dim(1) / 2
        let low = conv2d(x, gaussian, groups: 3)
        return (x[0..., c ..< (x.dim(1) - c), c ..< (x.dim(2) - c), 0...] - low) * highPassGain
    }

    /// 5×5 Gaussian, σ = 1, one per color channel (depthwise).
    static let gaussian: MLXArray = {
        let t: [Float] = (-2...2).map { exp(-Float($0 * $0) / 2) }
        var k: [Float] = []
        for a in t { for b in t { k.append(a * b) } }
        let sum = k.reduce(0, +)
        let one = MLXArray(k.map { $0 / sum }, [1, 5, 5, 1])
        return concatenated([one, one, one], axis: 0)
    }()

    private(set) var p: [String: MLXArray] = [:]
    /// Power-iteration vector of each spectrally normalized conv, keyed by layer name.
    private(set) var u: [String: MLXArray] = [:]
    let keys: [String]
    let optimizer: TrainAdamW

    /// Fresh weights, PyTorch-style uniform init, biases (first and last conv only) zero.
    init(learningRate: Float) {
        // β1 0.5 as usual for GAN discriminators: with 0.9 the momentum carried D through the moment
        // the model first fooled it, and D ended up insensitive (constant logits) for hundreds of steps.
        optimizer = TrainAdamW(learningRate: learningRate, beta1: 0.5, beta2: 0.99)
        for layer in Self.layers {
            let bound = 1 / sqrt(Float(layer.kernel * layer.kernel * layer.inCh))
            p[layer.name + ".weight"] = uniform(low: -bound, high: bound, [layer.out, layer.kernel, layer.kernel, layer.inCh])
            // Spectrally normalized convs carry no bias, as in Real-ESRGAN.
            if !layer.spectral { p[layer.name + ".bias"] = MLXArray.zeros([layer.out]) }
            if layer.spectral { u[layer.name] = Self.unit(normal([layer.out])) }
        }
        keys = p.keys.sorted()
        // The kernel is created on first use; evaluated here so a compiled step never traces its creation.
        eval(Array(p.values) + Array(u.values) + [Self.gaussian])
    }

    /// Weights, power-iteration vectors, and optimizer state for `compile(inputs:outputs:)`.
    func innerState() -> [MLXArray] {
        keys.map { p[$0]! } + u.keys.sorted().map { u[$0]! } + optimizer.innerState()
    }

    var parameterCount: Int { p.values.reduce(0) { $0 + $1.size } }

    /// D file next to a checkpoint package: `step-NNNNNN.mlxmodel` → `step-NNNNNN.disc.safetensors`.
    static func url(forPackage package: URL) -> URL {
        let name = package.deletingPathExtension().lastPathComponent + ".disc.safetensors"
        return package.deletingLastPathComponent().appendingPathComponent(name, isDirectory: false)
    }

    /// `x` (N, H, W, 3) in [0, 1] → logits (N, about H/8, about W/8, 1). `weights` stand in for `p` inside a gradient.
    /// Also returns the updated power-iteration vectors.
    func callAsFunction(_ x: MLXArray, weights: [String: MLXArray]? = nil) -> (logits: MLXArray, u: [String: MLXArray]) {
        let w = weights ?? p
        var h = Self.highPass(x.asType(.float32))
        var next: [String: MLXArray] = [:]
        for (index, layer) in Self.layers.enumerated() {
            var kernel = w[layer.name + ".weight"]!
            if let vector = u[layer.name] {
                let (normalized, updated) = Self.spectralNorm(kernel, vector)
                kernel = normalized
                next[layer.name] = updated
            }
            h = conv2d(h, kernel, stride: IntOrPair(integerLiteral: layer.stride), padding: 1)
            if let bias = w[layer.name + ".bias"] { h = h + bias }
            if index < Self.layers.count - 1 { h = maximum(h, h * Float(0.2)) }
        }
        return (h, next)
    }

    /// Weight over its largest singular value, estimated with one power iteration from `u`.
    private static func spectralNorm(_ weight: MLXArray, _ u: MLXArray) -> (MLXArray, MLXArray) {
        let matrix = weight.reshaped([weight.dim(0), -1])
        let fixed = stopGradient(matrix)
        let v = unit(matmul(u, fixed))
        let next = unit(matmul(fixed, v))
        let sigma = (next * matmul(matrix, v)).sum()
        return (weight / sigma, next)
    }

    private static func unit(_ x: MLXArray) -> MLXArray {
        x / (sqrt((x * x).sum()) + Float(1e-12))
    }

    /// Generator term: softplus(-D(fake)), the non-saturating loss.
    func generatorLoss(_ fake: MLXArray) -> MLXArray {
        mean(softplus(-self(fake).logits))
    }

    /// One D gradient step's loss on real and (detached) fake pictures in one pass:
    /// softplus(-D(real)) + softplus(D(fake)). Also the mean probabilities D gives real and fake.
    func loss(real: MLXArray, fake: MLXArray, weights: [String: MLXArray]) -> (loss: MLXArray, real: MLXArray, fake: MLXArray, u: [String: MLXArray]) {
        let n = real.dim(0)
        let (logits, next) = self(concatenated([real.asType(.float32), stopGradient(fake)], axis: 0), weights: weights)
        let onReal = logits[0 ..< n]
        let onFake = logits[n...]
        let loss = mean(softplus(-onReal)) + mean(softplus(onFake))
        return (loss, stopGradient(mean(sigmoid(onReal))), stopGradient(mean(sigmoid(onFake))), next)
    }

    /// Graph only; the caller evaluates (inside or after a compiled step).
    func update(grads: [MLXArray], u next: [String: MLXArray]) {
        var params = keys.map { p[$0]! }
        optimizer.update(keys: keys, params: &params, grads: grads)
        for (key, value) in zip(keys, params) { p[key] = value }
        if !next.isEmpty { u = next }
    }

    /// Bumped when the D input or layout changes; older D files are ignored (D starts fresh).
    /// 3: high-pass input, no inner biases. Files without it come from the full-picture D, which never learned.
    static let format: Int32 = 3

    func save(to url: URL) throws {
        var arrays: [String: MLXArray] = ["format": MLXArray(Self.format)]
        for (key, value) in p { arrays["w." + key] = value }
        for (key, value) in u { arrays["u." + key] = value }
        for (key, value) in optimizer.arrays() { arrays["adam." + key] = value }
        eval(Array(arrays.values))
        try MLX.save(arrays: arrays, url: url)
    }

    /// False when the file is from an older D format; then nothing is loaded.
    func load(from url: URL) throws -> Bool {
        let arrays = try loadArrays(url: url)
        guard let format = arrays["format"], format.item(Int32.self) == Self.format else { return false }
        var adam: [String: MLXArray] = [:]
        for (key, value) in arrays {
            if key.hasPrefix("w."), p[String(key.dropFirst(2))] != nil { p[String(key.dropFirst(2))] = value.asType(.float32) }
            if key.hasPrefix("u."), u[String(key.dropFirst(2))] != nil { u[String(key.dropFirst(2))] = value.asType(.float32) }
            if key.hasPrefix("adam.") { adam[String(key.dropFirst(5))] = value }
        }
        optimizer.load(arrays: adam)
        eval(Array(p.values) + Array(u.values))
        return true
    }
}

private func softplus(_ x: MLXArray) -> MLXArray {
    logAddExp(x, Float(0))
}
