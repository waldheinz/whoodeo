import Foundation
import MLX

/// The 3-frame latent_up in MLX on the GPU: stem and low-resolution blocks per frame,
/// feature alignment (frozen SPyNet, warp of the neighbor features, fusion), the rest
/// of the encoder with FiLM, vae2 decoder.
///
/// A `.mlxmodel` folder holds `model.safetensors` and `config.json`, written by
/// `python -m whoodeo.mlxport.convert … --app`. The math follows
/// src/whoodeo/mlxport/model.py, which is checked against PyTorch.
/// Layouts are NHWC. Flexible sizes: SPyNet resizes to a multiple of 32
/// itself, the generator pads to a multiple of 4 and the result is cropped.
nonisolated final class MLXAlignModel {
    struct Config: Decodable {
        var step: Int?
        var activation: String
        var in_frames: Int
        var condition_size: Int
        /// The `FilmControl`s (by name) the net was trained with; missing: none.
        var controls: [String]?
        var encoder_blocks: [Int]
        var blocks: Int
        var block_widths: [Int]
        var latent: Int
        var vae_blocks: Int
        var decoder_blocks_run: [Int]
        var align: String?
        /// float16 or float32 for latent_up and the decoder; SPyNet and its flow stay fp32.
        var compute: String?
    }

    static let fileExtension = "mlxmodel"
    static let dilations = [1, 2, 4]
    static let factor = 4
    /// State-dict prefix of SPyNet inside latent_up's FeatureAlign.
    static let spynetPrefix = "align.spynet."

    let config: Config
    /// Precision of latent_up and the decoder. float16, what the app
    /// computes; WHOODEO_MLX_PRECISION=float32 overrides it for checks.
    let dtype: DType
    private(set) var p: [String: MLXArray]
    let relu: Bool
    /// When true, the SPyNet flow stays in the graph so its weights can learn.
    /// The default detaches the flow (inference and the usual frozen-SPyNet training).
    var trainSpynet = false
    let mean = MLXArray([Float(0.485), 0.456, 0.406])
    let std = MLXArray([Float(0.229), 0.224, 0.225])

    /// What the front features of one frame depend on besides the model: its pixels
    /// (film and source frame), the size, and the condition through FiLM.
    private struct FrameKey: Hashable {
        var film: URL
        var slot: Int
        var variant: Int
        var width: Int
        var height: Int
        var condition: [Float]
    }
    /// Front features (stem and the low-resolution blocks) of the last window's frames.
    /// The next window of a run shares two of them; a seek, another film, size, or
    /// condition just misses. The features of a frame do not depend on its neighbors,
    /// so a scene cut needs nothing.
    private var held: [FrameKey: MLXArray] = [:]

    init(url: URL) throws {
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        config = try JSONDecoder().decode(Config.self, from: data)
        let precision = ProcessInfo.processInfo.environment["WHOODEO_MLX_PRECISION"] ?? config.compute ?? "float16"
        dtype = precision == "float32" ? .float32 : .float16
        let stored = try loadArrays(url: url.appendingPathComponent("model.safetensors"))
        var cast: [String: MLXArray] = [:]
        for (key, value) in stored {
            cast[key] = key.hasPrefix(Self.spynetPrefix) || dtype == .float32 ? value : value.asType(dtype)
        }
        p = cast
        relu = config.activation == "relu"
        guard config.in_frames == 3, p[Self.spynetPrefix + "basic_module.0.basic_module.0.conv.weight"] != nil,
              p["align.inner.weight"] != nil else {
            throw CLIError("das MLX-Modell braucht 3 Bilder mit Feature-Ausrichtung (align.spynet, align.inner)")
        }
        eval(Array(p.values) + [mean, std])
    }

    /// In-memory model for training or export, already in `dtype` except SPyNet (fp32).
    init(config: Config, weights: [String: MLXArray], dtype: DType) {
        self.config = config
        self.dtype = dtype
        var cast: [String: MLXArray] = [:]
        for (key, value) in weights {
            cast[key] = key.hasPrefix(Self.spynetPrefix) || dtype == .float32 ? value : value.asType(dtype)
        }
        p = cast
        relu = config.activation == "relu"
        guard config.in_frames == 3, p[Self.spynetPrefix + "basic_module.0.basic_module.0.conv.weight"] != nil,
              p["align.inner.weight"] != nil else {
            fatalError("das MLX-Modell braucht 3 Bilder mit Feature-Ausrichtung (align.spynet, align.inner)")
        }
        eval(Array(p.values) + [mean, std])
    }

    func replaceWeights(_ weights: [String: MLXArray]) {
        p = weights
    }

    func converted(to dtype: DType) -> UpscaleNet {
        MLXAlignModel(config: config, weights: p, dtype: dtype)
    }

    // MARK: ops, as mlxport/ops.py

    func act(_ x: MLXArray) -> MLXArray {
        relu ? maximum(x, Float(0)) : x * sigmoid(x)
    }

    func weight(_ name: String) -> MLXArray {
        guard let value = p[name] else { fatalError("MLX-Modell: \(name) fehlt") }
        return value
    }

    func conv(_ name: String, _ x: MLXArray, stride: Int = 1, padding: Int = 1, dilation: Int = 1) -> MLXArray {
        var y = conv2d(
            x, weight(name + ".weight"),
            stride: IntOrPair(integerLiteral: stride),
            padding: IntOrPair(integerLiteral: padding),
            dilation: IntOrPair(integerLiteral: dilation)
        )
        if let bias = p[name + ".bias"] { y = y + bias }
        return y
    }

    static func avgPool2(_ x: MLXArray) -> MLXArray {
        let s = x.shape
        return x.reshaped([s[0], s[1] / 2, 2, s[2] / 2, 2, s[3]]).mean(axes: [2, 4])
    }

    static func upsampleNearest2(_ x: MLXArray) -> MLXArray {
        let s = x.shape
        let wide = broadcast(x.expandedDimensions(axes: [2, 4]), to: [s[0], s[1], 2, s[2], 2, s[3]])
        return wide.reshaped([s[0], 2 * s[1], 2 * s[2], s[3]])
    }

    /// Indices and weights of 1-D bilinear sampling, as torch upsample_bilinear2d.
    /// Cached and evaluated on first use so a compiled training step never traces their creation.
    nonisolated(unsafe) static var useCache = ProcessInfo.processInfo.environment["WHOODEO_NOCACHE"] == nil
    private struct SourceKey: Hashable { var sizeIn, sizeOut: Int; var alignCorners: Bool }
    private static var sourceCache: [SourceKey: (MLXArray, MLXArray, MLXArray)] = [:]

    static func sourceIndex(_ sizeIn: Int, _ sizeOut: Int, alignCorners: Bool) -> (MLXArray, MLXArray, MLXArray) {
        let key = SourceKey(sizeIn: sizeIn, sizeOut: sizeOut, alignCorners: alignCorners)
        if Self.useCache, let hit = sourceCache[key] { return hit }
        var i0 = [Int32](repeating: 0, count: sizeOut)
        var i1 = [Int32](repeating: 0, count: sizeOut)
        var frac = [Float](repeating: 0, count: sizeOut)
        let scale: Float = alignCorners
            ? (sizeOut > 1 ? Float(sizeIn - 1) / Float(sizeOut - 1) : 0)
            : Float(sizeIn) / Float(sizeOut)
        for d in 0..<sizeOut {
            let src: Float = alignCorners ? Float(d) * scale : max((Float(d) + 0.5) * scale - 0.5, 0)
            let low = min(Int(src.rounded(.down)), sizeIn - 1)
            i0[d] = Int32(low)
            i1[d] = Int32(min(low + 1, sizeIn - 1))
            frac[d] = src - Float(low)
        }
        let a = MLXArray(i0), b = MLXArray(i1), c = MLXArray(frac)
        eval([a, b, c])
        sourceCache[key] = (a, b, c)
        return (a, b, c)
    }

    static func resizeBilinear(_ x: MLXArray, _ height: Int, _ width: Int, alignCorners: Bool) -> MLXArray {
        let h = x.dim(1), w = x.dim(2)
        if h == height, w == width, !alignCorners { return x }
        let (y0, y1, fy) = sourceIndex(h, height, alignCorners: alignCorners)
        let (x0, x1, fx) = sourceIndex(w, width, alignCorners: alignCorners)
        let fyb = fy.reshaped([1, height, 1, 1])
        let fxb = fx.reshaped([1, 1, width, 1])
        var top = take(x, y0, axis: 1)
        var bottom = take(x, y1, axis: 1)
        top = take(top, x0, axis: 2) * (1 - fxb) + take(top, x1, axis: 2) * fxb
        bottom = take(bottom, x0, axis: 2) * (1 - fxb) + take(bottom, x1, axis: 2) * fxb
        return top * (1 - fyb) + bottom * fyb
    }

    /// common.pad_to: bottom and right to a multiple of `factor`, reflect when it fits.
    static func padReflect(_ x: MLXArray, _ factor: Int) -> MLXArray {
        let h = x.dim(1), w = x.dim(2)
        let padH = (factor - h % factor) % factor
        let padW = (factor - w % factor) % factor
        if padH == 0 && padW == 0 { return x }
        let reflect = h > padH && w > padW
        let (rows, cols) = padIndex(h: h, w: w, padH: padH, padW: padW, reflect: reflect)
        return take(take(x, rows, axis: 1), cols, axis: 2)
    }

    private struct PadKey: Hashable { var h, w, padH, padW: Int; var reflect: Bool }
    private static var padCache: [PadKey: (MLXArray, MLXArray)] = [:]

    private static func padIndex(h: Int, w: Int, padH: Int, padW: Int, reflect: Bool) -> (MLXArray, MLXArray) {
        let key = PadKey(h: h, w: w, padH: padH, padW: padW, reflect: reflect)
        if Self.useCache, let hit = padCache[key] { return hit }
        let rows = (0..<h).map { Int32($0) } + (0..<padH).map { Int32(reflect ? h - 2 - $0 : h - 1) }
        let cols = (0..<w).map { Int32($0) } + (0..<padW).map { Int32(reflect ? w - 2 - $0 : w - 1) }
        let r = MLXArray(rows), c = MLXArray(cols)
        eval([r, c])
        padCache[key] = (r, c)
        return (r, c)
    }

    /// grid_sample(bilinear, border, align_corners=True) with the flow in pixels (dx, dy).
    static func flowWarp(_ x: MLXArray, _ flow: MLXArray) -> MLXArray {
        let n = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3)
        let flows = split(flow, parts: 2, axis: -1)
        let xs = warpX(w)
        let ys = warpY(h)
        var gx = xs + flows[0].squeezed(axis: -1)
        var gy = ys + flows[1].squeezed(axis: -1)
        let denomW = Float(max(w - 1, 1)), denomH = Float(max(h - 1, 1))
        gx = 2 * gx / denomW - 1
        gy = 2 * gy / denomH - 1
        let ix = clip((gx + 1) / 2 * Float(w - 1), min: Float(0), max: Float(w - 1))
        let iy = clip((gy + 1) / 2 * Float(h - 1), min: Float(0), max: Float(h - 1))
        let x0f = floor(ix), y0f = floor(iy)
        // Coordinates stay fp32; the weights take the type of x, so fp16 features interpolate in fp16.
        let fx = (ix - x0f).expandedDimensions(axis: -1).asType(x.dtype)
        let fy = (iy - y0f).expandedDimensions(axis: -1).asType(x.dtype)
        let x0 = x0f.asType(.int32), y0 = y0f.asType(.int32)
        let x1 = minimum(x0 + 1, Int32(w - 1)), y1 = minimum(y0 + 1, Int32(h - 1))
        let flat = x.reshaped([n * h * w, c])
        let base = warpBase(n: n, h: h, w: w)
        func gather(_ yi: MLXArray, _ xi: MLXArray) -> MLXArray {
            // The corners are discrete; bilinear grads go through fx/fy, not the gather index.
            let index = stopGradient((base + yi * Int32(w) + xi).reshaped([-1]))
            return take(flat, index, axis: 0).reshaped([n, h, w, c])
        }
        return gather(y0, x0) * ((1 - fx) * (1 - fy))
            + gather(y0, x1) * (fx * (1 - fy))
            + gather(y1, x0) * ((1 - fx) * fy)
            + gather(y1, x1) * (fx * fy)
    }

    private static var warpXCache: [Int: MLXArray] = [:]
    private static var warpYCache: [Int: MLXArray] = [:]
    private struct BaseKey: Hashable { var n, h, w: Int }
    private static var warpBaseCache: [BaseKey: MLXArray] = [:]
    private static var zeroFlowCache: [BaseKey: MLXArray] = [:]
    private struct ScaleKey: Hashable { var width, wUp, height, hUp: Int }
    private static var scaleCache: [ScaleKey: MLXArray] = [:]

    private static func warpX(_ w: Int) -> MLXArray {
        if Self.useCache, let hit = warpXCache[w] { return hit }
        let a = MLXArray((0..<w).map { Float($0) }).reshaped([1, 1, w])
        eval(a)
        warpXCache[w] = a
        return a
    }

    private static func warpY(_ h: Int) -> MLXArray {
        if Self.useCache, let hit = warpYCache[h] { return hit }
        let a = MLXArray((0..<h).map { Float($0) }).reshaped([1, h, 1])
        eval(a)
        warpYCache[h] = a
        return a
    }

    private static func warpBase(n: Int, h: Int, w: Int) -> MLXArray {
        let key = BaseKey(n: n, h: h, w: w)
        if Self.useCache, let hit = warpBaseCache[key] { return hit }
        let a = MLXArray((0..<n).map { Int32($0 * h * w) }).reshaped([n, 1, 1])
        eval(a)
        warpBaseCache[key] = a
        return a
    }

    private static func zeroFlow(n: Int, h: Int, w: Int) -> MLXArray {
        let key = BaseKey(n: n, h: h, w: w)
        if Self.useCache, let hit = zeroFlowCache[key] { return hit }
        let a = MLXArray.zeros([n, h, w, 2])
        eval(a)
        zeroFlowCache[key] = a
        return a
    }

    private static func flowScale(width: Int, wUp: Int, height: Int, hUp: Int) -> MLXArray {
        let key = ScaleKey(width: width, wUp: wUp, height: height, hUp: hUp)
        if Self.useCache, let hit = scaleCache[key] { return hit }
        let a = MLXArray([Float(width) / Float(wUp), Float(height) / Float(hUp)])
        eval(a)
        scaleCache[key] = a
        return a
    }

    /// Builds and evaluates the size-dependent index arrays SPyNet and the warps will close over,
    /// so `compile` does not trace their creation (same idea as the discriminator blur kernel).
    static func prepare(low: MLXArray) {
        let b = low.dim(0), h = low.dim(1), w = low.dim(2)
        let padH = (factor - h % factor) % factor
        let padW = (factor - w % factor) % factor
        let hP = h + padH, wP = w + padW
        if padH > 0 || padW > 0 {
            _ = padIndex(h: h, w: w, padH: padH, padW: padW, reflect: h > padH && w > padW)
        }
        let hUp = (hP + 31) / 32 * 32, wUp = (wP + 31) / 32 * 32
        _ = sourceIndex(hP, hUp, alignCorners: false)
        _ = sourceIndex(wP, wUp, alignCorners: false)
        _ = sourceIndex(hUp, hP, alignCorners: false)
        _ = sourceIndex(wUp, wP, alignCorners: false)
        _ = flowScale(width: wP, wUp: wUp, height: hP, hUp: hUp)
        let n = 2 * b
        var fh = hUp / 32, fw = wUp / 32
        _ = zeroFlow(n: n, h: fh, w: fw)
        for _ in 0..<6 {
            _ = warpX(fw)
            _ = warpY(fh)
            _ = warpBase(n: n, h: fh, w: fw)
            if fh < hUp {
                _ = sourceIndex(fh, fh * 2, alignCorners: true)
                _ = sourceIndex(fw, fw * 2, alignCorners: true)
                fh *= 2
                fw *= 2
            }
        }
        _ = warpX(wP)
        _ = warpY(hP)
        _ = warpBase(n: n, h: hP, w: wP)
    }

    // MARK: SPyNet

    func spynetBlock(_ level: Int, _ input: MLXArray) -> MLXArray {
        var x = input
        for index in 0..<5 {
            x = conv(Self.spynetPrefix + "basic_module.\(level).basic_module.\(index).conv", x, padding: 3)
            if index < 4 { x = maximum(x, Float(0)) }
        }
        return x
    }

    func computeFlow(_ refIn: MLXArray, _ suppIn: MLXArray) -> MLXArray {
        var ref = [(refIn - mean) / std]
        var supp = [(suppIn - mean) / std]
        for _ in 0..<5 {
            ref.append(Self.avgPool2(ref.last!))
            supp.append(Self.avgPool2(supp.last!))
        }
        ref.reverse()
        supp.reverse()
        let n = refIn.dim(0)
        var flow = Self.zeroFlow(n: n, h: refIn.dim(1) / 32, w: refIn.dim(2) / 32)
        for level in 0..<6 {
            let up = level == 0
                ? flow
                : Self.resizeBilinear(flow, 2 * flow.dim(1), 2 * flow.dim(2), alignCorners: true) * Float(2)
            let input = concatenated([ref[level], Self.flowWarp(supp[level], up), up], axis: -1)
            flow = up + spynetBlock(level, input)
        }
        return flow
    }

    /// Flow (N, H, W, 2) from ref to supp, any size, as spynet.SPyNet.forward.
    func spynet(_ ref: MLXArray, _ supp: MLXArray) -> MLXArray {
        let height = ref.dim(1), width = ref.dim(2)
        let hUp = (height + 31) / 32 * 32, wUp = (width + 31) / 32 * 32
        let refUp = Self.resizeBilinear(ref, hUp, wUp, alignCorners: false)
        let suppUp = Self.resizeBilinear(supp, hUp, wUp, alignCorners: false)
        let flow = Self.resizeBilinear(computeFlow(refUp, suppUp), height, width, alignCorners: false)
        let scale = Self.flowScale(width: width, wUp: wUp, height: height, hUp: hUp)
        return flow * scale
    }

    /// FeatureAlign: previous and next features warped onto the middle ones along the
    /// SPyNet flow (middle -> neighbor), fused with the warp error, added to the middle.
    /// `images` are the padded low frames in fp32, `feats` their features.
    func fuse(_ images: [MLXArray], _ feats: [MLXArray]) -> MLXArray {
        let b = feats[1].dim(0)
        let supp = concatenated([images[0], images[2]], axis: 0)
        let ref = concatenated([images[1], images[1]], axis: 0)
        var flow = spynet(ref, supp)
        if !trainSpynet { flow = stopGradient(flow) }
        let error = abs(Self.flowWarp(supp, flow) - ref).mean(axis: -1, keepDims: true).asType(dtype)
        let warped = Self.flowWarp(concatenated([feats[0], feats[2]], axis: 0), flow).asType(dtype)
        let parts = [
            feats[1], warped[0 ..< b], warped[b ..< 2 * b], error[0 ..< b], error[b ..< 2 * b],
        ]
        let hidden = conv("align.inner", concatenated(parts, axis: -1))
        return feats[1] + conv("align.outer", act(hidden))
    }

    // MARK: latent_up

    func film(_ condition: MLXArray) -> [(MLXArray, MLXArray)] {
        let first = act(matmul(condition, weight("film.inner.weight").T) + weight("film.inner.bias"))
        let hidden = act(matmul(first, weight("film.middle.weight").T) + weight("film.middle.bias"))
        let out = matmul(hidden, weight("film.outer.weight").T) + weight("film.outer.bias")
        let b = condition.dim(0)
        var pairs: [(MLXArray, MLXArray)] = []
        var start = 0
        for width in config.block_widths {
            let gamma = out[0..., start ..< start + width].reshaped([b, 1, 1, width])
            let beta = out[0..., (start + width) ..< (start + 2 * width)].reshaped([b, 1, 1, width])
            pairs.append((gamma, beta))
            start += 2 * width
        }
        return pairs
    }

    func block(_ name: String, _ x: MLXArray, dilation: Int) -> MLXArray {
        let h = conv(name + ".conv1", act(x), padding: dilation, dilation: dilation)
        return x + conv(name + ".conv2", act(h))
    }

    func blocks(
        _ prefix: String, _ count: Int, _ input: MLXArray,
        _ pairs: inout ArraySlice<(MLXArray, MLXArray)>, dilations: [Int] = [1]
    ) -> MLXArray {
        var x = input
        for index in 0..<count {
            x = block("\(prefix).\(index)", x, dilation: dilations[index % dilations.count])
            if let (gamma, beta) = pairs.popFirst() {
                x = x * (1 + gamma) + beta
            }
        }
        return x
    }

    /// Normalized code z of `padded` (B, H, W, 9), sides multiples of 4.
    /// `images` is the same input in fp32, for SPyNet.
    /// `front` gets each frame's index in the window and the computation of its features,
    /// so it can hand back features it already has.
    func code(
        _ padded: MLXArray, _ images: MLXArray, _ condition: MLXArray,
        front frontFor: (Int, () -> MLXArray) -> MLXArray = { $1() }
    ) -> MLXArray {
        let frames = config.in_frames
        var pairs = ArraySlice(film(condition))
        let first = config.encoder_blocks[0]
        let front = Array(pairs.prefix(first))
        pairs = pairs.dropFirst(first)
        // Stem and the blocks at low resolution one frame at a time: as one batch of three
        // they held about 13 GB at 720p instead of 8, for the same result and time.
        let feats = split(padded, parts: frames, axis: -1).enumerated().map { index, frame in
            frontFor(index) {
                var own = ArraySlice(front)
                return blocks("encoder.downs.0.blocks", first, conv("encoder.stem", frame), &own)
            }
        }
        var x = fuse(split(images.asType(.float32), parts: frames, axis: -1), feats)
        x = conv("encoder.downs.0.down", x, stride: 2)
        for level in 1 ..< config.encoder_blocks.count {
            x = blocks("encoder.downs.\(level).blocks", config.encoder_blocks[level], x, &pairs)
            x = conv("encoder.downs.\(level).down", x, stride: 2)
        }
        x = blocks("encoder.mid", config.blocks, x, &pairs, dilations: Self.dilations)
        return conv("encoder.to_stats", act(x))
    }

    // MARK: vae2 decoder

    func decode(_ latent: MLXArray) -> MLXArray {
        var none = ArraySlice<(MLXArray, MLXArray)>()
        var x = conv("decoder.from_latent", latent)
        x = blocks("decoder.mid", config.vae_blocks, x, &none, dilations: Self.dilations)
        for (index, n) in config.decoder_blocks_run.enumerated() {
            x = Self.upsampleNearest2(x)
            x = conv("decoder.ups.\(index).mix", x)
            x = blocks("decoder.ups.\(index).blocks", n, x, &none)
        }
        return conv("decoder.to_rgb", act(x))
    }

    // MARK: whole path

    /// `low` (B, H, W, 9) in [0, 1] -> (B, 2H, 2W, 3) in [0, 1].
    func callAsFunction(
        _ low: MLXArray, condition: MLXArray,
        front: (Int, () -> MLXArray) -> MLXArray = { $1() }
    ) -> MLXArray {
        let height = low.dim(1), width = low.dim(2)
        let padded = Self.padReflect(low, Self.factor)
        let z = code(padded.asType(dtype), padded, condition.asType(dtype), front: front)
        let latent = z / weight("vae.latent_scale") + weight("vae.latent_shift")
        let image = clip(decode(latent), min: Float(0), max: Float(1))
        return image[0..., 0 ..< 2 * height, 0 ..< 2 * width].asType(.float32)
    }


    /// Planar 9 × H × W in, planar 3 × 2H × 2W out, as Predictor hands frames around.
    /// With `frames` the front features of frames from the previous window are reused.
    func predict(stack: [Float], width: Int, height: Int, condition: [Float], frames: FrameKeys? = nil) -> [Float] {
        let channels = 3 * config.in_frames
        let low = MLXArray(stack, [1, channels, height, width]).transposed(0, 2, 3, 1)
        let cond = MLXArray(condition, [1, config.condition_size])
        let keys = frames.map { frames in
            frames.slots.indices.map { index in
                FrameKey(
                    film: frames.film,
                    slot: frames.slots[index],
                    variant: frames.variants.indices.contains(index) ? frames.variants[index] : 0,
                    width: width,
                    height: height,
                    condition: condition
                )
            }
        }
        var next: [FrameKey: MLXArray] = [:]
        let out = self(low, condition: cond) { index, compute in
            guard let keys, keys.indices.contains(index) else { return compute() }
            let key = keys[index]
            let feats = next[key] ?? held[key] ?? compute()
            next[key] = feats
            return feats
        }.transposed(0, 3, 1, 2).contiguous()  // planar in memory, made on the GPU: reading it back is one memcpy
        let values = out.asArray(Float.self)
        held = next
        return values
    }
}

nonisolated extension MLXAlignModel: UpscaleNet {
    var inFrames: Int { config.in_frames }
    var outFrames: Int { 1 }
    var conditionSize: Int { config.condition_size }

    func forward(_ low: MLXArray, condition: MLXArray, latent: Bool, pixels: Bool) -> (z: MLXArray?, rgb: MLXArray?) {
        let height = low.dim(1), width = low.dim(2)
        let padded = Self.padReflect(low, Self.factor)
        let z = code(padded.asType(dtype), padded, condition.asType(dtype))
        var rgb: MLXArray?
        if pixels {
            let full = decode(z / weight("vae.latent_scale") + weight("vae.latent_shift"))
            rgb = full[0..., 0 ..< 2 * height, 0 ..< 2 * width].asType(.float32)
        }
        return (latent ? z.asType(.float32) : nil, rgb)
    }
}
