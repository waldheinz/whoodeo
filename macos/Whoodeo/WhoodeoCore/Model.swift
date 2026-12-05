import Foundation

nonisolated struct FrameSize: Hashable {
    var width: Int
    var height: Int
}

/// The quantizer of every 16×16 macroblock of one picture (H.264 luma QP, or MPEG qscale converted to that scale, row by row). A net with
/// `qp_map` gets it as one more plane per input frame: QP / 51, each block spread over its 16×16 pixels.
nonisolated struct QPMap: Sendable {
    static let maxQP: Float = 51

    let mbWidth: Int
    let mbHeight: Int
    let values: [UInt8]

    /// The map of the picture `source_frame` decoded last. Throws when it came without one.
    static func read(from reader: OpaquePointer) throws -> QPMap {
        let blocks = ((Int(source_width(reader)) + 15) / 16) * ((Int(source_height(reader)) + 15) / 16)
        var values = [UInt8](repeating: 0, count: blocks)
        var mbWidth: Int32 = 0
        var mbHeight: Int32 = 0
        let status = values.withUnsafeMutableBufferPointer { buffer -> Int32 in
            guard let base = buffer.baseAddress else { return -1 }
            return source_qp(reader, base, Int32(buffer.count), &mbWidth, &mbHeight)
        }
        guard status == 0 else { throw CLIError(String(cString: source_error(reader))) }
        return QPMap(mbWidth: Int(mbWidth), mbHeight: Int(mbHeight), values: values)
    }

    /// QP / 51 of the pixels of a window of the picture, row by row. Blocks are copied, not interpolated.
    func plane(x: Int, y: Int, width: Int, height: Int) -> [Float] {
        var out = [Float](repeating: 0, count: width * height)
        for row in 0..<height {
            let block = min((y + row) / 16, mbHeight - 1) * mbWidth
            for column in 0..<width {
                out[row * width + column] = Float(values[block + min((x + column) / 16, mbWidth - 1)]) / Self.maxQP
            }
        }
        return out
    }
}

/// What the app knows about a loaded `.mlxmodel`.
nonisolated struct PackageInfo {
    var arch: String
    var blocks: Int
    var channels: Int
    var step: Int?
    var inFrames: Int
    /// Length of the codec condition vector, 0 when the model has none.
    var conditionSize: Int
    /// Pictures per source frame: 2 for a net that splits a blend into both fields (double rate).
    var outFrames: Int = 1
    /// The net takes the block QPs of every input frame as an extra plane (see `QPMap`).
    var qpMap: Bool = false

    var takesCondition: Bool { conditionSize > 0 }

    var label: String {
        var parts = ["\(arch) \(blocks)×\(channels)"]
        if outFrames > 1 { parts.append("\(outFrames)× Bildrate") }
        if let step { parts.append("Schritt \(step)") }
        return parts.joined(separator: " ")
    }

    func shapeError(width: Int, height: Int) -> String? {
        if width >= 4 && width <= 8192 && height >= 4 && height <= 8192 { return nil }
        return "Das Modell erwartet Breite und Höhe 4–8192. Der Film ist \(width)×\(height)."
    }
}

/// Which film and source frames a window stack holds, so the MLX model can reuse the
/// per-frame features of frames it saw in the previous window.
nonisolated struct FrameKeys {
    var film: URL
    var slots: [Int]
    /// Per slot: 0 for the source frame as decoded, otherwise which computed frame stands there
    /// (a time plan's reconstruction), so it never shares features with the plain frame.
    var variants: [Int] = []
}

nonisolated struct Prediction {
    /// One planar RGB picture per output of the net, in time order.
    var images: [[Float]]
    var image: [Float] { images[0] }
    var width: Int
    var height: Int
    var milliseconds: Double
}

/// An `.mlxmodel` (latent_up or simple) on the GPU.
nonisolated final class Predictor {
    let info: PackageInfo
    private let mlx: UpscaleNet
    /// Condition vector fed to a `-cond` model, nil when the model has none.
    private(set) var condition: [Float]?

    init(url: URL) throws {
        guard url.pathExtension == MLXAlignModel.fileExtension else {
            throw CLIError("\(url.lastPathComponent) ist kein .\(MLXAlignModel.fileExtension)")
        }
        let loaded = try loadUpscaleNet(url: url)
        mlx = loaded
        switch loaded {
        case let simple as SimpleSR:
            let c = simple.config
            info = PackageInfo(
                arch: SimpleSR.arch, blocks: c.blocks, channels: c.channels,
                step: c.step, inFrames: c.in_frames, conditionSize: simple.conditionSize, outFrames: simple.outFrames,
                qpMap: simple.qpMap
            )
        case let align as MLXAlignModel:
            let c = align.config
            info = PackageInfo(
                arch: "latent_up", blocks: c.blocks, channels: c.block_widths.first ?? 0,
                step: c.step, inFrames: c.in_frames, conditionSize: c.condition_size
            )
        default:
            throw CLIError("unbekannte Modell-Architektur in \(url.lastPathComponent)")
        }
        if info.takesCondition {
            setCondition(.unknown)
        }
    }

    func setCondition(_ codec: SourceCodec) {
        guard info.takesCondition else {
            condition = nil
            return
        }
        condition = codec.vector(size: info.conditionSize)
    }

    func predict(stack: [Float], width: Int, height: Int, frames: FrameKeys? = nil) throws -> Prediction {
        if let problem = info.shapeError(width: width, height: height) {
            throw CLIError(problem)
        }
        let count = info.inFrames * (info.qpMap ? 4 : 3) * height * width
        guard stack.count == count else {
            throw CLIError("Stapel hat \(stack.count) Werte, erwartet \(count)")
        }
        let started = CFAbsoluteTimeGetCurrent()
        // Padding, alignment, and the crop happen inside the MLX graph.
        let values = condition ?? [Float](repeating: 0, count: info.conditionSize)
        let flat = mlx.predict(stack: stack, width: width, height: height, condition: values, frames: frames)
        let size = 3 * 4 * width * height
        let images = flat.count <= size
            ? [flat]
            : stride(from: 0, to: flat.count, by: size).map { Array(flat[$0 ..< min($0 + size, flat.count)]) }
        return Prediction(
            images: images, width: 2 * width, height: 2 * height,
            milliseconds: (CFAbsoluteTimeGetCurrent() - started) * 1000
        )
    }
}
