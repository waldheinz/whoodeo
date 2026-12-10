import Foundation
import os

nonisolated struct FrameSize: Hashable {
    var width: Int
    var height: Int
}

/// How one picture was coded: the quantizer of every 16×16 macroblock (H.264 luma QP, or MPEG qscale converted to that scale, row by row)
/// and its coding type (0 I, 1 P, 2 B). A net with `coding_map` gets both per input frame where the frames are mixed (see `SimpleSR`).
nonisolated struct QPMap: Sendable {
    static let maxQP: Float = 51
    static let typeNames = ["I", "P", "B"]

    let mbWidth: Int
    let mbHeight: Int
    let values: [UInt8]
    /// 0 I, 1 P, 2 B.
    let type: Int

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
        let type = Int(source_frame_type(reader))
        guard (0...2).contains(type) else { throw CLIError("Bild ohne Frame-Typ (I/P/B)") }
        return QPMap(mbWidth: Int(mbWidth), mbHeight: Int(mbHeight), values: values, type: type)
    }

    /// The type plane of a window: I 0, P 0.5, B 1 on every pixel (`SimpleSR` turns it into a one-hot).
    func typePlane(width: Int, height: Int) -> [Float] {
        [Float](repeating: Float(type) / 2, count: width * height)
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
    /// The net takes the block QPs and the type of every input frame as two extra planes (see `QPMap`, `SimpleSR.planes`).
    var codingMap: Bool = false

    var takesCondition: Bool { conditionSize > 0 }
    /// The controls of the condition vector the net was trained with.
    var controls: [FilmControl] = []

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
/// per-frame features of frames it saw in the previous window (`FrameKey`).
nonisolated struct FrameKeys {
    var film: URL
    var slots: [Int]
    /// Per slot: 0 for the source frame as decoded, otherwise which computed frame stands there
    /// (a time plan's reconstruction), so it never shares features with the plain frame.
    var variants: [Int] = []

    /// One key per slot for a picture of this size and this condition vector. Slots that repeat an edge frame get equal keys.
    func keys(width: Int, height: Int, condition: [Float]) -> [FrameKey] {
        slots.indices.map { index in
            FrameKey(
                film: film, slot: slots[index], variant: variants.indices.contains(index) ? variants[index] : 0,
                width: width, height: height, condition: condition
            )
        }
    }
}

/// What the per-frame features of a net depend on besides its weights: the pixels (film and source frame,
/// or the computed frame of a time plan), the size, and the condition through FiLM.
nonisolated struct FrameKey: Hashable {
    var film: URL
    var slot: Int
    var variant: Int
    var width: Int
    var height: Int
    var condition: [Float]
}

nonisolated struct Prediction {
    /// One planar RGB picture per output of the net, in time order.
    var images: [[Float]]
    var image: [Float] { images[0] }
    var width: Int
    var height: Int
    var milliseconds: Double
}

/// A loaded net and the gate its users take turns on. Predictors of the same package share one, so the
/// reference with another codec than the main view does not load the weights twice.
nonisolated private final class LoadedNet {
    let net: UpscaleNet
    let gate = NSLock()

    private init(_ net: UpscaleNet) { self.net = net }

    private struct Weak { weak var net: LoadedNet? }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var held: [URL: Weak] = [:]

    static func open(_ url: URL) throws -> LoadedNet {
        let key = url.standardizedFileURL.resolvingSymlinksInPath()
        lock.lock()
        defer { lock.unlock() }
        if let net = held[key]?.net {
            Log.model.info("Gewichte von \(url.lastPathComponent, privacy: .public) geteilt")
            return net
        }
        held = held.filter { $0.value.net != nil }
        let loaded = LoadedNet(try loadUpscaleNet(url: url))
        held[key] = Weak(net: loaded)
        return loaded
    }
}

/// An `.mlxmodel` (latent_up or simple) on the GPU.
nonisolated final class Predictor {
    let info: PackageInfo
    private let shared: LoadedNet
    private var mlx: UpscaleNet { shared.net }
    /// Codec and physical control values fed to a `-cond` model, nil when the model has none. The size slot comes
    /// from the picture at `predict`.
    private var condition: (codec: SourceCodec, controls: [FilmControl: Float])?

    init(url: URL) throws {
        guard url.pathExtension == MLXAlignModel.fileExtension else {
            throw CLIError("\(url.lastPathComponent) ist kein .\(MLXAlignModel.fileExtension)")
        }
        shared = try LoadedNet.open(url)
        switch shared.net {
        case let simple as SimpleSR:
            let c = simple.config
            info = PackageInfo(
                arch: SimpleSR.arch, blocks: c.blocks, channels: c.channels,
                step: c.step, inFrames: c.in_frames, conditionSize: simple.conditionSize, outFrames: simple.outFrames,
                codingMap: simple.codingMap, controls: FilmControl.named(c.controls)
            )
        case let align as MLXAlignModel:
            let c = align.config
            info = PackageInfo(
                arch: "latent_up", blocks: c.blocks, channels: c.block_widths.first ?? 0,
                step: c.step, inFrames: c.in_frames, conditionSize: c.condition_size,
                controls: FilmControl.named(c.controls)
            )
        default:
            throw CLIError("unbekannte Modell-Architektur in \(url.lastPathComponent)")
        }
    }

    /// Whether a codec was set for a `-cond` model.
    var hasCondition: Bool { condition != nil }

    /// `controls` are the app's slider positions (`FilmControl.grid`). They are turned into the physical
    /// values the net was trained with (`FilmControl.physical(slider:)`).
    /// Controls the net was not trained with are ignored.
    func setCondition(_ codec: SourceCodec, controls: [FilmControl: Float]) {
        guard info.takesCondition else {
            condition = nil
            return
        }
        let physical = Dictionary(uniqueKeysWithValues: controls.map { ($0, $0.physical(slider: $1)) })
        condition = (codec, physical.filter { info.controls.contains($0.key) })
    }

    func predict(stack: [Float], width: Int, height: Int, frames: FrameKeys? = nil) throws -> Prediction {
        if let problem = info.shapeError(width: width, height: height) {
            throw CLIError(problem)
        }
        let count = info.inFrames * SimpleSR.planes(codingMap: info.codingMap) * height * width
        guard stack.count == count else {
            throw CLIError("Stapel hat \(stack.count) Werte, erwartet \(count)")
        }
        let started = CFAbsoluteTimeGetCurrent()
        // Padding, alignment, and the crop happen inside the MLX graph.
        // The low picture is the decoded frame, so its height is the film's.
        let values = condition.map { $0.codec.vector(controls: $0.controls, lowHeight: height) } ?? []
        let flat = shared.gate.withLock {
            mlx.predict(stack: stack, width: width, height: height, condition: values, frames: frames)
        }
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
