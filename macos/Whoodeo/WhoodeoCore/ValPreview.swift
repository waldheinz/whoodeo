import CoreGraphics
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers


/// Wall-clock breakdown of one validation, in seconds. The decode counters are summed by every cursor
/// (training workers too) and read by `loader-bench`.
enum ValClock {
    nonisolated(unsafe) static var decodeSource = 0.0
    nonisolated(unsafe) static var degrade = 0.0
    nonisolated(unsafe) static var preprocess = 0.0
    nonisolated(unsafe) static var forward = 0.0
    nonisolated(unsafe) static var loss = 0.0
    nonisolated(unsafe) static var oklab = 0.0
    nonisolated(unsafe) static var vgg = 0.0
    nonisolated(unsafe) static var images = 0.0

    static func reset() {
        decodeSource = 0
        degrade = 0
        preprocess = 0
        resetCompute()
    }

    static func resetCompute() {
        forward = 0
        loss = 0
        oklab = 0
        vgg = 0
        images = 0
    }

    static func log(samples: Int, wall: Double) {
        func t(_ value: Double) -> String { String(format: "%.2f", value) }
        let line = "val zeit \(t(wall))s  \(samples) Samples"
            + "  forward \(t(forward))s  loss \(t(loss))s (oklab/ms-ssim \(t(oklab)) vgg \(t(vgg)))  bilder \(t(images))s"
        fputs(line + "\n", stderr)
    }
}


/// On-disk val pictures under `Models/<run>/val/`, written during validation and by `whoodeo-train val-preview`.
///
/// Input and targets live once as `val/sample-NN-{low,orig}.png`; each step's predictions and `meta.json`
/// go in `val/step-XXXXXX/`. The samples are the same at every step: `--val-count` whole frames, no crop.
///
/// With two outputs the second one is stored next to the first as `…-pred-b.png` / `…-orig-b.png` with its
/// own target.
enum ValPreview {
    struct Meta: Codable, Equatable, Sendable {
        var step: Int
        var run: String
        var samples: [Sample]
    }

    struct Sample: Codable, Equatable, Identifiable, Sendable {
        var index: Int
        var name: String
        /// Master frame of (the first) `orig`.
        var frame: Int
        /// Center low frame of `low`, when it differs from `frame` (frame ratio not 1/1).
        var lowFrame: Int?
        /// Height of the whole low picture (the FiLM size input).
        var lowHeight: Int?
        /// Degradation of the input: recipe and drawn values (older runs: the preset name).
        var preset: String
        /// Scores of the first output.
        var psnr: Double?
        var ssim: Double?
        /// Number of separate outputs (2 for 50p), nil for one picture.
        var outputs: Int?
        var psnrB: Double?
        var ssimB: Double?
        /// Mean of output minus original over all pixels and channels, in steps of 1/255 (brightness offset).
        var bias: Double?

        var id: Int { index }
        var outputCount: Int { outputs ?? 1 }

        func psnr(output: Int) -> Double? { output == 0 ? psnr : psnrB }
        func ssim(output: Int) -> Double? { output == 0 ? ssim : ssimB }

        func caption(output: Int = 0) -> String {
            var parts = [name]
            if !preset.isEmpty { parts.append(preset) }
            if let lowHeight { parts.append("Low \(lowHeight)p") }
            let shown = frame + output
            if let lowFrame, lowFrame != frame {
                parts.append("Bild \(shown + 1) (low \(lowFrame + 1))")
            } else {
                parts.append("Bild \(shown + 1)")
            }
            if let psnr = psnr(output: output) { parts.append(String(format: "PSNR %.2f", psnr)) }
            if let ssim = ssim(output: output) { parts.append(String(format: "SSIM %.3f", ssim)) }
            if let bias { parts.append(String(format: "Helligkeit %+.2f", bias)) }
            return parts.joined(separator: " · ")
        }
    }

    struct Page: Equatable, Sendable {
        var meta: Meta
        var folder: URL

        /// `output` 0 is A, 1 is B; the input is the same for both.
        /// Predictions sit in the step folder; input and targets sit once next to it in `val/`.
        func url(sample: Int, kind: Kind, output: Int = 0) -> URL {
            var name = String(format: "sample-%02d-%@", sample, kind.rawValue)
            if output > 0, kind != .low { name += "-b" }
            let base = kind == .pred ? folder : folder.deletingLastPathComponent()
            return base.appendingPathComponent(name + ".png")
        }
    }

    enum Kind: String, CaseIterable, Sendable {
        case low, pred, orig

        var title: String {
            switch self {
            case .low: "Eingabe"
            case .pred: "Modell"
            case .orig: "Original"
            }
        }
    }

    static func root(runName: String) -> URL {
        WhoodeoPaths.modelsDirectory
            .appendingPathComponent(runName, isDirectory: true)
            .appendingPathComponent("val", isDirectory: true)
    }

    static func directory(runName: String, step: Int) -> URL {
        root(runName: runName)
            .appendingPathComponent(String(format: "step-%06d", step), isDirectory: true)
    }

    static func steps(forRun name: String) -> [Int] {
        let folder = root(runName: name)
        let items = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        var found: [Int] = []
        for item in items {
            guard item.hasPrefix("step-"), let step = Int(item.dropFirst(5)) else { continue }
            let meta = folder.appendingPathComponent(item, isDirectory: true).appendingPathComponent("meta.json")
            if FileManager.default.fileExists(atPath: meta.path) {
                found.append(step)
            }
        }
        return found.sorted()
    }

    static func load(runName: String, step: Int) -> Page? {
        let folder = directory(runName: runName, step: step)
        let metaURL = folder.appendingPathComponent("meta.json")
        guard let data = try? Data(contentsOf: metaURL),
              let meta = try? JSONDecoder().decode(Meta.self, from: data)
        else { return nil }
        return Page(meta: meta, folder: folder)
    }

    /// Fixed whole frames, kept between validations as fp16. Reading starts in the background when the
    /// frames are made, so it runs alongside training; `samples()` waits for it. The background thread only
    /// builds the arrays; the first `samples()` evaluates them on the caller's thread.
    final class Frames: @unchecked Sendable {
        /// Parallel cursors: each holds decoders and full-size buffers of an original, about 2 GB.
        private static let readers = 4
        private let lock = NSCondition()
        private var read: Result<[TrainSample], Error>?
        private var ready = false

        init(data: TrainDataset, count: Int) {
            let thread = Thread { [self] in
                let t0 = Date()
                let result = Result {
                    try data.previewSamples(count, readers: Self.readers) { sample in
                        var small = sample
                        small.low = sample.low.asType(.float16)
                        small.high = sample.high.asType(.float16)
                        return small
                    }
                }
                fputs(String(format: "val: %d Bilder gelesen in %.1fs\n", count, Date().timeIntervalSince(t0)), stderr)
                lock.lock()
                read = result
                lock.broadcast()
                lock.unlock()
            }
            thread.name = "whoodeo.val-frames"
            thread.qualityOfService = .userInitiated
            thread.start()
        }

        func samples() throws -> [TrainSample] {
            lock.lock()
            defer { lock.unlock() }
            while read == nil { lock.wait() }
            let samples = try read!.get()
            if !ready {
                eval(samples.flatMap { [$0.low, $0.high] })
                ready = true
            }
            return samples
        }
    }

    /// Scores every val frame, writes all of their pictures, and returns the mean loss, PSNR and SSIM.
    /// Input and targets are written once; predictions of this step go to the step folder. PNG encoding
    /// runs in the background alongside the next forward, so it does not sit on the training step.
    /// The net runs in fp16, as in the app. Every frame has its own size, so no buffer of one frame fits the
    /// next: the MLX cache is emptied before the first and after each frame, and memory stays at one frame.
    /// The first `fp32Check` frames also run once in fp32, one after the other: `fp16_psnr` (PSNR of the fp16 picture
    /// against the fp32 one), `fp16_maxdiff` (largest pixel difference, in steps of 1/255) and `fp16_dpsnr` (PSNR
    /// against the original, fp16 minus fp32), each the mean over those frames. They show whether the two drift apart.
    /// `stop` is asked before each frame; when it says yes, the step folder is removed and the result is nil.
    static func run(
        runName: String, step: Int, model: UpscaleNet, vae: MLXVAEEncoder,
        frames: Frames, lossFn: TrainLoss, stop: () throws -> Bool = { false }
    ) throws -> [String: Float]? {
        let samples = try frames.samples()
        let folder = directory(runName: runName, step: step)
        let shared = folder.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        ValClock.resetCompute()
        let wall0 = Date()
        let net = model.converted(to: .float16)
        let reference = model.converted(to: .float32)
        Memory.clearCache()
        let writer = PNGWriter()
        var rows: [Sample] = []
        var sums: [String: Float] = [:]
        var psnrSum: Float = 0
        var ssimSum: Float = 0
        var biasSum: Float = 0
        var drift: [String: Float] = [:]
        for (index, sample) in samples.enumerated() {
            if try stop() {
                try writer.finish()
                try removeIfSafe(folder)
                fputs("val abgebrochen bei Bild \(index + 1)\n", stderr)
                return nil
            }
            let (row, scalars, psnr, ssim) = try evaluate(
                sample, index: index, model: net, vae: vae, lossFn: lossFn,
                folder: folder, shared: shared, writer: writer
            )
            Memory.clearCache()
            if index < fp32Check {
                for (name, value) in try fp16Drift(sample, fp16: net, fp32: reference) { drift[name, default: 0] += value }
                Memory.clearCache()
            }
            rows.append(row)
            for (name, value) in scalars { sums[name, default: 0] += value }
            psnrSum += psnr
            ssimSum += ssim
            biasSum += Float(row.bias ?? 0)
        }
        let tImages = Date()
        try writer.finish()
        ValClock.images += Date().timeIntervalSince(tImages)
        let wall = Date().timeIntervalSince(wall0)
        let seen = Float(max(rows.count, 1))
        var mean = Dictionary(uniqueKeysWithValues: sums.map { ($0.key, $0.value / seen) })
        mean["psnr"] = psnrSum / seen
        mean["ssim"] = ssimSum / seen
        mean["bias"] = biasSum / seen
        let checked = Float(max(min(fp32Check, rows.count), 1))
        for (name, value) in drift { mean[name] = value / checked }
        try JSONEncoder().encode(Meta(step: step, run: runName, samples: rows))
            .write(to: folder.appendingPathComponent("meta.json"), options: .atomic)
        fputs("val-bilder \(runName)/val/step-\(String(format: "%06d", step))  \(rows.count) Samples\n", stderr)
        ValClock.log(samples: rows.count, wall: wall)
        ValClock.reset()
        return mean
    }

    /// Removes `Models/<run>/val/step-XXXXXX` and a now-empty `val/` folder (including the shared pictures).
    static func remove(runName: String, step: Int) throws {
        try removeIfSafe(directory(runName: runName, step: step))
        let valRoot = root(runName: runName)
        let leftover = (try? FileManager.default.contentsOfDirectory(atPath: valRoot.path)) ?? ["."]
        if leftover.filter({ !$0.hasPrefix(".") && $0.hasPrefix("step-") }).isEmpty {
            try removeIfSafe(valRoot)
        }
    }

    static func removeAll(runName: String) throws {
        try removeIfSafe(root(runName: runName))
    }


    /// Frames of every validation that are also run in fp32.
    private static let fp32Check = 4

    /// Distance between the fp16 and the fp32 picture of one frame, see `run`.
    private static func fp16Drift(_ sample: TrainSample, fp16: UpscaleNet, fp32: UpscaleNet) throws -> [String: Float] {
        let low = sample.low.asType(.float32)
        let high = sample.high.asType(.float32)
        func picture(_ net: UpscaleNet) throws -> MLXArray {
            guard let rgb = net.forward(low, condition: sample.condition, latent: false, pixels: true).rgb else {
                throw CLIError("Val-Vergleich: kein Ausgabebild")
            }
            let clipped = clip(rgb, min: Float(0), max: Float(1))
            eval(clipped)
            return clipped
        }
        let half = try picture(fp16)
        let full = try picture(fp32)
        let maxDiff = (abs(half - full).max() * 255).item(Float.self)
        return [
            "fp16_psnr": TrainLoss.psnr(half, full),
            "fp16_maxdiff": maxDiff,
            "fp16_dpsnr": TrainLoss.psnr(half, high) - TrainLoss.psnr(full, high),
        ]
    }

    /// One sample: loss and scores, then queue the pictures for background PNG encoding.
    private static func evaluate(
        _ sample: TrainSample, index: Int, model: UpscaleNet, vae: MLXVAEEncoder, lossFn: TrainLoss,
        folder: URL, shared: URL, writer: PNGWriter
    ) throws -> (Sample, scalars: [String: Float], psnr: Float, ssim: Float) {
        let t0 = Date()
        let lowIn = sample.low.asType(.float32)
        let high = sample.high.asType(.float32)
        let (z, rgb) = model.forward(lowIn, condition: sample.condition, latent: true, pixels: true)
        guard let rgb else { throw CLIError("Val-Bild \(index): kein Ausgabebild") }
        let pred = clip(rgb, min: Float(0), max: Float(1))
        eval(pred)
        ValClock.forward += Date().timeIntervalSince(t0)
        let t1 = Date()
        let targetZ = z.map { _ in vae.normalizedCode(high).asType(.float32) }
        let (_, values) = lossFn.terms(
            predZ: z, targetZ: targetZ, predRGB: pred, targetRGB: high, metrics: true
        )
        let scalars = lossFn.scalars(values)
        let psnrAll = TrainLoss.psnr(pred, high)
        let ssimAll = scalars["ms_ssim"].map { 1 - $0 } ?? 0
        let bias = (mean(pred - high) * 255).item(Float.self)
        ValClock.loss += Date().timeIntervalSince(t1)

        let t2 = Date()
        let lowH = lowIn.dim(1), lowW = lowIn.dim(2)
        let highH = high.dim(1), highW = high.dim(2)
        let outputs = high.dim(0)
        let lowName = String(format: "sample-%02d-low.png", index)
        if !FileManager.default.fileExists(atPath: shared.appendingPathComponent(lowName).path) {
            eval(lowIn)
            guard let image = upscaledInput(
                lowIn.asArray(Float.self), channels: lowIn.dim(3), frames: model.inFrames, width: lowW, height: lowH,
                targetWidth: highW, targetHeight: highH
            ) else { throw CLIError("Val-Bild \(index) lässt sich nicht schreiben") }
            writer.save(image, to: shared.appendingPathComponent(lowName))
        }
        // One output: the score of the loss term above. Two: each picture on its own.
        var psnr: [Double?] = [], ssim: [Double?] = []
        for output in 0..<outputs {
            let p = pred[output ..< output + 1, 0..., 0..., 0...]
            let t = high[output ..< output + 1, 0..., 0..., 0...]
            psnr.append(Double(TrainLoss.psnr(p, t)))
            ssim.append(outputs == 1
                ? Double(ssimAll)
                : Double(1 - lossFn.msSSIMLoss(lossFn.oklabFull(p), lossFn.oklabFull(t)).item(Float.self)))
            let tag = output == 0 ? "" : "-b"
            guard let predImage = imageNHWC(p.asArray(Float.self), width: highW, height: highH) else {
                throw CLIError("Val-Bild \(index) lässt sich nicht schreiben")
            }
            writer.save(predImage, to: folder.appendingPathComponent(String(format: "sample-%02d-pred%@.png", index, tag)))
            let origURL = shared.appendingPathComponent(String(format: "sample-%02d-orig%@.png", index, tag))
            if !FileManager.default.fileExists(atPath: origURL.path) {
                guard let origImage = imageNHWC(t.asArray(Float.self), width: highW, height: highH) else {
                    throw CLIError("Val-Bild \(index) lässt sich nicht schreiben")
                }
                writer.save(origImage, to: origURL)
            }
        }
        let info = sample.meta
        let row = Sample(
            index: index, name: info.name, frame: info.frame,
            lowFrame: nil, lowHeight: info.lowHeight, preset: info.degrade,
            psnr: psnr[0], ssim: ssim[0], outputs: outputs > 1 ? outputs : nil,
            psnrB: outputs > 1 ? psnr[1] : nil, ssimB: outputs > 1 ? ssim[1] : nil,
            bias: Double(bias)
        )
        ValClock.images += Date().timeIntervalSince(t2)
        return (row, scalars, psnrAll, ssimAll)
    }

    /// Encodes PNGs on a short background pool so the next forward can start immediately.
    private final class PNGWriter {
        private let group = DispatchGroup()
        private let queue = DispatchQueue(label: "whoodeo.val-png", qos: .utility, attributes: .concurrent)
        private let tickets = DispatchSemaphore(value: 4)
        private let lock = NSLock()
        private var error: Error?

        func save(_ image: CGImage, to url: URL) {
            group.enter()
            queue.async {
                self.tickets.wait()
                defer {
                    self.tickets.signal()
                    self.group.leave()
                }
                do {
                    try PlaygroundImage.savePNG(image, to: url)
                } catch {
                    self.lock.lock()
                    self.error = error
                    self.lock.unlock()
                }
            }
        }

        func finish() throws {
            group.wait()
            lock.lock()
            let error = self.error
            lock.unlock()
            if let error { throw error }
        }
    }

    /// Middle low frame of the stack, drawn to the master size.
    private static func upscaledInput(_ lowNHWC: [Float], channels: Int, frames: Int, width: Int, height: Int, targetWidth: Int, targetHeight: Int) -> CGImage? {
        let plane = width * height
        let center = 3 * (frames / 2)
        var planar = [Float](repeating: 0, count: plane * 3)
        for i in 0..<plane {
            planar[i] = lowNHWC[i * channels + center]
            planar[plane + i] = lowNHWC[i * channels + center + 1]
            planar[2 * plane + i] = lowNHWC[i * channels + center + 2]
        }
        guard let small = PlaygroundImage.image(planar: planar, width: width, height: height) else { return nil }
        if targetWidth == width, targetHeight == height { return small }
        let space = small.colorSpace ?? CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(
            data: nil, width: targetWidth, height: targetHeight, bitsPerComponent: 8,
            bytesPerRow: 0, space: space,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { return nil }
        context.interpolationQuality = .high
        context.draw(small, in: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))
        return context.makeImage()
    }

    private static func imageNHWC(_ values: [Float], width: Int, height: Int) -> CGImage? {
        let plane = width * height
        guard values.count >= plane * 3 else { return nil }
        var planar = [Float](repeating: 0, count: plane * 3)
        for i in 0..<plane {
            planar[i] = values[i * 3]
            planar[plane + i] = values[i * 3 + 1]
            planar[2 * plane + i] = values[i * 3 + 2]
        }
        return PlaygroundImage.image(planar: planar, width: width, height: height)
    }

    private static func removeIfSafe(_ url: URL) throws {
        let file = url.standardizedFileURL.resolvingSymlinksInPath()
        let folder = WhoodeoPaths.modelsDirectory.standardizedFileURL.resolvingSymlinksInPath()
        let filePath = file.path
        let folderPath = folder.path
        let prefix = folderPath.hasSuffix("/") ? folderPath : folderPath + "/"
        guard filePath.hasPrefix(prefix), filePath != folderPath else { return }
        if FileManager.default.fileExists(atPath: filePath) {
            try FileManager.default.removeItem(at: file)
        }
    }
}
