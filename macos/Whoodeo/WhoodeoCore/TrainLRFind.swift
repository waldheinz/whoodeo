import CoreGraphics
import CoreText
import Foundation
import ImageIO
import MLX
import UniformTypeIdentifiers

/// Learning-rate range test (Leslie Smith): one exponential sweep, no run, no checkpoints, no GAN, no val.
extension TrainLoop {
    private static let smoothBeta: Float = 0.98

    /// Writes a CSV (and a PNG when possible) under `WhoodeoPaths.lrFindDirectory`. Returns the CSV URL.
    @discardableResult
    static func lrFind(db: WhoodeoDB, config raw: TrainConfig, lrMin: Float, lrMax: Float, steps: Int) throws -> URL {
        var config = try raw.validated()
        if config.ganWeight > 0 {
            fputs("lr-find: GAN bleibt aus (--w-gan wird ignoriert)\n", stderr)
            config.ganWeight = 0
        }
        guard lrMin > 0, lrMax > lrMin else {
            throw CLIError("--lr-min muss > 0 und kleiner als --lr-max sein")
        }
        guard steps >= 2 else { throw CLIError("--steps muss mindestens 2 sein") }

        MLXCache.useTrainLimit()
        seed(config.seed)

        let trainData = try TrainDataset(scanner: db.sourceScan(), split: "train", config: config, seed: config.seed)
        let prefetch: TrainPrefetcher?
        if config.workers > 0 {
            prefetch = trainData.prefetcher(workers: config.workers, batch: config.batch)
            fputs("prefetch \(config.workers) Worker, Degradierung on the fly (\(config.degrade))\n", stderr)
        } else {
            prefetch = nil
            fputs("prefetch aus, Degradierung on the fly (\(config.degrade))\n", stderr)
        }
        defer { prefetch?.cancel() }

        let model: UpscaleNet
        if let parent = config.parentCheckpointID {
            guard let checkpoint = try db.checkpoint(id: parent) else {
                throw CLIError("Eltern-Checkpoint \(parent) nicht gefunden")
            }
            let package = WhoodeoPaths.modelsDirectory.appendingPathComponent(checkpoint.relPath)
            model = try TrainModel.load(from: package, train: config)
            fputs("lr-find Fine-Tune von Checkpoint \(parent) (Schritt \(checkpoint.step))\n", stderr)
        } else {
            model = try TrainModel.fromScratch(config)
            fputs(
                "lr-find from scratch  \(config.arch)  \(config.channels) Kanäle  crop \(config.cropSize.map(String.init) ?? "voll")\n",
                stderr
            )
        }
        (model as? MLXAlignModel)?.trainSpynet = config.trainSpynet
        fputs("Loss aktiv: \(config.activeLossText)\n", stderr)
        if !config.isSimple {
            fputs(
                config.pixelLossActive
                    ? "VAE-Decode im Trainingsschritt: an\n"
                    : "VAE-Decode im Trainingsschritt: übersprungen (nur Latent)\n",
                stderr
            )
        }

        let lossFn = try TrainLoss(config: config)
        let vae = try MLXVAEEncoder()
        installStopHandler()

        let keys = TrainModel.trainableKeys(model.p, trainSpynet: config.trainSpynet)
        let frozen = model.p.filter { !keys.contains($0.key) }
        let optimizer = TrainAdamW(learningRate: lrMin, weightDecay: 0)
        if config.trainSpynet {
            for key in keys where key.hasPrefix(TrainModel.spynetPrefix) {
                optimizer.lrScale[key] = config.spynetLrScale
            }
        }
        fputs("\(keys.count) trainierbare Tensoren\n", stderr)
        if config.isSimple {
            let count = model.p.values.reduce(0) { $0 + $1.size }
            fputs(
                "simple: \(config.inFrames) Bilder, \(config.simpleShape), "
                    + String(format: "%.2f", Double(count) / 1e6) + "M Parameter\n",
                stderr
            )
        }
        optimizer.prepare(keys: keys, params: keys.map { model.p[$0]! })
        let state = TrainState {
            keys.map { model.p[$0]! } + optimizer.innerState() + MLXRandom.globalState.innerState()
        }
        let layout = StepLayout()
        let body = trainStep(
            model: model, frozen: frozen, keys: keys, optimizer: optimizer, vae: vae, lossFn: lossFn,
            disc: nil, ganWeight: 0, accum: config.gradAccum, layout: layout
        )
        var stepFunction: (([MLXArray]) -> [MLXArray])?
        let logMin = log(lrMin), logSpan = log(lrMax / lrMin)

        fputs(
            String(
                format: "lr-find  lr %.2e … %.2e  %d Schritte  batch %d × accum %d  dtype %@  compile %@\n",
                lrMin, lrMax, steps, config.batch, config.gradAccum, config.dtype,
                compileSteps ? "an" : "aus"
            ),
            stderr
        )
        print("  step          lr        loss      smooth")
        fflush(stdout)

        var rows: [LRFindRow] = []
        var average: Float = 0
        var minSmooth = Float.infinity
        var minSmoothLR = lrMin
        var stopped = "fertig"
        let started = Date()
        var dataWait = 0.0
        var measured = 0
        var measureStart = Date()

        step: for step in 1...steps {
            let t = Float(step - 1) / Float(steps - 1)
            let lr = exp(logMin + t * logSpan)
            optimizer.learningRate = lr
            var batches: [MLXArray] = []
            let tData = Date()
            for _ in 0..<config.gradAccum {
                let data = try prefetch?.next() ?? trainData.batch(config.batch)
                batches += [data.low, data.high, data.condition]
            }
            // The first step waits for the queue to fill and compiles; it does not count.
            if step > 1 {
                dataWait += Date().timeIntervalSince(tData)
                measured += 1
            }
            if stepFunction == nil {
                if compileSteps {
                    if model is MLXAlignModel { MLXAlignModel.prepare(low: batches[0]) }
                    preparePadTo(batches[1], MLXVAEEncoder.factor)
                }
                stepFunction = compileSteps ? compile(inputs: [state], outputs: [state], body) : body
            }
            let out = stepFunction!(batches)
            eval(out + state.innerState())
            if step == 1 { measureStart = Date() }
            let values = Dictionary(uniqueKeysWithValues: zip(layout.names, out.map { $0.item(Float.self) }))
            let loss = values["total"] ?? values["objective"] ?? Float.nan
            if !loss.isFinite {
                stopped = "Abbruch: Loss ist nicht endlich"
                fputs("step \(step)  lr \(fmtLR(lr))  \(stopped)\n", stderr)
                break step
            }
            average = smoothBeta * average + (1 - smoothBeta) * loss
            let smooth = average / (1 - pow(smoothBeta, Float(step)))
            rows.append(LRFindRow(step: step, lr: lr, loss: loss, smooth: smooth))
            if smooth < minSmooth {
                minSmooth = smooth
                minSmoothLR = lr
            }
            if step % 10 == 0 || step == 1 || step == steps {
                print(String(format: "%6d  %10@  %10.4f  %10.4f", step, fmtLR(lr), loss, smooth))
                fflush(stdout)
            }
            if smooth > 4 * minSmooth {
                stopped = String(format: "Abbruch: geglätteter Loss %.4f > 4× Minimum %.4f", smooth, minSmooth)
                fputs("step \(step)  lr \(fmtLR(lr))  \(stopped)\n", stderr)
                break step
            }
            if TrainSignals.stopRequested {
                stopped = "abgebrochen"
                fputs("lr-find nach Schritt \(step) beendet\n", stderr)
                break step
            }
        }

        let elapsed = Date().timeIntervalSince(started)
        let csv = WhoodeoPaths.lrFindDirectory.appendingPathComponent(fileStem(config.name) + ".csv")
        try writeCSV(rows, to: csv, header: [
            "lr-min": fmtLR(lrMin), "lr-max": fmtLR(lrMax), "steps": "\(steps)",
            "arch": config.arch, "degrade": config.degrade,
            "status": stopped, "seconds": String(format: "%.1f", elapsed),
        ])
        fputs("CSV  \(csv.path)\n", stdout)
        let png = csv.deletingPathExtension().appendingPathExtension("png")
        let advice = lrFindAdvice(rows, lrMax: lrMax)
        if writeChart(rows, advice: advice, to: png) {
            fputs("PNG  \(png.path)\n", stdout)
        }

        fputs(String(format: "%@  %d Schritte  %.1f s\n", stopped, rows.count, elapsed), stdout)
        if measured > 0 {
            let span = Date().timeIntervalSince(measureStart)
            let samples = Double(measured * config.batch * config.gradAccum)
            fputs(
                String(
                    format: "Daten: %.1f Samples/s über %d Schritte, Warten auf Daten %.1f s von %.1f s (%.0f %%)\n",
                    samples / span, measured, dataWait, span, 100 * dataWait / max(span, 1e-9)
                ),
                stdout
            )
        }
        printAdvice(advice)
        return csv
    }

    private static func fileStem(_ name: String) -> String {
        let stamp = ISO8601DateFormatter()
        stamp.formatOptions = [.withYear, .withMonth, .withDay, .withTime, .withDashSeparatorInDate, .withColonSeparatorInTime]
        stamp.timeZone = TimeZone.current
        let raw = stamp.string(from: Date()).replacingOccurrences(of: ":", with: "")
        let suffix = raw.replacingOccurrences(of: "T", with: "-")
        if name.isEmpty || name.hasPrefix("train-") { return "lr-find-" + suffix }
        return name
    }

    private static func fmtLR(_ lr: Float) -> String { String(format: "%.3e", lr) }

    private static func writeCSV(_ rows: [LRFindRow], to url: URL, header: [String: String]) throws {
        var text = header.keys.sorted().map { "# \($0): \(header[$0]!)" }.joined(separator: "\n") + "\n"
        text += "step,lr,loss,smooth\n"
        for row in rows {
            text += "\(row.step),\(row.lr),\(row.loss),\(row.smooth)\n"
        }
        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    /// Baseline of the flat early region: median of the smoothed loss after a short EMA warmup,
    /// using the first two thirds of the sweep. Divergence is confirmed when the smooth loss
    /// stays at least 1.25× that median through to the end; the reported point is the earlier
    /// onset where it first stays at least 1.05× the median (the start of the terminal rise).
    /// Suggestion is one fifth of that learning rate (rule of thumb: 1/3–1/5 of the stability limit).
    static func lrFindAdvice(_ rows: [LRFindRow], lrMax: Float? = nil) -> LRFindAdvice {
        let cap = lrMax ?? rows.last?.lr ?? 0
        guard rows.count >= 8 else {
            return LRFindAdvice(divergeLR: nil, suggestLR: cap / 5, lrMax: cap)
        }
        let warmup = min(max(10, rows.count / 10), rows.count - 2)
        var earlyEnd = max(warmup + 5, rows.count * 2 / 3)
        if earlyEnd > rows.count { earlyEnd = rows.count }
        var early = rows[warmup..<earlyEnd].map(\.smooth)
        if early.isEmpty { early = rows.map(\.smooth) }
        let baseline = median(early)
        let confirm = baseline * 1.25
        let onset = baseline * 1.05
        guard rows.last!.smooth >= confirm,
              firstPermanent(rows, above: confirm) != nil,
              let start = firstPermanent(rows, above: onset)
        else {
            return LRFindAdvice(divergeLR: nil, suggestLR: cap / 5, lrMax: cap)
        }
        return LRFindAdvice(divergeLR: start.lr, suggestLR: start.lr / 5, lrMax: cap)
    }

    private static func firstPermanent(_ rows: [LRFindRow], above threshold: Float) -> LRFindRow? {
        for (index, row) in rows.enumerated() {
            if rows[index...].allSatisfy({ $0.smooth >= threshold }) { return row }
        }
        return nil
    }

    private static func median(_ values: [Float]) -> Float {
        let sorted = values.sorted()
        let n = sorted.count
        guard n > 0 else { return 0 }
        if n % 2 == 1 { return sorted[n / 2] }
        return (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    }

    static func printAdvice(_ advice: LRFindAdvice) {
        if let lr = advice.divergeLR {
            fputs("divergiert ab lr = \(fmtLR(lr))\n", stdout)
            fputs(
                "Vorschlag lr = \(fmtLR(advice.suggestLR))   "
                    + "(Faustregel: 1/5 der Stabilitätsgrenze, typisch 1/3–1/5)\n",
                stdout
            )
        } else {
            fputs("keine Divergenz bis lr-max = \(fmtLR(advice.lrMax))\n", stdout)
            fputs(
                "Vorschlag lr = \(fmtLR(advice.suggestLR))   "
                    + "(Obergrenze lr-max/5; --lr-max höher setzen, falls der Sweep die Grenze nicht zeigt)\n",
                stdout
            )
        }
        fflush(stdout)
    }

    /// Re-evaluate a previously written sweep CSV (no training). Rewrites the PNG beside it when possible.
    static func lrFindFromCSV(_ url: URL) throws {
        let (rows, headerMax) = try loadLRFindCSV(url)
        guard !rows.isEmpty else { throw CLIError("CSV enthält keine Schritte: \(url.path)") }
        let advice = lrFindAdvice(rows, lrMax: headerMax ?? rows.last?.lr)
        printAdvice(advice)
        let png = url.deletingPathExtension().appendingPathExtension("png")
        if writeChart(rows, advice: advice, to: png) {
            fputs("PNG  \(png.path)\n", stdout)
        }
    }

    static func loadLRFindCSV(_ url: URL) throws -> (rows: [LRFindRow], lrMax: Float?) {
        let text = try String(contentsOf: url, encoding: .utf8)
        var rows: [LRFindRow] = []
        var lrMax: Float?
        for line in text.split(whereSeparator: \.isNewline) {
            let raw = line.trimmingCharacters(in: .whitespaces)
            if raw.hasPrefix("#") {
                let body = raw.dropFirst().trimmingCharacters(in: .whitespaces)
                if body.lowercased().hasPrefix("lr-max:") {
                    let value = body.split(separator: ":", maxSplits: 1)[1].trimmingCharacters(in: .whitespaces)
                    lrMax = Float(value)
                }
                continue
            }
            if raw.isEmpty || raw.hasPrefix("step,") { continue }
            let cols = raw.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
            guard cols.count >= 4,
                  let step = Int(cols[0]),
                  let lr = Float(cols[1]),
                  let loss = Float(cols[2]),
                  let smooth = Float(cols[3])
            else { continue }
            rows.append(LRFindRow(step: step, lr: lr, loss: loss, smooth: smooth))
        }
        return (rows, lrMax)
    }

    /// Loss vs log LR. Raw in grey, smoothed in blue; divergence and suggested LR as vertical marks.
    private static func writeChart(_ rows: [LRFindRow], advice: LRFindAdvice, to url: URL) -> Bool {
        guard rows.count >= 2 else { return false }
        let width = 900, height = 560
        let left: CGFloat = 70, right: CGFloat = 24, top: CGFloat = 36, bottom: CGFloat = 50
        guard let ctx = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return false }
        ctx.setFillColor(CGColor(gray: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let lrs = rows.map(\.lr)
        let minSmooth = rows.map(\.smooth).min()!
        // Clip the vertical scale so a late explosion does not flatten the interesting part.
        let cap = max(minSmooth * 2, minSmooth + 1e-4)
        let ys = rows.flatMap { row -> [Float] in
            row.loss <= cap ? [row.smooth, row.loss] : [row.smooth]
        }
        let loX = log(lrs.min()!), hiX = log(lrs.max()!)
        var loY = min(ys.min() ?? minSmooth, minSmooth)
        var hiY = max(cap, loY + 1e-4)
        let pad = 0.05 * (hiY - loY)
        loY -= pad
        hiY += pad
        let plotW = CGFloat(width) - left - right
        let plotH = CGFloat(height) - top - bottom
        func pt(_ lr: Float, _ y: Float) -> CGPoint {
            let x = left + plotW * CGFloat((log(lr) - loX) / (hiX - loX))
            let py = bottom + plotH * CGFloat((y - loY) / (hiY - loY))
            return CGPoint(x: x, y: py)
        }
        ctx.setStrokeColor(CGColor(gray: 0.85, alpha: 1))
        ctx.setLineWidth(1)
        ctx.stroke(CGRect(x: left, y: bottom, width: plotW, height: plotH))
        ctx.saveGState()
        ctx.clip(to: CGRect(x: left, y: bottom, width: plotW, height: plotH))
        func polyline(_ values: [Float], _ color: CGColor, width w: CGFloat) {
            ctx.setStrokeColor(color)
            ctx.setLineWidth(w)
            ctx.beginPath()
            for (index, row) in rows.enumerated() {
                let p = pt(row.lr, values[index])
                if index == 0 { ctx.move(to: p) } else { ctx.addLine(to: p) }
            }
            ctx.strokePath()
        }
        polyline(rows.map(\.loss), CGColor(gray: 0.7, alpha: 1), width: 1)
        polyline(rows.map(\.smooth), CGColor(srgbRed: 0.1, green: 0.35, blue: 0.8, alpha: 1), width: 2)
        func vline(_ lr: Float, _ color: CGColor) {
            let x = pt(lr, loY).x
            ctx.setStrokeColor(color)
            ctx.setLineWidth(1)
            ctx.setLineDash(phase: 0, lengths: [4, 3])
            ctx.move(to: CGPoint(x: x, y: bottom))
            ctx.addLine(to: CGPoint(x: x, y: bottom + plotH))
            ctx.strokePath()
            ctx.setLineDash(phase: 0, lengths: [])
        }
        if let lr = advice.divergeLR { vline(lr, CGColor(srgbRed: 0.8, green: 0.25, blue: 0.1, alpha: 1)) }
        vline(advice.suggestLR, CGColor(srgbRed: 0.1, green: 0.55, blue: 0.25, alpha: 1))
        ctx.restoreGState()
        drawText(ctx, "Loss vs LR (log)", x: left, y: CGFloat(height) - 24, size: 14)
        drawText(ctx, "grau: Loss   blau: geglättet   rot: divergiert ab   grün: Vorschlag (÷5)", x: left, y: 16, size: 10)
        drawText(ctx, fmtLR(lrs.min()!), x: left, y: 32, size: 10)
        let lastLabel = fmtLR(lrs.max()!)
        drawText(ctx, lastLabel, x: CGFloat(width) - right - 70, y: 32, size: 10)
        drawText(ctx, String(format: "%.3f", loY + pad), x: 8, y: bottom - 2, size: 10)
        drawText(ctx, String(format: "%.3f", hiY - pad), x: 8, y: bottom + plotH - 10, size: 10)
        guard let image = ctx.makeImage(),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { return false }
        CGImageDestinationAddImage(dest, image, nil)
        return CGImageDestinationFinalize(dest)
    }

    private static func drawText(_ ctx: CGContext, _ text: String, x: CGFloat, y: CGFloat, size: CGFloat) {
        let font = CTFontCreateWithName("Menlo" as CFString, size, nil)
        let attrs: [CFString: Any] = [
            kCTFontAttributeName: font,
            kCTForegroundColorAttributeName: CGColor(gray: 0.15, alpha: 1),
        ]
        let attr = CFAttributedStringCreate(nil, text as CFString, attrs as CFDictionary)!
        let line = CTLineCreateWithAttributedString(attr)
        ctx.textPosition = CGPoint(x: x, y: y)
        CTLineDraw(line, ctx)
    }

}

struct LRFindRow {
    var step: Int
    var lr: Float
    var loss: Float
    var smooth: Float
}

struct LRFindAdvice {
    var divergeLR: Float?
    var suggestLR: Float
    var lrMax: Float
}
