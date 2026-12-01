import Darwin
import Foundation
import MLX

/// From-scratch, fine-tune, and resume training. Writes metrics and FP16 checkpoints the app can load.
enum TrainLoop {
    private static let slot = BatchSlot()

    @discardableResult
    static func run(db: WhoodeoDB, config raw: TrainConfig, resumeID: Int? = nil) throws -> TrainResult {
        let config = try raw.validated()
        Memory.cacheLimit = 48 << 30
        seed(config.seed)

        let trainData = try TrainDataset(db: db, split: "train", config: config, seed: config.seed)
        let valData = try TrainDataset(db: db, split: "val", config: config, seed: config.seed)
        let prefetch: TrainPrefetcher?
        if config.workers > 0 {
            prefetch = trainData.prefetcher(workers: config.workers, batch: config.batch)
            fputs("prefetch \(config.workers) Worker, Fast-Seek\n", stderr)
        } else {
            prefetch = nil
            fputs("prefetch aus, Fast-Seek\n", stderr)
        }
        defer { prefetch?.cancel() }

        let runID: Int
        var startStep = 0
        var model: UpscaleNet
        /// Package the weights came from; its D file (if any) seeds the discriminator.
        var sourcePackage: URL?
        let optimizer = TrainAdamW(learningRate: config.learningRate, weightDecay: 0)

        if let resumeID {
            guard let run = try db.run(id: resumeID) else {
                throw CLIError("Lauf \(resumeID) nicht gefunden")
            }
            runID = run.id
            guard let last = try db.latestCheckpoint(runID: run.id) else {
                throw CLIError("Lauf \(run.name) hat keinen Checkpoint zum Fortsetzen")
            }
            let package = WhoodeoPaths.modelsDirectory.appendingPathComponent(last.relPath)
            model = try TrainModel.load(from: package, train: config)
            sourcePackage = package
            if let opt = last.optimizerPath {
                let optURL = WhoodeoPaths.modelsDirectory.appendingPathComponent(opt)
                if FileManager.default.fileExists(atPath: optURL.path) {
                    try optimizer.load(from: optURL)
                    fputs("optimizer geladen, \(optimizer.momentCount) Momente, davon \(optimizer.spynetMomentCount) SPyNet\n", stderr)
                }
            }
            startStep = last.step
            if config.steps <= startStep {
                throw CLIError("Lauf \(run.name) steht schon bei Schritt \(startStep); steps ist die Gesamtzahl des Laufs und muss größer sein")
            }
            try db.updateRunConfig(runID, configJSON: config.configJSON(mergingInto: run.configJSON), cropSize: config.cropSize)
            try db.updateRunStatus(runID, status: "running", finished: false)
            fputs("resume \(run.name) ab Schritt \(startStep)\n", stderr)
        } else if let parent = config.parentCheckpointID {
            guard let checkpoint = try db.checkpoint(id: parent) else {
                throw CLIError("Eltern-Checkpoint \(parent) nicht gefunden")
            }
            let package = WhoodeoPaths.modelsDirectory.appendingPathComponent(checkpoint.relPath)
            model = try TrainModel.load(from: package, train: config)
            sourcePackage = package
            runID = try db.createRun(
                name: config.name,
                parentCheckpointID: parent,
                channels: config.channels,
                blocksJSON: config.blocksJSON,
                dtype: config.dtype,
                cropSize: config.cropSize,
                configJSON: config.configJSON,
                status: "running",
                notes: "Fine-Tune von Checkpoint \(parent) (Schritt \(checkpoint.step))",
                label: config.label
            )
            fputs("fine-tune von Checkpoint \(parent) → \(config.name)\n", stderr)
        } else {
            model = try TrainModel.fromScratch(config)
            runID = try db.createRun(
                name: config.name,
                parentCheckpointID: nil,
                channels: config.channels,
                blocksJSON: config.blocksJSON,
                dtype: config.dtype,
                cropSize: config.cropSize,
                configJSON: config.configJSON,
                status: "running",
                notes: "from scratch",
                label: config.label
            )
            fputs("from scratch \(config.name)  \(config.arch)  \(config.channels) Kanäle  crop \(config.cropSize.map(String.init) ?? "voll")\n", stderr)
        }

        try db.setRunPid(getpid(), runID: runID)
        (model as? MLXAlignModel)?.trainSpynet = config.trainSpynet
        try db.clearStopRequest(runID: runID)
        stepDecodes = 0
        fputs("Loss aktiv: \(config.activeLossText)\n", stderr)
        if !config.isSimple {
            fputs(config.pixelLossActive ? "VAE-Decode im Trainingsschritt: an\n" : "VAE-Decode im Trainingsschritt: übersprungen (nur Latent)\n", stderr)
        }
        let lossFn = try TrainLoss(config: config)
        let vae = try MLXVAEEncoder()
        installStopHandler()

        let keys = TrainModel.trainableKeys(model.p, trainSpynet: config.trainSpynet)
        var params = keys.map { model.p[$0]! }
        let frozen = model.p.filter { !keys.contains($0.key) }
        if config.trainSpynet {
            for key in keys where key.hasPrefix(TrainModel.spynetPrefix) {
                optimizer.lrScale[key] = config.spynetLrScale
            }
        }
        let spyBefore = model.p.filter { $0.key.hasPrefix(TrainModel.spynetPrefix) }
        eval(Array(spyBefore.values))
        let spyTrainable = keys.filter { $0.hasPrefix(TrainModel.spynetPrefix) }.count
        fputs("\(keys.count) trainierbare Tensoren, davon \(spyTrainable) SPyNet\n", stderr)
        if config.isSimple {
            let count = model.p.values.reduce(0) { $0 + $1.size }
            fputs("simple: \(config.inFrames) Bilder, \(config.simpleShape), \(String(format: "%.2f", Double(count) / 1e6))M Parameter (\(String(format: "%.1f", Double(count * 2) / 1_048_576)) MiB fp16), ohne VAE und SPyNet\n", stderr)
        } else if config.trainSpynet {
            fputs(
                String(format: "SPyNet wird mittrainiert, lr %.2e (%.2g×)\n", config.spynetLearningRate, config.spynetLrScale),
                stderr
            )
        } else {
            fputs("SPyNet eingefroren\n", stderr)
        }
        let disc: PatchDiscriminator? = config.ganWeight > 0 ? PatchDiscriminator(learningRate: config.dLearningRate) : nil
        if let disc {
            let file = sourcePackage.map(PatchDiscriminator.url(forPackage:))
            if let file, FileManager.default.fileExists(atPath: file.path), try disc.load(from: file) {
                fputs("Diskriminator geladen (\(disc.optimizer.step) D-Schritte): \(file.lastPathComponent)\n", stderr)
            } else if let file, FileManager.default.fileExists(atPath: file.path) {
                fputs("Diskriminator neu (\(file.lastPathComponent) hat ein älteres Format)\n", stderr)
            } else {
                fputs("Diskriminator neu\n", stderr)
            }
            fputs(
                String(
                    format: "GAN: w %@  d-lr %.2e  Vorlauf %d D-Schritte  Patch-D %d Parameter\n",
                    TrainParameterSpec.floatText(config.ganWeight), config.dLearningRate, config.dWarmup, disc.parameterCount
                ),
                stderr
            )
        }
        slot.disc = disc
        let dvg = disc.map { disc in
            valueAndGrad({ arrays -> [MLXArray] in
                guard let real = slot.high, let fake = slot.fake else { return [MLXArray(Float(0))] }
                let weights = Dictionary(uniqueKeysWithValues: zip(disc.keys, arrays))
                let result = disc.loss(real: real, fake: fake, weights: weights)
                slot.discU = result.u
                return [result.loss / Float(max(slot.accum, 1)), result.real, result.fake]
            }, argumentNumbers: Array(disc.keys.indices))
        }

        let vg = valueAndGrad({ arrays -> [MLXArray] in
            var merged = frozen
            for (key, array) in zip(keys, arrays) { merged[key] = array }
            model.replaceWeights(merged)
            return [computeLoss(model: model, vae: vae, lossFn: lossFn, slot: slot)]
        }, argumentNumbers: Array(keys.indices))

        var lastTrain: [String: Float] = [:]
        var lastVal: [String: Float] = [:]
        var ran = 0
        // `steps` is the run's total, so resume continues to the same end and the schedule where it was.
        let endStep = config.steps
        var status = "finished"

        fputs(
            "train bis Schritt \(endStep)  batch \(config.batch) × accum \(config.gradAccum)  lr \(config.learningRate)  dtype \(config.dtype)\n",
            stderr
        )

        step: for step in (startStep + 1)...endStep {
            let t0 = Date()
            var accumGrads: [MLXArray]?
            var accumDGrads: [MLXArray]?
            var accumScalars: [String: Float] = [:]
            // The GAN term reaches the model once the discriminator has had its warm-up steps.
            slot.ganWeight = disc.map { $0.optimizer.step >= config.dWarmup ? config.ganWeight : 0 } ?? 0
            for _ in 0..<config.gradAccum {
                let data = try prefetch?.next() ?? trainData.batch(config.batch)
                slot.low = data.low
                slot.high = data.high
                slot.condition = data.condition
                slot.accum = config.gradAccum
                let (values, grads) = vg(params)
                eval(values + (slot.fake.map { [$0] } ?? []))
                let total = values[0].item(Float.self)
                if !total.isFinite {
                    try db.updateRunStatus(runID, status: "failed", finished: true)
                    throw CLIError("NaN oder Inf im Loss bei Schritt \(step)")
                }
                for (name, value) in slot.scalars {
                    accumScalars[name, default: 0] += value / Float(config.gradAccum)
                }
                if accumGrads == nil {
                    accumGrads = grads
                } else {
                    for index in grads.indices {
                        accumGrads![index] = accumGrads![index] + grads[index]
                    }
                }
                if let disc, let dvg {
                    let params = disc.keys.map { disc.p[$0]! }
                    let (dValues, dGrads) = dvg(params)
                    eval(dValues)
                    let dLoss = dValues[0].item(Float.self) * Float(config.gradAccum)
                    if !dLoss.isFinite {
                        try db.updateRunStatus(runID, status: "failed", finished: true)
                        throw CLIError("NaN oder Inf im Diskriminator bei Schritt \(step)")
                    }
                    accumScalars["d_loss", default: 0] += dLoss / Float(config.gradAccum)
                    accumScalars["d_real", default: 0] += dValues[1].item(Float.self) / Float(config.gradAccum)
                    accumScalars["d_fake", default: 0] += dValues[2].item(Float.self) / Float(config.gradAccum)
                    if accumDGrads == nil {
                        accumDGrads = dGrads
                    } else {
                        for index in dGrads.indices {
                            accumDGrads![index] = accumDGrads![index] + dGrads[index]
                        }
                    }
                    slot.fake = nil
                }
            }
            if let disc, let dGrads = accumDGrads {
                eval(dGrads)
                disc.update(grads: dGrads, u: slot.discU)
            }
            var grads = accumGrads!
            eval(grads)
            if config.schedule == "cosine" {
                let t = Float(step) / Float(max(config.steps, 1))
                optimizer.learningRate = config.learningRate * 0.5 * (1 + cos(Float.pi * min(t, 1)))
            }
            optimizer.update(keys: keys, params: &params, grads: grads)
            var merged = frozen
            for (key, array) in zip(keys, params) { merged[key] = array }
            model.replaceWeights(merged)
            lastTrain = accumScalars
            let elapsed = Date().timeIntervalSince(t0)
            lastTrain["seconds"] = Float(elapsed)
            lastTrain["lr"] = optimizer.learningRate
            if config.trainSpynet {
                lastTrain["spynet_lr"] = optimizer.learningRate * config.spynetLrScale
            }
            try db.insertMetrics(runID: runID, step: step, split: "train", values: lastTrain.mapValues { Double($0) })

            if step % max(config.logEvery, 1) == 0 {
                // Only the active terms; a term with weight 0 is not computed and not logged.
                var line = String(format: "step %d  loss %.4f", step, lastTrain["total"] ?? 0)
                for (key, label) in [
                    ("latent_l1", "latent"), ("oklab", "oklab"), ("ms_ssim", "ms-ssim"), ("vgg", "vgg"),
                    ("g_adv", "g-adv"), ("d_loss", "d"), ("d_real", "d-real"), ("d_fake", "d-fake"),
                ] {
                    if let value = lastTrain[key] { line += String(format: "  %@ %.4f", label, value) }
                }
                line += String(format: "  %.2fs\n", elapsed)
                fputs(line, stderr)
            }

            let doVal = config.valEvery > 0 && step % config.valEvery == 0
            let doSave = config.saveEvery > 0 && step % config.saveEvery == 0
            let requested = try TrainSignals.takeCheckpoint() || db.consumeCheckpointRequest(runID: runID)
            if !TrainSignals.stopRequested, try db.hasStopRequest(runID: runID) {
                TrainSignals.requestStopFromDB()
            }
            if doVal {
                lastVal = try validate(
                    model: model, vae: vae, lossFn: lossFn, data: valData,
                    count: config.valCount, batch: config.batch
                )
                try db.insertMetrics(runID: runID, step: step, split: "val", values: lastVal.mapValues { Double($0) })
                try? ValPreview.write(
                    runName: config.name, step: step, model: model, vae: vae, data: valData, lossFn: lossFn
                )
                fputs(
                    String(
                        format: "  val  loss %.4f  psnr %.2f  ssim %.4f\n",
                        lastVal["total"] ?? 0, lastVal["psnr"] ?? 0, lastVal["ssim"] ?? 0
                    ),
                    stderr
                )
            }
            if doSave || TrainSignals.stopRequested || requested {
                if !doVal && (doSave || TrainSignals.stopRequested) {
                    lastVal = (try? validate(
                        model: model, vae: vae, lossFn: lossFn, data: valData,
                        count: config.valCount, batch: config.batch
                    )) ?? lastVal
                    try? ValPreview.write(
                        runName: config.name, step: step, model: model, vae: vae, data: valData, lossFn: lossFn
                    )
                }
                try saveCheckpoint(
                    db: db, runID: runID, step: step, model: model, optimizer: optimizer, disc: disc,
                    config: config, val: lastVal,
                    pause: TrainSignals.stopRequested && step < endStep && !requested,
                    visible: requested ? true : nil
                )
            }
            ran = step
            if TrainSignals.stopRequested {
                status = "paused"
                try db.updateRunStatus(runID, status: "paused", finished: false)
                try db.clearStopRequest(runID: runID)
                fputs("pausiert nach Schritt \(step)\n", stderr)
                break step
            }
        }

        if status == "finished" {
            if ran > startStep, config.saveEvery == 0 || ran % max(config.saveEvery, 1) != 0 {
                try saveCheckpoint(
                    db: db, runID: runID, step: ran, model: model, optimizer: optimizer, disc: disc,
                    config: config, val: lastVal, pause: false
                )
            }
            try db.updateRunStatus(runID, status: "finished", finished: true)
        }
        let spyDelta = TrainModel.spynetL2Delta(before: spyBefore, after: model.p)
        if !config.isSimple {
            fputs("VAE-Decodes in Trainingsschritten: \(stepDecodes)\n", stderr)
            fputs(String(format: "SPyNet L2-Delta %.6g  %@\n", spyDelta, config.trainSpynet ? "trainiert" : "eingefroren"), stderr)
        }
        if spyDelta.isNaN {
            try db.updateRunStatus(runID, status: "failed", finished: true)
            throw CLIError("NaN in den SPyNet-Gewichten")
        }

        return TrainResult(runID: runID, lastStep: ran, train: lastTrain, val: lastVal, status: status)
    }

    /// VAE decodes inside training steps (not validation). Stays 0 in latent-only training.
    nonisolated(unsafe) private static var stepDecodes = 0

    private static func computeLoss(model: UpscaleNet, vae: MLXVAEEncoder, lossFn: TrainLoss, slot: BatchSlot) -> MLXArray {
        guard let low = slot.low, let high = slot.high, let condition = slot.condition else {
            return MLXArray(Float(0))
        }
        let config = lossFn.config
        // The target latent is only needed for the latent term, the decode only for pixel terms.
        let wantLatent = config.latentWeight > 0
        let (z, predRGB) = model.forward(low, condition: condition, latent: wantLatent, pixels: config.pixelLossActive)
        let target = wantLatent && z != nil ? stopGradient(vae.normalizedCode(high)).asType(.float32) : nil
        if predRGB != nil { stepDecodes += 1 }
        let (total, values) = lossFn.terms(
            predZ: z, targetZ: target,
            predRGB: predRGB, targetRGB: high
        )
        var objective = total
        var logged = values
        if let disc = slot.disc, let predRGB {
            // `total` stays the anchor sum, comparable with runs without GAN; g_adv is logged on its own.
            if slot.ganWeight > 0 {
                let adversarial = disc.generatorLoss(predRGB)
                logged["g_adv"] = adversarial
                objective = objective + adversarial * slot.ganWeight
            }
            slot.fake = stopGradient(predRGB)
        }
        slot.scalars = lossFn.scalars(logged)
        return objective / Float(max(slot.accum, 1))
    }

    private static func validate(
        model: UpscaleNet, vae: MLXVAEEncoder, lossFn: TrainLoss, data: TrainDataset,
        count: Int, batch: Int
    ) throws -> [String: Float] {
        // Fresh cursor from the dataset seed, so every validation measures the same samples.
        let cursor = data.makeCursor()
        var sums: [String: Float] = [:]
        var seen = 0
        var psnrSum: Float = 0
        var ssimSum: Float = 0
        while seen < count {
            let need = min(batch, count - seen)
            let batchData = try cursor.batch(need)
            let (z, rgb) = model.forward(batchData.low, condition: batchData.condition, latent: true, pixels: true)
            let predRGB = rgb!
            let target = z.map { _ in vae.normalizedCode(batchData.high).asType(.float32) }
            let (_, values) = lossFn.terms(
                predZ: z, targetZ: target,
                predRGB: predRGB, targetRGB: batchData.high, metrics: true
            )
            let scalars = lossFn.scalars(values)
            for (name, value) in scalars { sums[name, default: 0] += value * Float(need) }
            psnrSum += TrainLoss.psnr(predRGB, batchData.high) * Float(need)
            if let ms = scalars["ms_ssim"] { ssimSum += (1 - ms) * Float(need) }
            seen += need
        }
        var mean = Dictionary(uniqueKeysWithValues: sums.map { ($0.key, $0.value / Float(seen)) })
        mean["psnr"] = psnrSum / Float(seen)
        mean["ssim"] = ssimSum / Float(seen)
        return mean
    }

    private static func saveCheckpoint(
        db: WhoodeoDB, runID: Int, step: Int, model: UpscaleNet, optimizer: TrainAdamW, disc: PatchDiscriminator?,
        config: TrainConfig, val: [String: Float], pause: Bool, visible: Bool? = nil
    ) throws {
        let rel = String(format: "%@/step-%06d.mlxmodel", config.name, step)
        let package = WhoodeoPaths.modelsDirectory.appendingPathComponent(rel)
        try TrainModel.exportFP16(model: model, to: package, step: step, train: config)
        let optRel = String(format: "%@/step-%06d.optimizer.safetensors", config.name, step)
        let optURL = WhoodeoPaths.modelsDirectory.appendingPathComponent(optRel)
        try optimizer.save(to: optURL)
        try disc?.save(to: PatchDiscriminator.url(forPackage: package))
        _ = try db.insertCheckpoint(
            runID: runID,
            step: step,
            relPath: rel,
            exportDtype: "fp16",
            optimizerPath: optRel,
            valLoss: val["total"].map(Double.init),
            valPSNR: val["psnr"].map(Double.init),
            valSSIM: val["ssim"].map(Double.init),
            visibleInApp: visible ?? (pause ? false : !config.hidden)
        )
        let hidden = !(visible ?? (pause ? false : !config.hidden))
        var mark = ""
        if visible == true { mark = " (auf Anfrage)" }
        else if hidden { mark = " (versteckt)" }
        fputs("checkpoint \(rel)\(mark)\n", stderr)
    }

    private static func installStopHandler() {
        TrainSignals.reset()
        signal(SIGINT, TrainSignals.handleSigint)
        signal(SIGTERM, TrainSignals.handleSigterm)
        signal(SIGUSR1, TrainSignals.handleSigusr1)
    }
}

struct TrainResult {
    var runID: Int
    var lastStep: Int
    var train: [String: Float]
    var val: [String: Float]
    var status: String
}

/// Current micro-batch for the valueAndGrad closure.
private final class BatchSlot: @unchecked Sendable {
    var low: MLXArray?
    var high: MLXArray?
    var condition: MLXArray?
    var accum: Int = 1
    var scalars: [String: Float] = [:]
    /// GAN fine-tune: the discriminator, the current weight of its term (0 in warm-up),
    /// the detached prediction of the last micro-batch, and the power-iteration vectors of the last D pass.
    var disc: PatchDiscriminator?
    var ganWeight: Float = 0
    var fake: MLXArray?
    var discU: [String: MLXArray] = [:]
}

private enum TrainSignals {
    nonisolated(unsafe) static var stop: Int32 = 0
    nonisolated(unsafe) static var checkpoint: Int32 = 0
    nonisolated(unsafe) static var sigint: Int32 = 0

    static var stopRequested: Bool { stop != 0 }

    /// Same first-SIGINT path, used when the app or `whoodeo-train stop` sets `stop_request.<run_id>`.
    static func requestStopFromDB() {
        if stop != 0 { return }
        stop = 1
        let msg: StaticString = "Stop angefordert, beende nach diesem Schritt …\n"
        _ = write(STDERR_FILENO, msg.utf8Start, msg.utf8CodeUnitCount)
    }

    static func takeCheckpoint() -> Bool {
        if checkpoint != 0 {
            checkpoint = 0
            return true
        }
        return false
    }

    static func reset() {
        stop = 0
        checkpoint = 0
        sigint = 0
    }

    static let handleSigint: @convention(c) (Int32) -> Void = { _ in
        if TrainSignals.sigint != 0 {
            _exit(130)
        }
        TrainSignals.sigint = 1
        TrainSignals.stop = 1
        let msg: StaticString = "Stop angefordert, beende nach diesem Schritt … (nochmal Ctrl+C bricht sofort ab)\n"
        _ = write(STDERR_FILENO, msg.utf8Start, msg.utf8CodeUnitCount)
    }

    static let handleSigterm: @convention(c) (Int32) -> Void = { _ in
        TrainSignals.stop = 1
        let msg: StaticString = "Stop angefordert, beende nach diesem Schritt …\n"
        _ = write(STDERR_FILENO, msg.utf8Start, msg.utf8CodeUnitCount)
    }

    static let handleSigusr1: @convention(c) (Int32) -> Void = { _ in
        TrainSignals.checkpoint = 1
        let msg: StaticString = "Checkpoint angefordert\n"
        _ = write(STDERR_FILENO, msg.utf8Start, msg.utf8CodeUnitCount)
    }
}
