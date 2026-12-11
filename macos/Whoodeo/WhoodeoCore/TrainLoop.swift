import Darwin
import Foundation
import MLX

/// From-scratch, fine-tune, and resume training. Writes metrics and FP16 checkpoints the app can load.
enum TrainLoop {
    @discardableResult
    static func run(db: WhoodeoDB, config raw: TrainConfig, resumeID: Int? = nil) throws -> TrainResult {
        var config = try raw.validated()
        config.degrade = try DegradeConfig.install(path: config.degrade, runName: config.name)
        // Freed buffers held for reuse, not the training working set.
        // Default 32 GB; the CLI may already have changed `trainLimit` via --cache-gb.
        MLXCache.useTrainLimit()
        // Resume draws from `seed + step` like the periodic data refresh, so it does not replay the run's first samples.
        let resumeStep = try resumeID.flatMap { try db.latestCheckpoint(runID: $0)?.step } ?? 0
        let stepSeed = config.seed &+ UInt64(resumeStep)
        seed(stepSeed)

        // A fine-tune keeps its parent's val list, so val stays comparable along the tree
        // and the parent's val files never land in training.
        if resumeID == nil, let parentID = config.parentCheckpointID {
            guard let checkpoint = try db.checkpoint(id: parentID), let parentRun = try db.run(id: checkpoint.runID) else {
                throw CLIError("Checkpoint \(parentID) nicht gefunden")
            }
            let source = SourceScan.valListURL(runName: parentRun.name)
            guard FileManager.default.fileExists(atPath: source.path) else {
                throw CLIError("Eltern-Lauf „\(parentRun.name)“ hat keine Val-Liste (Models/\(parentRun.name)/val.txt)")
            }
            let target = SourceScan.valListURL(runName: config.name)
            try FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: target)
            try FileManager.default.copyItem(at: source, to: target)
            fputs("val: Liste von \(parentRun.name) übernommen\n", stderr)
        }

        let scanner = try db.sourceScan()
        var trainData = try TrainDataset(
            scanner: scanner, split: "train", config: config, seed: stepSeed,
            runName: config.name, writeVal: resumeID == nil
        )
        var storedJSON = config.configJSON
        var valConfig = config
        valConfig.cropSize = nil
        let valData = try TrainDataset(
            scanner: scanner, split: "val", config: valConfig, seed: config.seed, runName: config.name
        )
        let valFrames = ValPreview.Frames(data: valData, count: config.valCount)
        var prefetch: TrainPrefetcher?
        if config.workers > 0 {
            prefetch = trainData.prefetcher(workers: config.workers, batch: config.batch)
            fputs("prefetch \(config.workers) Worker, Degradierung on the fly (\(config.degrade))\n", stderr)
        } else {
            prefetch = nil
            fputs("prefetch aus, Degradierung on the fly (\(config.degrade))\n", stderr)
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
            if config.decayStart > 0, startStep >= config.decayStart + max(config.decaySteps, 1) {
                throw CLIError("Lauf \(run.name) hat den Decay bereits beendet (Schritt \(startStep))")
            }
            if config.steps > 0, config.steps <= startStep {
                throw CLIError("Lauf \(run.name) steht schon bei Schritt \(startStep); steps ist die Gesamtzahl des Laufs und muss größer sein")
            }
            storedJSON = config.configJSON(mergingInto: run.configJSON)
            try db.updateRunConfig(runID, configJSON: storedJSON, cropSize: config.cropSize)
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
        try recordSources(db: db, runID: runID, step: startStep, train: trainData.count, val: valData.count)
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
        optimizer.prepare(keys: keys, params: keys.map { model.p[$0]! })
        if let disc { disc.optimizer.prepare(keys: disc.keys, params: disc.keys.map { disc.p[$0]! }) }
        // Everything a step reads and writes, as in MLX's compiled training loop:
        // G weights, D weights, vectors and optimizer, G optimizer, random state. Listed afresh on every call.
        let state = TrainState {
            keys.map { model.p[$0]! } + (disc?.innerState() ?? []) + optimizer.innerState()
                + MLXRandom.globalState.innerState()
        }
        // One step function per GAN weight (0 in the D warm-up, then w), each traced once by `compile`.
        var stepFunctions: [Float: (run: ([MLXArray]) -> [MLXArray], layout: StepLayout)] = [:]

        var lastTrain: [String: Float] = [:]
        var lastVal: [String: Float] = [:]
        /// Step of `lastVal`; a checkpoint carries val scores only from its own step.
        var valStep = -1
        /// SIGINT, `whoodeo-train stop` or the app: all end in `TrainSignals.stopRequested`.
        let stopNow = {
            if !TrainSignals.stopRequested, try db.hasStopRequest(runID: runID) {
                TrainSignals.requestStopFromDB()
            }
            return TrainSignals.stopRequested
        }
        var ran = startStep
        var status = "finished"

        let bound: String
        if config.schedule == "wsd" {
            bound = config.steps > 0 ? "bis Schritt \(config.steps) (wsd, Decay endet dort)" : "ohne festes Ende (wsd)"
        } else {
            bound = "bis Schritt \(config.steps)"
        }
        fputs(
            "train \(bound)  batch \(config.batch) × accum \(config.gradAccum)  lr \(config.learningRate)  dtype \(config.dtype)  compile \(compileSteps ? "an" : "aus")\n",
            stderr
        )
        if config.schedule == "wsd", config.decayStart > 0 {
            fputs("decay läuft: ab Schritt \(config.decayStart + 1), \(config.decaySteps) Schritte\n", stderr)
        }

        var step = startStep
        step: while true {
            if config.schedule == "wsd" {
                if config.decayStart > 0, step >= config.decayStart + config.decaySteps { break }
                if config.steps > 0, step >= config.steps { break }
            } else if step >= config.steps {
                break
            }
            step += 1
            let t0 = Date()
            if config.schedule == "wsd", config.decayStart == 0 {
                try startWSDDecayIfNeeded(db: db, runID: runID, config: &config, json: &storedJSON, completed: step - 1)
            }
            // The GAN term reaches the model once the discriminator has had its warm-up steps.
            let ganWeight = disc.map { $0.optimizer.step >= config.dWarmup ? config.ganWeight : 0 } ?? 0
            if config.schedule == "cosine" || config.schedule == "wsd" {
                optimizer.learningRate = config.learningRate(at: step)
            }
            var batches: [MLXArray] = []
            let tData = Date()
            for _ in 0..<config.gradAccum {
                let data = try prefetch?.next() ?? trainData.batch(config.batch)
                batches += [data.low, data.high, data.condition]
            }
            let dataWait = Date().timeIntervalSince(tData)
            let (stepFunction, layout) = stepFunctions[ganWeight] ?? {
                let layout = StepLayout()
                let f = trainStep(
                    model: model, frozen: frozen, keys: keys, optimizer: optimizer, vae: vae, lossFn: lossFn,
                    disc: disc, ganWeight: ganWeight, accum: config.gradAccum, layout: layout
                )
                if compileSteps {
                    // Index arrays for SPyNet/warps and VAE pad, evaluated before the trace
                    // (same idea as the discriminator blur kernel).
                    if model is MLXAlignModel { MLXAlignModel.prepare(low: batches[0]) }
                    preparePadTo(batches[1], MLXVAEEncoder.factor)
                }
                let made = (run: compileSteps ? compile(inputs: [state], outputs: [state], f) : f, layout: layout)
                stepFunctions[ganWeight] = made
                return made
            }()
            let out = stepFunction(batches)
            eval(out + state.innerState())
            let values = zip(layout.names, out).map { ($0, $1.item(Float.self)) }
            let accumScalars = Dictionary(uniqueKeysWithValues: values)
            if !(accumScalars["objective"] ?? 0).isFinite {
                try db.updateRunStatus(runID, status: "failed", finished: true)
                throw CLIError("NaN oder Inf im Loss bei Schritt \(step)")
            }
            if let dLoss = accumScalars["d_loss"], !dLoss.isFinite {
                try db.updateRunStatus(runID, status: "failed", finished: true)
                throw CLIError("NaN oder Inf im Diskriminator bei Schritt \(step)")
            }
            if layout.decodes { stepDecodes += config.gradAccum }
            lastTrain = accumScalars.filter { $0.key != "objective" }
            let elapsed = Date().timeIntervalSince(t0)
            lastTrain["seconds"] = Float(elapsed)
            lastTrain["data_wait"] = Float(dataWait)
            lastTrain["lr"] = optimizer.learningRate
            if config.trainSpynet {
                lastTrain["spynet_lr"] = optimizer.learningRate * config.spynetLrScale
            }
            lastTrain.merge(memoryMetrics()) { $1 }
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
                line += String(format: "  %.2fs (Daten %.2fs)  ", elapsed, dataWait) + memoryText(lastTrain) + "\n"
                fputs(line, stderr)
            }

            let decayDone = config.schedule == "wsd" && config.decayStart > 0 && step >= config.decayStart + config.decaySteps
            let atEnd = config.schedule == "wsd"
                ? (decayDone || (config.steps > 0 && step >= config.steps))
                : step >= config.steps
            let doVal = config.valEvery > 0 && step % config.valEvery == 0
            let doSave = (config.saveEvery > 0 && step % config.saveEvery == 0) || decayDone
            let requested = try TrainSignals.takeCheckpoint() || db.consumeCheckpointRequest(runID: runID)
            _ = try stopNow()
            // Pick up sources enabled since the last scan. The new prefetcher fills its queue while the
            // validation or checkpoint runs, so the next steps do not wait for a cold start. The val set stays.
            if !atEnd, !TrainSignals.stopRequested, doVal || doSave || requested {
                refreshTrainingData(
                    db: db, runID: runID, config: config, step: step,
                    trainData: &trainData, prefetch: &prefetch, valCount: valData.count
                )
            }
            if doVal, let values = try validate(
                model: model, vae: vae, lossFn: lossFn, frames: valFrames, runName: config.name, step: step, stop: stopNow
            ) {
                lastVal = values
                valStep = step
                try db.insertMetrics(runID: runID, step: step, split: "val", values: lastVal.mapValues { Double($0) })
                fputs(
                    String(
                        format: "  val  loss %.4f  psnr %.2f  ssim %.4f  bias %+.2f  ",
                        lastVal["total"] ?? 0, lastVal["psnr"] ?? 0, lastVal["ssim"] ?? 0, lastVal["bias"] ?? 0
                    ) + memoryText(lastVal) + "\n",
                    stderr
                )
            }
            // A stop or a requested checkpoint saves right away; its val scores are those of this step, if any.
            if doSave || TrainSignals.stopRequested || requested || atEnd {
                if !doVal, doSave || atEnd, let values = try validate(
                    model: model, vae: vae, lossFn: lossFn, frames: valFrames, runName: config.name, step: step, stop: stopNow
                ) {
                    lastVal = values
                    valStep = step
                }
                try saveCheckpoint(
                    db: db, runID: runID, step: step, model: model, optimizer: optimizer, disc: disc,
                    config: config, val: valStep == step ? lastVal : [:],
                    pause: TrainSignals.stopRequested && !atEnd && !requested,
                    visible: requested ? true : nil
                )
            }
            ran = step
            if atEnd {
                status = "finished"
                if decayDone {
                    fputs("decay fertig nach Schritt \(step)\n", stderr)
                }
                break step
            }
            if TrainSignals.stopRequested {
                status = "paused"
                try db.updateRunStatus(runID, status: "paused", finished: false)
                try db.clearStopRequest(runID: runID)
                fputs("pausiert nach Schritt \(step)\n", stderr)
                break step
            }
        }

        if status == "finished" {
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

    /// Off with `whoodeo-train --no-compile`: the same step runs eagerly, op by op.
    nonisolated(unsafe) static var compileSteps = true

    /// One training step in the shape of MLX's compiled training loop: arguments are the batches of
    /// all micro-batches (low, high, condition each), the weights and optimizers are state that the step
    /// reads and updates. Per micro-batch G's loss and gradients, then (with GAN) D's on the detached
    /// prediction, both against the weights before the step; after the last one D and G are updated.
    /// Returns the logged scalars named in `layout.names`, averaged over the micro-batches
    /// (`objective` is what G minimized, for the NaN check).
    /// Frozen weights, the VAE and VGG are constants of the trace.
    static func trainStep(
        model: UpscaleNet, frozen: [String: MLXArray], keys: [String], optimizer: TrainAdamW,
        vae: MLXVAEEncoder, lossFn: TrainLoss, disc: PatchDiscriminator?, ganWeight: Float, accum: Int,
        layout: StepLayout
    ) -> ([MLXArray]) -> [MLXArray] {
        let scale = Float(max(accum, 1))
        let vectorKeys = disc?.u.keys.sorted() ?? []
        func setWeights(_ arrays: [MLXArray]) {
            var merged = frozen
            for (key, array) in zip(keys, arrays) { merged[key] = array }
            model.replaceWeights(merged)
        }
        return { batches in
            var params = keys.map { model.p[$0]! }
            let dParams = disc.map { disc in disc.keys.map { disc.p[$0]! } } ?? []
            var grads: [MLXArray]?
            var dGrads: [MLXArray]?
            var vectors: [String: MLXArray] = [:]
            var sums: [String: MLXArray] = [:]
            func add(_ name: String, _ value: MLXArray) {
                sums[name] = sums[name].map { $0 + value / scale } ?? value / scale
            }
            for index in 0 ..< accum {
                let (low, high, condition) = (batches[3 * index], batches[3 * index + 1], batches[3 * index + 2])
                var names: [String] = []
                let generator = valueAndGrad({ arrays -> [MLXArray] in
                    setWeights(arrays)
                    let config = lossFn.config
                    // The target latent is only needed for the latent term, the decode only for pixel terms.
                    let wantLatent = config.latentWeight > 0
                    let (z, predRGB) = model.forward(low, condition: condition, latent: wantLatent, pixels: config.pixelLossActive)
                    let target = wantLatent && z != nil ? stopGradient(vae.normalizedCode(high)).asType(.float32) : nil
                    layout.decodes = predRGB != nil
                    var (objective, logged) = lossFn.terms(predZ: z, targetZ: target, predRGB: predRGB, targetRGB: high)
                    // `total` stays the anchor sum, comparable with runs without GAN; g_adv is logged on its own.
                    if let disc, let predRGB, ganWeight > 0 {
                        let adversarial = disc.generatorLoss(predRGB)
                        logged["g_adv"] = adversarial
                        objective = objective + adversarial * ganWeight
                    }
                    logged["objective"] = objective
                    names = logged.keys.sorted()
                    let fake = predRGB.map { stopGradient($0) } ?? MLXArray(Float(0))
                    return [objective / scale, fake] + names.map { logged[$0]! }
                }, argumentNumbers: Array(keys.indices))
                let (values, g) = generator(params)
                setWeights(params)
                grads = grads.map { zip($0, g).map { $0 + $1 } } ?? g
                for (name, value) in zip(names, values[2...]) { add(name, value) }

                if let disc {
                    let fake = values[1]
                    let discriminator = valueAndGrad({ arrays -> [MLXArray] in
                        let weights = Dictionary(uniqueKeysWithValues: zip(disc.keys, arrays))
                        let result = disc.loss(real: high, fake: fake, weights: weights)
                        return [result.loss, result.real, result.fake] + vectorKeys.map { result.u[$0]! }
                    }, argumentNumbers: Array(disc.keys.indices))
                    let (d, g) = discriminator(dParams)
                    vectors = Dictionary(uniqueKeysWithValues: zip(vectorKeys, d[3...]))
                    dGrads = dGrads.map { zip($0, g).map { $0 + $1 / scale } } ?? g.map { $0 / scale }
                    add("d_loss", d[0])
                    add("d_real", d[1])
                    add("d_fake", d[2])
                }
            }
            disc?.update(grads: dGrads!, u: vectors)
            optimizer.update(keys: keys, params: &params, grads: grads!)
            setWeights(params)
            layout.names = sums.keys.sorted()
            return layout.names.map { sums[$0]! }
        }
    }

    /// The same `--val-count` whole frames every time: loss, PSNR, SSIM, and a picture of each.
    /// Also MLX memory (`mem_*`, GB) with the validation peak; the peak counter starts over afterwards.
    /// Nil when a stop came in during the validation.
    private static func validate(
        model: UpscaleNet, vae: MLXVAEEncoder, lossFn: TrainLoss, frames: ValPreview.Frames,
        runName: String, step: Int, stop: () throws -> Bool
    ) throws -> [String: Float]? {
        let values = try ValPreview.run(
            runName: runName, step: step, model: model, vae: vae, frames: frames, lossFn: lossFn, stop: stop
        )
        return values?.merging(memoryMetrics()) { $1 }
    }

    /// Active, cache, and peak MLX memory in GB; resets the peak so each value covers one step or one validation.
    static func memoryMetrics() -> [String: Float] {
        let gb = { (bytes: Int) in Float(Double(bytes) / 1_073_741_824) }
        let values = [
            "mem_active": gb(Memory.activeMemory),
            "mem_cache": gb(Memory.cacheMemory),
            "mem_peak": gb(Memory.peakMemory),
        ]
        Memory.peakMemory = 0
        return values
    }

    static func memoryText(_ values: [String: Float]) -> String {
        String(format: "mem %.1f/%.1f/%.1f GB", values["mem_active"] ?? 0, values["mem_cache"] ?? 0, values["mem_peak"] ?? 0)
    }

    /// The source counts of a scan as metric `sources` (train and val split), for the app.
    private static func recordSources(db: WhoodeoDB, runID: Int, step: Int, train: Int, val: Int) throws {
        try db.insertMetrics(runID: runID, step: step, split: "train", values: ["sources": Double(train)])
        try db.insertMetrics(runID: runID, step: step, split: "val", values: ["sources": Double(val)])
    }

    /// Scans the dataset root again before a validation or checkpoint (same filters as at the start, including the
    /// window length). A failure keeps the previous data and does not stop the run. The val set is not rebuilt.
    /// The new sampler starts from `seed + step` so the first clips are not immediately repeated (resume does the same).
    private static func refreshTrainingData(
        db: WhoodeoDB, runID: Int, config: TrainConfig, step: Int,
        trainData: inout TrainDataset, prefetch: inout TrainPrefetcher?, valCount: Int
    ) {
        do {
            let previous = trainData
            let fresh = try TrainDataset(
                scanner: previous.scanner, split: "train", config: config, seed: config.seed &+ UInt64(step), log: false,
                runName: config.name
            )
            let next = config.workers > 0
                ? fresh.prefetcher(workers: config.workers, batch: config.batch)
                : nil
            let old = prefetch
            trainData = fresh
            prefetch = next
            old?.cancel()
            if let line = fresh.changeLog(since: previous) {
                fputs(line + "\n", stderr)
            }
            try recordSources(db: db, runID: runID, step: step, train: fresh.count, val: valCount)
        } catch {
            fputs("Warnung: Trainingsdaten nicht aktualisiert: \(error.localizedDescription)\n", stderr)
        }
    }

    /// Starts the WSD decay when requested or when a step limit is close enough that the decay ends there.
    private static func startWSDDecayIfNeeded(
        db: WhoodeoDB, runID: Int, config: inout TrainConfig, json: inout String, completed: Int
    ) throws {
        let requested = try db.consumeDecayRequest(runID: runID)
        if requested == nil, config.steps <= 0 { return }
        if requested == nil {
            let want = config.decaySteps > 0 ? config.decaySteps : TrainConfig.defaultDecaySteps(afterSteps: completed)
            if config.steps - completed > want { return }
        }
        config.beginDecay(after: completed, requested: requested ?? 0)
        json = config.configJSON(mergingInto: json)
        try db.updateRunConfig(runID, configJSON: json, cropSize: config.cropSize)
        fputs(
            "decay ab Schritt \(config.decayStart + 1), \(config.decaySteps) Schritte, lr \(TrainParameterSpec.floatText(config.learningRate)) → 0\n",
            stderr
        )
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

    static func installStopHandler() {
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

/// Names of a training step's outputs and whether it decoded pixels; set while it runs or is traced.
/// State list for `compile(inputs:outputs:)`, read afresh on every call (weights are replaced, not mutated).
struct TrainState: Updatable {
    let arrays: () -> [MLXArray]
    func innerState() -> [MLXArray] { arrays() }
}

final class StepLayout {
    var names: [String] = []
    var decodes = false
}

enum TrainSignals {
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
