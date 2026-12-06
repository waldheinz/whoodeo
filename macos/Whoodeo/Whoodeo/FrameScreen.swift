import AppKit
import AVFoundation
import CoreMedia
import os

/// Which picture the screen shows: the upscale, the original, or the upscale of the comparison model.
nonisolated enum ScreenSource: Sendable {
    case upscale, original, comparison
}

/// The sound of a film for the screen: one track of the file, and where the first picture sits in file time.
nonisolated struct Sound: Sendable {
    let url: URL
    let track: AudioFacts
    let origin: Double
}

/// What the screen can show for one film, timed on the film clock: the stored upscale when there
/// is a model, the decoded original, and the stored upscale of a comparison model.
nonisolated struct Reel: Sendable {
    let pictures: Pictures?
    let originals: Originals?
    /// The comparison model's pictures. The session computes a missing frame before showing it.
    let comparison: Pictures?
    /// Mean rate; only sizes the clock's observer period. Frame times are `starts`.
    let fps: Double
    /// Start of every frame on the film clock, from zero, and the end of the last: `count + 1` entries.
    let starts: [CMTime]
    let count: Int
    /// Nil for a silent film.
    let sound: Sound?

    func has(_ frame: Int, source: ScreenSource) -> Bool {
        guard frame >= 0, frame < count else { return false }
        switch source {
        case .upscale: return pictures?.contains(frame) == true
        case .original: return originals != nil
        case .comparison: return comparison?.contains(frame) == true
        }
    }

    func sample(_ frame: Int, source: ScreenSource) throws -> CMSampleBuffer {
        let time = Self.time(frame, starts: starts)
        let duration = CMTimeSubtract(Self.time(frame + 1, starts: starts), time)
        switch source {
        case .original:
            guard let originals else { throw CLIError("Original fehlt") }
            return try originals.sample(at: frame, time: time, duration: duration)
        case .comparison:
            guard let comparison else { throw CLIError("Vergleichsmodell fehlt") }
            return try comparison.sample(at: frame, time: time, duration: duration)
        case .upscale:
            guard let pictures else { throw CLIError("Bilder fehlen") }
            return try pictures.sample(at: frame, time: time, duration: duration)
        }
    }

    /// Where a frame starts. A frame past the end starts at the end.
    static func time(_ frame: Int, starts: [CMTime]) -> CMTime {
        guard !starts.isEmpty else { return .zero }
        return starts[min(max(frame, 0), starts.count - 1)]
    }

    /// The frame on screen at `time`: the last one that has started. Within `count`.
    static func frame(at time: CMTime, starts: [CMTime], count: Int, tolerance: Double) -> Int {
        let seconds = time.seconds + tolerance
        var low = 0
        var high = min(count, starts.count)
        while low < high {
            let middle = (low + high) / 2
            if starts[middle].seconds <= seconds { low = middle + 1 } else { high = middle }
        }
        return min(max(low - 1, 0), max(count - 1, 0))
    }
}

/// The low-res film at its own size. It has its own reader, so it never waits for the model queue.
/// With a frame map it shows the same kept frames as the upscale.
nonisolated final class Originals: @unchecked Sendable {
    private let url: URL
    private let map: FrameMap?
    private let fields: Int
    private let lock = NSLock()
    private var film: Film?

    /// With `fields` 2 both pictures of a frame show its original.
    init(url: URL, map: FrameMap? = nil, fields: Int = 1) {
        self.url = url
        self.map = map
        self.fields = fields
    }

    /// One original frame as 16-bit RGB, tagged BT.709 like the cache. The layer scales it.
    func sample(at index: Int, time: CMTime, duration: CMTime) throws -> CMSampleBuffer {
        lock.lock()
        defer { lock.unlock() }
        if film == nil { film = try Film.open(url, map: map, fields: fields) }
        let decoded = try film!.decode(at: index)
        let buffer = try Pixels.rgba16(decoded.rgb, width: decoded.width, height: decoded.height)
        PictureSample.tag(buffer)
        return try PictureSample.make(buffer, time: time, duration: duration)
    }
}

/// The only way the picture reaches the screen. Stills and playback both go through the system
/// video display: a still is one sample, playback a stream on a clock. The layer decodes ProRes
/// and scales the picture. It shows one source at a time, the upscale, the original or the comparison;
/// switching flushes and feeds the other source from the frame on screen.
/// The clock waits until the renderer has decoded a cushion. A realtime clock that starts
/// earlier drops frames that are already late and still advances at the film's speed.
@MainActor
final class FrameScreen {
    enum Event {
        case show(Int)
        case needs(Int)
        case ended
        case failed(String)
    }

    private let host = VideoHost()
    private let display = AVSampleBufferDisplayLayer()
    private let synchronizer = AVSampleBufferRenderSynchronizer()
    private var receiver: AVSampleBufferVideoRenderer.Receiver?
    /// The sound rides on the same clock as the picture. It is attached only while the film has sound:
    /// an attached renderer without samples would keep the clock from starting.
    private var speaker = AVSampleBufferAudioRenderer()
    private var soundReceiver: AVSampleBufferAudioRenderer.Receiver?
    private var soundFeed: Task<Void, Never>?
    private var observer: Any?
    private var feed: Task<Void, Never>?
    nonisolated private let tokenLock = OSAllocatedUnfairLock(initialState: 0)
    nonisolated private let cursorLock = OSAllocatedUnfairLock(initialState: FeedCursor())
    nonisolated private let failures = OSAllocatedUnfairLock(initialState: 0)
    private weak var view: PictureView?
    private var onEvent: ((Event) -> Void)?
    private var playing = false
    private var soundFailed = false
    private var reel: Reel?
    /// The original or the comparison instead of the upscale, while the mouse button is down.
    private(set) var source = ScreenSource.upscale
    /// The still on screen, or where playback started.
    private var frame = 0
    private var clockStarted = false
    /// Ignore timebase callbacks until they land on this play. A seek leaves the old time in place
    /// until setRate applies, and that stale time would pause the new clock.
    private var awaitingAnchor = false
    private var holding = false
    private var fps = 25.0
    private var starts: [CMTime] = []
    private var count = 0
    private var startIndex = 0
    private var enqueued = 0
    private var lastShown = 0
    private var grade = ColorGrade.neutral

    func attach(to view: PictureView) {
        self.view = view
        if host.superview !== view {
            view.addSubview(host)
        }
        // A pinch scales the video layer past the edges of its views until the fingers lift.
        view.clipsToBounds = false
        host.clipsToBounds = false
        if display.superlayer == nil {
            host.wantsLayer = true
            host.layer?.backgroundColor = nil
            host.layer?.isOpaque = false
            display.videoGravity = .resize
            display.actions = [
                "bounds": NSNull(),
                "position": NSNull(),
                "frame": NSNull(),
                "transform": NSNull(),
                "hidden": NSNull(),
                "contents": NSNull(),
                "opacity": NSNull(),
            ]
            host.layer?.addSublayer(display)
        }
        if receiver == nil {
            receiver = synchronizer.sampleBufferReceiver(adding: display.sampleBufferRenderer)
            synchronizer.delaysRateChangeUntilHasSufficientMediaData = true
        }
        layout(in: view.bounds)
        updateScale()
        setSharp(view.sharp)
        applyGrade()
    }

    private func attachSound(_ wanted: Bool) {
        if wanted, soundReceiver == nil {
            // A renderer of its own each time: a removal runs in the background and must not meet the next attach.
            speaker = AVSampleBufferAudioRenderer()
            soundReceiver = synchronizer.sampleBufferReceiver(adding: speaker)
        } else if !wanted, let old = soundReceiver {
            soundReceiver = nil
            let synchronizer = synchronizer
            Task { _ = await synchronizer.removeReceiver(old, at: .invalid) }
        }
    }

    /// Light and color over whatever the screen shows, stills and playback alike. Core Animation
    /// renders the filters, so moving a slider never touches the frames or the cache.
    func setGrade(_ next: ColorGrade) {
        guard next != grade else { return }
        grade = next
        applyGrade()
    }

    private func applyGrade() {
        host.layerUsesCoreImageFilters = true
        host.layer?.filters = grade.isNeutral ? nil : grade.filters()
    }

    func layout(in bounds: CGRect) {
        guard host.frame != bounds || display.bounds.size != bounds.size else { return }
        // The video layer is a plain sublayer: without this every frame change starts its own
        // implicit animation, which lags behind and fights a window or panel animation.
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        host.frame = bounds
        // Bounds and position, not frame: they stay valid while a pinch transform is on the layer.
        display.bounds = CGRect(origin: .zero, size: bounds.size)
        display.position = CGPoint(x: bounds.width / 2, y: bounds.height / 2)
        CATransaction.commit()
        updateScale()
    }

    /// During a pinch the stage moves and scales the picture as one GPU transform instead of
    /// laying out views on every step. `target` is where the picture goes, in `stage` coordinates.
    /// Nil drops the transform; the caller sets the real frame in the same transaction.
    func setLiveFrame(_ target: CGRect?, from stage: NSView) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let box = host.bounds
        if let target, box.width > 0, box.height > 0 {
            let shown = host.convert(target, from: stage)
            display.setAffineTransform(
                CGAffineTransform(translationX: shown.midX - box.midX, y: shown.midY - box.midY)
                    .scaledBy(x: shown.width / box.width, y: shown.height / box.height)
            )
        } else {
            display.setAffineTransform(.identity)
        }
        CATransaction.commit()
    }

    func updateScale() {
        let scale = view?.window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2
        if host.layer?.contentsScale != scale {
            host.layer?.contentsScale = scale
        }
        if display.contentsScale != scale {
            display.contentsScale = scale
        }
    }

    func setSharp(_ sharp: Bool) {
        let filter: CALayerContentsFilter = sharp ? .nearest : .linear
        display.magnificationFilter = filter
        display.minificationFilter = filter
    }

    /// Switch the source at the frame on screen. Playback keeps running.
    /// `reel` is the current one; the comparison may have been chosen after this picture went up.
    func setSource(_ next: ScreenSource, reel current: Reel) {
        guard next != source else { return }
        source = next
        guard reel != nil else { return }
        reel = current
        if playing {
            start(at: currentFrame(), keepPicture: true)
        } else {
            show(frame, reel: current)
        }
    }

    /// One frame as a still, from `source` when given. A frame the source does not have leaves the picture as it is.
    func show(_ index: Int, reel: Reel, source next: ScreenSource? = nil) {
        if let next { source = next }
        shutdownFeed()
        self.reel = reel
        fps = max(reel.fps, 1)
        starts = reel.starts
        count = reel.count
        frame = index
        guard reel.has(index, source: source), let receiver else { return }
        let token = invalidate()
        let source = source
        synchronizer.setRate(0, time: mediaTime(index))
        let previous = feed
        let previousSound = soundFeed
        let soundReceiver = soundReceiver
        feed = Task.detached {
            await previous?.value
            await previousSound?.value
            guard let sample = try? reel.sample(index, source: source) else { return }
            Self.displayImmediately(sample)
            await receiver.flush(removingDisplayedImage: false)
            soundReceiver?.flush()
            guard self.tokenMatches(token) else { return }
            _ = try? await receiver.enqueue(CMReadySampleBuffer<CMSampleBuffer.DynamicContent>(unsafeBuffer: sample))
        }
    }

    /// Start playback at `index`. Samples use film time, not the order they were stored.
    func play(from index: Int, reel: Reel, on event: @escaping (Event) -> Void) {
        onEvent = event
        self.reel = reel
        start(at: index, keepPicture: false)
    }

    /// Stop the clock and return the frame on screen. The picture stays.
    func pause() -> Int {
        guard playing else { return frame }
        let shown = currentFrame()
        shutdownFeed()
        frame = shown
        return shown
    }

    /// Seek and step. The picture stays until the next still replaces it.
    func yield() {
        guard playing else { return }
        frame = currentFrame()
        shutdownFeed()
    }

    /// Drop the picture. Used when the film or the model goes away.
    func stop() {
        shutdownFeed()
        reel = nil
        let receiver = receiver
        let soundReceiver = soundReceiver
        let previous = feed
        let previousSound = soundFeed
        feed = Task { @MainActor in
            await previous?.value
            await previousSound?.value
            await receiver?.flush(removingDisplayedImage: true)
            soundReceiver?.flush()
        }
    }

    /// The frame the clock is on. Before the clock runs, the first frame of this play.
    private func currentFrame() -> Int {
        guard playing, clockStarted else { return startIndex }
        let raw = frameIndex(synchronizer.currentTime())
        return min(max(raw, startIndex), max(enqueued - 1, startIndex))
    }

    private func start(at index: Int, keepPicture: Bool) {
        shutdownFeed()
        guard let reel, let receiver else {
            onEvent?(.failed("Die Video-Anzeige fehlt."))
            return
        }
        fps = max(reel.fps, 1)
        starts = reel.starts
        count = reel.count
        frame = index
        startIndex = index
        lastShown = index
        enqueued = index
        failures.withLock { $0 = 0 }
        cursorLock.withLock { $0.reset() }
        attachSound(reel.sound != nil)
        speaker.isMuted = false
        speaker.volume = 1
        soundFailed = false
        if reel.sound == nil {
            Log.play.info("Film ohne Tonspur, Wiedergabe bleibt stumm")
        }
        playing = true
        display.preventsDisplaySleepDuringVideoPlayback = true
        // The first sample shows as soon as it is decoded; the clock starts after the cushion.
        synchronizer.setRate(0, time: mediaTime(index))
        let token = invalidate()
        cursorLock.withLock { state in
            state.token = token
            state.next = index
            state.wake = true
            state.signaled = false
        }
        let source = source
        let previous = feed
        let previousSound = soundFeed
        let soundReceiver = soundReceiver
        feed = Task { @MainActor in
            await previous?.value
            await previousSound?.value
            // Drop the queued samples. A seek also drops the picture, or it flashes the old frame.
            await receiver.flush(removingDisplayedImage: !keepPicture)
            soundReceiver?.flush()
            guard self.tokenMatches(token), self.playing else { return }
            self.installObserver()
            let screen = self
            self.feed = Task.detached {
                await screen.read(token: token, receiver: receiver, reel: reel, source: source, from: index)
            }
            if let soundReceiver, let sound = reel.sound {
                self.soundFeed = Task.detached {
                    await screen.readSound(token: token, receiver: soundReceiver, reel: reel, sound: sound, from: index)
                }
            }
        }
    }

    private func shutdownFeed() {
        playing = false
        clockStarted = false
        awaitingAnchor = false
        holding = false
        synchronizer.rate = 0
        display.preventsDisplaySleepDuringVideoPlayback = false
        _ = invalidate()
        feed?.cancel()
        soundFeed?.cancel()
        if let observer {
            synchronizer.removeTimeObserver(observer)
            self.observer = nil
        }
    }

    private func invalidate() -> Int {
        tokenLock.withLock { value in
            value += 1
            return value
        }
    }

    private nonisolated func tokenMatches(_ token: Int) -> Bool {
        tokenLock.withLock { $0 == token }
    }

    private func installObserver() {
        if let observer {
            synchronizer.removeTimeObserver(observer)
            self.observer = nil
        }
        let interval = CMTime(seconds: 1 / fps, preferredTimescale: 600)
        observer = synchronizer.addPeriodicTimeObserver(forInterval: interval, queue: .main) { [weak self] time in
            MainActor.assumeIsolated {
                self?.consider(time)
            }
        }
    }

    private func thin(_ next: Int) -> Bool {
        next >= count || reel?.has(next, source: source) != true
    }

    /// Wait for decoded ProRes before the clock runs. Originals arrive decoded already.
    private func preroll(_ next: Int) -> Bool {
        source != .original && !thin(next)
    }

    private func startClock() {
        guard playing, !clockStarted else { return }
        enqueued = cursorLock.withLock { $0.next }
        clockStarted = true
        awaitingAnchor = true
        // A gap has nothing more to preroll. A cached span waits until the renderer has decoded enough.
        synchronizer.delaysRateChangeUntilHasSufficientMediaData = preroll(enqueued)
        synchronizer.setRate(1, time: mediaTime(startIndex))
        cursorLock.withLock { $0.wake = false }
    }

    /// The sound follows the clock, but at a clearly slower speed it would only stutter: it is muted below this.
    private static let slowestSound: Float = 0.9

    private func setPlayRate(_ rate: Float) {
        synchronizer.rate = rate
        speaker.isMuted = rate < Self.slowestSound
    }

    /// Continues after a gap. A cached span waits for decoded media; a gap starts on the frame in hand.
    private func resumeTiming() {
        enqueued = cursorLock.withLock { $0.next }
        holding = false
        synchronizer.delaysRateChangeUntilHasSufficientMediaData = preroll(enqueued)
        setPlayRate(pacedRate(ahead: enqueued - lastShown))
        cursorLock.withLock { $0.wake = false }
    }

    /// The clock's speed. In the cache it is the film's. At the upscaler's edge it follows the rate the
    /// frames come in, so they show evenly instead of waiting and then showing a pair at once. A buffer
    /// of three frames is the aim: more ahead speeds the clock up a little, less slows it down. The pull is weak: a pair arriving at once
    /// moves `ahead` by two, and the speed should not follow that.
    private func pacedRate(ahead: Int) -> Float {
        let supply = cursorLock.withLock { $0.supply(now: ProcessInfo.processInfo.systemUptime) }
        guard let supply else { return 1 }
        let correction = min(1.3, max(0.7, 1 + 0.03 * Double(ahead - 3)))
        return Float(min(1, max(0.05, supply / fps * correction)))
    }

    /// The speed of the clock, 1 at the film's rate. 0 while it waits.
    var clockRate: Double { Double(synchronizer.rate) }

    private func consider(_ time: CMTime) {
        guard playing, clockStarted else { return }
        noteSpeakerFailure()
        let end = mediaTime(count)
        if CMTimeCompare(time, end) >= 0 {
            onEvent?(.ended)
            return
        }
        if CMTimeCompare(time, mediaTime(startIndex)) < 0 { return }
        enqueued = cursorLock.withLock { $0.next }
        let raw = frameIndex(time)
        if awaitingAnchor {
            guard raw >= startIndex, raw <= max(enqueued, startIndex) else { return }
            awaitingAnchor = false
        }
        let shown = enqueued > startIndex ? min(raw, max(enqueued - 1, startIndex)) : startIndex
        lastShown = shown
        onEvent?(.show(shown))
        if synchronizer.rate > 0 {
            let target = pacedRate(ahead: enqueued - raw)
            if abs(synchronizer.rate - target) > 0.02 { setPlayRate(target) }
        }
        if raw >= enqueued, enqueued < count {
            if synchronizer.rate > 0 {
                synchronizer.rate = 0
                holding = true
                cursorLock.withLock { $0.wake = true }
            }
            onEvent?(.needs(enqueued))
        }
    }

    /// The feed calls this when the clock still needs a nudge. The enqueue loop itself does not wait for the main actor.
    private func applyCursor(_ token: Int) {
        guard tokenMatches(token), playing else { return }
        let next = cursorLock.withLock { state -> Int in
            state.signaled = false
            return state.next
        }
        guard next >= enqueued else { return }
        enqueued = next
        let cushion = next - startIndex
        let blocked = thin(next)
        // The renderer queues only a few decoded originals, fewer than the ProRes cushion.
        let wanted = source == .original ? 2 : 8
        if !clockStarted, cushion >= wanted || (blocked && cushion >= 1) {
            startClock()
        } else if holding, next > lastShown {
            resumeTiming()
        }
    }

    private func noteSpeakerFailure() {
        guard !soundFailed, soundReceiver != nil, speaker.status == .failed else { return }
        soundFailed = true
        let message = speaker.error?.localizedDescription ?? "fehlgeschlagen"
        Log.play.error("Ton-Renderer: \(message, privacy: .public)")
    }

    private func mediaTime(_ frame: Int) -> CMTime {
        Reel.time(frame, starts: starts)
    }

    private func frameIndex(_ time: CMTime) -> Int {
        guard time.isValid, !starts.isEmpty else { return startIndex }
        return Reel.frame(at: time, starts: starts, count: count, tolerance: 0.001 / fps)
    }

    private func fail(_ message: String, token: Int) {
        guard tokenMatches(token), playing else { return }
        onEvent?(.failed(message))
    }

    /// Off the main actor. `enqueue` waits until the display wants another sample.
    private nonisolated func read(
        token: Int,
        receiver: AVSampleBufferVideoRenderer.Receiver,
        reel: Reel,
        source: ScreenSource,
        from start: Int
    ) async {
        var cursor = start
        var strikes = 0
        var asked: (frame: Int, time: TimeInterval) = (-1, 0)
        while !Task.isCancelled {
            if !tokenMatches(token) { return }
            if cursor >= reel.count { return }
            if !reel.has(cursor, source: source) {
                let now = ProcessInfo.processInfo.systemUptime
                cursorLock.withLock { $0.starve(at: cursor, now: now) }
                // Ask once per frame, and again a few times a second in case the first ask was passed over.
                if asked.frame != cursor || now - asked.time > 0.25 {
                    asked = (cursor, now)
                    let missing = cursor
                    await MainActor.run {
                        guard tokenMatches(token) else { return }
                        onEvent?(.needs(missing))
                    }
                }
                try? await Task.sleep(for: .milliseconds(5))
                continue
            }
            cursorLock.withLock { $0.arrive(at: cursor, now: ProcessInfo.processInfo.systemUptime) }
            do {
                let sample = try reel.sample(cursor, source: source)
                let ready = CMReadySampleBuffer<CMSampleBuffer.DynamicContent>(unsafeBuffer: sample)
                let result = try await receiver.enqueue(ready)
                switch result {
                case .enqueued:
                    strikes = 0
                    cursor += 1
                    publish(cursor, token: token)
                case .enqueuedWithDecodeFailures(let errors):
                    strikes = 0
                    noteFailure(cursor, message: errors.first?.localizedDescription ?? "Decode")
                    cursor += 1
                    publish(cursor, token: token)
                case .cancelledDueToFlush, .cancelledDueToFlushRequiredToResume:
                    return
                case .cancelledDueToError(let error):
                    let message = error.localizedDescription
                    await MainActor.run { fail(message, token: token) }
                    return
                @unknown default:
                    return
                }
            } catch {
                strikes += 1
                if strikes >= 3 {
                    let message = error.localizedDescription
                    await MainActor.run { fail(message, token: token) }
                    return
                }
                try? await Task.sleep(for: .milliseconds(10))
            }
        }
    }

    /// Off the main actor. Feeds the sound from picture `start` to the out point; `enqueue` waits until the renderer wants more.
    /// Without sound the clock would wait for it, so a track that fails to play is detached.
    private nonisolated func readSound(
        token: Int,
        receiver: AVSampleBufferAudioRenderer.Receiver,
        reel: Reel,
        sound: Sound,
        from start: Int
    ) async {
        let begin = sound.origin + Reel.time(start, starts: reel.starts).seconds
        let end = sound.origin + Reel.time(reel.count, starts: reel.starts).seconds
        Log.play.info("Ton ab \(begin, format: .fixed(precision: 3), privacy: .public)s, bis \(end, format: .fixed(precision: 3), privacy: .public)s, Versatz \(sound.origin, format: .fixed(precision: 3), privacy: .public)s, \(sound.track.channels, privacy: .public) Kanäle, \(sound.track.sampleRate, format: .fixed(precision: 0), privacy: .public) Hz")
        do {
            let reader = try AudioReader(url: sound.url, track: sound.track, start: begin, end: end, origin: sound.origin)
            var chunks = 0
            defer { Log.play.info("Ton: \(chunks, privacy: .public) Blöcke eingereiht") }
            while !Task.isCancelled, tokenMatches(token) {
                guard let chunk = try reader.next() else { return }
                chunks += 1
                switch try await receiver.enqueue(chunk) {
                case .cancelledDueToFlush:
                    return
                case .cancelledDueToError(let error):
                    throw error
                default:
                    continue
                }
            }
        } catch {
            let message = error.localizedDescription
            Log.play.error("Ton fällt aus: \(message, privacy: .public)")
            await MainActor.run {
                guard tokenMatches(token) else { return }
                attachSound(false)
            }
        }
    }

    /// Records the next frame for the clock. Hops to the main actor only while the clock is waiting to start or to resume.
    private nonisolated func publish(_ next: Int, token: Int) {
        let hop = cursorLock.withLock { state -> Bool in
            guard state.token == token else { return false }
            state.next = next
            guard state.wake, !state.signaled else { return false }
            state.signaled = true
            return true
        }
        if hop {
            Task { @MainActor in
                applyCursor(token)
            }
        }
    }

    private nonisolated func noteFailure(_ frame: Int, message: String) {
        let first = failures.withLock { count -> Bool in
            count += 1
            return count == 1
        }
        if first {
            Log.play.error("Bild \(frame + 1, privacy: .public) decodiert nicht: \(message, privacy: .public)")
        }
    }

    /// A still ignores the clock.
    private nonisolated static func displayImmediately(_ sample: CMSampleBuffer) {
        guard let attachments = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: true),
              CFArrayGetCount(attachments) > 0 else { return }
        let first = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFMutableDictionary.self)
        CFDictionarySetValue(
            first,
            Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(),
            Unmanaged.passUnretained(kCFBooleanTrue).toOpaque()
        )
    }
}

private nonisolated struct FeedCursor: Sendable {
    var token = 0
    var next = 0
    var wake = false
    var signaled = false
    /// The feed has no frame to hand over: the upscaler has not delivered it yet.
    var starved = false
    var starvedAt: TimeInterval = 0
    /// Where and when the last delivery after a starvation began. A negative cursor means none yet.
    var arrivalCursor = -1
    var arrival: TimeInterval = 0
    /// Recent deliveries: when one began and how many frames it brought before the feed starved again.
    /// A model with two pictures per run brings two at once.
    var deliveries: [(time: TimeInterval, frames: Int)] = []

    mutating func reset() {
        starved = false
        arrivalCursor = -1
        deliveries.removeAll()
    }

    mutating func starve(at cursor: Int, now: TimeInterval) {
        guard !starved else { return }
        starved = true
        starvedAt = now
        guard arrivalCursor >= 0, cursor > arrivalCursor else { return }
        deliveries.append((arrival, cursor - arrivalCursor))
        if deliveries.count > 8 { deliveries.removeFirst() }
        arrivalCursor = -1
    }

    mutating func arrive(at cursor: Int, now: TimeInterval) {
        guard starved else { return }
        starved = false
        arrival = now
        arrivalCursor = cursor
    }

    /// Frames per second the upscaler delivers at the edge: the frames of all deliveries but the last
    /// over the time from the first to the last. Nil without two recent deliveries, or after a pause
    /// in the supply.
    func supply(now: TimeInterval) -> Double? {
        guard starved || now - starvedAt < 1.5 else { return nil }
        let recent = deliveries.filter { now - $0.time < 10 }
        guard recent.count >= 2, let first = recent.first, let last = recent.last else { return nil }
        let span = last.time - first.time
        guard span > 0.2 else { return nil }
        return Double(recent.dropLast().reduce(0) { $0 + $1.frames }) / span
    }
}

private final class VideoHost: NSView {
    override var isFlipped: Bool { false }

    /// Clicks belong to the picture view underneath.
    override func hitTest(_: NSPoint) -> NSView? { nil }
}
