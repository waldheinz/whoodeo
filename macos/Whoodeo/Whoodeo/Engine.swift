import CoreGraphics
import Foundation

/// One frame the engine computed or found. The screen reads it from its `Pictures`: the archive or the memory.
nonisolated struct Shown {
    var index: Int
    var milliseconds: Double
    var width: Int
    var height: Int
    /// Found, not computed.
    var fromCache: Bool
    /// Now in the archive.
    var archived: Bool
}

/// The main actor only enqueues work. `queue` runs the model, and `lock` covers the request slot.
/// The queue runs at utility, below the main thread, so background fill never competes with
/// scrolling or a pinch. A frame the user asks for raises its own work to user-initiated.
/// The FiLM inputs a frame request was made with. Applied at the start of the run so a later
/// change of the sliders cannot write this frame into another archive.
nonisolated struct RequestCondition: Sendable {
    var codec: SourceCodec
    var controls: [FilmControl: Float]
}

nonisolated final class Engine: @unchecked Sendable {
    private let queue = DispatchQueue(label: "whoodeo.engine", qos: .utility)
    private let lock = NSLock()
    private var wanted: Int?
    private var handler: ((Result<Shown, Error>) -> Void)?
    private var pictures: Pictures?
    private var wantedCondition: RequestCondition?
    private var busy = false
    private var film: Film?
    private var predictor: Predictor?
    /// Set when the app quits: no new model work starts, so MLX is idle before `exit` tears down Metal.
    private var closing = false

    /// `map` is the preprocessing of the film; one made for another frame count is ignored.
    func openFilm(_ url: URL, filmID: String, map: FrameMap? = nil, fields: Int = 1, done: @escaping (Result<FilmFacts, Error>) -> Void) {
        queue.async(qos: .userInitiated, flags: .enforceQoS) {
            do {
                let film = try Self.wait { try await Film.load(url, map: map, fields: fields) }
                self.film = film
                done(.success(film.facts))
            } catch {
                done(.failure(error))
            }
        }
    }

    /// Switch the preprocessing of the open film and its pictures per frame. Runs after the requests already queued.
    func applyMap(_ map: FrameMap?, fields: Int = 1, done: @escaping (Result<FilmFacts, Error>) -> Void) {
        queue.async(qos: .userInitiated, flags: .enforceQoS) {
            guard let film = self.film else {
                done(.failure(CLIError("kein Film")))
                return
            }
            film.apply(map)
            film.setFields(fields)
            done(.success(film.facts))
        }
    }

    func openModel(_ url: URL, condition: SourceCodec? = nil, controls: [FilmControl: Float] = [:], done: @escaping (Result<PackageInfo, Error>) -> Void) {
        queue.async(qos: .userInitiated, flags: .enforceQoS) {
            defer { MLXCache.releaseNow() }
            do {
                let predictor = try Predictor(url: url)
                if let condition { predictor.setCondition(condition, controls: controls) }
                self.predictor = predictor
                done(.success(predictor.info))
            } catch {
                done(.failure(error))
            }
        }
    }

    /// Set the condition vector of a `-cond` package. Runs on the model queue, before later requests.
    func setCondition(_ codec: SourceCodec, controls: [FilmControl: Float]) {
        queue.async(qos: .userInitiated, flags: .enforceQoS) {
            self.predictor?.setCondition(codec, controls: controls)
        }
    }

    /// Drop the loaded package so it no longer occupies the GPU. The open film stays.
    func dropModel() {
        queue.async(qos: .userInitiated, flags: .enforceQoS) {
            self.predictor = nil
            MLXCache.releaseNow()
        }
    }

    /// `qos` is how urgent the frame is: `.utility` for background fill, `.userInitiated` for a
    /// frame on screen. Enforced, so fill does not inherit the main thread's priority.
    func request(
        _ index: Int,
        pictures: Pictures?,
        condition: RequestCondition? = nil,
        qos: DispatchQoS = .userInitiated,
        done: @escaping (Result<Shown, Error>) -> Void
    ) {
        lock.lock()
        if closing {
            lock.unlock()
            return
        }
        // A request that has not started yet is replaced. Tell its caller, or the
        // session keeps believing that fill is still running and never asks again.
        let displaced = handler
        wanted = index
        handler = done
        self.pictures = pictures
        self.wantedCondition = condition
        let start = !busy
        if start { busy = true }
        lock.unlock()
        if let displaced {
            displaced(.failure(CancellationError()))
        }
        if start {
            queue.async(execute: DispatchWorkItem(qos: qos, flags: .enforceQoS) { self.drain() })
        } else if qos.qosClass.rawValue.rawValue > DispatchQoS.QoSClass.utility.rawValue.rawValue {
            // The slot is taken over by a running utility drain. An empty item at the higher QoS
            // behind it lifts that drain until it has run this request.
            queue.async(execute: DispatchWorkItem(qos: qos, flags: .enforceQoS) {})
        }
    }

    /// Stop for quitting: drop the waiting request and refuse new work.
    /// Returns once the model queue has finished what it was running, or after `timeout` seconds.
    /// Call it off the main thread; work on the queue may still report to the main actor.
    @discardableResult
    func shutdown(timeout: TimeInterval) -> Bool {
        lock.lock()
        closing = true
        wanted = nil
        handler = nil
        pictures = nil
        wantedCondition = nil
        lock.unlock()
        let idle = DispatchSemaphore(value: 0)
        queue.async { idle.signal() }
        return idle.wait(timeout: .now() + timeout) == .success
    }

    /// Forget the pictures and return once the queue has finished work that already holds them.
    /// `done` runs on the engine queue.
    func settle(done: @escaping () -> Void) {
        lock.lock()
        let displaced = handler
        wanted = nil
        handler = nil
        pictures = nil
        wantedCondition = nil
        lock.unlock()
        displaced?(.failure(CancellationError()))
        queue.async { [weak self] in
            guard let self else {
                done()
                return
            }
            self.lock.lock()
            self.pictures = nil
            self.wantedCondition = nil
            self.lock.unlock()
            done()
        }
    }

    private func drain() {
        MLXCache.beginWork()
        ComputeActivity.begin()
        defer {
            ComputeActivity.end()
            MLXCache.endWork()
        }
        while true {
            lock.lock()
            if closing {
                wanted = nil
                handler = nil
            }
            let index = wanted
            let done = handler
            let pictures = pictures
            let condition = wantedCondition
            wanted = nil
            handler = nil
            wantedCondition = nil
            if index == nil || done == nil {
                busy = false
                lock.unlock()
                return
            }
            lock.unlock()
            let result: Result<Shown, Error>
            do {
                result = .success(try make(index!, pictures: pictures, condition: condition))
            } catch {
                result = .failure(error)
            }
            done?(result)
        }
    }

    /// Runs the model for a frame that has no picture yet. The result goes to the archive when the film's fill is on,
    /// into the memory otherwise.
    private func make(_ index: Int, pictures: Pictures?, condition: RequestCondition?) throws -> Shown {
        guard film != nil else { throw CLIError("kein Film") }
        let started = CFAbsoluteTimeGetCurrent()
        if let pictures, pictures.complete(index) {
            let size = pictures.dimensions(at: index)
            return Shown(
                index: index, milliseconds: 0, width: size?.width ?? 0, height: size?.height ?? 0,
                fromCache: true, archived: pictures.archived(index)
            )
        }
        guard let film, let predictor else { throw CLIError("kein Modell") }
        if let condition {
            predictor.setCondition(condition.codec, controls: condition.controls)
        } else if predictor.info.takesCondition, !predictor.hasCondition {
            throw CLIError("Der Codec des Films ist keinem Trainingscodec (h264, MPEG-4, MPEG-2) zugeordnet. Bitte im Codec-Menü einen wählen.")
        }
        // With two fields per frame one run yields both pictures; both are kept.
        let computed = try Self.wait { try await Self.predictPictures(index, film: film, predictor: predictor) }
        guard let mine = computed.first(where: { $0.index == index }) else { throw CLIError("Bild \(index + 1) fehlt") }
        var archived = false
        if let pictures {
            for picture in computed where picture.index == index || !pictures.complete(picture.index) {
                let stored = try pictures.put(rgb: picture.rgb, width: picture.width, height: picture.height, index: picture.index)
                if picture.index == index { archived = stored }
            }
        }
        return Shown(
            index: index,
            milliseconds: (CFAbsoluteTimeGetCurrent() - started) * 1000,
            width: mine.width,
            height: mine.height,
            fromCache: false,
            archived: archived
        )
    }

    /// Runs the model once for the frame behind `index` and returns every picture of that frame:
    /// one, or both fields when the film shows two pictures per frame. A net with fewer outputs
    /// than the film has fields repeats its last one.
    static func predictPictures(
        _ index: Int, film: Film, predictor: Predictor
    ) async throws -> [(index: Int, rgb: [Float], width: Int, height: Int)] {
        let window = try await film.window(at: index, frames: predictor.info.inFrames, coding: predictor.info.codingMap)
        let predicted = try predictor.predict(
            stack: window.stack,
            width: window.current.width,
            height: window.current.height,
            frames: window.frames
        )
        let first = index - film.field(index)
        let end = min(first + film.fields, film.facts.count)
        return (first ..< end).map { picture in
            let rgb = predicted.images[min(picture - first, predicted.images.count - 1)]
            return (picture, rgb, predicted.width, predicted.height)
        }
    }

    private static func wait<T>(_ body: @escaping () async throws -> T) throws -> T {
        var result: Result<T, Error>?
        let gate = DispatchSemaphore(value: 0)
        Task {
            do { result = .success(try await body()) }
            catch { result = .failure(error) }
            gate.signal()
        }
        gate.wait()
        return try result!.get()
    }
}
