import CoreMedia
import CoreVideo
import os

/// Whether the frames of the film on screen may go to its archive: applied settings, and „Cache füllen“ or playback.
/// The session sets it, the engine thread reads it. Nothing else decides whether the disk is written.
nonisolated final class FillGate: Sendable {
    private let state: OSAllocatedUnfairLock<Bool>

    init(on: Bool = false) { state = OSAllocatedUnfairLock(initialState: on) }

    var isOn: Bool { state.withLock { $0 } }
    func set(_ on: Bool) { state.withLock { $0 = on } }
}

/// Finished pictures that have no archive: the last few computed frames, in memory. A picture is keyed by the
/// archive key it would have (film, model, every setting that changes the picture) and its frame number,
/// so a picture of another setting is never shown. The oldest unused picture goes first.
nonisolated final class RamPictures: @unchecked Sendable {
    /// Frames, not bytes: all values of two sliders (21 + 16 each, one frame) and a few more for playback and
    /// the neighbours of the frame on screen. A frame is 16-bit RGBA, about 10 MB at 1280 × 960.
    static let capacity = 96

    private struct Slot: Hashable {
        let key: String
        let index: Int
    }

    private let lock = NSLock()
    private var buffers: [Slot: CVPixelBuffer] = [:]
    /// Oldest first.
    private var order: [Slot] = []

    func contains(_ key: String, _ index: Int) -> Bool {
        lock.withLock { buffers[Slot(key: key, index: index)] != nil }
    }

    /// The picture, and now the newest one.
    func buffer(_ key: String, _ index: Int) -> CVPixelBuffer? {
        lock.withLock {
            let slot = Slot(key: key, index: index)
            guard let buffer = buffers[slot] else { return nil }
            touch(slot)
            return buffer
        }
    }

    func put(_ key: String, _ index: Int, _ buffer: CVPixelBuffer) {
        lock.withLock {
            let slot = Slot(key: key, index: index)
            buffers[slot] = buffer
            touch(slot)
            while order.count > Self.capacity {
                buffers[order.removeFirst()] = nil
            }
        }
    }

    var count: Int { lock.withLock { buffers.count } }

    private func touch(_ slot: Slot) {
        if let at = order.firstIndex(of: slot) { order.remove(at: at) }
        order.append(slot)
    }
}

/// The pictures of one film under one key: the archive when there is one, the memory otherwise. Every picture
/// is shown, in a still and in playback, through the same `Reel`, wherever it lives.
/// The archive is written only while the gate is on; everything else computed stays in memory.
nonisolated struct Pictures: Sendable {
    /// The archive path: film, model and settings.
    let key: String
    let archive: FrameStore?
    let ram: RamPictures?
    /// Nil never writes the archive.
    let gate: FillGate?

    func contains(_ index: Int) -> Bool {
        archive?.contains(index) == true || ram?.contains(key, index) == true
    }

    func archived(_ index: Int) -> Bool { archive?.contains(index) == true }

    /// Nothing left to compute for this picture. While the archive is being written a picture in memory is not enough:
    /// the fill needs it in the archive.
    func complete(_ index: Int) -> Bool {
        archive != nil && gate?.isOn == true ? archived(index) : contains(index)
    }

    func dimensions(at index: Int) -> (width: Int, height: Int)? {
        if archived(index), let size = archive?.dimensions() { return size }
        guard let buffer = ram?.buffer(key, index) else { return nil }
        return (CVPixelBufferGetWidth(buffer), CVPixelBufferGetHeight(buffer))
    }

    func sample(at index: Int, time: CMTime, duration: CMTime) throws -> CMSampleBuffer {
        if let archive, archive.contains(index) { return try archive.sample(at: index, time: time, duration: duration) }
        guard let buffer = ram?.buffer(key, index) else { throw CLIError("Bild \(index) fehlt") }
        return try PictureSample.make(buffer, time: time, duration: duration)
    }

    func image(at index: Int) throws -> CVPixelBuffer {
        if let archive, archive.contains(index) { return try archive.image(at: index) }
        guard let buffer = ram?.buffer(key, index) else { throw CLIError("Bild \(index) fehlt") }
        return buffer
    }

    /// A computed picture goes to the archive when the gate is on, else into memory. True when it is in the archive.
    @discardableResult
    func put(rgb: [Float], width: Int, height: Int, index: Int) throws -> Bool {
        if let archive, gate?.isOn == true {
            try archive.put(rgb: rgb, width: width, height: height, index: index)
            return true
        }
        guard let ram else { return false }
        let buffer = try Pixels.rgba16(rgb, width: width, height: height)
        PictureSample.tag(buffer)
        ram.put(key, index, buffer)
        return false
    }
}

/// A 16-bit RGBA picture as a sample for the display layer.
nonisolated enum PictureSample {
    /// Tagged BT.709 like the cache. Without the profile the layer renders 709 darker than the ProRes
    /// upscales, whose decoder attaches the same one. Once per buffer, before it is shown.
    static func tag(_ buffer: CVPixelBuffer) {
        CVBufferRemoveAllAttachments(buffer)
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_ITU_R_709_2, .shouldPropagate)
        if let tags = CVBufferCopyAttachments(buffer, .shouldPropagate),
           let space = CVImageBufferCreateColorSpaceFromAttachments(tags)?.takeRetainedValue() {
            CVBufferSetAttachment(buffer, kCVImageBufferCGColorSpaceKey, space, .shouldPropagate)
        }
    }

    static func make(_ buffer: CVPixelBuffer, time: CMTime, duration: CMTime) throws -> CMSampleBuffer {
        var format: CMVideoFormatDescription?
        var status = CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: buffer,
            formatDescriptionOut: &format
        )
        guard status == noErr, let format else { throw CLIError("Bild ohne Bildformat (\(status))") }
        var timing = CMSampleTimingInfo(duration: duration, presentationTimeStamp: time, decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        status = CMSampleBufferCreateReadyWithImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: buffer,
            formatDescription: format,
            sampleTiming: &timing,
            sampleBufferOut: &sample
        )
        guard status == noErr, let sample else { throw CLIError("Bild (\(status))") }
        return sample
    }
}
