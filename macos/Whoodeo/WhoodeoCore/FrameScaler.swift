import CoreVideo
import Foundation

/// Makes training targets from VideoToolbox pictures on the CPU, all in fp32: YCbCr codes to RGB with the stream's matrix
/// and range (chroma brought up to full size bilinearly at its sited position), the stream's transfer curve undone,
/// Lanczos3 scaled down separably in linear light (the filter widened by the scale factor), the curve put back.
/// Only the window the target needs is read: the target window mapped into the original plus the filter reach on each
/// side. Taps past the picture edge repeat the edge. The GPU stays free for the training step.
final class FrameScaler {
    /// Where a target window lies: the whole target picture is `pictureWidth` x `pictureHeight` (the original scaled to
    /// it), the window `width` x `height` at `x`, `y` in it.
    struct Window {
        var pictureWidth: Int
        var pictureHeight: Int
        var x: Int
        var y: Int
        var width: Int
        var height: Int
    }

    private var linear: [Float] = []
    private var vertical: [Float] = []

    /// Writes the window of `pixels` as planar RGB, `window.width * window.height * 3` floats, to `output`.
    func scale(_ pixels: CVPixelBuffer, color: SourceColor, window: Window, into output: UnsafeMutablePointer<Float>) throws {
        let width = CVPixelBufferGetWidth(pixels), height = CVPixelBufferGetHeight(pixels)
        let deep: Bool
        switch CVPixelBufferGetPixelFormatType(pixels) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: deep = false
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: deep = true
        case let other: throw CLIError("Skalierer: Pixelformat \(other) wird nicht unterstützt")
        }

        // Original coordinate of target pixel t: (t + 0.5) · factor - 0.5, per axis.
        let fx = Float(width) / Float(window.pictureWidth), fy = Float(height) / Float(window.pictureHeight)
        let reachX = 3 * max(fx, 1), reachY = 3 * max(fy, 1)
        let firstX = (Float(window.x) + 0.5) * fx - 0.5, firstY = (Float(window.y) + 0.5) * fy - 0.5
        let lastX = firstX + Float(window.width - 1) * fx, lastY = firstY + Float(window.height - 1) * fy
        let x0 = max(Int((firstX - reachX).rounded(.down)), 0), x1 = min(Int((lastX + reachX).rounded(.up)), width - 1)
        let y0 = max(Int((firstY - reachY).rounded(.down)), 0), y1 = min(Int((lastY + reachY).rounded(.up)), height - 1)
        let regionW = x1 - x0 + 1, regionH = y1 - y0 + 1
        guard regionW >= 4 else { throw CLIError("Skalierer: Fenster zu schmal (\(regionW) Pixel)") }
        let rows = Taps(start: firstY - Float(y0), step: fy, count: window.height)
        let columns = Taps(start: firstX - Float(x0), step: fx, count: window.width)
        if linear.count < 3 * regionW * regionH { linear = [Float](repeating: 0, count: 3 * regionW * regionH) }
        if vertical.count < 3 * regionW * window.height { vertical = [Float](repeating: 0, count: 3 * regionW * window.height) }

        guard CVPixelBufferLockBaseAddress(pixels, .readOnly) == kCVReturnSuccess,
              let luma = CVPixelBufferGetBaseAddressOfPlane(pixels, 0),
              let chroma = CVPixelBufferGetBaseAddressOfPlane(pixels, 1) else { throw CLIError("Skalierer: Bild nicht lesbar") }
        defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        var color = color
        let curves = Curves.shared(transfer: Int(color.transfer))
        scale_convert(
            luma, CVPixelBufferGetBytesPerRowOfPlane(pixels, 0), chroma, CVPixelBufferGetBytesPerRowOfPlane(pixels, 1),
            Int32(CVPixelBufferGetWidthOfPlane(pixels, 1)), Int32(CVPixelBufferGetHeightOfPlane(pixels, 1)),
            deep ? 1 : 0, &color, curves.toLinear, Int32(x0), Int32(y0), Int32(regionW), Int32(regionH), &linear
        )
        scale_down(&linear, Int32(regionW), Int32(regionH), &vertical, Int32(window.height), Int32(rows.taps), rows.first, rows.weights)
        scale_across(
            &vertical, Int32(regionW), Int32(window.height), output, Int32(window.width), Int32(columns.taps),
            columns.first, columns.weights, curves.fromLinear
        )
    }

    /// Lanczos3 weights along one axis, the filter stretched by the step when it scales down: output pixel o sits at
    /// start + o · step in input coordinates and reads `taps` inputs from `first[o]` on (rounded up to a multiple of 4), weights normalized to sum 1.
    private struct Taps {
        let taps: Int
        let first: [Int32]
        let weights: [Float]

        init(start: Float, step: Float, count: Int) {
            let stretch = max(step, 1)
            let reach = 3 * stretch
            var lows: [Int32] = [], highs: [Int32] = []
            for o in 0..<count {
                let center = start + Float(o) * step
                lows.append(Int32((center - reach).rounded(.up)))
                highs.append(Int32((center + reach).rounded(.down)))
            }
            // A multiple of 4 for the vector loop; the extra weights are 0.
            let taps = (Int(zip(lows, highs).map { $1 - $0 + 1 }.max() ?? 1) + 3) / 4 * 4
            var weights = [Float](repeating: 0, count: count * taps)
            for o in 0..<count {
                let center = start + Float(o) * step
                var sum: Float = 0
                for t in 0 ..< Int(highs[o] - lows[o] + 1) {
                    let w = Self.lanczos3((Float(Int(lows[o]) + t) - center) / stretch)
                    weights[o * taps + t] = w
                    sum += w
                }
                for t in 0..<taps { weights[o * taps + t] /= sum }
            }
            self.taps = taps
            self.first = lows
            self.weights = weights
        }

        private static func lanczos3(_ value: Float) -> Float {
            let x = abs(value)
            if x < 1e-6 { return 1 }
            if x >= 3 { return 0 }
            let px = Float.pi * x
            return 3 * sin(px) * sin(px / 3) / (px * px)
        }
    }

    /// The stream's transfer curve and its inverse as tables over 0...1, one pair per curve, built once.
    /// BT.709 (also BT.601 and BT.2020), sRGB, gamma 2.2, gamma 2.8; anything else is the identity.
    private struct Curves {
        /// 16384 entries, read at the nearest one.
        let toLinear: [Float]
        /// 65536 entries, read with interpolation: the curve is steep next to black.
        let fromLinear: [Float]

        private static let all: [Curves] = (0...4).map { Curves(transfer: $0) }

        static func shared(transfer: Int) -> Curves { all[transfer >= 0 && transfer <= 3 ? transfer : 4] }

        private init(transfer: Int) {
            func decode(_ v: Double) -> Double {
                switch transfer {
                case 0: return v < 0.081 ? v / 4.5 : pow((v + 0.099) / 1.099, 1 / 0.45)
                case 1: return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
                case 2: return pow(v, 2.2)
                case 3: return pow(v, 2.8)
                default: return v
                }
            }
            func encode(_ l: Double) -> Double {
                switch transfer {
                case 0: return l < 0.018 ? 4.5 * l : 1.099 * pow(l, 0.45) - 0.099
                case 1: return l <= 0.0031308 ? 12.92 * l : 1.055 * pow(l, 1 / 2.4) - 0.055
                case 2: return pow(l, 1 / 2.2)
                case 3: return pow(l, 1 / 2.8)
                default: return l
                }
            }
            toLinear = (0..<16384).map { Float(decode(Double($0) / 16383)) }
            fromLinear = (0..<65536).map { Float(encode(Double($0) / 65535)) }
        }
    }
}
