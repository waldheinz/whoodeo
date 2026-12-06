import CoreVideo
import Foundation
import Metal

/// Makes training targets from VideoToolbox pictures on the GPU, all in fp32: YCbCr codes to RGB with the stream's matrix
/// and range (chroma brought up to full size with Catmull-Rom at its sited position), the stream's transfer curve undone,
/// Lanczos3 scaled down separably in linear light (the filter widened by the scale factor), the curve put back.
/// Only the window the target needs is read: the target window mapped into the original plus the filter reach on each
/// side. Taps past the picture edge repeat the edge.
final class GPUScaler {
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

    private struct Shared {
        let device: MTLDevice
        let convert: MTLComputePipelineState
        let resample: MTLComputePipelineState
    }

    private static let shared: Result<Shared, CLIError> = {
        guard let device = MTLCreateSystemDefaultDevice() else { return .failure(CLIError("keine Metal-GPU")) }
        do {
            let options = MTLCompileOptions()
            options.mathMode = .safe
            let library = try device.makeLibrary(source: kernelSource, options: options)
            guard let convert = library.makeFunction(name: "convert_window"), let resample = library.makeFunction(name: "resample_axis") else {
                return .failure(CLIError("GPU-Skalierer: Kernel fehlen"))
            }
            return .success(Shared(
                device: device,
                convert: try device.makeComputePipelineState(function: convert),
                resample: try device.makeComputePipelineState(function: resample)
            ))
        } catch {
            return .failure(CLIError("GPU-Skalierer startet nicht: \(error.localizedDescription)"))
        }
    }()

    private let shared: Shared
    private let queue: MTLCommandQueue
    private let textures: CVMetalTextureCache
    private var linear: MTLBuffer?
    private var vertical: MTLBuffer?
    private var output: MTLBuffer?
    private var inFlight: [MTLCommandBuffer] = []

    init() throws {
        shared = try Self.shared.get()
        guard let queue = shared.device.makeCommandQueue() else { throw CLIError("GPU-Skalierer: keine Befehlsschlange") }
        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(nil, nil, shared.device, nil, &cache) == kCVReturnSuccess, let cache else {
            throw CLIError("GPU-Skalierer: kein Texturcache")
        }
        self.queue = queue
        self.textures = cache
    }

    /// Room for `count` target pictures of `width` x `height` (planar RGB floats); `scale` writes picture i of them.
    func begin(count: Int, width: Int, height: Int) throws {
        try autoreleasepool { output = try buffer(output, floats: count * width * height * 3) }
    }

    /// Queues target picture `index` from `pixels`. Runs while the next picture decodes; `finish` waits for all.
    /// The loader threads are plain threads that never drain an autorelease pool, so every Metal call here runs in
    /// its own: an autoreleased command buffer would otherwise keep its textures, and with them the decoder's
    /// pictures, alive for the whole run.
    func scale(_ pixels: CVPixelBuffer, color: SourceColor, window: Window, index: Int) throws {
        try autoreleasepool { try encode(pixels, color: color, window: window, index: index) }
    }

    private func encode(_ pixels: CVPixelBuffer, color: SourceColor, window: Window, index: Int) throws {
        let width = CVPixelBufferGetWidth(pixels), height = CVPixelBufferGetHeight(pixels)
        let deep: Bool
        switch CVPixelBufferGetPixelFormatType(pixels) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: deep = false
        case kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange: deep = true
        case let other: throw CLIError("GPU-Skalierer: Pixelformat \(other) wird nicht unterstützt")
        }
        let luma = try texture(pixels, plane: 0, format: deep ? .r16Unorm : .r8Unorm)
        let chroma = try texture(pixels, plane: 1, format: deep ? .rg16Unorm : .rg8Unorm)

        // Original coordinate of target pixel t: (t + 0.5) · factor - 0.5, per axis.
        let fx = Float(width) / Float(window.pictureWidth), fy = Float(height) / Float(window.pictureHeight)
        let reachX = 3 * max(fx, 1), reachY = 3 * max(fy, 1)
        let firstX = (Float(window.x) + 0.5) * fx - 0.5, firstY = (Float(window.y) + 0.5) * fy - 0.5
        let lastX = firstX + Float(window.width - 1) * fx, lastY = firstY + Float(window.height - 1) * fy
        let x0 = max(Int((firstX - reachX).rounded(.down)), 0), x1 = min(Int((lastX + reachX).rounded(.up)), width - 1)
        let y0 = max(Int((firstY - reachY).rounded(.down)), 0), y1 = min(Int((lastY + reachY).rounded(.up)), height - 1)
        let regionW = x1 - x0 + 1, regionH = y1 - y0 + 1
        linear = try buffer(linear, floats: regionW * regionH * 3)
        vertical = try buffer(vertical, floats: regionW * window.height * 3)

        // Codes are 8 bit, or 10 bit at the top of 16; normalized texture values times codeScale give the code.
        let depth: Float = deep ? 10 : 8
        let steps = Float(1 << Int(depth)) - 1
        let codeScale: Float = deep ? 65535 / 64 : 255
        let s = Float(1 << (Int(depth) - 8))
        var convert = ConvertParams(
            origin: SIMD2(Int32(x0), Int32(y0)), size: SIMD2(Int32(regionW), Int32(regionH)),
            kr: color.kr, kb: color.kb,
            yOffset: color.fullRange != 0 ? 0 : 16 * s, yScale: color.fullRange != 0 ? steps : 219 * s,
            cOffset: color.fullRange != 0 ? Float(1 << (Int(depth) - 1)) : 128 * s, cScale: color.fullRange != 0 ? steps : 224 * s,
            codeScale: codeScale, chroma: SIMD2(color.chromaX, color.chromaY), transfer: color.transfer
        )
        var down = ResampleParams(
            inSize: SIMD2(Int32(regionW), Int32(regionH)), outSize: SIMD2(Int32(regionW), Int32(window.height)),
            start: firstY - Float(y0), step: fy, vertical: 1, encode: 0, transfer: color.transfer, outOffset: 0
        )
        var across = ResampleParams(
            inSize: SIMD2(Int32(regionW), Int32(window.height)), outSize: SIMD2(Int32(window.width), Int32(window.height)),
            start: firstX - Float(x0), step: fx, vertical: 0, encode: 1, transfer: color.transfer,
            outOffset: Int32(index * window.width * window.height * 3)
        )

        guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder(),
              let linear, let vertical, let output else { throw CLIError("GPU-Skalierer: kein Befehlspuffer") }
        encoder.setComputePipelineState(shared.convert)
        encoder.setTexture(CVMetalTextureGetTexture(luma), index: 0)
        encoder.setTexture(CVMetalTextureGetTexture(chroma), index: 1)
        encoder.setBuffer(linear, offset: 0, index: 0)
        encoder.setBytes(&convert, length: MemoryLayout<ConvertParams>.stride, index: 1)
        encoder.dispatchThreads(MTLSize(width: regionW, height: regionH, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.setComputePipelineState(shared.resample)
        encoder.setBuffer(linear, offset: 0, index: 0)
        encoder.setBuffer(vertical, offset: 0, index: 1)
        encoder.setBytes(&down, length: MemoryLayout<ResampleParams>.stride, index: 2)
        encoder.dispatchThreads(MTLSize(width: regionW, height: window.height, depth: 3), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.setBuffer(vertical, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.setBytes(&across, length: MemoryLayout<ResampleParams>.stride, index: 2)
        encoder.dispatchThreads(MTLSize(width: window.width, height: window.height, depth: 3), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.endEncoding()
        // The picture and its textures stay alive until the GPU is done with them.
        commands.addCompletedHandler { _ in withExtendedLifetime((pixels, luma, chroma)) {} }
        commands.commit()
        inFlight.append(commands)
        if inFlight.count > 2 { try wait(inFlight.removeFirst()) }
    }

    /// Waits for every queued picture and copies the targets to `into`.
    /// Afterwards no texture of this sample is cached any more, so the decoder can reuse its pictures.
    func finish(into: UnsafeMutablePointer<Float>, floats: Int) throws {
        try autoreleasepool {
            let pending = inFlight
            inFlight = []
            for commands in pending { try wait(commands) }
            CVMetalTextureCacheFlush(textures, 0)
            guard let output, output.length >= floats * 4 else { throw CLIError("GPU-Skalierer: Ausgabe fehlt") }
            into.update(from: output.contents().assumingMemoryBound(to: Float.self), count: floats)
        }
    }

    private func wait(_ commands: MTLCommandBuffer) throws {
        commands.waitUntilCompleted()
        if let error = commands.error { throw CLIError("GPU-Skalierer: \(error.localizedDescription)") }
    }

    private func buffer(_ current: MTLBuffer?, floats: Int) throws -> MTLBuffer {
        let bytes = max(floats, 1) * 4
        if let current, current.length >= bytes { return current }
        // A larger buffer replaces one still in use only after the queued work is done.
        for commands in inFlight { try wait(commands) }
        inFlight = []
        guard let made = shared.device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw CLIError("GPU-Skalierer: \(bytes / 1_048_576) MiB Puffer fehlen")
        }
        return made
    }

    private func texture(_ pixels: CVPixelBuffer, plane: Int, format: MTLPixelFormat) throws -> CVMetalTexture {
        var made: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            nil, textures, pixels, nil, format,
            CVPixelBufferGetWidthOfPlane(pixels, plane), CVPixelBufferGetHeightOfPlane(pixels, plane), plane, &made
        )
        guard status == kCVReturnSuccess, let made else { throw CLIError("GPU-Skalierer: Ebene \(plane) nicht als Textur lesbar (\(status))") }
        return made
    }

    private struct ConvertParams {
        var origin: SIMD2<Int32>
        var size: SIMD2<Int32>
        var kr: Float
        var kb: Float
        var yOffset: Float
        var yScale: Float
        var cOffset: Float
        var cScale: Float
        var codeScale: Float
        var chroma: SIMD2<Float>
        var transfer: Int32
    }

    private struct ResampleParams {
        var inSize: SIMD2<Int32>
        var outSize: SIMD2<Int32>
        var start: Float
        var step: Float
        var vertical: Int32
        var encode: Int32
        var transfer: Int32
        var outOffset: Int32
    }

    private static let kernelSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct ConvertParams {
        int2 origin;
        int2 size;
        float kr, kb;
        float yOffset, yScale, cOffset, cScale;
        float codeScale;
        float2 chroma;
        int transfer;
    };

    struct ResampleParams {
        int2 inSize;
        int2 outSize;
        float start;
        float step;
        int vertical;
        int encode;
        int transfer;
        int outOffset;
    };

    // Transfer curves (SOURCE_TRANSFER_*): BT.709 (also BT.601 and BT.2020), sRGB, gamma 2.2, gamma 2.8.
    static float to_linear(float v, int transfer) {
        switch (transfer) {
        case 0: return v < 0.081f ? v / 4.5f : pow((v + 0.099f) / 1.099f, 1.0f / 0.45f);
        case 1: return v <= 0.04045f ? v / 12.92f : pow((v + 0.055f) / 1.055f, 2.4f);
        case 2: return pow(v, 2.2f);
        case 3: return pow(v, 2.8f);
        default: return v;
        }
    }

    static float from_linear(float l, int transfer) {
        switch (transfer) {
        case 0: return l < 0.018f ? 4.5f * l : 1.099f * pow(l, 0.45f) - 0.099f;
        case 1: return l <= 0.0031308f ? 12.92f * l : 1.055f * pow(l, 1.0f / 2.4f) - 0.055f;
        case 2: return pow(l, 1.0f / 2.2f);
        case 3: return pow(l, 1.0f / 2.8f);
        default: return l;
        }
    }

    // Catmull-Rom: passes through the samples, weights sum to 1.
    static float cubic(float x) {
        x = fabs(x);
        if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
        if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
        return 0.0f;
    }

    static float lanczos3(float x) {
        x = fabs(x);
        if (x < 1e-6f) return 1.0f;
        if (x >= 3.0f) return 0.0f;
        float px = M_PI_F * x;
        return 3.0f * sin(px) * sin(px / 3.0f) / (px * px);
    }

    // One pixel of the region: luma code, chroma interpolated at this luma position, matrix, clamp to 0..1, linear light.
    kernel void convert_window(texture2d<float, access::read> luma [[texture(0)]],
                               texture2d<float, access::read> chroma [[texture(1)]],
                               device float *linear [[buffer(0)]],
                               constant ConvertParams &p [[buffer(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
        if (int(gid.x) >= p.size.x || int(gid.y) >= p.size.y) return;
        int x = p.origin.x + int(gid.x), y = p.origin.y + int(gid.y);
        float code = luma.read(uint2(x, y)).r * p.codeScale;
        float cx = (float(x) - p.chroma.x) * 0.5f, cy = (float(y) - p.chroma.y) * 0.5f;
        int ix = int(floor(cx)), iy = int(floor(cy));
        float fx = cx - float(ix), fy = cy - float(iy);
        int cw = int(chroma.get_width()), ch = int(chroma.get_height());
        float2 c = 0.0f;
        for (int j = -1; j <= 2; j++) {
            float wy = cubic(float(j) - fy);
            uint yy = uint(clamp(iy + j, 0, ch - 1));
            for (int i = -1; i <= 2; i++) {
                uint xx = uint(clamp(ix + i, 0, cw - 1));
                c += wy * cubic(float(i) - fx) * chroma.read(uint2(xx, yy)).rg;
            }
        }
        c *= p.codeScale;
        float Y = (code - p.yOffset) / p.yScale;
        float cb = (c.x - p.cOffset) / p.cScale, cr = (c.y - p.cOffset) / p.cScale;
        float r = Y + 2.0f * (1.0f - p.kr) * cr;
        float b = Y + 2.0f * (1.0f - p.kb) * cb;
        float g = (Y - p.kr * r - p.kb * b) / (1.0f - p.kr - p.kb);
        float3 rgb = clamp(float3(r, g, b), 0.0f, 1.0f);
        int plane = p.size.x * p.size.y, at = int(gid.y) * p.size.x + int(gid.x);
        linear[at] = to_linear(rgb.r, p.transfer);
        linear[plane + at] = to_linear(rgb.g, p.transfer);
        linear[2 * plane + at] = to_linear(rgb.b, p.transfer);
    }

    // Lanczos3 along one axis, the filter stretched by the step when it scales down; output pixel o sits at
    // start + o · step in input coordinates. The last pass puts the transfer curve back and clamps to 0..1.
    kernel void resample_axis(device const float *input [[buffer(0)]],
                              device float *output [[buffer(1)]],
                              constant ResampleParams &p [[buffer(2)]],
                              uint3 gid [[thread_position_in_grid]]) {
        if (int(gid.x) >= p.outSize.x || int(gid.y) >= p.outSize.y || gid.z >= 3) return;
        int along = p.vertical != 0 ? int(gid.y) : int(gid.x);
        int n = p.vertical != 0 ? p.inSize.y : p.inSize.x;
        float center = p.start + float(along) * p.step;
        float stretch = max(p.step, 1.0f);
        float reach = 3.0f * stretch;
        int lo = int(ceil(center - reach)), hi = int(floor(center + reach));
        device const float *plane = input + int(gid.z) * p.inSize.x * p.inSize.y;
        float sum = 0.0f, weights = 0.0f;
        for (int k = lo; k <= hi; k++) {
            float w = lanczos3((float(k) - center) / stretch);
            int kk = clamp(k, 0, n - 1);
            float v = p.vertical != 0 ? plane[kk * p.inSize.x + int(gid.x)] : plane[int(gid.y) * p.inSize.x + kk];
            sum += w * v;
            weights += w;
        }
        float v = sum / weights;
        if (p.encode != 0) v = clamp(from_linear(max(v, 0.0f), p.transfer), 0.0f, 1.0f);
        output[p.outOffset + int(gid.z) * p.outSize.x * p.outSize.y + int(gid.y) * p.outSize.x + int(gid.x)] = v;
    }
    """
}
