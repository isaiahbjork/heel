// Mac test: H264Depacketizer turns the hub's Annex-B access units into sample buffers VideoToolbox decodes.
import AVFoundation
import VideoToolbox
let data = try! Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
var aus: [Data] = []
var i = 0
while i + 4 <= data.count {
    let n = Int(data[i]) << 24 | Int(data[i + 1]) << 16 | Int(data[i + 2]) << 8 | Int(data[i + 3])
    aus.append(data.subdata(in: (i + 4)..<(i + 4 + n))); i += 4 + n
}
let dep = H264Depacketizer()
var session: VTDecompressionSession?
var decoded = 0, samples = 0
for au in aus {
    guard let (sb, dims) = dep.sample(au) else { continue }
    samples += 1
    if session == nil {
        precondition(dims.width == 1280 && dims.height == 720, "dims \(dims)")
        VTDecompressionSessionCreate(allocator: nil, formatDescription: dep.format!, decoderSpecification: nil,
                                     imageBufferAttributes: nil, outputCallback: nil, decompressionSessionOut: &session)
    }
    VTDecompressionSessionDecodeFrame(session!, sampleBuffer: sb, flags: [], infoFlagsOut: nil) { st, _, img, _, _ in
        if st == noErr, img != nil { decoded += 1 }
    }
}
VTDecompressionSessionWaitForAsynchronousFrames(session!)
print("access units \(aus.count), samples \(samples), decoded \(decoded)")
print(decoded == aus.count ? "ALL OK" : "FAIL")
