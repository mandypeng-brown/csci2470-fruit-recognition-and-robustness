import Foundation
import Vision
import ImageIO
import CoreGraphics

struct Record: Decodable { let key: String; let image_path: String }
struct Dataset: Decodable { let records: [Record] }
let root = URL(fileURLWithPath: CommandLine.arguments[1])
let records = try JSONDecoder().decode(Dataset.self, from: Data(contentsOf: root.appendingPathComponent("labels.json"))).records
var prints: [VNFeaturePrintObservation] = []
var previews: [[UInt8]] = []
let side = 24
for row in records {
    let url = root.appendingPathComponent(row.image_path)
    let source = CGImageSourceCreateWithURL(url as CFURL, nil)!
    let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: 640
    ] as CFDictionary)!
    let request = VNGenerateImageFeaturePrintRequest()
    request.revision = VNGenerateImageFeaturePrintRequestRevision2
    try VNImageRequestHandler(cgImage: image).perform([request])
    prints.append(request.results!.first!)
    var pixels = [UInt8](repeating: 0, count: side * side * 4)
    pixels.withUnsafeMutableBytes { buffer in
        let ctx = CGContext(data: buffer.baseAddress, width: side, height: side, bitsPerComponent: 8,
                            bytesPerRow: side * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
    }
    previews.append(pixels)
}
for i in records.indices {
    for j in (i+1)..<records.count {
        var distance: Float = 0
        try prints[i].computeDistance(&distance, to: prints[j])
        var error = 0
        for k in stride(from: 0, to: side*side*4, by: 4) {
            error += abs(Int(previews[i][k]) - Int(previews[j][k]))
            error += abs(Int(previews[i][k+1]) - Int(previews[j][k+1]))
            error += abs(Int(previews[i][k+2]) - Int(previews[j][k+2]))
        }
        let mae = Double(error) / Double(side*side*3)
        if distance < 0.63 || mae < 19 {
            print("\(i)\t\(j)\t\(distance)\t\(mae)")
        }
    }
}
