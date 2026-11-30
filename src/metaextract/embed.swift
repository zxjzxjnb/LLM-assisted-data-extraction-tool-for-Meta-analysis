// Run from the benchmark script. JSON arrays enter over stdin; one vector per line.
import Foundation
import NaturalLanguage

guard let encoder = NLEmbedding.sentenceEmbedding(for: .english, revision: 1) else {
    fatalError("English sentence embedding revision 1 is unavailable")
}
let input = FileHandle.standardInput.readDataToEndOfFile()
let passages = try JSONDecoder().decode([String].self, from: input)
for passage in passages {
    let vector = encoder.vector(for: passage) ?? Array(repeating: 0.0, count: encoder.dimension)
    let encoded = try JSONEncoder().encode(vector.map(Float.init))
    print(String(decoding: encoded, as: UTF8.self))
}
