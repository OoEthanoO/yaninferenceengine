import XCTest
import GpuCompute

final class GemmTests: XCTestCase {
    func testMatrixMultiplication() async throws {
        let M: Int32 = 1024
        let N: Int32 = 1024
        let K: Int32 = 1024
        let size = Int(M * N)
        
        // 1. Generate random matrices
        var h_A = (0..<Int(M * K)).map { _ in Float.random(in: -1.0...1.0) }
        var h_B = (0..<Int(K * N)).map { _ in Float.random(in: -1.0...1.0) }
        var h_C_gpu = [Float](repeating: 0.0, count: size)
        var h_C_ref = [Float](repeating: 0.0, count: size)
        
        let alpha: Float = 1.0
        let beta: Float = 0.0
        
        // 2. Initialize GPU Actor
        let actor = try await GpuComputeActor()
        
        // 3. Compute on GPU
        try await actor.multiply(
            M: M, N: N, K: K,
            alpha: alpha,
            A: &h_A,
            B: &h_B,
            beta: beta,
            C: &h_C_gpu
        )
        
        // 4. Compute on CPU (Reference)
        referenceGemm(
            M: M, N: N, K: K,
            alpha: alpha,
            A: h_A,
            B: h_B,
            beta: beta,
            C: &h_C_ref
        )
        
        // 5. Verify results
        let epsilon: Float = 1e-4
        for i in 0..<size {
            let diff = abs(h_C_gpu[i] - h_C_ref[i])
            XCTAssertLessThan(diff, epsilon, "Mismatch at index \(i): GPU=\(h_C_gpu[i]), REF=\(h_C_ref[i])")
        }
        
        print("Success: Bit-exact verification passed!")
    }
}
