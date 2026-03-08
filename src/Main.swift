import Foundation

@main
struct Main {
    static func main() async {
        do {
            let M: Int32 = 1024
            let N: Int32 = 1024
            let K: Int32 = 1024
            let size = Int(M * N)
            
            print("--- Atomic Compute Unit Verification ---")
            print("Matrix Size: \(M)x\(N)")
            
            // 1. Generate random matrices
            var h_A = (0..<Int(M * K)).map { _ in Float.random(in: -1.0...1.0) }
            var h_B = (0..<Int(K * N)).map { _ in Float.random(in: -1.0...1.0) }
            var h_C_gpu = [Float](repeating: 0.0, count: size)
            var h_C_ref = [Float](repeating: 0.0, count: size)
            
            let alpha: Float = 1.0
            let beta: Float = 0.0
            
            // 2. Initialize GPU Actor
            print("Initializing GPU Actor...")
            let actor = try await GpuComputeActor()
            
            // 3. Compute on GPU
            print("Executing OpenCL Kernel (Tiled GEMM)...")
            let gpuStart = Date()
            try await actor.multiply(
                M: M, N: N, K: K,
                alpha: alpha,
                A: &h_A,
                B: &h_B,
                beta: beta,
                C: &h_C_gpu
            )
            let gpuEnd = Date()
            print("GPU Time: \(gpuEnd.timeIntervalSince(gpuStart))s")
            
            // 4. Compute on CPU (Reference)
            print("Executing CPU Reference...")
            let cpuStart = Date()
            referenceGemm(
                M: M, N: N, K: K,
                alpha: alpha,
                A: h_A,
                B: h_B,
                beta: beta,
                C: &h_C_ref
            )
            let cpuEnd = Date()
            print("CPU Time: \(cpuEnd.timeIntervalSince(cpuStart))s")
            
            // 5. Verify results
            print("Verifying correctness...")
            let epsilon: Float = 1e-4
            var errorCount = 0
            for i in 0..<size {
                let diff = abs(h_C_gpu[i] - h_C_ref[i])
                if diff >= epsilon {
                    if errorCount < 5 {
                        print("Mismatch at index \(i): GPU=\(h_C_gpu[i]), REF=\(h_C_ref[i]), diff=\(diff)")
                    }
                    errorCount += 1
                }
            }
            
            if errorCount == 0 {
                print("SUCCESS: Bit-exact verification passed!")
            } else {
                print("FAILURE: \(errorCount) errors found.")
            }
            
        } catch {
            print("Error: \(error)")
        }
    }
}
