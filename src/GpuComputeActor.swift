import Foundation
import OpenCL

public enum OpenCLError: Error {
    case initializationFailed(String)
    case kernelExecutionFailed(Int32)
    case memoryAllocationFailed
}

/**
 * GpuComputeActor
 * 
 * Orchestrates OpenCL operations in a thread-safe, non-blocking manner using Swift Concurrency.
 */
public actor GpuComputeActor {
    private var context: cl_context?
    private var queue: cl_command_queue?
    private var program: cl_program?
    private var kernel: cl_kernel?
    
    public init() async throws {
        var err: Int32 = CL_SUCCESS
        
        // 1. Get Platform
        var platformId: cl_platform_id?
        err = clGetPlatformIDs(1, &platformId, nil)
        guard err == CL_SUCCESS, let pId = platformId else {
            throw OpenCLError.initializationFailed("Failed to get platform: \(err)")
        }
        
        // 2. Get Device (GPU)
        var deviceId: cl_device_id?
        err = clGetDeviceIDs(pId, cl_device_type(CL_DEVICE_TYPE_GPU), 1, &deviceId, nil)
        guard err == CL_SUCCESS, let dId = deviceId else {
            throw OpenCLError.initializationFailed("Failed to get device: \(err)")
        }
        
        // 3. Create Context
        context = clCreateContext(nil, 1, [dId], nil, nil, &err)
        guard err == CL_SUCCESS, let ctx = context else {
            throw OpenCLError.initializationFailed("Failed to create context: \(err)")
        }
        
        // 4. Create Command Queue
        queue = clCreateCommandQueue(ctx, dId, 0, &err)
        guard err == CL_SUCCESS, queue != nil else {
            throw OpenCLError.initializationFailed("Failed to create queue: \(err)")
        }
        
        // 5. Load and Build Kernel
        try buildKernel(context: ctx, deviceId: dId)
    }
    
    private func buildKernel(context: cl_context, deviceId: cl_device_id) throws {
        // Load kernel source from gemm.cl
        let appSupportDir = FileManager.default.currentDirectoryPath
        let kernelPath = "\(appSupportDir)/gemm.cl"
        
        guard let source = try? String(contentsOfFile: kernelPath, encoding: .utf8) else {
            throw OpenCLError.initializationFailed("Failed to load kernel source from \(kernelPath)")
        }
        
        var err: Int32 = CL_SUCCESS
        let sourcePtr = (source as NSString).utf8String
        var lengths: Int = source.count
        
        var sourcePtrVar: UnsafePointer<Int8>? = sourcePtr
        let program = clCreateProgramWithSource(context, 1, &sourcePtrVar, &lengths, &err)
        guard err == CL_SUCCESS, let p = program else {
            throw OpenCLError.initializationFailed("Failed to create program: \(err)")
        }
        
        err = clBuildProgram(p, 1, [deviceId], nil, nil, nil)
        if err != CL_SUCCESS {
            // Get build log
            var logSize: Int = 0
            clGetProgramBuildInfo(p, deviceId, cl_program_build_info(CL_PROGRAM_BUILD_LOG), 0, nil, &logSize)
            let log = UnsafeMutablePointer<Int8>.allocate(capacity: logSize)
            clGetProgramBuildInfo(p, deviceId, cl_program_build_info(CL_PROGRAM_BUILD_LOG), logSize, log, nil)
            let logStr = String(cString: log)
            log.deallocate()
            throw OpenCLError.initializationFailed("Kernel build failed: \(logStr)")
        }
        
        self.program = p
        
        self.kernel = clCreateKernel(p, "gemm_tiled", &err)
        guard err == CL_SUCCESS else {
            throw OpenCLError.initializationFailed("Failed to create kernel: \(err)")
        }
    }
    
    public func multiply(
        M: Int32, N: Int32, K: Int32,
        alpha: Float,
        A: UnsafeMutablePointer<Float>,
        B: UnsafeMutablePointer<Float>,
        beta: Float,
        C: UnsafeMutablePointer<Float>
    ) async throws {
        guard let ctx = context, let q = queue, let k = kernel else {
            throw OpenCLError.initializationFailed("Not initialized")
        }
        
        var err: Int32 = CL_SUCCESS
        
        // Zero-copy buffers using CL_MEM_USE_HOST_PTR
        let memA = clCreateBuffer(ctx, cl_mem_flags(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR), Int(M * K) * 4, A, &err)
        let memB = clCreateBuffer(ctx, cl_mem_flags(CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR), Int(K * N) * 4, B, &err)
        let memC = clCreateBuffer(ctx, cl_mem_flags(CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR), Int(M * N) * 4, C, &err)
        
        guard err == CL_SUCCESS, let mA = memA, let mB = memB, let mC = memC else {
            throw OpenCLError.memoryAllocationFailed
        }
        
        // Set kernel arguments
        var m_arg = M
        var n_arg = N
        var k_arg = K
        var alpha_arg = alpha
        
        clSetKernelArg(k, 0, 4, &m_arg)
        clSetKernelArg(k, 1, 4, &n_arg)
        clSetKernelArg(k, 2, 4, &k_arg)
        clSetKernelArg(k, 3, 4, &alpha_arg)
        
        var mA_arg: cl_mem? = mA
        var mB_arg: cl_mem? = mB
        
        clSetKernelArg(k, 4, MemoryLayout<cl_mem>.size, &mA_arg)
        clSetKernelArg(k, 5, MemoryLayout<cl_mem>.size, &mB_arg)
        
        var beta_arg = beta
        var mC_arg: cl_mem? = mC
        
        clSetKernelArg(k, 6, 4, &beta_arg)
        clSetKernelArg(k, 7, MemoryLayout<cl_mem>.size, &mC_arg)
        
        // Define work sizes
        let localSize: [Int] = [16, 16]
        let globalSize: [Int] = [
            Int((Int(M) + 15) / 16 * 16),
            Int((Int(N) + 15) / 16 * 16)
        ]
        
        // Execute kernel
        err = clEnqueueNDRangeKernel(q, k, 2, nil, globalSize, localSize, 0, nil, nil)
        guard err == CL_SUCCESS else {
            throw OpenCLError.kernelExecutionFailed(err)
        }
        
        // Map back to sync memory
        clEnqueueMapBuffer(q, mC, cl_bool(CL_TRUE), cl_map_flags(CL_MAP_READ), 0, Int(M * N) * 4, 0, nil, nil, &err)
        
        clReleaseMemObject(mA)
        clReleaseMemObject(mB)
        clReleaseMemObject(mC)
    }
    
    deinit {
        if let k = kernel { clReleaseKernel(k) }
        if let p = program { clReleaseProgram(p) }
        if let q = queue { clReleaseCommandQueue(q) }
        if let ctx = context { clReleaseContext(ctx) }
    }
}
