// Talos-O Phase 7 Autonomic Brainstem — Strict 2-Column Containment (Cols 0-1)
// Entry symbols:
//   - "cortex_2col:init_and_step"  : One-time static load_pdi + Tick 1 (cold start / TDR / s0i3)
//   - "cortex_2col:brainstem_step" : Zero-reload steady-state 10 Hz tick (preserves L1/L2 recurrence)
module @talos_cortex_brainstem_2col {
  aie.device(npu2_2col) @cortex_2col {
    func.func private @mpc_50step_aie2p(memref<1024xi32>, memref<64xi32>, memref<16xi32>) attributes {link_with = "mpc_core.o"}
    func.func private @kuramoto_aie2p(memref<1024xi32>, memref<1024xi32>, memref<64xi16>,
                                      memref<1024xi32>, memref<16xi32>) attributes {link_with = "kuramoto_core.o"}
    func.func private @stdp_i8_aie2p(memref<4096xi8>, memref<4096xi8>, memref<16xi32>) attributes {link_with = "stdp_core.o"}
    func.func private @epistemic_audit_aie2p(memref<1024xbf16>, memref<16xi32>,
                                             memref<16xi32>, memref<16xi32>, memref<1024xi32>) attributes {link_with = "audit_core.o"}

    %shim_0_0 = aie.tile(0, 0)
    %shim_1_0 = aie.tile(1, 0)
    %mem_0_1  = aie.tile(0, 1)
    %mem_1_1  = aie.tile(1, 1)

    %tile_0_2 = aie.tile(0, 2) // MPC 50-step predictor
    %tile_0_3 = aie.tile(0, 3) // Kuramoto 64-oscillator integrator
    %tile_1_2 = aie.tile(1, 2) // STDP 8 KiB INT8 synaptic engine
    %tile_1_3 = aie.tile(1, 3) // Epistemic audit & AUT2 packet finalizer

    // Persistent on-silicon L1 state buffers
    %mpc_state_l1      = aie.buffer(%tile_0_2) {sym_name = "mpc_state_l1"}      : memref<64xi32>
    %kuramoto_phase_l1 = aie.buffer(%tile_0_3) {sym_name = "kuramoto_phase_l1"} : memref<64xi16>
    %stdp_weights_l1   = aie.buffer(%tile_1_2) {sym_name = "stdp_weights_l1"}   : memref<4096xi8>

    // Column 0 ObjectFIFOs staged via MemTile (0,1)
    aie.objectfifo @of_bo0_in(%shim_0_0, {%mem_0_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @of_bo0_to_col0(%mem_0_1, {%tile_0_2, %tile_0_3}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@of_bo0_in] -> [@of_bo0_to_col0] ([] [])

    aie.objectfifo @of_bo1_seed_in(%shim_0_0, {%mem_0_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @of_bo1_seed_core(%mem_0_1, {%tile_0_3}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@of_bo1_seed_in] -> [@of_bo1_seed_core] ([] [])

    aie.objectfifo @of_bo1_ckpt_core(%tile_0_3, {%mem_0_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @of_bo1_ckpt_out(%mem_0_1, {%shim_0_0}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@of_bo1_ckpt_core] -> [@of_bo1_ckpt_out] ([] [])

    // Column 1 ObjectFIFOs staged via MemTile (1,1)
    aie.objectfifo @of_bo2_stdp(%shim_1_0, {%mem_1_1}, 2 : i32) : !aie.objectfifo<memref<4096xi8>>
    aie.objectfifo @of_stdp_in(%mem_1_1, {%tile_1_2}, 2 : i32) : !aie.objectfifo<memref<4096xi8>>
    aie.objectfifo.link [@of_bo2_stdp] -> [@of_stdp_in] ([] [])

    aie.objectfifo @of_bo2_audit(%shim_1_0, {%mem_1_1}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo @of_audit_in(%mem_1_1, {%tile_1_3}, 2 : i32) : !aie.objectfifo<memref<1024xbf16>>
    aie.objectfifo.link [@of_bo2_audit] -> [@of_audit_in] ([] [])

    aie.objectfifo @of_bo3_core(%tile_1_3, {%mem_1_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @of_bo3_out(%mem_1_1, {%shim_1_0}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo.link [@of_bo3_core] -> [@of_bo3_out] ([] [])

    // Inter-core summary packets: (0,3)->(1,3) West L1 & (1,2)->(1,3) South L1 use 0 DMA channels
    aie.objectfifo @of_mpc_pkt(%tile_0_2, {%tile_1_3}, 2 : i32)  : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @of_kura_pkt(%tile_0_3, {%tile_1_3}, 2 : i32) : !aie.objectfifo<memref<16xi32>>
    aie.objectfifo @of_stdp_pkt(%tile_1_2, {%tile_1_3}, 2 : i32) : !aie.objectfifo<memref<16xi32>>

    // Core (0,2): 50-Step MPC
    %core_0_2 = aie.core(%tile_0_2) {
      %c0 = arith.constant 0 : index
      %cmax = arith.constant 0x7FFFFFFF : index
      %c1 = arith.constant 1 : index
      scf.for %iter = %c0 to %cmax step %c1 {
        %buf_in  = aie.objectfifo.acquire @of_bo0_to_col0(Consume, 1) : memref<1024xi32>
        %buf_out = aie.objectfifo.acquire @of_mpc_pkt(Produce, 1)     : memref<16xi32>

        func.call @mpc_50step_aie2p(%buf_in, %mpc_state_l1, %buf_out)
            : (memref<1024xi32>, memref<64xi32>, memref<16xi32>) -> ()

        aie.objectfifo.release @of_bo0_to_col0(Consume, 1)
        aie.objectfifo.release @of_mpc_pkt(Produce, 1)
      }
      aie.end
    } {stack_size = 2048 : i32, stack_bank = 0 : i32}

    // Core (0,3): Kuramoto 64-Oscillator Integrator + bo1 Seed/Checkpoint
    %core_0_3 = aie.core(%tile_0_3) {
      %c0 = arith.constant 0 : index
      %cmax = arith.constant 0x7FFFFFFF : index
      %c1 = arith.constant 1 : index
      scf.for %iter = %c0 to %cmax step %c1 {
        %buf_in   = aie.objectfifo.acquire @of_bo0_to_col0(Consume, 1)   : memref<1024xi32>
        %buf_seed = aie.objectfifo.acquire @of_bo1_seed_core(Consume, 1) : memref<1024xi32>
        %buf_ckpt = aie.objectfifo.acquire @of_bo1_ckpt_core(Produce, 1) : memref<1024xi32>
        %buf_pkt  = aie.objectfifo.acquire @of_kura_pkt(Produce, 1)      : memref<16xi32>

        func.call @kuramoto_aie2p(%buf_in, %buf_seed, %kuramoto_phase_l1, %buf_ckpt, %buf_pkt)
            : (memref<1024xi32>, memref<1024xi32>, memref<64xi16>, memref<1024xi32>, memref<16xi32>) -> ()

        aie.objectfifo.release @of_bo0_to_col0(Consume, 1)
        aie.objectfifo.release @of_bo1_seed_core(Consume, 1)
        aie.objectfifo.release @of_bo1_ckpt_core(Produce, 1)
        aie.objectfifo.release @of_kura_pkt(Produce, 1)
      }
      aie.end
    } {stack_size = 2048 : i32, stack_bank = 0 : i32}

    // Core (1,2): STDP 8 KiB INT8 Synaptic Engine
    %core_1_2 = aie.core(%tile_1_2) {
      %c0 = arith.constant 0 : index
      %cmax = arith.constant 0x7FFFFFFF : index
      %c1 = arith.constant 1 : index
      scf.for %iter = %c0 to %cmax step %c1 {
        %buf_tr  = aie.objectfifo.acquire @of_stdp_in(Consume, 1)  : memref<4096xi8>
        %buf_pkt = aie.objectfifo.acquire @of_stdp_pkt(Produce, 1) : memref<16xi32>

        func.call @stdp_i8_aie2p(%stdp_weights_l1, %buf_tr, %buf_pkt)
            : (memref<4096xi8>, memref<4096xi8>, memref<16xi32>) -> ()

        aie.objectfifo.release @of_stdp_in(Consume, 1)
        aie.objectfifo.release @of_stdp_pkt(Produce, 1)
      }
      aie.end
    } {stack_size = 2048 : i32, stack_bank = 0 : i32}

    // Core (1,3): Epistemic Audit & AUT2 Packet Finalizer
    %core_1_3 = aie.core(%tile_1_3) {
      %c0 = arith.constant 0 : index
      %cmax = arith.constant 0x7FFFFFFF : index
      %c1 = arith.constant 1 : index
      scf.for %iter = %c0 to %cmax step %c1 {
        %buf_aud  = aie.objectfifo.acquire @of_audit_in(Consume, 1)  : memref<1024xbf16>
        %buf_mpc  = aie.objectfifo.acquire @of_mpc_pkt(Consume, 1)   : memref<16xi32>
        %buf_kura = aie.objectfifo.acquire @of_kura_pkt(Consume, 1)  : memref<16xi32>
        %buf_stdp = aie.objectfifo.acquire @of_stdp_pkt(Consume, 1)  : memref<16xi32>
        %buf_out  = aie.objectfifo.acquire @of_bo3_core(Produce, 1)  : memref<1024xi32>

        func.call @epistemic_audit_aie2p(%buf_aud, %buf_mpc, %buf_kura, %buf_stdp, %buf_out)
            : (memref<1024xbf16>, memref<16xi32>, memref<16xi32>, memref<16xi32>, memref<1024xi32>) -> ()

        aie.objectfifo.release @of_audit_in(Consume, 1)
        aie.objectfifo.release @of_mpc_pkt(Consume, 1)
        aie.objectfifo.release @of_kura_pkt(Consume, 1)
        aie.objectfifo.release @of_stdp_pkt(Consume, 1)
        aie.objectfifo.release @of_bo3_core(Produce, 1)
      }
      aie.end
    } {stack_size = 2048 : i32, stack_bank = 0 : i32}

    // Sequence 1: One-time static PDI overlay load + Tick 1 (cold boot / TDR / s0i3 resume)
    aie.runtime_sequence @init_and_step(
        %bo0: memref<1024xi32>,
        %bo1: memref<1024xi32>,
        %bo2: memref<2048xi32>,
        %bo3: memref<1024xi32>) {
      aiex.npu.load_pdi { device_ref = @cortex_2col }
      aiex.npu.dma_memcpy_nd(%bo0[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo0_in, id = 0 : i64} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo1[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo1_seed_in, id = 1 : i64} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo2[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo2_stdp, id = 2 : i64} : memref<2048xi32>
      aiex.npu.dma_memcpy_nd(%bo2[0, 0, 4, 0][1, 1, 2, 256][0, 0, 256, 1])
          {metadata = @of_bo2_audit, id = 3 : i64} : memref<2048xi32>
      aiex.npu.dma_memcpy_nd(%bo1[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo1_ckpt_out, id = 4 : i64, issue_token = true} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo3[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo3_out, id = 5 : i64, issue_token = true} : memref<1024xi32>
      aiex.npu.dma_wait {symbol = @of_bo1_ckpt_out}
      aiex.npu.dma_wait {symbol = @of_bo3_out}
    }

    // Sequence 2: Steady-state zero-reload tick (preserves live L1/L2 recurrent state)
    aie.runtime_sequence @brainstem_step(
        %bo0: memref<1024xi32>,
        %bo1: memref<1024xi32>,
        %bo2: memref<2048xi32>,
        %bo3: memref<1024xi32>) {
      aiex.npu.dma_memcpy_nd(%bo0[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo0_in, id = 0 : i64} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo1[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo1_seed_in, id = 1 : i64} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo2[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo2_stdp, id = 2 : i64} : memref<2048xi32>
      aiex.npu.dma_memcpy_nd(%bo2[0, 0, 4, 0][1, 1, 2, 256][0, 0, 256, 1])
          {metadata = @of_bo2_audit, id = 3 : i64} : memref<2048xi32>
      aiex.npu.dma_memcpy_nd(%bo1[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo1_ckpt_out, id = 4 : i64, issue_token = true} : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo3[0, 0, 0, 0][1, 1, 4, 256][0, 0, 256, 1])
          {metadata = @of_bo3_out, id = 5 : i64, issue_token = true} : memref<1024xi32>
      aiex.npu.dma_wait {symbol = @of_bo1_ckpt_out}
      aiex.npu.dma_wait {symbol = @of_bo3_out}
    }
  }
}
