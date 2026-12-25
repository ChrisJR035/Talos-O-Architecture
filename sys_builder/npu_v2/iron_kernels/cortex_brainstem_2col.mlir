// =============================================================================
// TALOS-O: 2-COLUMN (npu2_2col) 4-TILE AUTONOMIC BRAINSTEM (v2.0)
// Silicon: AMD Strix Halo XDNA 2 (Cols 0-1 Exclusive; Cols 2-7 Free for Offload)
//   Col 0: Shim(0,0) <-> Mem(0,1) <-> Core(0,2) [50-Step MPC] -> Core(0,3) [Kuramoto]
//   Col 1: Shim(1,0) <-> Mem(1,1) <-> Core(1,2) [STDP Core]   -> Core(1,3) [Epistemic Audit]
//   Inter-column: Core(0,2) -> Core(1,2) live thermal modulation packet (256 B)
// =============================================================================

module @talos_brainstem_2col attributes { aie.target = "npu2_2col" } {
  aie.device(npu2_2col) {

    // Physical tiles strictly bounded to Columns 0 and 1
    %tile_0_0 = aie.tile(0, 0)
    %tile_0_1 = aie.tile(0, 1)
    %tile_0_2 = aie.tile(0, 2)
    %tile_0_3 = aie.tile(0, 3)

    %tile_1_0 = aie.tile(1, 0)
    %tile_1_1 = aie.tile(1, 1)
    %tile_1_2 = aie.tile(1, 2)
    %tile_1_3 = aie.tile(1, 3)

    // Column 0 ObjectFIFOs (256B telemetry, 4KiB MPC/Kuramoto state, 256B cross-col mod)
    aie.objectfifo @tel_in_fifo      (%tile_0_0, {%tile_0_1}, 2 : i32) : !aie.objectfifo<memref<64xi32>>
    aie.objectfifo @tel_mpc_fifo     (%tile_0_1, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>

    aie.objectfifo @state_in_fifo    (%tile_0_0, {%tile_0_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @state_mpc_fifo   (%tile_0_1, {%tile_0_2}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>

    aie.objectfifo @mpc_to_kur_fifo  (%tile_0_2, {%tile_0_3}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @mpc_to_stdp_fifo (%tile_0_2, {%tile_1_2}, 2 : i32) : !aie.objectfifo<memref<64xi32>>

    aie.objectfifo @kur_out_fifo     (%tile_0_3, {%tile_0_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @auton_out_fifo   (%tile_0_1, {%tile_0_0}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>

    // Column 1 ObjectFIFOs (8KiB synaptic tensor streamed as 2 x 4KiB chunks)
    aie.objectfifo @syn_in_fifo        (%tile_1_0, {%tile_1_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @syn_stdp_fifo      (%tile_1_1, {%tile_1_2}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @stdp_to_audit_fifo (%tile_1_2, {%tile_1_3}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @audit_out_fifo     (%tile_1_3, {%tile_1_1}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>
    aie.objectfifo @syn_out_fifo       (%tile_1_1, {%tile_1_0}, 2 : i32) : !aie.objectfifo<memref<1024xi32>>

    // MemTile ObjectFIFO Links
    "aie.objectfifo.link"() {fifoIns = [@tel_in_fifo],    fifoOuts = [@tel_mpc_fifo],   src_offsets = [], dst_offsets = []} : () -> ()
    "aie.objectfifo.link"() {fifoIns = [@state_in_fifo],  fifoOuts = [@state_mpc_fifo], src_offsets = [], dst_offsets = []} : () -> ()
    "aie.objectfifo.link"() {fifoIns = [@kur_out_fifo],   fifoOuts = [@auton_out_fifo], src_offsets = [], dst_offsets = []} : () -> ()
    "aie.objectfifo.link"() {fifoIns = [@syn_in_fifo],    fifoOuts = [@syn_stdp_fifo],  src_offsets = [], dst_offsets = []} : () -> ()
    "aie.objectfifo.link"() {fifoIns = [@audit_out_fifo], fifoOuts = [@syn_out_fifo],   src_offsets = [], dst_offsets = []} : () -> ()

    // =========================================================================
    // TILE (0, 2): 50-STEP MPC THERMAL & FREE-ENERGY STATE-SPACE FORECASTER
    // =========================================================================
    %core_0_2 = aie.core(%tile_0_2) {
      cf.br ^loop
    ^loop:
      %sv_tel = aie.objectfifo.acquire @tel_mpc_fifo(Consume, 1) : !aie.objectfifosubview<memref<64xi32>>
      %sv_st  = aie.objectfifo.acquire @state_mpc_fifo(Consume, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %sv_kur = aie.objectfifo.acquire @mpc_to_kur_fifo(Produce, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %sv_mod = aie.objectfifo.acquire @mpc_to_stdp_fifo(Produce, 1) : !aie.objectfifosubview<memref<64xi32>>

      %tel = aie.objectfifo.subview.access %sv_tel[0] : !aie.objectfifosubview<memref<64xi32>> -> memref<64xi32>
      %st  = aie.objectfifo.subview.access %sv_st[0]  : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>
      %kur = aie.objectfifo.subview.access %sv_kur[0] : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>
      %mod = aie.objectfifo.subview.access %sv_mod[0] : !aie.objectfifosubview<memref<64xi32>> -> memref<64xi32>

      %c0     = arith.constant 0 : index
      %c1     = arith.constant 1 : index
      %c2     = arith.constant 2 : index
      %c3     = arith.constant 3 : index
      %c4     = arith.constant 4 : index
      %c5     = arith.constant 5 : index
      %c6     = arith.constant 6 : index
      %c50    = arith.constant 50 : index
      %c64    = arith.constant 64 : index
      %c1024  = arith.constant 1024 : index

      %z32    = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      %c4_i32 = arith.constant 4 : i32
      %c6_i32 = arith.constant 6 : i32
      %c8_i32 = arith.constant 8 : i32
      %c10_i32 = arith.constant 10 : i32
      %c16_i32 = arith.constant 16 : i32
      %c26_i32 = arith.constant 26 : i32
      %c255   = arith.constant 255 : i32

      // Copy persistent state_in -> mpc_to_kur
      scf.for %i = %c0 to %c1024 step %c1 {
        %v = memref.load %st[%i] : memref<1024xi32>
        memref.store %v, %kur[%i] : memref<1024xi32>
      }

      // Extract BiophysicalState signals: word 4 byte 0 = thermal_state, word 54 = pkg_power_mw
      %w_therm = memref.load %tel[%c4] : memref<64xi32>
      %therm_st = arith.andi %w_therm, %c255 : i32
      %c54 = arith.constant 54 : index
      %ppt_mw = memref.load %tel[%c54] : memref<64xi32>

      // Initial Q8 state from bo1 words 0..3 (fallback T0=45.0C=11520 if uninitialized)
      %raw_t0  = memref.load %st[%c0] : memref<1024xi32>
      %raw_dt0 = memref.load %st[%c1] : memref<1024xi32>
      %is_zero = arith.cmpi eq, %raw_t0, %z32 : i32
      %def_t0  = arith.constant 11520 : i32
      %t_init  = arith.select %is_zero, %def_t0, %raw_t0 : i32

      %t_target = arith.constant 16640 : i32 // 65.0C in Q8
      %t_soft   = arith.constant 18944 : i32 // 74.0C in Q8
      %t_hard   = arith.constant 21504 : i32 // 84.0C in Q8
      %ppt_q8   = arith.shrsi %ppt_mw, %c8_i32 : i32

      // 50-step (5.0 s at 100 ms/step) discrete linear state-space MPC rollout
      %t_final, %dt_final, %f_acc = scf.for %k = %c0 to %c50 step %c1
          iter_args(%tk = %t_init, %dtk = %raw_dt0, %fsum = %z32) -> (i32, i32, i32) {
        %dt_step = arith.muli %dtk, %c26_i32 : i32
        %dt_inc  = arith.shrsi %dt_step, %c8_i32 : i32
        %t_next  = arith.addi %tk, %dt_inc : i32

        %damp    = arith.shrsi %dtk, %c4_i32 : i32
        %dt_d    = arith.subi %dtk, %damp : i32
        %err     = arith.subi %t_next, %t_target : i32
        %cool    = arith.shrsi %err, %c6_i32 : i32
        %drive   = arith.shrsi %ppt_q8, %c8_i32 : i32
        %dt_tmp  = arith.subi %dt_d, %cool : i32
        %dt_next = arith.addi %dt_tmp, %drive : i32

        %over_p  = arith.cmpi sgt, %err, %z32 : i32
        %over    = arith.select %over_p, %err, %z32 : i32
        %ov_sq   = arith.muli %over, %over : i32
        %f_step  = arith.shrsi %ov_sq, %c10_i32 : i32
        %f_next  = arith.addi %fsum, %f_step : i32
        scf.yield %t_next, %dt_next, %f_next : i32, i32, i32
      }

      // Compute MPC brake hint (0=NORM, 1=SOFT, 2=HARD)
      %is_hard = arith.cmpi sge, %t_final, %t_hard : i32
      %is_soft = arith.cmpi sge, %t_final, %t_soft : i32
      %b_soft  = arith.select %is_soft, %c1_i32, %therm_st : i32
      %b_hint  = arith.select %is_hard, %c2_i32, %b_soft : i32

      // Stamp MPC forecast header into mpc_to_kur[0..5]
      %magic_aut = arith.constant 1096107058 : i32 // 0x41555432 ("AUT2")
      memref.store %magic_aut, %kur[%c0] : memref<1024xi32>
      memref.store %t_final,   %kur[%c1] : memref<1024xi32>
      memref.store %dt_final,  %kur[%c2] : memref<1024xi32>
      memref.store %f_acc,     %kur[%c3] : memref<1024xi32>
      memref.store %b_hint,    %kur[%c4] : memref<1024xi32>
      memref.store %ppt_mw,    %kur[%c5] : memref<1024xi32>

      // Forward modulation packet to Col 1 STDP Core(1,2)
      %tel0 = memref.load %tel[%c0] : memref<64xi32>
      scf.for %j = %c0 to %c64 step %c1 {
        memref.store %z32, %mod[%j] : memref<64xi32>
      }
      memref.store %tel0,   %mod[%c0] : memref<64xi32>
      memref.store %b_hint, %mod[%c1] : memref<64xi32>
      memref.store %t_final,%mod[%c2] : memref<64xi32>
      memref.store %f_acc,  %mod[%c3] : memref<64xi32>

      aie.objectfifo.release @tel_mpc_fifo(Consume, 1)
      aie.objectfifo.release @state_mpc_fifo(Consume, 1)
      aie.objectfifo.release @mpc_to_kur_fifo(Produce, 1)
      aie.objectfifo.release @mpc_to_stdp_fifo(Produce, 1)
      cf.br ^loop
    }

    // =========================================================================
    // TILE (0, 3): KURAMOTO 16-OSCILLATOR Q15 PHASE-COHERENCE ENGINE
    // =========================================================================
    %core_0_3 = aie.core(%tile_0_3) {
      cf.br ^loop
    ^loop:
      %sv_in  = aie.objectfifo.acquire @mpc_to_kur_fifo(Consume, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %sv_out = aie.objectfifo.acquire @kur_out_fifo(Produce, 1) : !aie.objectfifosubview<memref<1024xi32>>

      %in  = aie.objectfifo.subview.access %sv_in[0]  : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>
      %out = aie.objectfifo.subview.access %sv_out[0] : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>

      %c0     = arith.constant 0 : index
      %c1     = arith.constant 1 : index
      %c6     = arith.constant 6 : index
      %c7     = arith.constant 7 : index
      %c16    = arith.constant 16 : index
      %c32    = arith.constant 32 : index
      %c1024  = arith.constant 1024 : index

      %z32    = arith.constant 0 : i32
      %c4_i32 = arith.constant 4 : i32
      %c15_i32 = arith.constant 15 : i32
      %q15_one = arith.constant 32767 : i32
      %q15_six = arith.constant 5461 : i32  // 32767 / 6
      %q15_half = arith.constant 16384 : i32

      // Pass MPC header & state through to output buffer
      scf.for %i = %c0 to %c1024 step %c1 {
        %v = memref.load %in[%i] : memref<1024xi32>
        memref.store %v, %out[%i] : memref<1024xi32>
      }

      // Compute mean phase across 16 oscillators stored in words 16..31 (Q15)
      %sum_th = scf.for %i = %c16 to %c32 step %c1 iter_args(%acc = %z32) -> (i32) {
        %th = memref.load %in[%i] : memref<1024xi32>
        %na = arith.addi %acc, %th : i32
        scf.yield %na : i32
      }
      %mean_th = arith.shrsi %sum_th, %c4_i32 : i32

      // Update each oscillator via Global + Ring Kuramoto coupling (scalar recurrence avoids <16 x s32> G_MUL)
      %sum_c, %sum_s, %last_th = scf.for %i = %c16 to %c32 step %c1
          iter_args(%ac = %z32, %as = %z32, %prev_th = %mean_th) -> (i32, i32, i32) {
        %th   = memref.load %in[%i] : memref<1024xi32>
        %d_g  = arith.subi %mean_th, %th : i32
        %d_n  = arith.subi %prev_th, %th : i32
        %d_ns = arith.shrsi %d_n, %c4_i32 : i32
        %diff = arith.addi %d_g, %d_ns : i32
        // Q15 cubic sine approx: sin(d) ~ d - (d^3 / 6)
        %d2   = arith.muli %diff, %diff : i32
        %d2q  = arith.shrsi %d2, %c15_i32 : i32
        %d3   = arith.muli %d2q, %diff : i32
        %d3q  = arith.shrsi %d3, %c15_i32 : i32
        %d3s  = arith.muli %d3q, %q15_six : i32
        %d3f  = arith.shrsi %d3s, %c15_i32 : i32
        %sin_d = arith.subi %diff, %d3f : i32

        // Phase step: th_new = th + (K * sin(diff)) >> 4
        %step = arith.shrsi %sin_d, %c4_i32 : i32
        %th_n = arith.addi %th, %step : i32
        memref.store %th_n, %out[%i] : memref<1024xi32>

        // Order parameter terms: cos(th_n) ~ 1 - th_n^2 / 2, sin(th_n) ~ th_n
        %t2   = arith.muli %th_n, %th_n : i32
        %t2q  = arith.shrsi %t2, %c15_i32 : i32
        %t2h  = arith.muli %t2q, %q15_half : i32
        %t2hf = arith.shrsi %t2h, %c15_i32 : i32
        %cos_t = arith.subi %q15_one, %t2hf : i32

        %nc = arith.addi %ac, %cos_t : i32
        %ns = arith.addi %as, %th_n : i32
        scf.yield %nc, %ns, %th_n : i32, i32, i32
      }

      // Coherence R^2 = ((sum_c/16)^2 + (sum_s/16)^2) >> 15
      %mc  = arith.shrsi %sum_c, %c4_i32 : i32
      %ms  = arith.shrsi %sum_s, %c4_i32 : i32
      %mc2 = arith.muli %mc, %mc : i32
      %ms2 = arith.muli %ms, %ms : i32
      %r2_raw = arith.addi %mc2, %ms2 : i32
      %r2_q15 = arith.shrsi %r2_raw, %c15_i32 : i32

      memref.store %r2_q15,  %out[%c6] : memref<1024xi32>
      memref.store %mean_th, %out[%c7] : memref<1024xi32>

      aie.objectfifo.release @mpc_to_kur_fifo(Consume, 1)
      aie.objectfifo.release @kur_out_fifo(Produce, 1)
      cf.br ^loop
    }

    // =========================================================================
    // TILE (1, 2): THERMAL-DAMPED STDP SYNAPTIC PLASTICITY ENGINE
    // =========================================================================
    %core_1_2 = aie.core(%tile_1_2) {
      cf.br ^loop
    ^loop:
      %sv_mod = aie.objectfifo.acquire @mpc_to_stdp_fifo(Consume, 1) : !aie.objectfifosubview<memref<64xi32>>
      %mod = aie.objectfifo.subview.access %sv_mod[0] : !aie.objectfifosubview<memref<64xi32>> -> memref<64xi32>

      %c0     = arith.constant 0 : index
      %c1     = arith.constant 1 : index
      %c2     = arith.constant 2 : index
      %c16    = arith.constant 16 : index
      %c1024  = arith.constant 1024 : index

      %z32    = arith.constant 0 : i32
      %c6_i32 = arith.constant 6 : i32
      %c255   = arith.constant 255 : i32

      %mod_w0   = memref.load %mod[%c0] : memref<64xi32>
      %brake_h  = memref.load %mod[%c1] : memref<64xi32>
      %gain_raw = arith.andi %mod_w0, %c255 : i32
      // Damp plasticity to zero whenever MPC brake_hint > 0
      %is_norm  = arith.cmpi eq, %brake_h, %z32 : i32
      %gain     = arith.select %is_norm, %gain_raw, %z32 : i32

      // Chunk 0 (words 0..15 preserved as 64B SynapsePacketHeader; words 16..1023 STDP-modulated)
      %sv_in0  = aie.objectfifo.acquire @syn_stdp_fifo(Consume, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %sv_out0 = aie.objectfifo.acquire @stdp_to_audit_fifo(Produce, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %in0  = aie.objectfifo.subview.access %sv_in0[0]  : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>
      %out0 = aie.objectfifo.subview.access %sv_out0[0] : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>

      scf.for %i = %c0 to %c16 step %c1 {
        %h = memref.load %in0[%i] : memref<1024xi32>
        memref.store %h, %out0[%i] : memref<1024xi32>
      }
      scf.for %i = %c16 to %c1024 step %c1 {
        %w     = memref.load %in0[%i] : memref<1024xi32>
        %decay = arith.shrsi %w, %c6_i32 : i32
        %w_d   = arith.subi %w, %decay : i32
        %w_new = arith.addi %w_d, %gain : i32
        memref.store %w_new, %out0[%i] : memref<1024xi32>
      }
      aie.objectfifo.release @syn_stdp_fifo(Consume, 1)
      aie.objectfifo.release @stdp_to_audit_fifo(Produce, 1)

      // Chunk 1 (words 0..1023 STDP-modulated)
      %sv_in1  = aie.objectfifo.acquire @syn_stdp_fifo(Consume, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %sv_out1 = aie.objectfifo.acquire @stdp_to_audit_fifo(Produce, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %in1  = aie.objectfifo.subview.access %sv_in1[0]  : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>
      %out1 = aie.objectfifo.subview.access %sv_out1[0] : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>

      scf.for %i = %c0 to %c1024 step %c1 {
        %w     = memref.load %in1[%i] : memref<1024xi32>
        %decay = arith.shrsi %w, %c6_i32 : i32
        %w_d   = arith.subi %w, %decay : i32
        %w_new = arith.addi %w_d, %gain : i32
        memref.store %w_new, %out1[%i] : memref<1024xi32>
      }
      aie.objectfifo.release @syn_stdp_fifo(Consume, 1)
      aie.objectfifo.release @stdp_to_audit_fifo(Produce, 1)

      aie.objectfifo.release @mpc_to_stdp_fifo(Consume, 1)
      cf.br ^loop
    }

    // =========================================================================
    // TILE (1, 3): EPISTEMIC AUDIT, L1 ENERGY & INTEGRITY SCORER
    // =========================================================================
    %core_1_3 = aie.core(%tile_1_3) {
      cf.br ^loop
    ^loop:
      %c0     = arith.constant 0 : index
      %c1     = arith.constant 1 : index
      %c8     = arith.constant 8 : index
      %c9     = arith.constant 9 : index
      %c10    = arith.constant 10 : index
      %c11    = arith.constant 11 : index
      %c16    = arith.constant 16 : index
      %c1020  = arith.constant 1020 : index
      %c1021  = arith.constant 1021 : index
      %c1022  = arith.constant 1022 : index
      %c1023  = arith.constant 1023 : index
      %c1024  = arith.constant 1024 : index

      %z32    = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %audit_magic = arith.constant 1096107057 : i32 // 0x41555431 ("AUT1")

      // Chunk 0: forward payload & stamp audit metrics into SynapsePacketHeader::reserved[0..15] (words 8..11)
      %sv_in0  = aie.objectfifo.acquire @stdp_to_audit_fifo(Consume, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %sv_out0 = aie.objectfifo.acquire @audit_out_fifo(Produce, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %in0  = aie.objectfifo.subview.access %sv_in0[0]  : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>
      %out0 = aie.objectfifo.subview.access %sv_out0[0] : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>

      scf.for %i = %c0 to %c16 step %c1 {
        %h = memref.load %in0[%i] : memref<1024xi32>
        memref.store %h, %out0[%i] : memref<1024xi32>
      }

      %l1_0, %xor_0, %nz_0 = scf.for %i = %c16 to %c1024 step %c1
          iter_args(%a_l1 = %z32, %a_xor = %z32, %a_nz = %z32) -> (i32, i32, i32) {
        %v = memref.load %in0[%i] : memref<1024xi32>
        memref.store %v, %out0[%i] : memref<1024xi32>
        %is_neg = arith.cmpi slt, %v, %z32 : i32
        %neg_v  = arith.subi %z32, %v : i32
        %abs_v  = arith.select %is_neg, %neg_v, %v : i32
        %nl1    = arith.addi %a_l1, %abs_v : i32
        %nxor   = arith.xori %a_xor, %v : i32
        %is_nz  = arith.cmpi ne, %v, %z32 : i32
        %inc    = arith.select %is_nz, %c1_i32, %z32 : i32
        %nnz    = arith.addi %a_nz, %inc : i32
        scf.yield %nl1, %nxor, %nnz : i32, i32, i32
      }

      memref.store %audit_magic, %out0[%c8]  : memref<1024xi32>
      memref.store %l1_0,        %out0[%c9]  : memref<1024xi32>
      memref.store %xor_0,       %out0[%c10] : memref<1024xi32>
      memref.store %nz_0,        %out0[%c11] : memref<1024xi32>

      aie.objectfifo.release @stdp_to_audit_fifo(Consume, 1)
      aie.objectfifo.release @audit_out_fifo(Produce, 1)

      // Chunk 1: forward payload & stamp cumulative 8 KiB audit in trailing 4 words (1020..1023)
      %sv_in1  = aie.objectfifo.acquire @stdp_to_audit_fifo(Consume, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %sv_out1 = aie.objectfifo.acquire @audit_out_fifo(Produce, 1) : !aie.objectfifosubview<memref<1024xi32>>
      %in1  = aie.objectfifo.subview.access %sv_in1[0]  : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>
      %out1 = aie.objectfifo.subview.access %sv_out1[0] : !aie.objectfifosubview<memref<1024xi32>> -> memref<1024xi32>

      %l1_1, %xor_1, %nz_1 = scf.for %i = %c0 to %c1020 step %c1
          iter_args(%a_l1 = %l1_0, %a_xor = %xor_0, %a_nz = %nz_0) -> (i32, i32, i32) {
        %v = memref.load %in1[%i] : memref<1024xi32>
        memref.store %v, %out1[%i] : memref<1024xi32>
        %is_neg = arith.cmpi slt, %v, %z32 : i32
        %neg_v  = arith.subi %z32, %v : i32
        %abs_v  = arith.select %is_neg, %neg_v, %v : i32
        %nl1    = arith.addi %a_l1, %abs_v : i32
        %nxor   = arith.xori %a_xor, %v : i32
        %is_nz  = arith.cmpi ne, %v, %z32 : i32
        %inc    = arith.select %is_nz, %c1_i32, %z32 : i32
        %nnz    = arith.addi %a_nz, %inc : i32
        scf.yield %nl1, %nxor, %nnz : i32, i32, i32
      }

      memref.store %audit_magic, %out1[%c1020] : memref<1024xi32>
      memref.store %l1_1,        %out1[%c1021] : memref<1024xi32>
      memref.store %xor_1,       %out1[%c1022] : memref<1024xi32>
      memref.store %nz_1,        %out1[%c1023] : memref<1024xi32>

      aie.objectfifo.release @stdp_to_audit_fifo(Consume, 1)
      aie.objectfifo.release @audit_out_fifo(Produce, 1)
      cf.br ^loop
    }

    // =========================================================================
    // RUNTIME SEQUENCE: 5-BO CONTRACT MATCHING talos_npu_daemon v19.0
    //   bo0 = 8KiB ingress | bo1 = 4KiB MPC/Kuramoto state | bo2 = 256B telemetry
    //   bo3 = 4KiB MPC/Kuramoto output | bo4 = 8KiB STDP + Epistemic Audit output
    // =========================================================================
    aie.runtime_sequence @MLIR_AIE(
        %bo0: memref<2048xi32>,
        %bo1: memref<1024xi32>,
        %bo2: memref<64xi32>,
        %bo3: memref<1024xi32>,
        %bo4: memref<2048xi32>) {
      aiex.npu.dma_memcpy_nd(%bo0[0, 0, 0, 0][1, 1, 1, 2048][0, 0, 0, 1]) { metadata = @syn_in_fifo,    id = 1 : i64 } : memref<2048xi32>
      aiex.npu.dma_memcpy_nd(%bo1[0, 0, 0, 0][1, 1, 1, 1024][0, 0, 0, 1]) { metadata = @state_in_fifo,  id = 2 : i64 } : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo2[0, 0, 0, 0][1, 1, 1, 64][0, 0, 0, 1])   { metadata = @tel_in_fifo,    id = 3 : i64 } : memref<64xi32>
      aiex.npu.dma_memcpy_nd(%bo3[0, 0, 0, 0][1, 1, 1, 1024][0, 0, 0, 1]) { metadata = @auton_out_fifo, id = 4 : i64 } : memref<1024xi32>
      aiex.npu.dma_memcpy_nd(%bo4[0, 0, 0, 0][1, 1, 1, 2048][0, 0, 0, 1]) { metadata = @syn_out_fifo,   id = 5 : i64 } : memref<2048xi32>
      aiex.npu.dma_wait { symbol = @auton_out_fifo }
      aiex.npu.dma_wait { symbol = @syn_out_fifo }
    }

    aie.end
  }
}
