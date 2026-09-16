//! simt_nn — the transformer forward's glue kernels on the SIMT substrate.
//!
//! [`crate::simt`] carries the alphabet (12 ops) and the one weight kernel (the GEMV fold, the
//! carrier the dial). A transformer decode step is that GEMV at every projection (QKV, O,
//! gate/up/down, lm_head, and attention's Q·Kᵀ / ·V — the same fold), plus a handful of small
//! glue maps: the norm (`x = B/U`), the rotor (RoPE), the gate (SiLU·up), the monad residual
//! (add), the boost (softmax), the KV append, and the embed gather. This module emits those as
//! hand-built SPIR-V 1.3 compute modules — same substrate, no glslang, no CUDA — each gated by
//! `spirv-val` (tests/simt_nn.rs) and by a metal check against a CPU reference
//! (`examples/simt_nn_check.rs`). The op semantics mirror sanguine
//! `proof/Runtime/SeedForward.lean` (`rmsNormB` / `ropeB` / `attnHead` / `swigluB` / `addB`),
//! the cell faces the forward is made of.
//!
//! Dynamic state (the token position / token id) lives in a tiny `params` SSBO — `params[0] =
//! pos`, `params[1] = token id` — so the whole token step records ONCE and replays per token
//! (the STREAM-spine collapse, `FusionCost.fold_is_one_kernel`: one submit per token, the loop
//! bounds read `pos` on the device). Every opcode below is cited from the local Khronos grammars
//! (`spirv.core.grammar.json`, `extinst.glsl.std.450.grammar.json`), never from memory.
//!
//! **Builder families — the GPU primitive surface** (dispatched by [`crate::gpu::Gpu`]).
//! GEMM+norm fusion: [`gemv_norm_bytes`] (rmsnorm co-reduced into the gemv, carrier the dial —
//! F16 direct or chart DP4A in one kernel).
//! Reduction: [`rmsnorm_fused_bytes`], [`argmax_partial_bytes`] / [`argmax_finish_bytes`].
//! Elementwise: [`silu_mul_bytes`], [`add_inplace_bytes`], [`qk_norm_bytes`]. Sparse-attention
//! (the knot): [`theta_scan_bytes`] / [`theta_select_bytes`], [`flash_partial_bytes`] /
//! [`flash_combine_bytes`]. Model glue (compositions/consumers of the above): [`embed_f16_bytes`]
//! / [`embed_chart_bytes`], [`fused_rope_kv_bytes`], [`commit_advance_bytes`]. All `#[cfg]`-free
//! (always built); only the runtime that dispatches them is behind the `gpu` feature.

use crate::simt::{SPV_MAGIC, SPV_VERSION_1_3};

// ── core opcodes (spirv.core.grammar.json) ──────────────────────────────────────────────────────
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_VECTOR_EXTRACT_DYNAMIC: u32 = 77;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_IADD: u32 = 128;
const OP_FADD: u32 = 129;
const OP_ISUB: u32 = 130;
const OP_FSUB: u32 = 131;
const OP_IMUL: u32 = 132;
const OP_FMUL: u32 = 133;
const OP_UDIV: u32 = 134;
const OP_FDIV: u32 = 136;
const OP_UMOD: u32 = 137;
const OP_SELECT: u32 = 169;
const OP_ULESS_THAN: u32 = 176;
const OP_FORD_GREATER_THAN: u32 = 186;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_FCONVERT: u32 = 115;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;

// enums (spirv.core.grammar.json operand_kinds)
const CAP_SHADER: u32 = 1;
const MODEL_GL_COMPUTE: u32 = 5;
const ADDR_LOGICAL: u32 = 0;
const MEM_GLSL450: u32 = 1;
const MODE_LOCAL_SIZE: u32 = 17;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_INPUT: u32 = 1;
const SC_FUNCTION: u32 = 7;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

// GLSL.std.450 (extinst.glsl.std.450.grammar.json)
const GLSL_ROUND: u32 = 1; // GLSL.std.450 Round — for RoPE angle range reduction
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP: u32 = 27;
const GLSL_LOG: u32 = 28; // natural log (GLSL.std.450) — the heavy-cut score threshold
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMAX: u32 = 40;
const GLSL_UNPACK_HALF2X16: u32 = 62;

/// A NUL-terminated LE-packed literal string (the SPIR-V string encoding).
fn lit_string(s: &str) -> Vec<u32> {
    let mut bytes: Vec<u8> = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The kernel builder: an id allocator over the module's fixed sections. The gemv encoder pins
/// its ids by hand (it mirrors song's ISA tables); a dozen glue kernels would breed id bugs that
/// way, so these allocate — the assembled module is gated by `module walks` + spirv-val + the
/// metal check, same as the hand-pinned ones.
struct Kb {
    deco: Vec<u32>,
    tycon: Vec<u32>, // types, constants, global variables
    fvars: Vec<u32>, // function-scope OpVariables (spliced at the entry block's head)
    body: Vec<u32>,
    next: u32,
    glsl: u32, // OpExtInstImport id (always emitted; unused imports are legal)
    // the fixed types
    void_t: u32,
    fnty: u32,
    uint: u32,
    float: u32,
    float16: u32,
    ptr_sb_buf_f16: u32,
    ptr_sb_f16: u32,
    f16_storage: bool,
    dp4a: bool,   // uses OpSDot → emit the integer-dot capability + extension
    sint0: u32,   // signed-i32 constant 0 (the DP4A accumulator seed), lazily made
    ptr_fn_s: u32, // function pointer to sint (the DP4A accumulator var), lazily made
    bool_t: u32,
    uvec3: u32,
    vec2f: u32,
    ptr_sb_f: u32,
    ptr_sb_u: u32,
    ptr_fn_f: u32,
    ptr_fn_u: u32,
    ptr_sb_buf_f: u32,
    ptr_sb_buf_u: u32,
    gid: u32,
    main_id: u32,
    ucache: Vec<(u32, u32)>,
    fcache: Vec<(u32, u32)>,
    lii: u32,        // LocalInvocationIndex builtin var, lazily made (0 = unused)
}

impl Kb {
    fn new() -> Kb {
        let mut k = Kb {
            deco: vec![],
            tycon: vec![],
            fvars: vec![],
            body: vec![],
            next: 1,
            glsl: 0,
            void_t: 0,
            fnty: 0,
            uint: 0,
            float: 0,
            float16: 0,
            ptr_sb_buf_f16: 0,
            ptr_sb_f16: 0,
            f16_storage: false,
            dp4a: false,
            sint0: 0,
            ptr_fn_s: 0,
            bool_t: 0,
            uvec3: 0,
            vec2f: 0,
            ptr_sb_f: 0,
            ptr_sb_u: 0,
            ptr_fn_f: 0,
            ptr_fn_u: 0,
            ptr_sb_buf_f: 0,
            ptr_sb_buf_u: 0,
            gid: 0,
            main_id: 0,
            ucache: vec![],
            fcache: vec![],
            lii: 0,
        };
        k.glsl = k.id();
        k.main_id = k.id();
        k.void_t = k.id();
        k.fnty = k.id();
        k.uint = k.id();
        k.float = k.id();
        k.bool_t = k.id();
        k.uvec3 = k.id();
        k.vec2f = k.id();
        let (void_t, fnty, uint, float, bool_t, uvec3, vec2f) =
            (k.void_t, k.fnty, k.uint, k.float, k.bool_t, k.uvec3, k.vec2f);
        k.ty(OP_TYPE_VOID, &[void_t]);
        k.ty(OP_TYPE_FUNCTION, &[fnty, void_t]);
        k.ty(OP_TYPE_INT, &[uint, 32, 0]);
        k.ty(OP_TYPE_FLOAT, &[float, 32]);
        k.ty(OP_TYPE_BOOL, &[bool_t]);
        k.ty(OP_TYPE_VECTOR, &[uvec3, uint, 3]);
        k.ty(OP_TYPE_VECTOR, &[vec2f, float, 2]);
        let ptr_in_uvec3 = k.id();
        k.ty(OP_TYPE_POINTER, &[ptr_in_uvec3, SC_INPUT, uvec3]);
        k.gid = k.id();
        let gid = k.gid;
        k.ty(OP_VARIABLE, &[ptr_in_uvec3, gid, SC_INPUT]);
        k.deco(&[OP_DECORATE, gid, DEC_BUILT_IN, BUILTIN_GLOBAL_INVOCATION_ID]);
        k.ptr_sb_f = k.id();
        k.ptr_sb_u = k.id();
        k.ptr_fn_f = k.id();
        k.ptr_fn_u = k.id();
        let (psf, psu, pff, pfu) = (k.ptr_sb_f, k.ptr_sb_u, k.ptr_fn_f, k.ptr_fn_u);
        k.ty(OP_TYPE_POINTER, &[psf, SC_STORAGE_BUFFER, float]);
        k.ty(OP_TYPE_POINTER, &[psu, SC_STORAGE_BUFFER, uint]);
        k.ty(OP_TYPE_POINTER, &[pff, SC_FUNCTION, float]);
        k.ty(OP_TYPE_POINTER, &[pfu, SC_FUNCTION, uint]);
        // the two SSBO block shapes: { float[] } and { uint[] }
        let (rta_f, buf_f, pbf) = (k.id(), k.id(), k.id());
        k.ty(OP_TYPE_RUNTIME_ARRAY, &[rta_f, float]);
        k.ty(OP_TYPE_STRUCT, &[buf_f, rta_f]);
        k.ty(OP_TYPE_POINTER, &[pbf, SC_STORAGE_BUFFER, buf_f]);
        k.deco(&[OP_DECORATE, rta_f, DEC_ARRAY_STRIDE, 4]);
        k.deco(&[OP_DECORATE, buf_f, DEC_BLOCK]);
        k.deco(&[OP_MEMBER_DECORATE, buf_f, 0, DEC_OFFSET, 0]);
        let (rta_u, buf_u, pbu) = (k.id(), k.id(), k.id());
        k.ty(OP_TYPE_RUNTIME_ARRAY, &[rta_u, uint]);
        k.ty(OP_TYPE_STRUCT, &[buf_u, rta_u]);
        k.ty(OP_TYPE_POINTER, &[pbu, SC_STORAGE_BUFFER, buf_u]);
        k.deco(&[OP_DECORATE, rta_u, DEC_ARRAY_STRIDE, 4]);
        k.deco(&[OP_DECORATE, buf_u, DEC_BLOCK]);
        k.deco(&[OP_MEMBER_DECORATE, buf_u, 0, DEC_OFFSET, 0]);
        k.ptr_sb_buf_f = pbf;
        k.ptr_sb_buf_u = pbu;
        k
    }
    /// Lazily declare the f16 storage-buffer types (only kernels that use the KV cache get the
    /// `OpTypeFloat 16` + `StorageBuffer16BitAccess` — else spirv-val rejects the unused f16 type).
    fn ensure_f16(&mut self) {
        if self.f16_storage {
            return;
        }
        self.f16_storage = true;
        self.float16 = self.id();
        let f16 = self.float16;
        self.ty(OP_TYPE_FLOAT, &[f16, 16]);
        self.ptr_sb_f16 = self.id();
        let psf16 = self.ptr_sb_f16;
        self.ty(OP_TYPE_POINTER, &[psf16, SC_STORAGE_BUFFER, f16]);
        let (rta_f16, buf_f16, pbf16) = (self.id(), self.id(), self.id());
        self.ty(OP_TYPE_RUNTIME_ARRAY, &[rta_f16, f16]);
        self.ty(OP_TYPE_STRUCT, &[buf_f16, rta_f16]);
        self.ty(OP_TYPE_POINTER, &[pbf16, SC_STORAGE_BUFFER, buf_f16]);
        self.deco(&[OP_DECORATE, rta_f16, DEC_ARRAY_STRIDE, 2]);
        self.deco(&[OP_DECORATE, buf_f16, DEC_BLOCK]);
        self.deco(&[OP_MEMBER_DECORATE, buf_f16, 0, DEC_OFFSET, 0]);
        self.ptr_sb_buf_f16 = pbf16;
    }
    /// A binding to an f16 storage buffer (the KV cache) → `StorageBuffer16BitAccess`.
    fn ssbo_f16(&mut self, binding: u32) -> u32 {
        self.ensure_f16();
        let pbf16 = self.ptr_sb_buf_f16;
        let id = self.id();
        self.ty(OP_VARIABLE, &[pbf16, id, SC_STORAGE_BUFFER]);
        self.deco(&[OP_DECORATE, id, DEC_DESCRIPTOR_SET, 0]);
        self.deco(&[OP_DECORATE, id, DEC_BINDING, binding]);
        id
    }
    /// Load `buf[idx]` as f16, converted up to f32 for arithmetic.
    fn load_f16(&mut self, buf: u32, idx: u32) -> u32 {
        let (psf16, f16, f) = (self.ptr_sb_f16, self.float16, self.float);
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, psf16, &[buf, c0, idx]);
        let h = self.e(OP_LOAD, f16, &[p]);
        self.e(OP_FCONVERT, f, &[h])
    }
    /// Store f32 `val` as f16 into `buf[idx]`.
    fn store_f16(&mut self, buf: u32, idx: u32, val: u32) {
        let (psf16, f16) = (self.ptr_sb_f16, self.float16);
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, psf16, &[buf, c0, idx]);
        let h = self.e(OP_FCONVERT, f16, &[val]);
        self.ins(OP_STORE, &[p, h]);
    }

    fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }
    fn deco(&mut self, words: &[u32]) {
        // `words[0]` is the opcode — the count is the whole slice's length
        self.deco.push(((words.len() as u32) << 16) | words[0]);
        self.deco.extend(&words[1..]);
    }
    fn ty(&mut self, opcode: u32, operands: &[u32]) {
        self.tycon.push(((operands.len() as u32 + 1) << 16) | opcode);
        self.tycon.extend(operands);
    }
    fn ins(&mut self, opcode: u32, operands: &[u32]) {
        self.body.push(((operands.len() as u32 + 1) << 16) | opcode);
        self.body.extend(operands);
    }
    /// `res = op ty a b …` into the body; returns `res`.
    fn e(&mut self, opcode: u32, ty: u32, args: &[u32]) -> u32 {
        let res = self.id();
        let mut ops = vec![ty, res];
        ops.extend(args);
        self.ins(opcode, &ops);
        res
    }
    fn cu(&mut self, v: u32) -> u32 {
        if let Some(&(_, id)) = self.ucache.iter().find(|&&(w, _)| w == v) {
            return id;
        }
        let id = self.id();
        let uint = self.uint;
        self.ty(OP_CONSTANT, &[uint, id, v]);
        self.ucache.push((v, id));
        id
    }
    fn cf(&mut self, v: f32) -> u32 {
        let bits = v.to_bits();
        if let Some(&(_, id)) = self.fcache.iter().find(|&&(w, _)| w == bits) {
            return id;
        }
        let id = self.id();
        let float = self.float;
        self.ty(OP_CONSTANT, &[float, id, bits]);
        self.fcache.push((bits, id));
        id
    }
    /// An SSBO of f32 at (set 0, `binding`); returns the variable id.
    fn ssbo_f(&mut self, binding: u32) -> u32 {
        let var = self.id();
        let pbf = self.ptr_sb_buf_f;
        self.ty(OP_VARIABLE, &[pbf, var, SC_STORAGE_BUFFER]);
        self.deco(&[OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        self.deco(&[OP_DECORATE, var, DEC_BINDING, binding]);
        var
    }
    /// An SSBO of u32 at (set 0, `binding`).
    fn ssbo_u(&mut self, binding: u32) -> u32 {
        let var = self.id();
        let pbu = self.ptr_sb_buf_u;
        self.ty(OP_VARIABLE, &[pbu, var, SC_STORAGE_BUFFER]);
        self.deco(&[OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        self.deco(&[OP_DECORATE, var, DEC_BINDING, binding]);
        var
    }
    fn fvar(&mut self, ptr_ty: u32) -> u32 {
        let v = self.id();
        self.fvars.push((4 << 16) | OP_VARIABLE);
        self.fvars.extend([ptr_ty, v, SC_FUNCTION]);
        v
    }
    fn fvar_f(&mut self) -> u32 {
        let t = self.ptr_fn_f;
        self.fvar(t)
    }
    fn fvar_u(&mut self) -> u32 {
        let t = self.ptr_fn_u;
        self.fvar(t)
    }
    fn load_var_f(&mut self, var: u32) -> u32 {
        let f = self.float;
        self.e(OP_LOAD, f, &[var])
    }
    fn load_var_u(&mut self, var: u32) -> u32 {
        let u = self.uint;
        self.e(OP_LOAD, u, &[var])
    }
    fn store_var(&mut self, var: u32, val: u32) {
        self.ins(OP_STORE, &[var, val]);
    }
    /// `buf[idx]` load, f32 SSBO.
    fn load_f(&mut self, buf: u32, idx: u32) -> u32 {
        let (psf, f) = (self.ptr_sb_f, self.float);
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, psf, &[buf, c0, idx]);
        self.e(OP_LOAD, f, &[p])
    }
    fn store_f(&mut self, buf: u32, idx: u32, val: u32) {
        let psf = self.ptr_sb_f;
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, psf, &[buf, c0, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    fn load_u(&mut self, buf: u32, idx: u32) -> u32 {
        let (psu, u) = (self.ptr_sb_u, self.uint);
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, psu, &[buf, c0, idx]);
        self.e(OP_LOAD, u, &[p])
    }
    /// GlobalInvocationId.(x|y).
    fn gid_comp(&mut self, comp: u32) -> u32 {
        let (uv3, u, gid) = (self.uvec3, self.uint, self.gid);
        let v = self.e(OP_LOAD, uv3, &[gid]);
        self.e(OP_COMPOSITE_EXTRACT, u, &[v, comp])
    }
    // arithmetic sugar
    fn iadd(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_IADD, u, &[a, b])
    }
    fn imul(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_IMUL, u, &[a, b])
    }
    fn udiv(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_UDIV, u, &[a, b])
    }
    fn umod(&mut self, a: u32, b: u32) -> u32 {
        let u = self.uint;
        self.e(OP_UMOD, u, &[a, b])
    }
    fn fadd(&mut self, a: u32, b: u32) -> u32 {
        let f = self.float;
        self.e(OP_FADD, f, &[a, b])
    }
    fn fsub(&mut self, a: u32, b: u32) -> u32 {
        let f = self.float;
        self.e(OP_FSUB, f, &[a, b])
    }
    fn fmul(&mut self, a: u32, b: u32) -> u32 {
        let f = self.float;
        self.e(OP_FMUL, f, &[a, b])
    }
    fn fdiv(&mut self, a: u32, b: u32) -> u32 {
        let f = self.float;
        self.e(OP_FDIV, f, &[a, b])
    }
    fn ult(&mut self, a: u32, b: u32) -> u32 {
        let b_t = self.bool_t;
        self.e(OP_ULESS_THAN, b_t, &[a, b])
    }
    fn utof(&mut self, a: u32) -> u32 {
        let f = self.float;
        self.e(OP_CONVERT_U_TO_F, f, &[a])
    }
    /// One-operand GLSL.std.450 call.
    fn ext1(&mut self, inst: u32, x: u32) -> u32 {
        let (f, g) = (self.float, self.glsl);
        self.e(OP_EXT_INST, f, &[g, inst, x])
    }
    fn ext2(&mut self, inst: u32, x: u32, y: u32) -> u32 {
        let (f, g) = (self.float, self.glsl);
        self.e(OP_EXT_INST, f, &[g, inst, x, y])
    }
    /// `if cond { then(self) }` — a selection construct.
    fn iff(&mut self, cond: u32, then: impl FnOnce(&mut Kb)) {
        let (then_l, end_l) = (self.id(), self.id());
        self.ins(OP_SELECTION_MERGE, &[end_l, 0]);
        self.ins(OP_BRANCH_CONDITIONAL, &[cond, then_l, end_l]);
        self.ins(OP_LABEL, &[then_l]);
        then(self);
        self.ins(OP_BRANCH, &[end_l]);
        self.ins(OP_LABEL, &[end_l]);
    }
    /// `for c in start..bound { body(self, c) }` — a structured loop; `c` is the loaded counter.
    fn loop_u(&mut self, start: u32, bound: u32, body: impl FnOnce(&mut Kb, u32)) {
        let ctr = self.fvar_u();
        self.store_var(ctr, start);
        let (hdr, chk, bod, cont, merge) = (self.id(), self.id(), self.id(), self.id(), self.id());
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[hdr]);
        self.ins(OP_LOOP_MERGE, &[merge, cont, 0]);
        self.ins(OP_BRANCH, &[chk]);
        self.ins(OP_LABEL, &[chk]);
        let c = self.load_var_u(ctr);
        let cond = self.ult(c, bound);
        self.ins(OP_BRANCH_CONDITIONAL, &[cond, bod, merge]);
        self.ins(OP_LABEL, &[bod]);
        body(self, c);
        self.ins(OP_BRANCH, &[cont]);
        self.ins(OP_LABEL, &[cont]);
        let c2 = self.load_var_u(ctr);
        let one = self.cu(1);
        let cn = self.iadd(c2, one);
        self.store_var(ctr, cn);
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[merge]);
    }
    /// `for c in (start..bound).step_by(step) { body(self, c) }` — the workgroup-strided loop
    /// (each lane walks its own slice; `step` is the workgroup width). `step` is a constant id.
    fn loop_step(&mut self, start: u32, bound: u32, step: u32, body: impl FnOnce(&mut Kb, u32)) {
        let ctr = self.fvar_u();
        self.store_var(ctr, start);
        let (hdr, chk, bod, cont, merge) = (self.id(), self.id(), self.id(), self.id(), self.id());
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[hdr]);
        self.ins(OP_LOOP_MERGE, &[merge, cont, 0]);
        self.ins(OP_BRANCH, &[chk]);
        self.ins(OP_LABEL, &[chk]);
        let c = self.load_var_u(ctr);
        let cond = self.ult(c, bound);
        self.ins(OP_BRANCH_CONDITIONAL, &[cond, bod, merge]);
        self.ins(OP_LABEL, &[bod]);
        body(self, c);
        self.ins(OP_BRANCH, &[cont]);
        self.ins(OP_LABEL, &[cont]);
        let c2 = self.load_var_u(ctr);
        let cn = self.iadd(c2, step);
        self.store_var(ctr, cn);
        self.ins(OP_BRANCH, &[hdr]);
        self.ins(OP_LABEL, &[merge]);
    }
    /// Assemble the module: header, capability, GLSL import, entry `main` at `LocalSize local·1·1`.
    fn finish(mut self, local: u32) -> Vec<u32> {
        let entry_l = self.id();
        let mut w = vec![SPV_MAGIC, SPV_VERSION_1_3, 0, self.next, 0];
        // SPIR-V logical layout: ALL OpCapability first, THEN ALL OpExtension.
        w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
        if self.f16_storage {
            w.extend([(2 << 16) | OP_CAPABILITY, CAP_STORAGE_BUFFER_16BIT_ACCESS]);
        }
        if self.dp4a {
            w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
            w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED]);
        }
        // OpExtension follows ALL capabilities, precedes ext-inst imports (logical layout).
        if self.dp4a {
            let ext = lit_string("SPV_KHR_integer_dot_product");
            w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
            w.extend(&ext);
        }
        let g = lit_string("GLSL.std.450");
        w.push(((2 + g.len() as u32) << 16) | OP_EXT_INST_IMPORT);
        w.push(self.glsl);
        w.extend(&g);
        let mem_model = MEM_GLSL450;
        w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, mem_model]);
        // the entry-point interface: every Input/Output global the entry uses (SPIR-V ≤1.3).
        let mut iface = vec![self.gid];
        if self.lii != 0 {
            iface.push(self.lii);
        }
        let main = lit_string("main");
        w.push(((3 + main.len() as u32 + iface.len() as u32) << 16) | OP_ENTRY_POINT);
        w.extend([MODEL_GL_COMPUTE, self.main_id]);
        w.extend(&main);
        w.extend(&iface);
        w.extend([(6 << 16) | OP_EXECUTION_MODE, self.main_id, MODE_LOCAL_SIZE, local, 1, 1]);
        w.extend(&self.deco);
        w.extend(&self.tycon);
        w.extend([(5 << 16) | OP_FUNCTION, self.void_t, self.main_id, 0, self.fnty]);
        w.extend([(2 << 16) | OP_LABEL, entry_l]);
        w.extend(&self.fvars);
        w.extend(&self.body);
        w.extend([(1 << 16) | OP_RETURN]);
        w.extend([(1 << 16) | OP_FUNCTION_END]);
        w
    }
}

fn bytes(words: Vec<u32>) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// ═══════════════ the kernels ═══════════════

/// **Embed gather (f16 store)** — `x[i] = E[i·(vocab/2) + tok/2].lane(tok%2)`; E is the SAME
/// f16 col-major pack the lm_head GEMV reads (the tied weight stored once, two access patterns).
/// Bindings: 0 = E (u32 words), 1 = params (`params[1]` = token id), 2 = x out. Dispatch ≥ hidden.
pub fn embed_f16_module(hidden: u32, vocab: u32, local: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let e = k.ssbo_u(0);
    let params = k.ssbo_u(1);
    let x = k.ssbo_f(2);
    let i = k.gid_comp(0);
    let ch = k.cu(hidden);
    let guard = k.ult(i, ch);
    k.iff(guard, |k| {
        let c1 = k.cu(1);
        let tok = k.load_u(params, c1);
        let cv2 = k.cu(vocab / 2);
        let c2 = k.cu(2);
        let t2 = k.udiv(tok, c2);
        let widx1 = k.imul(i, cv2);
        let widx = k.iadd(widx1, t2);
        let word = k.load_u(e, widx);
        let c2b = k.cu(2);
        let lane = k.umod(tok, c2b);
        let unp = {
            let (v2, g) = (k.vec2f, k.glsl);
            k.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, word])
        };
        let f = k.float;
        let val = k.e(OP_VECTOR_EXTRACT_DYNAMIC, f, &[unp, lane]);
        k.store_f(x, i, val);
    });
    k.finish(local)
}

const OP_IEQ: u32 = 170;

/// **Fused RoPE + KV-append — one workgroup per head, the intra-WG hand-off.** Rotates q/k in place
/// (`rope`) then the k-head workgroups append the roped k and the (unroped) v to the f16 caches — the
/// rope writes are read by the SAME workgroup, so a cheap workgroup barrier replaces the pipeline
/// drain (no cross-workgroup hand-off). When `blk>0`, each k-head also folds its dim into the
/// per-block key box (max_i,min_i, f16 truth) AND re-packs the current block's box into the int8
/// selector chart (two SDot planes, word-i-major by block, + per-block scale) — old blocks are
/// immutable (their keys never change), so only the block being built is re-packed per append.
/// The int8 pack widens the box's f16 epsilon slightly (ub stays a bound up to quant ε; the
/// keep_band + quality gate absorb it — same seam as the K cache's own int8 chart).
/// Dispatch `(nh+nkv, 1, 1)` at LocalSize `hd`. Bindings: 0 = qkv (rw), 1 = K cache, 2 = V cache,
/// 3 = params (`params[0]`=pos), 4 = sk, blk>0: 5 = box f16, 6 = boxq (u32 planes), 7 = sb (f32).
pub fn fused_rope_kv_module(nh: u32, nkv: u32, hd: u32, tmax: u32, theta: f32, blk: u32, klev: u32, kg: u32) -> Vec<u32> {
    let d2 = hd / 2;
    let qn = nh * hd;
    let kn = nkv * hd;
    let nblocks = if blk > 0 { tmax.div_ceil(blk) } else { 0 };
    let mut k = Kb::new();
    let qkv = k.ssbo_f(0);
    let kcq = k.ssbo_u(1); // int8 K cache, word-i-major: Kq[(kvh·(hd/4)+w)·tmax + pos], 4 codes/word
    let vc = k.ssbo_f16(2);
    let params = k.ssbo_u(3);
    let sk = k.ssbo_f(4); // per-token K absmax scale sk[kvh·tmax + pos]
    // SparseSelection KNOT = (centroid c, covering radius ρ) per block — the ball bound
    // `⟪q,k⟫ ≤ ⟪q,c⟫ + ‖q‖ρ` (`dot_ball_bound`), tighter than the axis box by ~√hd (L2 vs L1).
    let bx = (blk > 0).then(|| k.ssbo_f16(5)); // centroid c: bx[(kvh·hd+i)·nblocks+b] (dim-major-by-block)
    let bxq = (blk > 0).then(|| k.ssbo_u(6)); // int8 centroid plane: bxq[(kvh·(hd/4)+w)·nblocks+b]
    let sbb = (blk > 0).then(|| k.ssbo_f(7)); // per-block centroid scale sc[kvh·nblocks+b]
    let rho = (blk > 0).then(|| k.ssbo_f(8)); // per-block covering radius ρ[kvh·nblocks+b]
    let (red, redp) = k.shared_f32(hd); // the per-token absmax tree-reduce scratch
    let chd = k.cu(hd);
    let gid = k.gid_comp(0);
    let slot = k.udiv(gid, chd); // one WG per head-slot (q heads 0..nh, k heads nh..nh+nkv)
    let lane = k.umod(gid, chd);
    let ntot = k.cu(nh + nkv);
    let guard = k.ult(slot, ntot);
    k.iff(guard, |k| {
        let c0 = k.cu(0);
        let pos = k.load_u(params, c0);
        let cnh = k.cu(nh);
        let is_k = k.e(OP_UGE, k.bool_t, &[slot, cnh]);
        // base offset of this head in qkv: q head → slot·hd; k head → qn + (slot−nh)·hd
        let qbase = k.imul(slot, chd);
        let kvh = k.e(OP_ISUB, k.uint, &[slot, cnh]);
        let cqn = k.cu(qn);
        let kvbase0 = k.imul(kvh, chd);
        let kbase = k.iadd(cqn, kvbase0);
        let f = k.uint;
        let base = k.e(OP_SELECT, f, &[is_k, kbase, qbase]);
        // rope: pair-leader lanes (lane < d2) rotate (base+lane, base+lane+d2)
        let cd2 = k.cu(d2);
        let is_leader = k.ult(lane, cd2);
        k.iff(is_leader, |k| {
            let i0 = k.iadd(base, lane);
            let cd2b = k.cu(d2);
            let i1 = k.iadd(i0, cd2b);
            let jf = k.utof(lane);
            let two_over_hd = k.cf(-2.0 / hd as f32 * theta.ln());
            let expo = k.fmul(jf, two_over_hd);
            let invf = k.ext1(GLSL_EXP, expo);
            let posf = k.utof(pos);
            let ang0 = k.fmul(posf, invf);
            // RANGE-REDUCE to [−π,π] before the trig. GPU builtin sin/cos lose ALL range past
            // ~2^12 rad: MEASURED (2026-07-08) dense output collapses to token 0 at EXACTLY pos
            // 4096 — the highest-freq RoPE dim has invf=1 ⇒ ang=pos, so ang overruns the range
            // and every position ≥ 4096 was garbage (the entire >4k context was broken). Cody–
            // Waite two-part 2π so n·2π stays exact in f32 at pos ~64k (single-const loses ~0.5
            // ulp·n ≈ 0.04 rad by 64k). n = round(ang/2π); ang = (ang − n·C1) − n·C2.
            let inv2pi = k.cf(1.0 / (2.0 * std::f32::consts::PI));
            let nr0 = k.fmul(ang0, inv2pi);
            let n = k.ext1(GLSL_ROUND, nr0);
            let c1 = k.cf(6.283203125_f32); // 2π high part, exact in f32 (13 bits)
            let c2 = k.cf(2.0 * std::f32::consts::PI - 6.283203125_f32); // 2π low part
            let nc1 = k.fmul(n, c1);
            let a1 = k.fsub(ang0, nc1);
            let nc2 = k.fmul(n, c2);
            let ang = k.fsub(a1, nc2);
            let c = k.ext1(GLSL_COS, ang);
            let sn = k.ext1(GLSL_SIN, ang);
            let x0 = k.load_f(qkv, i0);
            let x1 = k.load_f(qkv, i1);
            let a = k.fmul(x0, c);
            let b = k.fmul(x1, sn);
            let r0 = k.fsub(a, b);
            let cc = k.fmul(x1, c);
            let dd = k.fmul(x0, sn);
            let r1 = k.fadd(cc, dd);
            k.store_f(qkv, i0, r0);
            k.store_f(qkv, i1, r1);
        });
        // the rope writes of THIS head are read below by the SAME workgroup → a workgroup barrier
        // (cheap) suffices; no cross-workgroup drain.
        k.wg_barrier();
        // k-head workgroups append the roped k + the (unroped) v to the caches
        k.iff(is_k, |k| {
            let ct = k.cu(tmax);
            let ki = k.iadd(kbase, lane);
            let kval = k.load_f(qkv, ki); // roped k at this lane (for the key box below)
            // V[(kvh·tmax + pos)·hd + lane] = qkv[qn + kn + kvh·hd + lane]
            let ckn = k.cu(kn);
            let vsrc0 = k.iadd(cqn, ckn);
            let vsrc1 = k.iadd(vsrc0, kvbase0);
            let vsrc = k.iadd(vsrc1, lane);
            let vval = k.load_f(qkv, vsrc);
            let v1 = k.imul(kvh, ct);
            let v2 = k.iadd(v1, pos);
            let v3 = k.imul(v2, chd);
            let vidx = k.iadd(v3, lane);
            k.store_f16(vc, vidx, vval);
            // SparseSelection KNOT, incremental (`radius_update_sound`): fold this dim into the
            // block's running-mean centroid c and covering radius ρ, O(1)/token, from the f16 roped
            // key directly (no int8 round-trip). bx[(kvh·hd+lane)·nblocks+block] = c_lane; ρ is a
            // scalar (lane 0). First token seeds c=k, ρ=0. Each next: c' = c + (k−c)/count; ρ' =
            // max(ρ + ‖c−c'‖, ‖k−c'‖) — the triangle rule keeps ρ ≥ max‖k−c'‖ between rebuilds
            // (`radius_update_sound`). ‖k−c‖ is one dim-reduce; ‖c−c'‖ = ‖k−c‖/count and ‖k−c'‖ =
            // ‖k−c‖·r/count fall out algebraically, so only ONE reduction per append.
            if let (Some(bx), Some(rho)) = (bx, rho) {
                let cblk = k.cu(blk);
                let block = k.udiv(pos, cblk);
                let cnb = k.cu(nblocks);
                let c1 = k.cu(1);
                let bt0 = k.imul(kvh, chd);
                let bt1 = k.iadd(bt0, lane);
                let bt2 = k.imul(bt1, cnb);
                let ci = k.iadd(bt2, block); // centroid slot for (kvh, dim=lane, block)
                let rrow = k.imul(kvh, cnb);
                let rhi = k.iadd(rrow, block); // radius slot for (kvh, block)
                let r = k.umod(pos, cblk);
                let is_first = k.e(OP_IEQ, k.bool_t, &[r, c0]);
                k.iff(is_first, |k| {
                    k.store_f16(bx, ci, kval); // c = k
                    let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
                    k.iff(is0, |k| {
                        let z = k.cf(0.0);
                        k.store_f(rho, rhi, z); // ρ = 0
                    });
                });
                let notf = k.ult(c0, r); // 0 < pos%blk (uniform: pos is params[0]) — not the first token
                k.iff(notf, |k| {
                    let cold = k.load_f16(bx, ci);
                    let diff = k.fsub(kval, cold); // k − c_old, this dim
                    let d2v = k.fmul(diff, diff);
                    k.shared_store(red, redp, lane, d2v);
                    k.wg_barrier();
                    k.tree_reduce(red, redp, hd, lane, false); // Σ_dim (k−c)²
                    let sumsq = k.shared_load(red, redp, c0);
                    let dist = k.ext1(GLSL_SQRT, sumsq); // ‖k − c_old‖ (same for all lanes)
                    let cntv = k.iadd(r, c1); // count' = r+1
                    let cntf = k.utof(cntv);
                    let dc = k.fdiv(diff, cntf);
                    let cnew = k.fadd(cold, dc); // c' = c + (k−c)/count'
                    k.store_f16(bx, ci, cnew);
                    let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
                    k.iff(is0, |k| {
                        let rold = k.load_f(rho, rhi);
                        // ρ' = max(ρ_old, ‖k − c'‖) — running max distance to the CURRENT centroid.
                        let rf = k.utof(r);
                        let dnew0 = k.fmul(dist, rf);
                        let dnew = k.fdiv(dnew0, cntf); // ‖k − c'‖ = ‖k−c‖·r/count'
                        let rnew = k.ext2(GLSL_FMAX, rold, dnew);
                        k.store_f(rho, rhi, rnew);
                    });
                });
                k.wg_barrier(); // centroid/ρ writes done before the int8 pack (below) re-reads bx
            }
            // int8 K chart: the whole k-head WG reduces the roped-k absmax → per-token scale sk,
            // then lanes lane<hd/4 pack 4 codes/word into the DP4A K cache (word-i-major). The dim
            // is already in qkv (roped, synced by the wg_barrier above), so no extra shared copy.
            let chd4 = k.cu(hd / 4);
            if kg > 1 {
                // TRIT chart, PER-GROUP absmean scales (the structure the working tern3 weights
                // use): the key splits into `kg` groups of `hd/kg` dims, each with its own
                // `s_g = mean|k|` chart, sk[(kvh·kg+g)·tmax + pos]. Same fixed lane work — O(1).
                let gsz = hd / kg;
                let f = k.float;
                let gl = k.glsl;
                let akv = k.e(OP_EXT_INST, f, &[gl, GLSL_FABS, kval]);
                k.shared_store(red, redp, lane, akv);
                k.wg_barrier();
                let ckg = k.cu(kg);
                let is_leader_g = k.ult(lane, ckg);
                k.iff(is_leader_g, |k| {
                    let cgsz = k.cu(gsz);
                    let gb = k.imul(lane, cgsz);
                    let sv = k.fvar_f();
                    let tiny = k.cf(1.0e-12);
                    k.store_var(sv, tiny);
                    let c0g = k.cu(0);
                    k.loop_u(c0g, cgsz, |k, j| {
                        let idx = k.iadd(gb, j);
                        let av = k.shared_load(red, redp, idx);
                        let s0 = k.load_var_f(sv);
                        let s1 = k.fadd(s0, av);
                        k.store_var(sv, s1);
                    });
                    let tot = k.load_var_f(sv);
                    let invg = k.cf(1.0 / gsz as f32);
                    let mean = k.fmul(tot, invg);
                    // sk[(kvh·kg + lane)·tmax + pos] = mean
                    let r0 = k.imul(kvh, ckg);
                    let r1 = k.iadd(r0, lane);
                    let r2 = k.imul(r1, ct);
                    let skidx = k.iadd(r2, pos);
                    k.store_f(sk, skidx, mean);
                });
                k.wg_barrier(); // pass-1 reads of red complete before any red overwrite below
                k.iff(is_leader_g, |k| {
                    // RACE-FREE pass 2: reload the mean from sk (global, written in pass 1) —
                    // recomputing from `red` here races other leaders' red[lane] stores against
                    // this leader's reads of those same slots (measured: corrupted group scales,
                    // rel dev 10.8 vs single-scale 8.5).
                    let ckg2 = k.cu(kg);
                    let r0 = k.imul(kvh, ckg2);
                    let r1 = k.iadd(r0, lane);
                    let r2 = k.imul(r1, ct);
                    let skidx = k.iadd(r2, pos);
                    let mean = k.load_f(sk, skidx);
                    k.shared_store(red, redp, lane, mean); // red[g] = the group scale, for the pack
                });
                k.wg_barrier();
                let chd4 = k.cu(hd / 4);
                let inpack = k.ult(lane, chd4);
                k.iff(inpack, |k| {
                    let wpg = k.cu((hd / 4) / kg); // words per group
                    let grp = k.udiv(lane, wpg);
                    let scg = k.shared_load(red, redp, grp);
                    let c4 = k.cu(4);
                    let l4 = k.imul(lane, c4);
                    let base4 = k.iadd(kbase, l4);
                    let word = k.pack_intn_global(qkv, base4, scg, klev);
                    let wrow0 = k.imul(kvh, chd4);
                    let wrow = k.iadd(wrow0, lane);
                    let w1 = k.imul(wrow, ct);
                    let kidx = k.iadd(w1, pos);
                    k.store_u(kcq, kidx, word);
                });
            } else {
            let _ = kval; // kval consumed by the box; the pack re-reads qkv (roped)
            let sc = {
                k.absmax_reduce_global(qkv, kbase, red, redp, hd, hd, lane);
                let c0b = k.cu(0);
                let amax = k.shared_load(red, redp, c0b);
                let invl = k.cf(1.0 / klev as f32);
                k.fmul(amax, invl)
            };
            let c0b = k.cu(0);
            let isz = k.e(OP_IEQ, k.bool_t, &[lane, c0b]);
            k.iff(isz, |k| {
                let skrow = k.imul(kvh, ct);
                let skidx = k.iadd(skrow, pos);
                k.store_f(sk, skidx, sc);
            });
            let chd4 = k.cu(hd / 4);
            let inpack = k.ult(lane, chd4);
            k.iff(inpack, |k| {
                let c4 = k.cu(4);
                let l4 = k.imul(lane, c4);
                let base4 = k.iadd(kbase, l4);
                let word = k.pack_intn_global(qkv, base4, sc, klev);
                let wrow0 = k.imul(kvh, chd4);
                let wrow = k.iadd(wrow0, lane);
                let w1 = k.imul(wrow, ct);
                let kidx = k.iadd(w1, pos);
                k.store_u(kcq, kidx, word);
            });
            }
            // int8 selector chart: re-pack THIS block's f16 CENTROID → one SDot plane + per-block
            // scale (old blocks are immutable). Same-WG as the centroid fold; the barrier above
            // ordered the cross-lane centroid writes. theta_scan reads this plane for ⟪q,c⟫.
            if let (Some(bx), Some(bxq), Some(sbb)) = (bx, bxq, sbb) {
                let cblk = k.cu(blk);
                let block = k.udiv(pos, cblk);
                let cnb = k.cu(nblocks);
                k.wg_barrier();
                // absmax over the block's hd centroid values: lane i folds its own c_i
                let bt0 = k.imul(kvh, chd);
                let bt1 = k.iadd(bt0, lane);
                let bt2 = k.imul(bt1, cnb);
                let ci = k.iadd(bt2, block);
                let cval = k.load_f16(bx, ci);
                let f = k.float;
                let g = k.glsl;
                let ac = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, cval]);
                let tiny = k.cf(1.0e-12);
                let am = k.ext2(GLSL_FMAX, ac, tiny);
                k.shared_store(red, redp, lane, am);
                k.wg_barrier();
                k.tree_reduce(red, redp, hd, lane, true);
                let c0r = k.cu(0);
                let bam = k.shared_load(red, redp, c0r);
                let inv127b = k.cf(1.0 / 127.0);
                let sb = k.fmul(bam, inv127b);
                let isz0 = k.e(OP_IEQ, k.bool_t, &[lane, c0r]);
                k.iff(isz0, |k| {
                    let sbi0 = k.imul(kvh, cnb);
                    let sbi = k.iadd(sbi0, block);
                    k.store_f(sbb, sbi, sb);
                });
                // lanes w < hd/4 pack word w of the centroid plane: bxq[(kvh·(hd/4)+w)·nblocks+block]
                let inw = k.ult(lane, chd4);
                k.iff(inw, |k| {
                    let word = k.fvar_u();
                    let zw = k.cu(0);
                    k.store_var(word, zw);
                    let c0j = k.cu(0);
                    let four = k.cu(4);
                    k.loop_u(c0j, four, |k, j| {
                        let c4b = k.cu(4);
                        let l4b = k.imul(lane, c4b);
                        let i = k.iadd(l4b, j);
                        let e0 = k.imul(kvh, chd);
                        let e1 = k.iadd(e0, i);
                        let e2 = k.imul(e1, cnb);
                        let eip = k.iadd(e2, block);
                        let v = k.load_f16(bx, eip);
                        let byte = k.int8_code(v, sb);
                        let u = k.uint;
                        let c8 = k.cu(8);
                        let sh = k.imul(j, c8);
                        let shifted = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[byte, sh]);
                        let w0 = k.load_var_u(word);
                        let w1 = k.e(OP_BITWISE_OR, u, &[w0, shifted]);
                        k.store_var(word, w1);
                    });
                    let wv = k.load_var_u(word);
                    let p0 = k.imul(kvh, chd4);
                    let p3 = k.iadd(p0, lane);
                    let p4 = k.imul(p3, cnb);
                    let p5 = k.iadd(p4, block);
                    k.store_u(bxq, p5, wv);
                });
            }
        });
    });
    k.finish(hd)
}


/// **SiLU gate** — `out[i] = g/(1+e^{−g}) · u[i]` (the NB gate, `SeedForward.swigluB`).
/// Bindings: 0 = g, 1 = u, 2 = out. Dispatch ≥ n.
pub fn silu_mul_module(n: u32, local: u32, u_off: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let g = k.ssbo_f(0);
    let u = k.ssbo_f(1);
    let out = k.ssbo_f(2);
    let i = k.gid_comp(0);
    let cn = k.cu(n);
    let guard = k.ult(i, cn);
    k.iff(guard, |k| {
        let gv = k.load_f(g, i);
        let cuo = k.cu(u_off);
        let ui = k.iadd(i, cuo);
        let uv = k.load_f(u, ui);
        let f = k.float;
        let ng = k.e(OP_FNEG, f, &[gv]);
        let eg = k.ext1(GLSL_EXP, ng);
        let one = k.cf(1.0);
        let den = k.fadd(one, eg);
        let sil = k.fdiv(gv, den);
        let o = k.fmul(sil, uv);
        k.store_f(out, i, o);
    });
    k.finish(local)
}
const OP_FNEG: u32 = 127;

/// **Residual / bias add, in place** — `x[i] += y[i]` (the monad pass-through). Bindings:
/// 0 = x (rw), 1 = y. Dispatch ≥ n.
pub fn add_inplace_module(n: u32, local: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let y = k.ssbo_f(1);
    let i = k.gid_comp(0);
    let cn = k.cu(n);
    let guard = k.ult(i, cn);
    k.iff(guard, |k| {
        let xv = k.load_f(x, i);
        let yv = k.load_f(y, i);
        let s = k.fadd(xv, yv);
        k.store_f(x, i, s);
    });
    k.finish(local)
}

/// **Per-head QK-norm** (Qwen3) — RMSNorm over each head's `hd` slice, one invocation per head
/// (`SeedForward.qkNormB`, plain-`w` convention). Bindings: 0 = x (rw), 1 = g. Dispatch ≥ heads.
pub fn qk_norm_module(heads: u32, hd: u32, eps: f32, off: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let g = k.ssbo_f(1);
    let h = k.gid_comp(0);
    let ch = k.cu(heads);
    let guard = k.ult(h, ch);
    k.iff(guard, |k| {
        let chd = k.cu(hd);
        let base0 = k.imul(h, chd);
        let coff = k.cu(off);
        let base = k.iadd(base0, coff);
        let acc = k.fvar_f();
        let zero = k.cf(0.0);
        k.store_var(acc, zero);
        let c0 = k.cu(0);
        let chd2 = k.cu(hd);
        k.loop_u(c0, chd2, |k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(x, idx);
            let sq = k.fmul(v, v);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, sq);
            k.store_var(acc, a1);
        });
        let ss = k.load_var_f(acc);
        let invn = k.cf(1.0 / hd as f32);
        let mean = k.fmul(ss, invn);
        let ce = k.cf(eps);
        let me = k.fadd(mean, ce);
        let inv = k.ext1(GLSL_INVERSE_SQRT, me);
        let c0b = k.cu(0);
        let chd3 = k.cu(hd);
        k.loop_u(c0b, chd3, |k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(x, idx);
            let gv = k.load_f(g, i);
            let t = k.fmul(v, inv);
            let o = k.fmul(t, gv);
            k.store_f(x, idx, o);
        });
    });
    k.finish(1)
}


const GLSL_FABS: u32 = 4;

const OP_CONVERT_F_TO_S: u32 = 110;
const OP_BITCAST: u32 = 124;
const OP_BITWISE_OR: u32 = 197;
const OP_UGE: u32 = 174;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX2: u32 = 40;

impl Kb {
    /// The signed i32 type, created on first use.
    fn sint_ty(&mut self) -> u32 {
        if let Some(&(_, id)) = self.ucache.iter().find(|&&(v, _)| v == u32::MAX) {
            return id; // stashed under the sentinel key
        }
        let id = self.id();
        self.ty(OP_TYPE_INT, &[id, 32, 1]);
        self.ucache.push((u32::MAX, id));
        id
    }
}



const OP_TYPE_ARRAY: u32 = 28;
const OP_CONTROL_BARRIER: u32 = 224;
const SC_WORKGROUP: u32 = 4;
const SCOPE_WORKGROUP: u32 = 2;
// MemorySemantics: AcquireRelease (0x8) | WorkgroupMemory (0x100)
const SEM_WG_ACQREL: u32 = 0x108;

/// Where `Kb::rmsnorm_wg` writes its normalized·gain output: a shared array (`buf, bufp`, the
/// fused-norm-into-gemv shape) or a global SSBO (the standalone `rmsnorm_module` shape).
enum NormOut {
    Shared(u32, u32),
    Global(u32),
}

impl Kb {
    /// A Workgroup-scope shared f32 array of `len`; returns (var id, element ptr type id).
    fn shared_f32(&mut self, len: u32) -> (u32, u32) {
        let clen = self.cu(len);
        let (arr, ptr_arr, var, ptr_el) = (self.id(), self.id(), self.id(), self.id());
        let f = self.float;
        self.ty(OP_TYPE_ARRAY, &[arr, f, clen]);
        self.ty(OP_TYPE_POINTER, &[ptr_arr, SC_WORKGROUP, arr]);
        self.ty(OP_VARIABLE, &[ptr_arr, var, SC_WORKGROUP]);
        self.ty(OP_TYPE_POINTER, &[ptr_el, SC_WORKGROUP, f]);
        (var, ptr_el)
    }
    fn shared_load(&mut self, var: u32, ptr_el: u32, idx: u32) -> u32 {
        let f = self.float;
        let p = self.e(OP_ACCESS_CHAIN, ptr_el, &[var, idx]);
        self.e(OP_LOAD, f, &[p])
    }
    fn shared_store(&mut self, var: u32, ptr_el: u32, idx: u32, val: u32) {
        let p = self.e(OP_ACCESS_CHAIN, ptr_el, &[var, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    /// OpControlBarrier at Workgroup scope, acquire-release on workgroup memory.
    fn wg_barrier(&mut self) {
        let sc = self.cu(SCOPE_WORKGROUP);
        let sem = self.cu(SEM_WG_ACQREL);
        self.ins(OP_CONTROL_BARRIER, &[sc, sc, sem]);
    }
    /// Reduce `red[0..wg]` (a power-of-two shared f32 array) into `red[0]` by `+` (`is_max=false`)
    /// or `max` (`is_max=true`): the log₂(wg) tree, a barrier between levels. `tid` is the lane id.
    /// Grouping-free by ℝ associativity (`MLPrimitivesBridge.osFuse_grouping_free` at the softmax
    /// chart) — the parallel tree denotes the same sum/max as the serial fold.
    fn tree_reduce(&mut self, red: u32, redp: u32, wg: u32, tid: u32, is_max: bool) {
        // MEASURED (2026-07-08, q4 smollm, DEC_UNROLL=32, 3-run medians): a subgroup two-phase
        // form (OpGroupNonUniformFAdd per warp + balanced warp-0 combine, 8 barriers -> 3) timed
        // 944.6 us/token GPU-active vs 938.5 for this tree -- NO win: the decode kernels are
        // work/bandwidth-bound, so barrier stalls overlap memory latency at occupancy and sync
        // savings don't convert (the megakernel lesson again). The FAdd reorder also rode the
        // rmsnorm quantize-to-int8 threshold through 30 requant layers -> a q4 argmax edge-flip
        // (1/24 teacher-forced vs 0/24 here). Tree kept; Kb's subgroup machinery (sg_reduce /
        // sg_builtin) stays for genuinely sync-bound future sites.
        let mut stride = wg / 2;
        while stride >= 1 {
            let cs = self.cu(stride);
            let lt = self.ult(tid, cs);
            self.iff(lt, |k| {
                let a = k.shared_load(red, redp, tid);
                let ti = k.iadd(tid, cs);
                let b = k.shared_load(red, redp, ti);
                let r = if is_max { k.ext2(GLSL_FMAX, a, b) } else { k.fadd(a, b) };
                k.shared_store(red, redp, tid, r);
            });
            self.wg_barrier();
            stride /= 2;
        }
    }
    /// The WG-cooperative RMSNorm wrapper: strided sumsq over `src[0..n]` → shared tree-reduce →
    /// `rsqrt(mean+eps)` → per-element `src[j]·inv·gain[j]`, written to `out`. `red/redp` is a
    /// caller-owned WG-sized shared f32 array (reused as reduction scratch, not the output). `tid`
    /// is whichever builtin fits the caller's dispatch shape (`LocalInvocationId` when the
    /// workgroup shares the grid with other rows/segments, `GlobalInvocationId.x` when the
    /// dispatch is a single workgroup) — the caller supplies it, this method does not choose.
    /// Does NOT emit a trailing `wg_barrier()`: call sites differ on whether one is needed before
    /// the next stage reads `out`. Literal extraction of the shape shared by `rmsnorm_module` and
    /// `gemv_dp4a_norm_module`'s norm section — same emission order, bit-identical results.
    fn rmsnorm_wg(&mut self, src: u32, gain: u32, red: u32, redp: u32, n: u32, eps: f32, tid: u32, wg: u32, out: NormOut) {
        let cwg = self.cu(wg);
        let cn = self.cu(n);
        let acc = self.fvar_f();
        let zero = self.cf(0.0);
        self.store_var(acc, zero);
        self.loop_step(tid, cn, cwg, |k, i| {
            let v = k.load_f(src, i);
            let sq = k.fmul(v, v);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, sq);
            k.store_var(acc, a1);
        });
        let af = self.load_var_f(acc);
        self.shared_store(red, redp, tid, af);
        self.wg_barrier();
        self.tree_reduce(red, redp, wg, tid, false);
        let c0 = self.cu(0);
        let tot = self.shared_load(red, redp, c0);
        let invn = self.cf(1.0 / n as f32);
        let mean = self.fmul(tot, invn);
        let ce = self.cf(eps);
        let me = self.fadd(mean, ce);
        let inv = self.ext1(GLSL_INVERSE_SQRT, me);
        let cn2 = self.cu(n);
        self.loop_step(tid, cn2, cwg, |k, j| {
            let xv = k.load_f(src, j);
            let gv = k.load_f(gain, j);
            let t = k.fmul(xv, inv);
            let ov = k.fmul(t, gv);
            match out {
                NormOut::Shared(buf, bufp) => k.shared_store(buf, bufp, j, ov),
                NormOut::Global(buf) => k.store_f(buf, j, ov),
            }
        });
    }
    /// `rmsnorm_wg` into a shared scratch array, then quantize that into the DP4A activation
    /// chart (`emit_quantize_to_shared`) — the fused-norm gemv's whole phase-1a in one call,
    /// barriers included (one after the norm write, one after the quantize, matching the
    /// pre-existing call-site convention exactly). The shape `gemv_dp4a_norm_module` and Stage
    /// 2's chart megakernel both need for "normalize x, quantize it, gemv folds read the chart."
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_quant_wg(
        &mut self, src: u32, gain: u32, red: u32, redp: u32,
        nrm: u32, nrmp: u32, xqs: u32, xqsp: u32, sxs: u32, sxsp: u32, xss: u32, xssp: u32,
        n: u32, eps: f32, dpw: u32, tid: u32, wg: u32,
    ) {
        self.rmsnorm_wg(src, gain, red, redp, n, eps, tid, wg, NormOut::Shared(nrm, nrmp));
        self.wg_barrier();
        self.emit_quantize_to_shared(nrm, nrmp, xqs, xqsp, sxs, sxsp, xss, xssp, n, dpw, tid, wg);
        self.wg_barrier();
    }
    /// Quantize a shared f32 array `nrm[0..n]` into the DP4A activation chart, in place from
    /// shared: per-32-block absmax → `scales[b]` + block sum → `xs[b]` (a `wg_barrier` closes the
    /// scales), then per-word int8 pack deinterleaved for `dpw` → `xq[c]`. The `block_scale` +
    /// `actquant_pack` pair folded into a producer kernel, reading shared not global.
    #[allow(clippy::too_many_arguments)]
    fn emit_quantize_from_shared(
        &mut self,
        nrm: u32,
        nrmp: u32,
        xq: u32,
        scales: u32,
        xs: u32,
        n: u32,
        dpw: u32,
        sint: u32,
        tid: u32,
        wg: u32,
    ) {
        let cwg = self.cu(wg);
        // per-block absmax → scale + block sum
        let cblk = self.cu(n / 32);
        self.loop_step(tid, cblk, cwg, |k, b| {
            let c32 = k.cu(32);
            let base = k.imul(b, c32);
            let mxv = k.fvar_f();
            let sumv = k.fvar_f();
            let tiny = k.cf(1.0e-12);
            k.store_var(mxv, tiny);
            let z = k.cf(0.0);
            k.store_var(sumv, z);
            let c0u = k.cu(0);
            let c32b = k.cu(32);
            k.loop_u(c0u, c32b, |k, j| {
                let idx = k.iadd(base, j);
                let v = k.shared_load(nrm, nrmp, idx);
                let f = k.float;
                let gl = k.glsl;
                let av = k.e(OP_EXT_INST, f, &[gl, GLSL_FABS, v]);
                let m0 = k.load_var_f(mxv);
                let m1 = k.ext2(GLSL_FMAX, m0, av);
                k.store_var(mxv, m1);
                let s0 = k.load_var_f(sumv);
                let s1 = k.fadd(s0, v);
                k.store_var(sumv, s1);
            });
            let mx = k.load_var_f(mxv);
            let inv127 = k.cf(1.0 / 127.0);
            let sc = k.fmul(mx, inv127);
            k.store_f(scales, b, sc);
            let sm = k.load_var_f(sumv);
            k.store_f(xs, b, sm);
        });
        self.wg_barrier();
        // per-word int8 pack, deinterleaved for dpw
        let cwords = self.cu(n / 4);
        self.loop_step(tid, cwords, cwg, |k, c| {
            let cdpw = k.cu(dpw);
            let cc = k.udiv(c, cdpw);
            let ll = k.umod(c, cdpw);
            let c4d = k.cu(4 * dpw);
            let base0 = k.imul(cc, c4d);
            let base = k.iadd(base0, ll);
            let c32 = k.cu(32);
            let kb = k.udiv(base0, c32);
            let sx = k.load_f(scales, kb);
            let word = k.fvar_u();
            let z = k.cu(0);
            k.store_var(word, z);
            let c0u = k.cu(0);
            let four = k.cu(4);
            k.loop_u(c0u, four, |k, b| {
                let bd = k.imul(b, cdpw);
                let idx = k.iadd(base, bd);
                let v = k.shared_load(nrm, nrmp, idx);
                let q = k.fdiv(v, sx);
                let half = k.cf(0.5);
                let nhalf = k.cf(-0.5);
                let zf = k.cf(0.0);
                let bt = k.bool_t;
                let pos = k.e(OP_FORD_GREATER_THAN, bt, &[q, zf]);
                let f = k.float;
                let adj = k.e(OP_SELECT, f, &[pos, half, nhalf]);
                let qa = k.fadd(q, adj);
                let hi = k.cf(127.0);
                let lo = k.cf(-127.0);
                let gl = k.glsl;
                let q1 = k.e(OP_EXT_INST, f, &[gl, GLSL_FMIN, qa, hi]);
                let q2 = k.e(OP_EXT_INST, f, &[gl, GLSL_FMAX2, q1, lo]);
                let si = k.e(OP_CONVERT_F_TO_S, sint, &[q2]);
                let u = k.uint;
                let ub = k.e(OP_BITCAST, u, &[si]);
                let cff = k.cu(0xFF);
                let byte = k.e(OP_BITWISE_AND, u, &[ub, cff]);
                let c8 = k.cu(8);
                let sh = k.imul(b, c8);
                let shifted = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[byte, sh]);
                let w0 = k.load_var_u(word);
                let w1 = k.e(OP_BITWISE_OR, u, &[w0, shifted]);
                k.store_var(word, w1);
            });
            let wv = k.load_var_u(word);
            let psu = k.ptr_sb_u;
            let c0b = k.cu(0);
            let p = k.e(OP_ACCESS_CHAIN, psu, &[xq, c0b, c]);
            k.ins(OP_STORE, &[p, wv]);
        });
    }
    /// `emit_quantize_from_shared`'s twin that writes the DP4A chart to SHARED (`xqs`/`sxs`/`xss`)
    /// instead of global SSBOs — the co-reduction form for [`gemv_dp4a_norm_module`]: the quantized
    /// activation never lands in global, it rides the consuming gemv's own workgroup. The VALUES are
    /// byte-identical to the global twin (same 1e-12 absmax floor, 1/127 scale, round-half-away int8,
    /// per-`dpw` deinterleaved pack) so the fused logits match the un-fused path bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    fn emit_quantize_to_shared(
        &mut self,
        nrm: u32, nrmp: u32,
        xqs: u32, xqsp: u32,
        sxs: u32, sxsp: u32,
        xss: u32, xssp: u32,
        n: u32, dpw: u32, tid: u32, wg: u32,
    ) {
        let cwg = self.cu(wg);
        // per-32-block absmax → scale + block sum, into shared
        let cblk = self.cu(n / 32);
        self.loop_step(tid, cblk, cwg, |k, b| {
            let c32 = k.cu(32);
            let base = k.imul(b, c32);
            let mxv = k.fvar_f();
            let sumv = k.fvar_f();
            let tiny = k.cf(1.0e-12);
            k.store_var(mxv, tiny);
            let z = k.cf(0.0);
            k.store_var(sumv, z);
            let c0u = k.cu(0);
            let c32b = k.cu(32);
            k.loop_u(c0u, c32b, |k, j| {
                let idx = k.iadd(base, j);
                let v = k.shared_load(nrm, nrmp, idx);
                let f = k.float;
                let gl = k.glsl;
                let av = k.e(OP_EXT_INST, f, &[gl, GLSL_FABS, v]);
                let m0 = k.load_var_f(mxv);
                let m1 = k.ext2(GLSL_FMAX, m0, av);
                k.store_var(mxv, m1);
                let s0 = k.load_var_f(sumv);
                let s1 = k.fadd(s0, v);
                k.store_var(sumv, s1);
            });
            let mx = k.load_var_f(mxv);
            let inv127 = k.cf(1.0 / 127.0);
            let sc = k.fmul(mx, inv127);
            k.shared_store(sxs, sxsp, b, sc);
            let sm = k.load_var_f(sumv);
            k.shared_store(xss, xssp, b, sm);
        });
        self.wg_barrier();
        // per-word int8 pack, deinterleaved for dpw, into shared
        let cwords = self.cu(n / 4);
        self.loop_step(tid, cwords, cwg, |k, c| {
            let cdpw = k.cu(dpw);
            let cc = k.udiv(c, cdpw);
            let ll = k.umod(c, cdpw);
            let c4d = k.cu(4 * dpw);
            let base0 = k.imul(cc, c4d);
            let base = k.iadd(base0, ll);
            let c32 = k.cu(32);
            let kb = k.udiv(base0, c32);
            let sx = k.shared_load(sxs, sxsp, kb);
            let word = k.fvar_u();
            let z = k.cu(0);
            k.store_var(word, z);
            let c0u = k.cu(0);
            let four = k.cu(4);
            k.loop_u(c0u, four, |k, b| {
                let bd = k.imul(b, cdpw);
                let idx = k.iadd(base, bd);
                let v = k.shared_load(nrm, nrmp, idx);
                let byte = k.int8_code(v, sx);
                let u = k.uint;
                let c8 = k.cu(8);
                let sh = k.imul(b, c8);
                let shifted = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[byte, sh]);
                let w0 = k.load_var_u(word);
                let w1 = k.e(OP_BITWISE_OR, u, &[w0, shifted]);
                k.store_var(word, w1);
            });
            let wv = k.load_var_u(word);
            k.shared_store_u(xqs, xqsp, c, wv);
        });
    }
}

// ── the DP4A attention lever (int8 q·k via OpSDot, the gemv's integer-dot fold on the scores) ──
const OP_EXTENSION: u32 = 10;
const OP_SDOT: u32 = 4450; // OpSDot — signed·signed 4×8-bit dot → i32 (both q and k are signed
                           // absmax-int8; the gemv's OpSUDot=4452 is for unsigned WEIGHTS, this is its sibling)
const OP_SUDOT: u32 = 4452; // OpSUDot — signed activation · UNSIGNED weight 4×8-bit dot → i32 (the
                            // gemv chart fold; mirrors simt::gemv_dp4a_module_dyn's inner instruction)
const OP_CONVERT_S_TO_F: u32 = 111;
const CAP_DOT_PRODUCT: u32 = 6019;
const CAP_DOT_INPUT_4X8_PACKED: u32 = 6018;
const PACKED_VEC_4X8: u32 = 0;

impl Kb {
    /// A Workgroup-scope shared u32 array (the packed int8 query codes); returns (var, elem ptr).
    fn shared_u32(&mut self, len: u32) -> (u32, u32) {
        let clen = self.cu(len);
        let (arr, ptr_arr, var, ptr_el) = (self.id(), self.id(), self.id(), self.id());
        let u = self.uint;
        self.ty(OP_TYPE_ARRAY, &[arr, u, clen]);
        self.ty(OP_TYPE_POINTER, &[ptr_arr, SC_WORKGROUP, arr]);
        self.ty(OP_VARIABLE, &[ptr_arr, var, SC_WORKGROUP]);
        self.ty(OP_TYPE_POINTER, &[ptr_el, SC_WORKGROUP, u]);
        (var, ptr_el)
    }
    fn shared_load_u(&mut self, var: u32, ptr_el: u32, idx: u32) -> u32 {
        let u = self.uint;
        let p = self.e(OP_ACCESS_CHAIN, ptr_el, &[var, idx]);
        self.e(OP_LOAD, u, &[p])
    }
    fn shared_store_u(&mut self, var: u32, ptr_el: u32, idx: u32, val: u32) {
        let p = self.e(OP_ACCESS_CHAIN, ptr_el, &[var, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    /// Store f32 `val` reinterpreted into `buf[idx]` of a u32 SSBO (the int8 K cache word).
    fn store_u(&mut self, buf: u32, idx: u32, val: u32) {
        let psu = self.ptr_sb_u;
        let c0 = self.cu(0);
        let p = self.e(OP_ACCESS_CHAIN, psu, &[buf, c0, idx]);
        self.ins(OP_STORE, &[p, val]);
    }
    /// A function-scope signed-i32 variable (the DP4A accumulator).
    fn fvar_s(&mut self) -> u32 {
        let s = self.sint_ty();
        if self.ptr_fn_s == 0 {
            self.ptr_fn_s = self.id();
            let p = self.ptr_fn_s;
            self.ty(OP_TYPE_POINTER, &[p, SC_FUNCTION, s]);
        }
        let t = self.ptr_fn_s;
        self.fvar(t)
    }
    fn sconst0(&mut self) -> u32 {
        if self.sint0 == 0 {
            let s = self.sint_ty();
            self.sint0 = self.id();
            let z = self.sint0;
            self.ty(OP_CONSTANT, &[s, z, 0]);
        }
        self.sint0
    }
    fn load_var_s(&mut self, var: u32) -> u32 {
        let s = self.sint_ty();
        self.e(OP_LOAD, s, &[var])
    }
    /// The int8 code of `round(v/scale)` clamped ±127, as the low byte (two's-complement u32) —
    /// the SAME chart the activation quantizer packs (`emit_quantize_from_shared`), one element.
    fn int8_code(&mut self, v: u32, scale: u32) -> u32 {
        self.intn_code(v, scale, 127)
    }
    /// Round-to-nearest code at level `lev` (127 = int8; 1 = the TRIT basis {-1,0,+1} — a strict
    /// subset of int8, so the same DP4A scoring kernels read it unchanged; only the pack differs).
    fn intn_code(&mut self, v: u32, scale: u32, lev: u32) -> u32 {
        let q = self.fdiv(v, scale);
        let half = self.cf(0.5);
        let nhalf = self.cf(-0.5);
        let zf = self.cf(0.0);
        let bt = self.bool_t;
        let pos = self.e(OP_FORD_GREATER_THAN, bt, &[q, zf]);
        let f = self.float;
        let adj = self.e(OP_SELECT, f, &[pos, half, nhalf]);
        let qa = self.fadd(q, adj);
        let hi = self.cf(lev as f32);
        let lo = self.cf(-(lev as f32));
        let g = self.glsl;
        let q1 = self.e(OP_EXT_INST, f, &[g, GLSL_FMIN, qa, hi]);
        let q2 = self.e(OP_EXT_INST, f, &[g, GLSL_FMAX2, q1, lo]);
        let s = self.sint_ty();
        let si = self.e(OP_CONVERT_F_TO_S, s, &[q2]);
        let u = self.uint;
        let ub = self.e(OP_BITCAST, u, &[si]);
        let cff = self.cu(0xFF);
        self.e(OP_BITWISE_AND, u, &[ub, cff])
    }
    /// Pack 4 f32 values `buf[base..base+4]` into one int8 word (4 codes) with `scale`.
    fn pack_int8_global(&mut self, buf: u32, base: u32, scale: u32) -> u32 {
        self.pack_intn_global(buf, base, scale, 127)
    }
    fn pack_intn_global(&mut self, buf: u32, base: u32, scale: u32, lev: u32) -> u32 {
        let word = self.fvar_u();
        let z = self.cu(0);
        self.store_var(word, z);
        let c0 = self.cu(0);
        let four = self.cu(4);
        self.loop_u(c0, four, |k, b| {
            let idx = k.iadd(base, b);
            let v = k.load_f(buf, idx);
            let byte = k.intn_code(v, scale, lev);
            let u = k.uint;
            let c8 = k.cu(8);
            let sh = k.imul(b, c8);
            let shifted = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[byte, sh]);
            let w0 = k.load_var_u(word);
            let w1 = k.e(OP_BITWISE_OR, u, &[w0, shifted]);
            k.store_var(word, w1);
        });
        self.load_var_u(word)
    }
    /// Reduce `absmax_{i<n} |buf[base+i]|` into `red[0]` (shared, power-of-two `wg`); each lane
    /// folds its strided slice, a shared tree-reduce closes the max. Floor `red[0] ≥ 1e-12`.
    #[allow(clippy::too_many_arguments)]
    fn absmax_reduce_global(&mut self, buf: u32, base: u32, red: u32, redp: u32, n: u32, wg: u32, tid: u32) {
        let cwg = self.cu(wg);
        let cn = self.cu(n);
        let mxv = self.fvar_f();
        let tiny = self.cf(1.0e-12);
        self.store_var(mxv, tiny);
        self.loop_step(tid, cn, cwg, |k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(buf, idx);
            let f = k.float;
            let g = k.glsl;
            let av = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, v]);
            let m0 = k.load_var_f(mxv);
            let m1 = k.ext2(GLSL_FMAX, m0, av);
            k.store_var(mxv, m1);
        });
        let a = self.load_var_f(mxv);
        self.shared_store(red, redp, tid, a);
        self.wg_barrier();
        self.tree_reduce(red, redp, wg, tid, true);
    }
    /// Reduce `mean_{i<n} |buf[base+i]|` into `red[0]` — the TRIT chart's scale (BitNet-style
    /// `s = mean|k|`): at level 1, `round(k/s)` keeps everything above `s/2` as ±1 instead of
    /// absmax's zeroing of all mass below `amax/2` (the measured 11.8-rel-dev failure).
    #[allow(clippy::too_many_arguments)]
    fn absmean_reduce_global(&mut self, buf: u32, base: u32, red: u32, redp: u32, n: u32, wg: u32, tid: u32) {
        let cwg = self.cu(wg);
        let cn = self.cu(n);
        let sv = self.fvar_f();
        let tiny = self.cf(1.0e-12);
        self.store_var(sv, tiny);
        self.loop_step(tid, cn, cwg, |k, i| {
            let idx = k.iadd(base, i);
            let v = k.load_f(buf, idx);
            let f = k.float;
            let g = k.glsl;
            let av = k.e(OP_EXT_INST, f, &[g, GLSL_FABS, v]);
            let s0 = k.load_var_f(sv);
            let s1 = k.fadd(s0, av);
            k.store_var(sv, s1);
        });
        let a = self.load_var_f(sv);
        self.shared_store(red, redp, tid, a);
        self.wg_barrier();
        self.tree_reduce(red, redp, wg, tid, false); // SUM; caller divides by n for the mean
    }
    /// The integer q·k for position `s`: `Σ_w OpSDot(qq[w], Kq[(kbase_w+w)·ct+s])` → i32 → f32.
    /// `qq` is the shared packed-int8 query, `kcq` the packed-int8 K cache (word-i-major). This
    /// is the gemv's `SealChartFold` on the SCORE — 4 code·MACs/instruction, K one byte not two.
    #[allow(clippy::too_many_arguments)]
    fn dp4a_score(&mut self, kcq: u32, qq: u32, qqp: u32, kbase_w: u32, s: u32, ct: u32, nwords: u32) -> u32 {
        self.dp4a = true;
        let sint = self.sint_ty();
        let iacc = self.fvar_s();
        let z = self.sconst0();
        self.store_var(iacc, z);
        let c0 = self.cu(0);
        let cnw = self.cu(nwords);
        self.loop_u(c0, cnw, |k, w| {
            let qw = k.shared_load_u(qq, qqp, w);
            let krow = k.iadd(kbase_w, w);
            let kw1 = k.imul(krow, ct);
            let kidx = k.iadd(kw1, s);
            let kw = k.load_u(kcq, kidx);
            let d4 = k.e(OP_SDOT, sint, &[qw, kw, PACKED_VEC_4X8]);
            let a0 = k.load_var_s(iacc);
            let a1 = k.e(OP_IADD, sint, &[a0, d4]);
            k.store_var(iacc, a1);
        });
        let isum = self.load_var_s(iacc);
        let f = self.float;
        self.e(OP_CONVERT_S_TO_F, f, &[isum])
    }
    /// `dp4a_score` over words `[woff, woff+nwords)` — the per-GROUP slice for grouped K scales.
    #[allow(clippy::too_many_arguments)]
    fn dp4a_score_off(&mut self, kcq: u32, qq: u32, qqp: u32, kbase_w: u32, s: u32, ct: u32, woff: u32, nwords: u32) -> u32 {
        self.dp4a = true;
        let sint = self.sint_ty();
        let iacc = self.fvar_s();
        let z = self.sconst0();
        self.store_var(iacc, z);
        let cw0 = self.cu(woff);
        let cw1 = self.cu(woff + nwords);
        self.loop_u(cw0, cw1, |k, w| {
            let qw = k.shared_load_u(qq, qqp, w);
            let krow = k.iadd(kbase_w, w);
            let kw1 = k.imul(krow, ct);
            let kidx = k.iadd(kw1, s);
            let kw = k.load_u(kcq, kidx);
            let d4 = k.e(OP_SDOT, sint, &[qw, kw, PACKED_VEC_4X8]);
            let a0 = k.load_var_s(iacc);
            let a1 = k.e(OP_IADD, sint, &[a0, d4]);
            k.store_var(iacc, a1);
        });
        let isum = self.load_var_s(iacc);
        let f = self.float;
        self.e(OP_CONVERT_S_TO_F, f, &[isum])
    }
    /// One output row's affine-chart DP4A dot: `Σ_{b<blocks} d_b·(Σ q·x)_b·sx_b + m_b·xs_b`,
    /// `w` k-packed col-major (`widx = (b·cpb+cj)·cm + r`), `dm` f16-packed `(d,m)` at `b·cm+r`.
    /// `act_shared` selects the activation-chart source — shared `(xq,sx,xs)` (the fused-norm
    /// gemv's in-kernel chart) when true, else global buffers (a megakernel's cross-barrier
    /// chart) when false; `xqp/sxp/xsp` are the shared array's byte-offset id, ignored when
    /// global. Literal extraction of `gemv_dp4a_norm_module`'s inlined block loop — same emission
    /// order, so results stay bit-identical to the pre-refactor kernel.
    #[allow(clippy::too_many_arguments)]
    fn dp4a_chart_fold(
        &mut self, w: u32, dm: u32, r: u32, cm: u32, start_blk: u32, bound_blk: u32,
        xq: u32, xqp: u32, sx: u32, sxp: u32, xs: u32, xsp: u32,
        carrier: crate::simt::Carrier, act_shared: bool,
    ) -> u32 {
        self.dp4a = true;
        let sint = self.sint_ty();
        let codes_per_word = carrier.pack();
        let dpw = codes_per_word / 4;
        let cpb = 32 / codes_per_word;
        let wbits = 32 / codes_per_word;
        let byte_mask = 0x0101_0101u32 * ((1u32 << wbits) - 1);
        let split = dpw > 1;

        let accf = self.fvar_f();
        let zf = self.cf(0.0);
        self.store_var(accf, zf);
        self.loop_u(start_blk, bound_blk, |kb, b| {
            // block prelude: f16-packed (d, m) at b·cm + r, and the block's sx / Σx from the chart
            let bm = kb.imul(b, cm);
            let dmidx = kb.iadd(bm, r);
            let dmw = kb.load_u(dm, dmidx);
            let v2 = kb.vec2f;
            let g = kb.glsl;
            let unp = kb.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, dmw]);
            let f = kb.float;
            let dval = kb.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]);
            let mval = kb.e(OP_COMPOSITE_EXTRACT, f, &[unp, 1]);
            let sxv = if act_shared { kb.shared_load(sx, sxp, b) } else { kb.load_f(sx, b) };
            let xsv = if act_shared { kb.shared_load(xs, xsp, b) } else { kb.load_f(xs, b) };
            // inner: cpb weight words, each 1 (Q8) / 2 (Q4) / 4 (Q2) phases of OpSUDot
            let accq = kb.fvar_s();
            let s0 = kb.sconst0();
            kb.store_var(accq, s0);
            let ccpb = kb.cu(cpb);
            let c0b = kb.cu(0);
            kb.loop_u(c0b, ccpb, |kb, cj| {
                let ccpb2 = kb.cu(cpb);
                let cbase = kb.imul(b, ccpb2);
                let c = kb.iadd(cbase, cj);
                let widx1 = kb.imul(c, cm);
                let widx = kb.iadd(widx1, r);
                let wword = kb.load_u(w, widx);
                let xbase = if split {
                    let cdp = kb.cu(dpw);
                    kb.imul(c, cdp)
                } else {
                    c
                };
                let u = kb.uint;
                for l in 0..dpw {
                    let src = if !split {
                        wword
                    } else if l == 0 {
                        let mask = kb.cu(byte_mask);
                        kb.e(OP_BITWISE_AND, u, &[wword, mask])
                    } else {
                        let csh = kb.cu(wbits * l);
                        let shd = kb.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[wword, csh]);
                        let mask = kb.cu(byte_mask);
                        kb.e(OP_BITWISE_AND, u, &[shd, mask])
                    };
                    let xqi = if l == 0 {
                        xbase
                    } else {
                        let cl = kb.cu(l);
                        kb.iadd(xbase, cl)
                    };
                    let xw = if act_shared { kb.shared_load_u(xq, xqp, xqi) } else { kb.load_u(xq, xqi) };
                    let d4 = kb.e(OP_SUDOT, sint, &[xw, src, PACKED_VEC_4X8]);
                    let a0 = kb.load_var_s(accq);
                    let a1 = kb.e(OP_IADD, sint, &[a0, d4]);
                    kb.store_var(accq, a1);
                }
            });
            // block epilogue: acc += (d·float(Σqx))·sx + m·Σx
            let accqi = kb.load_var_s(accq);
            let f2 = kb.float;
            let accqf = kb.e(OP_CONVERT_S_TO_F, f2, &[accqi]);
            let dq = kb.fmul(dval, accqf);
            let dqs = kb.fmul(dq, sxv);
            let mxs = kb.fmul(mval, xsv);
            let s2 = kb.fadd(dqs, mxs);
            let a0 = kb.load_var_f(accf);
            let a1 = kb.fadd(a0, s2);
            kb.store_var(accf, a1);
        });
        self.load_var_f(accf)
    }

    /// The direct (F16 / F32) gemv fold — the non-chart sibling of [`Kb::dp4a_chart_fold`].
    /// Accumulates `Σ_k W[k·M+r] · x̂[k]` over the element window `[start_k, bound_k)`, reading the
    /// normalized activation `x̂` from **shared** `nrm` (the fused rmsnorm's output — no global
    /// round-trip). F16 weights are 2 rows per u32 word (`UnpackHalf2x16`, dynamic lane `r % 2`),
    /// byte-matching `simt::gemv_module`'s F16 layout; F32 is a direct load. `m % pack == 0`.
    fn direct_fold(
        &mut self, w: u32, r: u32, start_k: u32, bound_k: u32, nrm: u32, nrmp: u32, m: u32,
        carrier: crate::simt::Carrier,
    ) -> u32 {
        let pack = carrier.pack(); // F16 → 2, F32 → 1
        let f = self.float;
        let accf = self.fvar_f();
        let zf = self.cf(0.0);
        self.store_var(accf, zf);
        // per-invocation: the row's word column (r / pack) and F16 unpack lane (r % pack)
        let (wcol, lane) = if pack > 1 {
            let cpack = self.cu(pack);
            (self.udiv(r, cpack), self.umod(r, cpack))
        } else {
            (r, 0)
        };
        let words_per_col = m / pack;
        self.loop_u(start_k, bound_k, |kb, kid| {
            let wval = if pack > 1 {
                let cwords = kb.cu(words_per_col);
                let wi1 = kb.imul(kid, cwords);
                let widx = kb.iadd(wi1, wcol);
                let wraw = kb.load_u(w, widx);
                let v2 = kb.vec2f;
                let g = kb.glsl;
                let unp = kb.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, wraw]);
                kb.e(OP_VECTOR_EXTRACT_DYNAMIC, f, &[unp, lane])
            } else {
                let cm = kb.cu(m);
                let wi1 = kb.imul(kid, cm);
                let widx = kb.iadd(wi1, r);
                kb.load_f(w, widx)
            };
            let xv = kb.shared_load(nrm, nrmp, kid);
            let prod = kb.fmul(wval, xv);
            let a0 = kb.load_var_f(accf);
            let a1 = kb.fadd(a0, prod);
            kb.store_var(accf, a1);
        });
        self.load_var_f(accf)
    }
}

/// **Parametric RMSNorm — ONE dispatch of ONE workgroup**, the norm node for every decode site.
/// LocalSize 256, dispatched (1,1,1): each thread folds a strided partial sum of squares, a
/// shared-memory tree reduce closes it, every thread computes `1/√(Σ/n+eps)` and scales its
/// strided slice. Three flags select the site:
/// - `residual = Some(res_segs)` first folds the split-K stage-2 residual `Σ_{s<res_segs}
///   res[s·n+i]` into x in place (`SplitReduce.stage2_is_the_same_fold`; `res_segs = 1` is a plain
///   residual vector) — binding 2 = res.
/// - `quantize_out = true` scales into shared `nrm[]` and emits the DP4A activation chart in place
///   (`block_scale`+`actquant_pack` folded in, the f32 never lands in global) → bindings xq,
///   scales, xs; `false` scales `out[i] = x[i]·inv·g[i]` to a global f32 buffer (the f16-carrier
///   path). Bindings, in order: 0 = x, 1 = g, [2 = res if residual], then {out} | {xq, scales, xs}.
pub fn rmsnorm_module(n: u32, eps: f32, dpw: u32, residual: Option<u32>, quantize_out: bool) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let g = k.ssbo_f(1);
    let mut b = 2;
    let res = residual.map(|_| {
        let r = k.ssbo_f(b);
        b += 1;
        r
    });
    let (xq, scales, xs, out) = if quantize_out {
        (k.ssbo_u(b), k.ssbo_f(b + 1), k.ssbo_f(b + 2), 0)
    } else {
        (0, 0, 0, k.ssbo_f(b))
    };
    let (shv, shp) = k.shared_f32(WG);
    let (nrm, nrmp, sint) = if quantize_out {
        let (nrm, nrmp) = k.shared_f32(n);
        (nrm, nrmp, k.sint_ty())
    } else {
        (0, 0, 0)
    };
    let tid = k.gid_comp(0); // one workgroup: gid.x == local id
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    // residual add (the folded stage-2 reduce), in place, same-lane
    if let (Some(res), Some(res_segs)) = (res, residual) {
        k.loop_step(tid, cn, cwg, |k, i| {
            let xv = k.load_f(x, i);
            let rv = if res_segs <= 1 {
                k.load_f(res, i)
            } else {
                let acc = k.fvar_f();
                let z = k.cf(0.0);
                k.store_var(acc, z);
                let c0 = k.cu(0);
                let cseg = k.cu(res_segs);
                k.loop_u(c0, cseg, |k, s| {
                    let cnn = k.cu(n);
                    let base = k.imul(s, cnn);
                    let idx = k.iadd(base, i);
                    let p = k.load_f(res, idx);
                    let a0 = k.load_var_f(acc);
                    let a1 = k.fadd(a0, p);
                    k.store_var(acc, a1);
                });
                k.load_var_f(acc)
            };
            let s = k.fadd(xv, rv);
            k.store_f(x, i, s);
        });
    }
    // strided partial sum of squares → shared tree reduce → inv rms → scale
    if quantize_out {
        k.rmsnorm_wg(x, g, shv, shp, n, eps, tid, WG, NormOut::Shared(nrm, nrmp));
        k.wg_barrier();
        k.emit_quantize_from_shared(nrm, nrmp, xq, scales, xs, n, dpw, sint, tid, WG);
    } else {
        k.rmsnorm_wg(x, g, shv, shp, n, eps, tid, WG, NormOut::Global(out));
    }
    k.finish(WG)
}

/// **The RMSNorm co-reduction folded into the DP4A GEMV — a lone reduction never runs alone**
/// (sanguine `FusionHidesLatency.fusion_hides_the_coreduction`). A standalone `rmsnorm_fused_q`
/// is a degree-2 reduction (`Σxᵢ²`, absmax) dispatched at pipeline depth 1 — `lone_reduction_is_
/// latency_bound` makes it `n·L`, MEASURED at 1 GB/s (159µs, ~11% of the decode step). Folded into
/// the consuming gemv — which runs transport-bound at depth `p ≥ L`, the `latency_hidden` regime —
/// the norm's sumsq/absmax reductions issue into the gemv's already-full weight-transport pipe and
/// the entire dependent stall `n·(L−1)` disappears. The megakernel's value was never fewer barriers;
/// it is that **x-in-shared lets the norm ride the gemv's reads**.
///
/// Each workgroup (LocalSize 256, `m.div_ceil(256)` × `segments` groups) recomputes the whole
/// norm+quant over shared x — redundant across WGs but sub-µs and barrier-free relative to the
/// weight transport (this is the co-reduction, NOT a separate latency-bound dispatch). The reduction
/// is byte-identical to `rmsnorm_module(n,eps,dpw,·,true)` at WG=256 (same strided sumsq + 256-tree)
/// and the quantize byte-identical to `emit_quantize_from_shared`, so the fused logits match the
/// `[rmsnorm_fused_q → gemv_dp4a_dyn]` pair bit-for-bit.
///
/// Bindings — `residual = None`: 0 = W (u32 codes, k-packed), 1 = x (f32 residual stream),
/// 2 = γ (ln gain, f32), 3 = OUT (f32), 4 = DM (u32 f16-packed d,m per block·row). `residual =
/// Some(res_segs)`: + 5 = res (f32 branch, split-K `res_segs` partials at `res[s·n+i]`), 6 = x_out
/// (f32, the updated residual stream `x + Σres`). The residual add persists to x_out **≠ x_in**
/// (every WG writes the identical sum — idempotent, no cross-WG read-after-write on x); the caller
/// ping-pongs x_out ↔ x_in. XQ/XS/SX are internal shared (the old separate bindings dissolve). The
/// DP4A inner loop, DM f16 unpack, and `d'·float(Σqx)·sx + m·Σx` epilogue mirror
/// `simt::gemv_dp4a_module_dyn` (dyn_sx form) exactly.
///
/// **Carrier is the dial — one kernel, every precision.** Chart carriers (Q8/Q4/Q2) fold in the
/// DP4A chart (`k % 32 == 0`, binding 4 = DM). Direct carriers (F16/F32) skip the quantize and
/// [`Kb::direct_fold`] the f32 `nrm` against the weight (F16 = `UnpackHalf2x16`, lane `r % 2`) —
/// no DM binding, so `residual`'s res/x_out shift to bindings 4/5. `m % pack == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gemv_norm_module(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: crate::simt::Carrier,
    eps: f32,
    residual: Option<u32>,
) -> Vec<u32> {
    let chart = carrier.is_chart();
    assert!(!chart || k % 32 == 0, "chart carriers need k % 32 == 0");
    assert!(m % carrier.pack() == 0, "m must divide the carrier pack");
    let _ = local; // WG forced to 256 to byte-match rmsnorm_fused's reduction tree
    const WG: u32 = 256;
    let n = k; // the norm/reduction dimension (`k` the builder is captured in closures)
    let dpw = carrier.pack() / 4; // chart dots per word: Q8→1 Q4→2 Q2→4
    let blocks = n / 32;

    let mut kb = Kb::new();
    if chart {
        kb.dp4a = true;
    }
    let uint = kb.uint;
    // bindings: 0=W (u32 codes / f16-packed, or f32 for F32), 1=x, 2=γ, 3=OUT. Chart adds 4=DM;
    // residual adds res + x_out after (index shifts by whether DM is present).
    let w = if carrier == crate::simt::Carrier::F32 { kb.ssbo_f(0) } else { kb.ssbo_u(0) };
    let xin = kb.ssbo_f(1);
    let gain = kb.ssbo_f(2);
    let out = kb.ssbo_f(3);
    let dm = if chart { kb.ssbo_u(4) } else { 0 }; // f16-packed (d, m), col-major idx b·M + r
    let rbase = if chart { 5 } else { 4 };
    let (res, xout) = match residual {
        Some(_) => (kb.ssbo_f(rbase), kb.ssbo_f(rbase + 1)),
        None => (0, 0),
    };
    // shared: normalized f32 + the reduce tree (both carriers); the DP4A chart (xq/sx/xs) only for
    // chart carriers — never lands in global.
    let (nrm, nrmp) = kb.shared_f32(n);
    let (red, redp) = kb.shared_f32(WG);
    let (sxs, sxsp, xss, xssp, xqs, xqsp) = if chart {
        let (a, ap) = kb.shared_f32(n / 32);
        let (b, bp) = kb.shared_f32(n / 32);
        let (c, cp) = kb.shared_u32(n / 4);
        (a, ap, b, bp, c, cp)
    } else {
        (0, 0, 0, 0, 0, 0)
    };

    let tid = kb.local_index(); // 0..256 within the WG (the cooperative-reduction lane)
    let r = kb.gid_comp(0); //     the output row (global)
    let cwg = kb.cu(WG);
    let cn = kb.cu(n);
    let normsrc = if residual.is_some() { xout } else { xin };

    // ── residual add → x_out (idempotent across WGs; x_out ≠ x_in), carrier-independent ──
    if let Some(res_segs) = residual {
        kb.loop_step(tid, cn, cwg, |k, i| {
            let xv = k.load_f(xin, i);
            let rv = if res_segs <= 1 {
                k.load_f(res, i)
            } else {
                let acc = k.fvar_f();
                let z = k.cf(0.0);
                k.store_var(acc, z);
                let c0 = k.cu(0);
                let cseg = k.cu(res_segs);
                k.loop_u(c0, cseg, |k, s| {
                    let cnn = k.cu(n);
                    let base = k.imul(s, cnn);
                    let idx = k.iadd(base, i);
                    let p = k.load_f(res, idx);
                    let a0 = k.load_var_f(acc);
                    let a1 = k.fadd(a0, p);
                    k.store_var(acc, a1);
                });
                k.load_var_f(acc)
            };
            let s = k.fadd(xv, rv);
            k.store_f(xout, i, s);
        });
    }

    // ── fused RMSNorm: normalize x into shared `nrm`. Chart also quantizes it to the DP4A chart
    //    (xq/sx/xs); direct (F16/F32) folds against the f32 `nrm` straight. ──
    if chart {
        kb.rmsnorm_quant_wg(normsrc, gain, red, redp, nrm, nrmp, xqs, xqsp, sxs, sxsp, xss, xssp, n, eps, dpw, tid, WG);
    } else {
        kb.rmsnorm_wg(normsrc, gain, red, redp, n, eps, tid, WG, NormOut::Shared(nrm, nrmp));
        kb.wg_barrier();
    }

    // ── the gemv fold: chart windows over 32-blocks (DP4A), direct over elements (FMA) ──
    let cm = kb.cu(m);
    let in_range = kb.ult(r, cm);
    let span = if chart { blocks } else { n };
    let (start, bound, out_idx) = if segments > 1 {
        let seg = kb.gid_comp(1);
        let seg_len = span.div_ceil(segments);
        let cseglen = kb.cu(seg_len);
        let w0 = kb.imul(seg, cseglen);
        let wend_raw = kb.iadd(w0, cseglen);
        let cspan = kb.cu(span);
        let over = kb.ult(cspan, wend_raw);
        let wend = kb.e(OP_SELECT, uint, &[over, cspan, wend_raw]);
        let oi1 = kb.imul(seg, cm);
        let oi2 = kb.iadd(oi1, r);
        (w0, wend, oi2)
    } else {
        let cspan = kb.cu(span);
        let c0 = kb.cu(0);
        (c0, cspan, r)
    };
    kb.iff(in_range, |kb| {
        let outv = if chart {
            kb.dp4a_chart_fold(w, dm, r, cm, start, bound, xqs, xqsp, sxs, sxsp, xss, xssp, carrier, true)
        } else {
            kb.direct_fold(w, r, start, bound, nrm, nrmp, m, carrier)
        };
        kb.store_f(out, out_idx, outv);
    });
    kb.finish(WG)
}

/// Back-compat alias — the fused-norm gemv is carrier-generic now (F16 direct or chart DP4A);
/// the historical name forwards to [`gemv_norm_module`].
#[allow(clippy::too_many_arguments)]
pub fn gemv_dp4a_norm_module(
    m: u32, k: u32, local: u32, segments: u32, carrier: crate::simt::Carrier, eps: f32,
    residual: Option<u32>,
) -> Vec<u32> {
    gemv_norm_module(m, k, local, segments, carrier, eps, residual)
}

/// **SiLU gate fused with the activation quantize — one dispatch, emits the DP4A chart.** The
/// down-proj GEMV read `silu → f32 → block_scale → pack → int8` (3 dispatches, an f32 round-trip);
/// here one workgroup computes `g/(1+e^{−g})·u` into shared and quantizes it in place, so the
/// f32 never lands in global. `u` at binding 1 offset `u_off` (the fused gate/up buffer). Bindings:
/// 0 = g, 1 = u, 2 = XQ, 3 = scales, 4 = XS. Dispatch (1,1,1). n = dff.
pub fn silu_mul_q_module(n: u32, u_off: u32, dpw: u32) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let g = k.ssbo_f(0);
    let u = k.ssbo_f(1);
    let xq = k.ssbo_u(2);
    let scales = k.ssbo_f(3);
    let xs = k.ssbo_f(4);
    let (nrm, nrmp) = k.shared_f32(n);
    let sint = k.sint_ty();
    let tid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    let cuo = k.cu(u_off);
    k.loop_step(tid, cn, cwg, |k, i| {
        let gv = k.load_f(g, i);
        let ui = k.iadd(i, cuo);
        let uv = k.load_f(u, ui);
        let f = k.float;
        let ng = k.e(OP_FNEG, f, &[gv]);
        let eg = k.ext1(GLSL_EXP, ng);
        let one = k.cf(1.0);
        let den = k.fadd(one, eg);
        let sil = k.fdiv(gv, den);
        let ov = k.fmul(sil, uv);
        k.shared_store(nrm, nrmp, i, ov);
    });
    k.wg_barrier();
    k.emit_quantize_from_shared(nrm, nrmp, xq, scales, xs, n, dpw, sint, tid, WG);
    k.finish(WG)
}

/// **Fused vector quantize** — load a vector into shared, then per-32-block absmax→scale + pack
/// to the chart, in ONE workgroup/dispatch (replaces the block_scale + actquant_pack PAIR for the
/// attention output; the producer-fused quant `rmsnorm_fused_q`/`silu_mul_q` shape). Bindings:
/// 0 = in (f32), 1 = xq (packed codes), 2 = scales (sx per block), 3 = xs (block sums). Dispatch 1.
pub fn quantize_vec_module(n: u32, dpw: u32) -> Vec<u32> {
    const WG: u32 = 256;
    let mut k = Kb::new();
    let inp = k.ssbo_f(0);
    let xq = k.ssbo_u(1);
    let scales = k.ssbo_f(2);
    let xs = k.ssbo_f(3);
    let (nrm, nrmp) = k.shared_f32(n);
    let sint = k.sint_ty();
    let tid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    k.loop_step(tid, cn, cwg, |k, i| {
        let v = k.load_f(inp, i);
        k.shared_store(nrm, nrmp, i, v);
    });
    k.wg_barrier();
    k.emit_quantize_from_shared(nrm, nrmp, xq, scales, xs, n, dpw, sint, tid, WG);
    k.finish(WG)
}

/// **Embed gather from the chart (q4/q2)** — the tied weight stored ONCE in the DP4A k-packed
/// chart, gathered by row: `x[i] = d·q + lo`, `q = (W[(i/pack)·vocab + tok] >> (i%pack)·width)
/// & mask`, `(d, lo)` the f16-packed word at `DM[(i/32)·vocab + tok]`. Bindings: 0 = W (u32),
/// 1 = DM (u32 f16 pairs), 2 = params (`params[1]` = token), 3 = x out. Dispatch ≥ hidden.
pub fn embed_chart_module(hidden: u32, vocab: u32, local: u32, carrier: crate::simt::Carrier) -> Vec<u32> {
    let pack = carrier.pack();
    let width = 32 / pack;
    let mask = carrier.qmask();
    let mut k = Kb::new();
    let w = k.ssbo_u(0);
    let dm = k.ssbo_u(1);
    let params = k.ssbo_u(2);
    let x = k.ssbo_f(3);
    let i = k.gid_comp(0);
    let ch = k.cu(hidden);
    let guard = k.ult(i, ch);
    k.iff(guard, |k| {
        let c1 = k.cu(1);
        let tok = k.load_u(params, c1);
        let cv = k.cu(vocab);
        let cp = k.cu(pack);
        let iw = k.udiv(i, cp);
        let widx0 = k.imul(iw, cv);
        let widx = k.iadd(widx0, tok);
        let word = k.load_u(w, widx);
        let lane = k.umod(i, cp);
        let cwd = k.cu(width);
        let sh = k.imul(lane, cwd);
        let u = k.uint;
        let shifted = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[word, sh]);
        let cm = k.cu(mask);
        let q = k.e(OP_BITWISE_AND, u, &[shifted, cm]);
        let qf = k.utof(q);
        let c32 = k.cu(32);
        let b = k.udiv(i, c32);
        // col-major DM: idx = b·vocab + tok, one u32 (d16 | lo16<<16); val = d·q + lo
        let dmi0 = k.imul(b, cv);
        let dmi = k.iadd(dmi0, tok);
        let word2 = k.load_u(dm, dmi);
        let unp = {
            let (v2, g) = (k.vec2f, k.glsl);
            k.e(OP_EXT_INST, v2, &[g, GLSL_UNPACK_HALF2X16, word2])
        };
        let f = k.float;
        let d = k.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]);
        let lo = k.e(OP_COMPOSITE_EXTRACT, f, &[unp, 1]);
        let dq = k.fmul(d, qf);
        let val = k.fadd(dq, lo);
        k.store_f(x, i, val);
    });
    k.finish(local)
}
const OP_SHIFT_RIGHT_LOGICAL2: u32 = 194;

/// **The SELECTOR, scan stage — the degree-1 half of attention** (sanguine `SpinorFold.one_half_
/// decides`: the block box is the boundary coordinate that decides relevance without touching the
/// keys). One WG per (q-head, slice) folds `ub_b = scale·(⟨q⁺,max_b⟩ + ⟨q⁻,min_b⟩) ≥ ⟪q,k⟫`
/// (`SparseSelection.dot_ball_bound`; `q⁺=max(q,0)`, `q⁻=min(q,0)` split the sign-select into two
/// straight dots) over its slice of the ⌈len/blk⌉ blocks, caches every `ub` and tree-maxes a
/// per-slice partial. The dots ride the int8 SDot planes `fused_rope_kv` packs (4 dims/inst, 4×
/// less traffic, 16-deep chain vs the f16 form's 64 — the same `fold_in_the_seed_chart` atom as
/// the score). Fanned at `nh·nsplit` WGs — one-WG-per-head was the `lone_reduction_is_latency_
/// bound` starvation (969µs at 64k). Bindings: 0=q 1=boxq(u32 planes) 2=sb 3=params
/// 4=pmax(nh·nsplit) 5=ub(nh·nblocks). Dispatch (nh·nsplit,1).
pub fn theta_scan_module(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, blk: u32, nsplit: u32) -> Vec<u32> {
    const WG: u32 = 64;
    let group = nh / nkv.max(1);
    let nblocks = tmax.div_ceil(blk);
    let hd4 = hd / 4;
    let mut k = Kb::new();
    k.dp4a = true;
    let q = k.ssbo_f(0);
    let bxq = k.ssbo_u(1); // int8 CENTROID plane: bxq[(kvh·(hd/4)+w)·nblocks+b]
    let sbb = k.ssbo_f(2); // per-block centroid scale sc[kvh·nblocks+b]
    let params = k.ssbo_u(3);
    let pmax = k.ssbo_f(4);
    let ubo = k.ssbo_f(5); // ub[h·nblocks + b] — theta_select compacts it, flash never re-reads it
    let rho = k.ssbo_f(6); // per-block covering radius ρ[kvh·nblocks+b]
    let (qq, qqp) = k.shared_u32(hd4); // packed int8 q (single plane) for ⟪q,c⟫
    let (red, redp) = k.shared_f32(WG);
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let hs = k.udiv(gid, cwg); // h·nsplit + slice
    let lane = k.umod(gid, cwg);
    let cns = k.cu(nsplit);
    let h = k.udiv(hs, cns);
    let sp = k.umod(hs, cns);
    let ctot = k.cu(nh * nsplit);
    let guard = k.ult(hs, ctot);
    k.iff(guard, |k| {
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        let pos = k.load_u(params, c0);
        let len = k.iadd(pos, c1);
        let cg = k.cu(group);
        let kvh = k.udiv(h, cg);
        let chd4 = k.cu(hd4);
        let cnb = k.cu(nblocks);
        let chd = k.cu(hd);
        let qbase = k.imul(h, chd);
        // int8-quantize q into ONE shared plane (scale sq), and compute ‖q‖ (L2) for the ball term.
        k.absmax_reduce_global(q, qbase, red, redp, hd, WG, lane);
        let qamax = k.shared_load(red, redp, c0);
        let inv127 = k.cf(1.0 / 127.0);
        let sq = k.fmul(qamax, inv127);
        k.loop_step(lane, chd4, cwg, |k, w| {
            let c4 = k.cu(4);
            let w4 = k.imul(w, c4);
            let base4 = k.iadd(qbase, w4);
            let word = k.pack_int8_global(q, base4, sq);
            k.shared_store_u(qq, qqp, w, word);
        });
        // ‖q‖ = sqrt(Σ q²): each lane sums its strided dims, tree-reduce
        let sq2 = k.fvar_f();
        let zf0 = k.cf(0.0);
        k.store_var(sq2, zf0);
        k.loop_step(lane, chd, cwg, |k, i| {
            let qi = k.iadd(qbase, i);
            let v = k.load_f(q, qi);
            let vv = k.fmul(v, v);
            let a0 = k.load_var_f(sq2);
            let a1 = k.fadd(a0, vv);
            k.store_var(sq2, a1);
        });
        let sq2v = k.load_var_f(sq2);
        k.wg_barrier();
        k.shared_store(red, redp, lane, sq2v);
        k.wg_barrier();
        k.tree_reduce(red, redp, WG, lane, false);
        let qn2 = k.shared_load(red, redp, c0);
        let qnorm = k.ext1(GLSL_SQRT, qn2); // ‖q‖ (L2) — the ball bound's radius coefficient
        k.wg_barrier();
        // this slice's block range [b0,b1) of the nba = ⌈len/blk⌉ active blocks
        let cblk = k.cu(blk);
        let blkm1 = k.cu(blk - 1);
        let lp = k.iadd(len, blkm1);
        let nba = k.udiv(lp, cblk);
        let nsm1 = k.cu(nsplit - 1);
        let bnum = k.iadd(nba, nsm1);
        let bslice = k.udiv(bnum, cns);
        let b0 = k.imul(sp, bslice);
        let b0e = k.iadd(b0, bslice);
        let bover = k.ult(nba, b0e);
        let b1 = k.e(OP_SELECT, k.uint, &[bover, nba, b0e]);
        let lub = k.fvar_f();
        let negu = k.cf(-1.0e30);
        k.store_var(lub, negu);
        let bstart = k.iadd(b0, lane);
        let sint = k.sint_ty();
        k.loop_step(bstart, b1, cwg, |k, b| {
            // BALL bound (`dot_ball_bound` + mirror): scale·⟪q,k⟫ ∈ [t1 − w, t1 + w] where
            // t1 = scale·sq·sc·⟨q_packed, c_packed⟩ (one dp4a, not the box's 4 SDOTs) and
            // w = scale·‖q‖·ρ. ub = t1 + w is the keep test; max_lb (t1 − w folded) is the exact
            // anchor ≤ m_true. Tighter than the axis box by ~√hd — the L2 radius, not the L1 corner.
            let iacc = k.fvar_s();
            let sz = k.sconst0();
            k.store_var(iacc, sz);
            let crow = k.imul(kvh, chd4); // centroid plane row base (kvh·(hd/4)+w)·nblocks
            let c0w = k.cu(0);
            k.loop_u(c0w, chd4, |k, w| {
                let qw = k.shared_load_u(qq, qqp, w);
                let cr0 = k.iadd(crow, w);
                let cr1 = k.imul(cr0, cnb);
                let cidx = k.iadd(cr1, b);
                let cw = k.load_u(bxq, cidx);
                let d0 = k.e(OP_SDOT, sint, &[qw, cw, PACKED_VEC_4X8]);
                let a0 = k.load_var_s(iacc);
                let a1 = k.e(OP_IADD, sint, &[a0, d0]);
                k.store_var(iacc, a1);
            });
            let f = k.float;
            let sbrow = k.imul(kvh, cnb);
            let sbi = k.iadd(sbrow, b);
            let scv = k.load_f(sbb, sbi); // centroid scale sc
            let csc = k.cf(scale);
            let t0 = k.fmul(csc, sq);
            let tsc = k.fmul(t0, scv); // scale·sq·sc
            let isum = k.load_var_s(iacc);
            let fdot = k.e(OP_CONVERT_S_TO_F, f, &[isum]);
            let t1 = k.fmul(tsc, fdot); // scale·⟪q,c⟫ — the block's centroid score
            // The ball's UPPER and LOWER bounds (`dot_ball_bound` / `dot_ball_lower_bound`):
            // scale·⟪q,k⟫ ∈ [t1 − w, t1 + w], w = scale·‖q‖·ρ. theta_select does NOT rank/cut by
            // the bound distribution (that is `heavy_cut_is_score_threshold` fed BOUNDS, whose
            // argmax ≠ the score argmax — `ub_rank_is_not_score_rank`, the measured needle miss).
            // Instead it runs `score_anchored_gather_keeps_argmax`: keep block b iff ub_b > θ with
            // θ = mlb − L SCORE-anchored (mlb = the max LOWER bound ≤ the true max score). So the
            // scan emits ub_b (the keep test) and anchors on the max lb_b (the score floor mlb).
            let rhov = k.load_f(rho, sbi); // ρ shares the (kvh·nblocks+b) layout with sc
            let w = k.fmul(csc, qnorm); // scale·‖q‖
            let w2 = k.fmul(w, rhov); // scale·‖q‖·ρ = the covering-radius slack
            let ub = k.fadd(t1, w2); // ⟪q,k⟫ ≤ ub (sound upper bound — the keep test)
            let ubrow = k.imul(h, cnb);
            let ubi = k.iadd(ubrow, b);
            k.store_f(ubo, ubi, ub);
            // Anchor mlb on the CENTROID score t1 = ⟪q,c⟫ = MEAN member score (inner product is
            // linear ⇒ ⟪q, mean(k)⟫ = mean⟪q,k⟫). mean ≤ max, so max_b t1_b ≤ the global max true
            // score — a VALID lower bound (`score_anchored_gather_keeps_argmax` holds for any such
            // mlb) yet far TIGHTER than the ball lower bound ⟪q,c⟫−‖q‖ρ (which floored θ so low the
            // cut kept every block). Tighter mlb ⇒ higher θ ⇒ real sparsity, needle still kept.
            let m0 = k.load_var_f(lub);
            let m1 = k.ext2(GLSL_FMAX, m0, t1);
            k.store_var(lub, m1);
        });
        let lubv = k.load_var_f(lub);
        k.shared_store(red, redp, lane, lubv);
        k.wg_barrier();
        k.tree_reduce(red, redp, WG, lane, true);
        let mlb = k.shared_load(red, redp, c0);
        let isz = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
        k.iff(isz, |k| {
            k.store_f(pmax, hs, mlb); // pmax now carries the per-slice max lower bound
        });
    });
    k.finish(WG)
}

/// **DEBUG: exact per-block MAX score** — the bound-vs-truth instrument. One WG per head; lane owns
/// blocks `b = lane, lane+64, …`; `escore[h·nblocks+b]` = max over the block's valid keys of the
/// EXACT score `scale·sq·sk[s]·⟨q,K[s]⟩` (the same `dp4a_score` the flash folds). Placed next to the
/// selector's `ub` it shows whether the bound RANKS by score (`ub_rank_is_not_score_rank` on metal).
/// Bindings: 0=q 1=kcq(int8) 2=params 3=sk 4=escore(f32 nh·nblocks). Dispatch (nh,1,1) at WG.
pub fn escore_module(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, blk: u32, kg: u32) -> Vec<u32> {
    const WG: u32 = 64;
    let group = nh / nkv.max(1);
    let nblocks = tmax.div_ceil(blk);
    let hd4 = hd / 4;
    let mut k = Kb::new();
    k.dp4a = true;
    let q = k.ssbo_f(0);
    let kcq = k.ssbo_u(1);
    let params = k.ssbo_u(2);
    let sk = k.ssbo_f(3);
    let esc = k.ssbo_f(4);
    let (qq, qqp) = k.shared_u32(hd4);
    let (red, redp) = k.shared_f32(WG);
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let h = k.udiv(gid, cwg);
    let lane = k.umod(gid, cwg);
    let cnh = k.cu(nh);
    let guard = k.ult(h, cnh);
    k.iff(guard, |k| {
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        let pos = k.load_u(params, c0);
        let len = k.iadd(pos, c1);
        let cg = k.cu(group);
        let kvh = k.udiv(h, cg);
        let chd = k.cu(hd);
        let chd4 = k.cu(hd4);
        let ct = k.cu(tmax);
        let cnb = k.cu(nblocks);
        let cblk = k.cu(blk);
        let qbase = k.imul(h, chd);
        k.absmax_reduce_global(q, qbase, red, redp, hd, WG, lane);
        let qamax = k.shared_load(red, redp, c0);
        let inv127 = k.cf(1.0 / 127.0);
        let sq = k.fmul(qamax, inv127);
        k.loop_step(lane, chd4, cwg, |k, w| {
            let c4 = k.cu(4);
            let w4 = k.imul(w, c4);
            let base4 = k.iadd(qbase, w4);
            let word = k.pack_int8_global(q, base4, sq);
            k.shared_store_u(qq, qqp, w, word);
        });
        k.wg_barrier();
        let kbase_w = k.imul(kvh, chd4);
        let skrow = k.imul(kvh, ct);
        let blkm1 = k.cu(blk - 1);
        let lp = k.iadd(len, blkm1);
        let nba = k.udiv(lp, cblk);
        k.loop_step(lane, nba, cwg, |k, b| {
            let bmax = k.fvar_f();
            let neg = k.cf(-1.0e30);
            k.store_var(bmax, neg);
            let s0 = k.imul(b, cblk);
            let s0e = k.iadd(s0, cblk);
            let over = k.ult(len, s0e);
            let s1 = k.e(OP_SELECT, k.uint, &[over, len, s0e]);
            k.loop_u(s0, s1, |k, s| {
                // grouped K scales (kg>1, the trit chart): score = scale·sq·Σ_g sk_g·dot_g.
                // kg==1 keeps the single-scale path byte-for-byte.
                let wsum = if kg > 1 {
                    let wpg = hd4 / kg;
                    let acc = k.fvar_f();
                    let zf = k.cf(0.0);
                    k.store_var(acc, zf);
                    for g in 0..kg {
                        let dg = k.dp4a_score_off(kcq, qq, qqp, kbase_w, s, ct, g * wpg, wpg);
                        let ckg = k.cu(kg);
                        let r0 = k.imul(kvh, ckg);
                        let cg = k.cu(g);
                        let r1 = k.iadd(r0, cg);
                        let r2 = k.imul(r1, ct);
                        let ski = k.iadd(r2, s);
                        let sg = k.load_f(sk, ski);
                        let term = k.fmul(sg, dg);
                        let a0 = k.load_var_f(acc);
                        let a1 = k.fadd(a0, term);
                        k.store_var(acc, a1);
                    }
                    k.load_var_f(acc)
                } else {
                    let fsum = k.dp4a_score(kcq, qq, qqp, kbase_w, s, ct, hd4);
                    let skidx = k.iadd(skrow, s);
                    let skv = k.load_f(sk, skidx);
                    k.fmul(skv, fsum)
                };
                let csc = k.cf(scale);
                let t0 = k.fmul(csc, sq);
                let sc = k.fmul(t0, wsum);
                let m0 = k.load_var_f(bmax);
                let m1 = k.ext2(GLSL_FMAX, m0, sc);
                k.store_var(bmax, m1);
            });
            let bm = k.load_var_f(bmax);
            let erow = k.imul(h, cnb);
            let ei = k.iadd(erow, b);
            k.store_f(esc, ei, bm);
        });
    });
    k.finish(WG)
}

/// **The SELECTOR, select stage — the three faces {sink, local, content} and the DERIVED cut.**
/// One WG per q-head. The keep set is the forced trinity (`SparseAttentionBudget.
/// sparse_attention_route_derived`, `Polymorphic.three_constructor_exhaustiveness`):
///   • **sink (NB)** — the first `n_sink` blocks (the softmax-mass drain, position 0), kept always;
///   • **local (B, the monad)** — the last `n_local` blocks (the residual/self/recent home,
///     `home(c)=c`, on neither side of the bound), kept always — never the bound's to judge;
///   • **content (B/U)** — the tail between them, judged by the DERIVED heavy cut.
/// The content budget is NOT a dialed band. It is the participation-ratio heavy cut
/// (`heavy_count_le_PR`, `budget_ceil_ppl_valid`): keep block `i` iff its softmax prob `p_i ≥
/// ∑ p_j²`, the heavy set whose count is `≤ PR = 1/∑p²` — read off the geometry, self-adjusting to
/// concentration (peaked head → few kept, diffuse → many; uniform → keep all, no false sparsity).
/// Realized as a closed-form SCORE threshold (`heavy_cut_is_score_threshold`): with `e_i =
/// exp(ub_i − m)`, `Se = Σe`, `Se2 = Σe²` over content, `p_i ≥ ∑p² ⟺ ub_i ≥ m + ln(Se2/Se)` — one
/// pass, no band, no top-k search, exactly the proven cut. `m` is any shift (θ is shift-invariant);
/// we reuse the scan's whole-cone max. `cut=false` keeps every content block ⇒ the list-fold is
/// byte-identical to dense (the equivalence gate). MEASURED (superseded band, 2026-07-08): pure
/// ub-ranking evicted the current-token block (`ub_rank_is_not_score_rank`) because the bound is a
/// content instrument reaching into the monad face; the local exemption is that face made explicit.
/// Bindings: 0=pmax 1=ub 2=params 3=kept(u32 nh·nblocks) 4=nkept(u32 nh). Dispatch (nh,1).
pub fn theta_select_module(nh: u32, tmax: u32, blk: u32, nsplit: u32, n_sink: u32, n_local: u32, lslack: f32, cut: bool) -> Vec<u32> {
    const WG: u32 = 64;
    let nblocks = tmax.div_ceil(blk);
    let chunk = nblocks.div_ceil(WG);
    let _ = nh; // dispatch is exactly (nh,1,1); h = wg index, no guard (barriers stay uniform)
    let mut k = Kb::new();
    let pmax = k.ssbo_f(0);
    let ubo = k.ssbo_f(1);
    let params = k.ssbo_u(2);
    let kept = k.ssbo_u(3);
    let nkept = k.ssbo_u(4);
    let (cnt, cntp) = k.shared_u32(WG);
    let (red, redp) = k.shared_f32(WG); // Se / Se2 reduction for the participation cut
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let h = k.udiv(gid, cwg);
    let lane = k.umod(gid, cwg);
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let _ = pmax; // the anchor is now the EXACT max read off ub (escore), not theta_scan's pmax
    let _ = nsplit;
    // nba = ⌈len/blk⌉; my contiguous chunk [lo,hi)
    let pos = k.load_u(params, c0);
    let len = k.iadd(pos, c1);
    let cblk = k.cu(blk);
    let blkm1 = k.cu(blk - 1);
    let lp = k.iadd(len, blkm1);
    let nba = k.udiv(lp, cblk);
    let cchunk = k.cu(chunk);
    let lo = k.imul(lane, cchunk);
    let hie = k.iadd(lo, cchunk);
    let hover = k.ult(nba, hie);
    let hi = k.e(OP_SELECT, k.uint, &[hover, nba, hie]);
    let cnb = k.cu(nblocks);
    let ubrow = k.imul(h, cnb);
    let csink = k.cu(n_sink);
    let clocal = k.cu(n_local);
    // **m = the EXACT global max score**, read off `ub` (which `escore` fills with the per-block
    // MAX key score, `quantized_glance_complete`): each lane maxes its chunk of `ub`, a tree-reduce
    // closes the whole-cone max. Unlike the centroid/ball BOUND (a q-independent block summary that
    // dilutes a lone needle and inflates uniformly — `ub_rank_is_not_score_rank`, the measured miss
    // AND the keep-all), the per-block max IS the block's true relevance, so its argmax is the score
    // argmax and the anchor is TIGHT.
    let mv = k.fvar_f();
    let neg = k.cf(-1.0e30);
    k.store_var(mv, neg);
    k.loop_u(lo, hi, |k, b| {
        let ubi = k.iadd(ubrow, b);
        let ub = k.load_f(ubo, ubi);
        let m0 = k.load_var_f(mv);
        let m1 = k.ext2(GLSL_FMAX, m0, ub);
        k.store_var(mv, m1);
    });
    let mmine = k.load_var_f(mv);
    k.shared_store(red, redp, lane, mmine);
    k.wg_barrier();
    k.tree_reduce(red, redp, WG, lane, true); // max reduction over lanes → whole-cone max
    let m = k.shared_load(red, redp, c0);
    k.wg_barrier();
    // **The cut is the participation ratio — over the EXACT scores (escore), where it is proven.**
    // `SparseAttentionBudget.heavy_cut_is_score_threshold` / `argmax_is_heavy` keep the heavy set
    // `p_b ≥ Σp²` = `ub_b ≥ m + ln(Se2/Se)` — but that guarantee is about the argmax of the FED
    // distribution. The bug was feeding it per-block BOUNDS, whose argmax ≠ the score argmax
    // (`ub_rank_is_not_score_rank`) — a lone needle's block bound is dominated by its neighbours, so
    // it was cut, and a looser bound cut it earlier (the box/ball inversion; the fixed-margin form
    // was non-adaptive and failed across depth). Fed `escore` (the block's TRUE max key score) the
    // argmax IS the needle block, so it is heavy ⇒ kept, ADAPTIVELY (peaked → few, diffuse → many,
    // `heavy_count_le_PR`). `m` is the exact whole-cone max (the exp shift; θ is shift-invariant).
    // `lslack` (DEC_LSLACK) is the additive keep-more margin. Sink/local ride unconditionally.
    let se = k.fvar_f();
    let se2 = k.fvar_f();
    let zf0 = k.cf(0.0);
    k.store_var(se, zf0);
    k.store_var(se2, zf0);
    k.loop_u(lo, hi, |k, b| {
        let sink = k.ult(b, csink);
        let bl = k.iadd(b, clocal);
        let local = k.e(OP_UGE, k.bool_t, &[bl, nba]);
        let s_or_l = k.e(OP_LOGICAL_OR, k.bool_t, &[sink, local]);
        let ubi = k.iadd(ubrow, b);
        let ub = k.load_f(ubo, ubi);
        let d = k.fsub(ub, m);
        let e = k.ext1(GLSL_EXP, d);
        let ce = k.e(OP_SELECT, k.float, &[s_or_l, zf0, e]); // content-only (sink/local → 0)
        let s0 = k.load_var_f(se);
        let s1 = k.fadd(s0, ce);
        k.store_var(se, s1);
        let ee = k.fmul(ce, ce);
        let q0 = k.load_var_f(se2);
        let q1 = k.fadd(q0, ee);
        k.store_var(se2, q1);
    });
    let sev = k.load_var_f(se);
    k.wg_barrier();
    k.shared_store(red, redp, lane, sev);
    k.wg_barrier();
    k.tree_reduce(red, redp, WG, lane, false);
    let se_tot = k.shared_load(red, redp, c0);
    k.wg_barrier();
    let se2v = k.load_var_f(se2);
    k.shared_store(red, redp, lane, se2v);
    k.wg_barrier();
    k.tree_reduce(red, redp, WG, lane, false);
    let se2_tot = k.shared_load(red, redp, c0);
    let tiny = k.cf(1.0e-30);
    let sed = k.ext2(GLSL_FMAX, se_tot, tiny);
    let ratio = k.fdiv(se2_tot, sed);
    let lnr = k.ext1(GLSL_LOG, ratio);
    let th0 = k.fadd(m, lnr); // m + ln(Se2/Se) — the participation heavy cut over escore
    let clsl = k.cf(lslack); // additive keep-more margin, 0 = pure derived cut
    let th = k.fsub(th0, clsl);
    let _ = len;
    // keep = sink ∨ local ∨ (content ∧ ub ≥ θ). By absorption (content = ¬(sink∨local)) this is
    // exactly (sink∨local) ∨ (ub ≥ θ). cut=false ⇒ keep every block ⇒ dense-equivalent.
    let keepp = move |k: &mut Kb, b: u32| -> u32 {
        let sink = k.ult(b, csink);
        let bl = k.iadd(b, clocal);
        let local = k.e(OP_UGE, k.bool_t, &[bl, nba]);
        let s_or_l = k.e(OP_LOGICAL_OR, k.bool_t, &[sink, local]);
        let heavy = if cut {
            let ubi = k.iadd(ubrow, b);
            let ub = k.load_f(ubo, ubi);
            k.e(OP_FORD_GREATER_THAN, k.bool_t, &[ub, th])
        } else {
            k.ult(c0, c1) // true: keep all content ⇒ dense
        };
        k.e(OP_LOGICAL_OR, k.bool_t, &[s_or_l, heavy])
    };
    // count my chunk's kept blocks
    let cntv = k.fvar_u();
    let z = k.cu(0);
    k.store_var(cntv, z);
    k.loop_u(lo, hi, |k, b| {
        let kp = keepp(k, b);
        k.iff(kp, |k| {
            let c0v = k.load_var_u(cntv);
            let one = k.cu(1);
            let c1v = k.iadd(c0v, one);
            k.store_var(cntv, c1v);
        });
    });
    let myc = k.load_var_u(cntv);
    k.shared_store_u(cnt, cntp, lane, myc);
    k.wg_barrier();
    // inclusive Hillis-Steele scan over cnt[0..WG] (barrier splits read from write — no hazard)
    let mut stride = 1;
    while stride < WG {
        let cs = k.cu(stride);
        let ge = k.e(OP_UGE, k.bool_t, &[lane, cs]);
        let lm = k.e(OP_ISUB, k.uint, &[lane, cs]);
        let idx = k.e(OP_SELECT, k.uint, &[ge, lm, lane]);
        let tv = k.shared_load_u(cnt, cntp, idx);
        let z2 = k.cu(0);
        let t = k.e(OP_SELECT, k.uint, &[ge, tv, z2]);
        k.wg_barrier();
        let cur = k.shared_load_u(cnt, cntp, lane);
        let nv = k.iadd(cur, t);
        k.shared_store_u(cnt, cntp, lane, nv);
        k.wg_barrier();
        stride *= 2;
    }
    // exclusive offset = inclusive − mine; write my chunk's kept blocks in order
    let inc = k.shared_load_u(cnt, cntp, lane);
    let off0 = k.e(OP_ISUB, k.uint, &[inc, myc]);
    let wv = k.fvar_u();
    k.store_var(wv, off0);
    k.loop_u(lo, hi, |k, b| {
        let kp = keepp(k, b);
        k.iff(kp, |k| {
            let w0 = k.load_var_u(wv);
            let ki = k.iadd(ubrow, w0); // kept row base = ub row base = h·nblocks
            k.store_u(kept, ki, b);
            let one = k.cu(1);
            let w1 = k.iadd(w0, one);
            k.store_var(wv, w1);
        });
    });
    let cwm1 = k.cu(WG - 1);
    let isl = k.e(OP_IEQ, k.bool_t, &[lane, cwm1]);
    k.iff(isl, |k| {
        let tot = k.shared_load_u(cnt, cntp, cwm1);
        k.store_u(nkept, h, tot);
    });
    k.finish(WG)
}

/// **Flash-attention partial (split-K) — the FOLD over the kept-block list, the degree-2 half.**
/// One WG per (head, slice) folds its slice of the kept list into an un-normalized partial
/// (o, m, l); `flash_combine` merges the `nsplit` slices in the log-sum-exp chart (`osFuse_is_
/// add`), exact by ℝ associativity (`osFuse_grouping_free` — any slicing of the list denotes the
/// same drag). ONE drive for dense and sparse: the fold walks list positions `j`, and
/// `blockAt(j)` is `kept[h·nblocks+j]` under the selector (`knot`) or the identity `j` (dense =
/// the degenerate selector that keeps every cone block). Slices split the LIST, not positions —
/// kept blocks distribute evenly across WGs however concentrated the relevance, and a dead block
/// is never touched (no per-block test in any pass; the old `ub>θ` re-check is gone with the θ/ub
/// bindings). Bindings: 0=q 1=K(int8) 2=V(f16) 3=partial_o 4=partial_m 5=partial_l 6=params 7=sk
/// [knot: 8=kept 9=nkept]. Dispatch `(nh·nsplit, 1, 1)` at LocalSize WG. `blk > 0` always.
#[allow(clippy::too_many_arguments)]
pub fn flash_partial_module(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, nsplit: u32, blk: u32, knot: bool, kg: u32) -> Vec<u32> {
    const WG: u32 = 64;
    let group = nh / nkv.max(1);
    let nblocks = tmax.div_ceil(blk);
    let slice_max = nblocks.div_ceil(nsplit) * blk; // worst-case keys a slice owns (kept ≤ all)
    let mut k = Kb::new();
    let q = k.ssbo_f(0);
    let kcq = k.ssbo_u(1); // int8 K cache (word-i-major, 4 codes/word) — the DP4A scoring lever
    let vc = k.ssbo_f16(2);
    let po = k.ssbo_f(3);
    let pm = k.ssbo_f(4);
    let pl = k.ssbo_f(5);
    let params = k.ssbo_u(6);
    let sk = k.ssbo_f(7); // per-token K absmax scale sk[kvh·tmax + pos]
    let kept = knot.then(|| k.ssbo_u(8)); // the selector's compacted block list kept[h·nblocks+j]
    let nkeptb = knot.then(|| k.ssbo_u(9)); // list length nkept[h]
    let (qq, qqp) = k.shared_u32(hd / 4); // the packed int8 query (DP4A vec1), built once per WG
    let kseg = knot.then(|| k.shared_u32(slice_max / blk + 2)); // the slice's kept range, preloaded
    let (psh, pshp) = k.shared_f32(slice_max);
    let (red, redp) = k.shared_f32(WG);
    let gid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let hs = k.udiv(gid, cwg); // h·nsplit + split
    let lane = k.umod(gid, cwg);
    let cns = k.cu(nsplit);
    let h = k.udiv(hs, cns);
    let split = k.umod(hs, cns);
    let ctot = k.cu(nh * nsplit);
    let guard = k.ult(hs, ctot);
    k.iff(guard, |k| {
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        let pos = k.load_u(params, c0);
        let len = k.iadd(pos, c1);
        let cg = k.cu(group);
        let kvh = k.udiv(h, cg);
        let chd = k.cu(hd);
        let ct = k.cu(tmax);
        let qbase = k.imul(h, chd);
        let vbase0 = k.imul(kvh, ct); // V row base: (kvh·Tmax + s)·hd + i (K base is word-i-major, below)
        // int8-quantize the query into shared packed codes qq + scale sq — the DP4A vec1, built
        // once per WG (the gemv's activation chart, reused). Score = scale·sq·sk[s]·⟨qq,Kq⟩.
        k.absmax_reduce_global(q, qbase, red, redp, hd, WG, lane);
        let qamax = k.shared_load(red, redp, c0);
        let inv127 = k.cf(1.0 / 127.0);
        let sq = k.fmul(qamax, inv127);
        let chd4 = k.cu(hd / 4);
        let kbase_w = k.imul(kvh, chd4); // K word-row base: (kvh·(hd/4)+w)·tmax + s
        k.loop_step(lane, chd4, cwg, |k, w| {
            let c4 = k.cu(4);
            let w4 = k.imul(w, c4);
            let base4 = k.iadd(qbase, w4);
            let word = k.pack_int8_global(q, base4, sq);
            k.shared_store_u(qq, qqp, w, word);
        });
        k.wg_barrier();
        // the kept VIRTUAL KEY STREAM: nk blocks × blk keys, sliced at KEY granularity. (Block-
        // granular slicing idled WGs whenever nk < nsplit — measured 3.5× vs the position-sliced
        // legacy at 2k.) Virtual key v ∈ [0, nk·blk): list index j = v/blk, block b = kept[j] (or
        // j dense), real key s = b·blk + v%blk, valid iff s < len (only the final cone block is
        // partial). psh slot = v − v0 — contiguous; invalid tail slots are never written nor read.
        let cblk = k.cu(blk);
        let cnb = k.cu(nblocks);
        let blkm1 = k.cu(blk - 1);
        let lp = k.iadd(len, blkm1);
        let nba = k.udiv(lp, cblk);
        // dense: the virtual stream IS the position stream — vtot = len, s = v, no validity test
        // (nba·blk would re-add a per-key guard the legacy drive never paid). knot: nk·blk.
        // NOTE (measured 2026-07-08): vtot_knot=nk·blk vs vtot_dense=len gives DIFFERENT slice
        // boundaries whenever ⌈nk·blk/nsplit⌉ ≠ ⌈len/nsplit⌉ → different f32 fold grouping →
        // ulp-level output drift, which the int8 requant chart amplifies chaotically across
        // layers (KNOTCMP keep-all rel dev ~1e0, argmax 15/16 — DEC_FLASHSPLIT=1 → 0.000e0
        // bit-identical). Benign (same class as the q4 carrier deviation), deterministic;
        // token-exactness is the MARGIN statement (SparseSelection.sparse_emits_same_token),
        // not bit-exactness. The pf=4096 0.000e0 of 2026-07-08 was a vlen coincidence (33=33).
        let vtot = if knot {
            let nk = k.load_u(nkeptb.unwrap(), h);
            k.imul(nk, cblk)
        } else {
            let _ = nba;
            len
        };
        let nsm1 = k.cu(nsplit - 1);
        let vnum = k.iadd(vtot, nsm1);
        let vlen = k.udiv(vnum, cns);
        let v0 = k.imul(split, vlen);
        let v0e = k.iadd(v0, vlen);
        let vover = k.ult(vtot, v0e);
        let v1 = k.e(OP_SELECT, k.uint, &[vover, vtot, v0e]);
        let krow = k.imul(h, cnb);
        // EMPTY slices (v0 ≥ vtot: nsplit finer than the fold — a sparse cut folds only nkept blocks,
        // so high nsplit leaves trailing slices with no keys) trap the driver if they run the drive.
        // MEASURED (2026-07-08, qwen q4 sparse cut nk=3): a SINGLE empty slice → DEVICE_LOST (fs=96
        // no-empty clean, fs=97 one-empty crashes) — the degenerate v0≥vtot execution traps below the
        // SPIR-V (passes are provably empty-loop no-ops on paper). osFuse_grouping_free makes an empty
        // slice a clean no-op: write the neutral partial (m=−1e30 ⇒ combine weights it 0, l=0, o=0)
        // and SKIP preload+passes. v0 is WG-uniform ⇒ the guarded wg_barriers stay uniform (a whole
        // WG enters `haswork` or a whole WG takes the neutral branch).
        let haswork = k.ult(v0, vtot);
        let mt = k.e(OP_UGE, k.bool_t, &[v0, vtot]);
        k.iff(mt, |k| {
            k.loop_step(lane, chd, cwg, |k, i| {
                let ob = k.imul(hs, chd);
                let oidx = k.iadd(ob, i);
                let z = k.cf(0.0);
                k.store_f(po, oidx, z);
            });
            let is0e = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
            k.iff(is0e, |k| {
                let ng = k.cf(-1.0e30);
                let z = k.cf(0.0);
                k.store_f(pm, hs, ng);
                k.store_f(pl, hs, z);
            });
        });
        k.iff(haswork, |k| {
        // knot: preload the slice's kept range [v0/blk, ⌈v1/blk⌉] into shared — a per-key GLOBAL
        // kept load put a memory dependency in front of every score's address chain (measured 2×
        // the dense per-key cost); from shared it is off the critical path.
        let klo = k.udiv(v0, cblk);
        if knot {
            let v1p = k.iadd(v1, blkm1);
            let khi = k.udiv(v1p, cblk);
            let nkw = k.e(OP_ISUB, k.uint, &[khi, klo]);
            k.loop_step(lane, nkw, cwg, |k, w| {
                let jw = k.iadd(klo, w);
                let ki = k.iadd(krow, jw);
                let b = k.load_u(kept.unwrap(), ki);
                let (ksv, ksp) = kseg.unwrap();
                k.shared_store_u(ksv, ksp, w, b);
            });
            k.wg_barrier();
        }
        // virtual key v → (clamped key s, psh slot, valid). Dense: s = v (identity — the legacy
        // drive, always valid). Knot: via the preloaded shared kept segment; an overhanging key
        // (final partial block / synthetic fill) is CLAMPED to `pos` (a safe address) and its
        // score poisoned to −1e30 in pass 1 — exp gives exact 0, so passes stay BRANCHLESS
        // (a guard `iff` around the score loop measured ~4× per-key: it wrecks the schedule).
        let key_of = move |k: &mut Kb, v: u32| -> (u32, u32, Option<u32>) {
            let soff = k.e(OP_ISUB, k.uint, &[v, v0]);
            if knot {
                let j = k.udiv(v, cblk);
                let jrel = k.e(OP_ISUB, k.uint, &[j, klo]);
                let (ks, ksp) = kseg.unwrap();
                let b = k.shared_load_u(ks, ksp, jrel);
                let off = k.umod(v, cblk);
                let bb = k.imul(b, cblk);
                let s = k.iadd(bb, off);
                let valid = k.ult(s, len);
                let sc = k.e(OP_SELECT, k.uint, &[valid, s, pos]);
                (sc, soff, Some(valid))
            } else {
                (v, soff, None)
            }
        };
        // pass 1: score → psh[v−v0], local max (valid keys only)
        let lmax = k.fvar_f();
        let neg = k.cf(-1.0e30);
        k.store_var(lmax, neg);
        let v0l = k.iadd(v0, lane);
        k.loop_step(v0l, v1, cwg, |k, v| {
            let (s, soff, valid) = key_of(k, v);
            // the score dot in the DP4A chart: ⟨qq, Kq[·,s]⟩ integer, ×scale·sq·sk[s] (4×
            // throughput + K one byte not two). `fold_in_the_seed_chart` on the SCORE.
            let wsum = if kg > 1 {
                let wpg = (hd / 4) / kg;
                let acc = k.fvar_f();
                let zf = k.cf(0.0);
                k.store_var(acc, zf);
                for g in 0..kg {
                    let dg = k.dp4a_score_off(kcq, qq, qqp, kbase_w, s, ct, g * wpg, wpg);
                    let ckg = k.cu(kg);
                    let r0 = k.imul(kvh, ckg);
                    let cg = k.cu(g);
                    let r1 = k.iadd(r0, cg);
                    let r2 = k.imul(r1, ct);
                    let ski = k.iadd(r2, s);
                    let sg = k.load_f(sk, ski);
                    let term = k.fmul(sg, dg);
                    let a0 = k.load_var_f(acc);
                    let a1 = k.fadd(a0, term);
                    k.store_var(acc, a1);
                }
                k.load_var_f(acc)
            } else {
                let fsum = k.dp4a_score(kcq, qq, qqp, kbase_w, s, ct, hd / 4);
                let skrow = k.imul(kvh, ct);
                let skidx = k.iadd(skrow, s);
                let skv = k.load_f(sk, skidx);
                k.fmul(skv, fsum)
            };
            let csc = k.cf(scale);
            let t0 = k.fmul(csc, sq);
            let sc0 = k.fmul(t0, wsum);
            let sc = if let Some(vd) = valid {
                let neg9 = k.cf(-1.0e30);
                k.e(OP_SELECT, k.float, &[vd, sc0, neg9])
            } else {
                sc0
            };
            k.shared_store(psh, pshp, soff, sc);
            let m0 = k.load_var_f(lmax);
            let m1 = k.ext2(GLSL_FMAX, m0, sc);
            k.store_var(lmax, m1);
        });
        let lm = k.load_var_f(lmax);
        k.shared_store(red, redp, lane, lm);
        k.wg_barrier();
        k.tree_reduce(red, redp, WG, lane, true);
        let m = k.shared_load(red, redp, c0);
        // pass 2: exp(score − m) into psh, local sum — the same virtual drive
        let lsum = k.fvar_f();
        let z2 = k.cf(0.0);
        k.store_var(lsum, z2);
        k.loop_step(v0l, v1, cwg, |k, v| {
            let (_s, soff, valid) = key_of(k, v);
            let sv = k.shared_load(psh, pshp, soff);
            let dd = k.fsub(sv, m);
            let e0 = k.ext1(GLSL_EXP, dd);
            // FORCE poison → 0, not via underflow: an ALL-poison slice has m = −1e30 = the poison
            // value, so exp(psh − m) = exp(0) = 1 (the underflow assumption fails). The SELECT is
            // branchless and unconditional-correct.
            let e = if let Some(vd) = valid {
                let zf = k.cf(0.0);
                k.e(OP_SELECT, k.float, &[vd, e0, zf])
            } else {
                e0
            };
            k.shared_store(psh, pshp, soff, e);
            let s0v = k.load_var_f(lsum);
            let s1v = k.fadd(s0v, e);
            k.store_var(lsum, s1v);
        });
        let ls = k.load_var_f(lsum);
        k.shared_store(red, redp, lane, ls);
        k.wg_barrier();
        k.tree_reduce(red, redp, WG, lane, false);
        let d = k.shared_load(red, redp, c0);
        // pass 3: o_i = Σ_s psh·V[s,i] (UN-normalized). Dim per lane, serial over the slice's keys.
        k.loop_step(lane, chd, cwg, |k, i| {
            let acc = k.fvar_f();
            let z = k.cf(0.0);
            k.store_var(acc, z);
            k.loop_u(v0, v1, |k, v| {
                let (s, soff, valid) = key_of(k, v);
                let p = k.shared_load(psh, pshp, soff); // 0 for poisoned slots (pass 2)
                let vi1 = k.iadd(vbase0, s);
                let vi2 = k.imul(vi1, chd);
                let vidx = k.iadd(vi2, i);
                let vv0 = k.load_f16(vc, vidx);
                // poison V is UNINITIALIZED (may be Inf/NaN); p=0 but 0·Inf=NaN, so zero the V too.
                let vv = if let Some(vd) = valid {
                    let zf = k.cf(0.0);
                    k.e(OP_SELECT, k.float, &[vd, vv0, zf])
                } else {
                    vv0
                };
                let pr = k.fmul(p, vv);
                let a0 = k.load_var_f(acc);
                let a1 = k.fadd(a0, pr);
                k.store_var(acc, a1);
            });
            let af = k.load_var_f(acc);
            let ob = k.imul(hs, chd);
            let oidx = k.iadd(ob, i);
            k.store_f(po, oidx, af);
        });
        // lane 0 writes this slice's m and l
        let is0 = k.e(OP_IEQ, k.bool_t, &[lane, c0]);
        k.iff(is0, |k| {
            k.store_f(pm, hs, m);
            k.store_f(pl, hs, d);
        });
        }); // end iff(haswork) — empty slices skipped the drive above
    });
    k.finish(WG)
}


/// **Flash-attention split-K — COMBINE the per-slice partials.** One WG per head merges the
/// `nsplit` partials in the log-sum-exp chart (`osFuse_is_add`): `gm = max_split m`, then
/// `out_i = Σ_split e^{m_split−gm}·o_i^{split} / Σ_split e^{m_split−gm}·l_split`. Bindings:
/// 0=partial_o 1=partial_m 2=partial_l 3=out. Dispatch `(nh, 1, 1)` at LocalSize `hd`.
pub fn flash_combine_module(nh: u32, hd: u32, nsplit: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let po = k.ssbo_f(0);
    let pm = k.ssbo_f(1);
    let pl = k.ssbo_f(2);
    let out = k.ssbo_f(3);
    let chd = k.cu(hd);
    let gid = k.gid_comp(0);
    let h = k.udiv(gid, chd);
    let i = k.umod(gid, chd);
    let cnh = k.cu(nh);
    let guard = k.ult(h, cnh);
    k.iff(guard, |k| {
        let cns = k.cu(nsplit);
        let hbase = k.imul(h, cns); // h·nsplit
        // global max over splits
        let gm = k.fvar_f();
        let neg = k.cf(-1.0e30);
        k.store_var(gm, neg);
        let c0 = k.cu(0);
        let c1 = k.cu(1);
        k.loop_u(c0, cns, |k, sp| {
            let hs = k.iadd(hbase, sp);
            let mv = k.load_f(pm, hs);
            let g0 = k.load_var_f(gm);
            let g1 = k.ext2(GLSL_FMAX, g0, mv);
            k.store_var(gm, g1);
        });
        let g = k.load_var_f(gm);
        // O = Σ w·o_i ; L = Σ w·l ; w = exp(m_split − gm)
        let onum = k.fvar_f();
        let lden = k.fvar_f();
        let z = k.cf(0.0);
        k.store_var(onum, z);
        k.store_var(lden, z);
        k.loop_u(c0, cns, |k, sp| {
            let hs = k.iadd(hbase, sp);
            let mv = k.load_f(pm, hs);
            let dd = k.fsub(mv, g);
            let w = k.ext1(GLSL_EXP, dd);
            let lv = k.load_f(pl, hs);
            let wl = k.fmul(w, lv);
            let ld0 = k.load_var_f(lden);
            let ld1 = k.fadd(ld0, wl);
            k.store_var(lden, ld1);
            let ob = k.imul(hs, chd);
            let oi = k.iadd(ob, i);
            let ov = k.load_f(po, oi);
            let wo = k.fmul(w, ov);
            let on0 = k.load_var_f(onum);
            let on1 = k.fadd(on0, wo);
            k.store_var(onum, on1);
        });
        let on = k.load_var_f(onum);
        let ld = k.load_var_f(lden);
        let res = k.fdiv(on, ld);
        let ob = k.imul(h, chd);
        let oidx = k.iadd(ob, i);
        k.store_f(out, oidx, res);
        let _ = c1;
    });
    k.finish(hd)
}

/// **Argmax stage 1 — strided partial argmax.** Invocation `p < P` scans `x[p], x[p+P], …`,
/// writing its best value to `partials[p]` and its index (as f32 — exact below 2²⁴) to
/// `partials[P+p]`. Bindings: 0 = x, 1 = partials. Dispatch ≥ P.
pub fn argmax_partial_module(n: u32, p_count: u32, local: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let partials = k.ssbo_f(1);
    let p = k.gid_comp(0);
    let cp = k.cu(p_count);
    let guard = k.ult(p, cp);
    k.iff(guard, |k| {
        let best = k.fvar_f();
        let bi = k.fvar_f();
        let neg = k.cf(-1.0e30);
        k.store_var(best, neg);
        let z = k.cf(0.0);
        k.store_var(bi, z);
        let iv = k.fvar_u();
        k.store_var(iv, p);
        let (hdr, chk, bod, cont, merge) = (k.id(), k.id(), k.id(), k.id(), k.id());
        k.ins(OP_BRANCH, &[hdr]);
        k.ins(OP_LABEL, &[hdr]);
        k.ins(OP_LOOP_MERGE, &[merge, cont, 0]);
        k.ins(OP_BRANCH, &[chk]);
        k.ins(OP_LABEL, &[chk]);
        let i = k.load_var_u(iv);
        let cn = k.cu(n);
        let cond = k.ult(i, cn);
        k.ins(OP_BRANCH_CONDITIONAL, &[cond, bod, merge]);
        k.ins(OP_LABEL, &[bod]);
        let v = k.load_f(x, i);
        let b0 = k.load_var_f(best);
        let bt = k.bool_t;
        let gt = k.e(OP_FORD_GREATER_THAN, bt, &[v, b0]);
        k.iff(gt, |k| {
            k.store_var(best, v);
            let inf = k.utof(i);
            k.store_var(bi, inf);
        });
        k.ins(OP_BRANCH, &[cont]);
        k.ins(OP_LABEL, &[cont]);
        let i2 = k.load_var_u(iv);
        let step = k.cu(p_count);
        let inx = k.iadd(i2, step);
        k.store_var(iv, inx);
        k.ins(OP_BRANCH, &[hdr]);
        k.ins(OP_LABEL, &[merge]);
        let bf = k.load_var_f(best);
        k.store_f(partials, p, bf);
        let bif = k.load_var_f(bi);
        let cpp = k.cu(p_count);
        let pi = k.iadd(p, cpp);
        k.store_f(partials, pi, bif);
    });
    k.finish(local)
}

/// **Argmax stage 2 — the finish.** ONE invocation reduces the P (value, index) pairs and
/// writes the winning index into `params[1]` — the sampled token, never leaving the device.
/// Bindings: 0 = partials, 1 = params (rw). Dispatch (1,1,1).
pub fn argmax_finish_module(p_count: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let partials = k.ssbo_f(0);
    let params = k.ssbo_u(1);
    let i = k.gid_comp(0);
    let c0 = k.cu(0);
    let b = k.bool_t;
    let is0 = k.e(OP_IEQ, b, &[i, c0]);
    k.iff(is0, |k| {
        let best = k.fvar_f();
        let bi = k.fvar_f();
        let neg = k.cf(-1.0e30);
        k.store_var(best, neg);
        let z = k.cf(0.0);
        k.store_var(bi, z);
        let c0u = k.cu(0);
        let cp = k.cu(p_count);
        k.loop_u(c0u, cp, |k, j| {
            let v = k.load_f(partials, j);
            let b0 = k.load_var_f(best);
            let bt = k.bool_t;
            let gt = k.e(OP_FORD_GREATER_THAN, bt, &[v, b0]);
            k.iff(gt, |k| {
                k.store_var(best, v);
                let cpp = k.cu(p_count);
                let ji = k.iadd(j, cpp);
                let idxf = k.load_f(partials, ji);
                k.store_var(bi, idxf);
            });
        });
        let bif = k.load_var_f(bi);
        let u = k.uint;
        let tok = k.e(OP_CONVERT_F_TO_U, u, &[bif]);
        let psu = k.ptr_sb_u;
        let c0b = k.cu(0);
        let c1 = k.cu(1);
        let ptr = k.e(OP_ACCESS_CHAIN, psu, &[params, c0b, c1]);
        k.ins(OP_STORE, &[ptr, tok]);
    });
    k.finish(1)
}
const OP_CONVERT_F_TO_U: u32 = 109;

/// **The GPU-resident decode step: commit + advance.** The one on-device state transition that
/// closes the spinor loop without a CPU round-trip. Copies the just-sampled token `params[1]` (the
/// argmax_finish output) into `tokens_out[slot]` for host readback, and increments `params[0]` (the
/// position) so the NEXT unrolled token-copy's embed/rope/attention see pos+1 — everything flows on
/// the device. `slot` is baked per recorded copy (each copy gets its own pipeline). One invocation,
/// dispatch (1,1,1). Bindings: 0 = params (rw u32: [0]=pos, [1]=token), 1 = tokens_out (u32[]).
pub fn commit_advance_module(slot: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let params = k.ssbo_u(0);
    let tokens = k.ssbo_u(1);
    let i = k.gid_comp(0);
    let c0 = k.cu(0);
    let b = k.bool_t;
    let is0 = k.e(OP_IEQ, b, &[i, c0]);
    k.iff(is0, |k| {
        // tokens_out[slot] = params[1] (the sampled token)
        let one = k.cu(1);
        let tok = k.load_u(params, one);
        let cslot = k.cu(slot);
        k.store_u(tokens, cslot, tok);
        // params[0] = pos + 1
        let zero = k.cu(0);
        let pos = k.load_u(params, zero);
        let cone = k.cu(1);
        let pos1 = k.iadd(pos, cone);
        k.store_u(params, zero, pos1);
    });
    k.finish(1)
}

const OP_LOGICAL_OR: u32 = 166;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;

impl Kb {
    /// The `LocalInvocationIndex` builtin (the flattened lane id within a workgroup), lazily made.
    fn local_index(&mut self) -> u32 {
        if self.lii == 0 {
            let ptr_in_u = self.id();
            let u = self.uint;
            self.ty(OP_TYPE_POINTER, &[ptr_in_u, SC_INPUT, u]);
            self.lii = self.id();
            let v = self.lii;
            self.ty(OP_VARIABLE, &[ptr_in_u, v, SC_INPUT]);
            self.deco(&[OP_DECORATE, v, DEC_BUILT_IN, BUILTIN_LOCAL_INVOCATION_INDEX]);
        }
        let (u, v) = (self.uint, self.lii);
        self.e(OP_LOAD, u, &[v])
    }
}

// bytes wrappers
/// `embed_f16_module` as bytes.
pub fn embed_f16_bytes(hidden: u32, vocab: u32, local: u32) -> Vec<u8> {
    bytes(embed_f16_module(hidden, vocab, local))
}
/// `embed_chart_module` as bytes.
pub fn embed_chart_bytes(hidden: u32, vocab: u32, local: u32, carrier: crate::simt::Carrier) -> Vec<u8> {
    bytes(embed_chart_module(hidden, vocab, local, carrier))
}
/// `rmsnorm_fused_q_module` as bytes.
pub fn rmsnorm_fused_q_bytes(n: u32, eps: f32, dpw: u32) -> Vec<u8> {
    bytes(rmsnorm_module(n, eps, dpw, None, true))
}
/// `rmsnorm_module` (residual-add + quantize-out) as bytes.
pub fn rmsnorm_add_q_seg_bytes(n: u32, eps: f32, dpw: u32, res_segs: u32) -> Vec<u8> {
    bytes(rmsnorm_module(n, eps, dpw, Some(res_segs), true))
}
/// `rmsnorm_module` (residual-add, f32 out — the F16 carrier's final-norm twin of
/// `rmsnorm_add_q_seg_bytes`). Bindings: 0 = x, 1 = g, 2 = res, 3 = out.
pub fn rmsnorm_add_seg_bytes(n: u32, eps: f32, res_segs: u32) -> Vec<u8> {
    bytes(rmsnorm_module(n, eps, 0, Some(res_segs), false))
}
/// `quantize_vec_module` as bytes.
pub fn quantize_vec_bytes(n: u32, dpw: u32) -> Vec<u8> {
    bytes(quantize_vec_module(n, dpw))
}
/// `gemv_norm_module` (fused RMSNorm → gemv, carrier the dial) as bytes.
pub fn gemv_norm_bytes(
    m: u32,
    k: u32,
    local: u32,
    segments: u32,
    carrier: crate::simt::Carrier,
    eps: f32,
    residual: Option<u32>,
) -> Vec<u8> {
    bytes(gemv_norm_module(m, k, local, segments, carrier, eps, residual))
}
/// Back-compat alias for [`gemv_norm_bytes`] (historical DP4A-only name).
#[allow(clippy::too_many_arguments)]
pub fn gemv_dp4a_norm_bytes(
    m: u32, k: u32, local: u32, segments: u32, carrier: crate::simt::Carrier, eps: f32,
    residual: Option<u32>,
) -> Vec<u8> {
    gemv_norm_bytes(m, k, local, segments, carrier, eps, residual)
}
/// `silu_mul_q_module` as bytes.
pub fn silu_mul_q_bytes(n: u32, u_off: u32, dpw: u32) -> Vec<u8> {
    bytes(silu_mul_q_module(n, u_off, dpw))
}
/// `rmsnorm_module` (f16-carrier f32 out, no residual) as bytes.
pub fn rmsnorm_fused_bytes(n: u32, eps: f32) -> Vec<u8> {
    bytes(rmsnorm_module(n, eps, 0, None, false))
}
/// `flash_partial_module` as bytes.
pub fn flash_partial_bytes(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, nsplit: u32, blk: u32, knot: bool, kg: u32) -> Vec<u8> {
    bytes(flash_partial_module(nh, nkv, hd, tmax, scale, nsplit, blk, knot, kg))
}
/// `theta_scan_module` as bytes.
pub fn theta_scan_bytes(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, blk: u32, nsplit: u32) -> Vec<u8> {
    bytes(theta_scan_module(nh, nkv, hd, tmax, scale, blk, nsplit))
}
/// `escore_module` as bytes (debug: exact per-block max score).
pub fn escore_bytes(nh: u32, nkv: u32, hd: u32, tmax: u32, scale: f32, blk: u32, kg: u32) -> Vec<u8> {
    bytes(escore_module(nh, nkv, hd, tmax, scale, blk, kg))
}
/// `theta_select_module` as bytes.
pub fn theta_select_bytes(nh: u32, tmax: u32, blk: u32, nsplit: u32, n_sink: u32, n_local: u32, lslack: f32, cut: bool) -> Vec<u8> {
    bytes(theta_select_module(nh, tmax, blk, nsplit, n_sink, n_local, lslack, cut))
}
/// `flash_combine_module` as bytes.
pub fn flash_combine_bytes(nh: u32, hd: u32, nsplit: u32) -> Vec<u8> {
    bytes(flash_combine_module(nh, hd, nsplit))
}
/// `fused_rope_kv_module` as bytes.
pub fn fused_rope_kv_bytes(nh: u32, nkv: u32, hd: u32, tmax: u32, theta: f32, blk: u32, klev: u32, kg: u32) -> Vec<u8> {
    bytes(fused_rope_kv_module(nh, nkv, hd, tmax, theta, blk, klev, kg))
}
/// `argmax_partial_module` as bytes.
pub fn argmax_partial_bytes(n: u32, p: u32, local: u32) -> Vec<u8> {
    bytes(argmax_partial_module(n, p, local))
}
/// `argmax_finish_module` as bytes.
pub fn argmax_finish_bytes(p: u32) -> Vec<u8> {
    bytes(argmax_finish_module(p))
}
/// `commit_advance_module` as bytes.
pub fn commit_advance_bytes(slot: u32) -> Vec<u8> {
    bytes(commit_advance_module(slot))
}
/// `silu_mul_module` as bytes.
pub fn silu_mul_bytes(n: u32, local: u32, u_off: u32) -> Vec<u8> {
    bytes(silu_mul_module(n, local, u_off))
}
/// `add_inplace_module` as bytes.
pub fn add_inplace_bytes(n: u32, local: u32) -> Vec<u8> {
    bytes(add_inplace_module(n, local))
}
/// `qk_norm_module` as bytes.
pub fn qk_norm_bytes(heads: u32, hd: u32, eps: f32, off: u32) -> Vec<u8> {
    bytes(qk_norm_module(heads, hd, eps, off))
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Every module's instruction stream walks (word counts self-consistent).
    #[test]
    fn modules_walk() {
        let mods: Vec<(&str, Vec<u32>)> = vec![
            ("embed", embed_f16_module(896, 151936, 256)),
            ("fusedropekv", fused_rope_kv_module(14, 2, 64, 2048, 1e6, 0)),
            ("fusedropekvknot", fused_rope_kv_module(14, 2, 64, 2048, 1e6, 64)),
            ("flashpartial", flash_partial_module(14, 2, 64, 2048, 0.125, 8, 64, false)),
            ("flashpartialknot", flash_partial_module(14, 2, 64, 2048, 0.125, 8, 64, true)),
            ("thetascan", theta_scan_module(14, 2, 64, 2048, 0.125, 64, 8)),
            ("thetaselect", theta_select_module(14, 2048, 64, 8, 1, 2, 16.635, true)),
            ("flashcombine", flash_combine_module(14, 64, 8)),
            ("silu", silu_mul_module(4864, 256, 4864)),
            ("add", add_inplace_module(896, 256)),
            ("qknorm", qk_norm_module(14, 128, 1e-6, 0)),
            ("rmsnorm", rmsnorm_module(896, 1e-6, 2, None, true)),
            ("rmsaddqseg", rmsnorm_module(896, 1e-6, 2, Some(8), true)),
            ("rmsfused", rmsnorm_module(896, 1e-6, 0, None, false)),
            ("quantvec", quantize_vec_module(896, 2)),
            ("siluq", silu_mul_q_module(4864, 4864, 2)),
            ("embchart", embed_chart_module(896, 151936, 256, crate::simt::Carrier::Q4)),
            ("amaxp", argmax_partial_module(151936, 256, 256)),
            ("amaxf", argmax_finish_module(256)),
        ];
        for (name, m) in mods {
            assert_eq!(m[0], SPV_MAGIC, "{name}");
            let mut i = 5;
            while i < m.len() {
                let wc = (m[i] >> 16) as usize;
                assert!(wc >= 1, "{name}: zero word count at {i}");
                i += wc;
            }
            assert_eq!(i, m.len(), "{name}: instruction stream misaligned");
        }
    }
}
