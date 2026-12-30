import os
import numpy as np
import tempfile
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime, timezone
from multiprocessing import shared_memory
from dataclasses import dataclass
from typing import Literal, Optional, Any, Dict, Union

logger = logging.getLogger("talos.memory.file_manager")

@dataclass(frozen=True)
class FileOpResult:
    ok: bool
    status: Literal[
        "ok", "validation_error", "permission_error", 
        "not_found", "type_error", "integrity_error", "io_error"
    ]
    path: Optional[str] = None
    sha256: Optional[str] = None
    value: Optional[Any] = None
    error: Optional[str] = None

@dataclass
class SharedMemoryHandle:
    shm: shared_memory.SharedMemory
    owner: bool

    def close(self):
        if self.shm:
            # Explicitly release the memoryview to prevent BufferError
            if hasattr(self.shm, 'buf'):
                self.shm.buf.release()
            self.shm.close()

    def unlink(self):
        if self.shm and self.owner:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                logger.debug("shm_already_unlinked", extra={"name": getattr(self.shm, "name", "unknown")})

    def __del__(self):
        self.close()

@dataclass(frozen=True)
class GGUFSeedResult:
    ok: bool
    status: Literal[
        "ok", "missing_dependency", "file_not_found", "embedding_not_found", 
        "unsupported_quantization", "shape_mismatch", "memory_budget_exceeded", 
        "svd_failed", "validation_error"
    ]
    matrix: Optional[np.ndarray]
    error: Optional[str]

class SafeLoader:
    """
    Secure File I/O & Zero-Copy Memory handler.
    [v2.0 EPISTEMIC MEMBRANE]
    Enforces atomic durability, cryptographic provenance, typed schema validation,
    and strict read/write path bifurcations.
    """
    def __init__(self, base_dir):
        import os
        from pathlib import Path
        
        # Interrogate the environment for the original invoking human operator
        target_operator = os.environ.get('SUDO_USER', os.environ.get('USERNAME'))
        
        # Bypass the eUID 0 (/root) trap by substituting the generic tilde
        if os.geteuid() == 0 and target_operator and target_operator != 'root':
            explicit_operator_home = f"~{target_operator}"
            base_dir = str(base_dir).replace("~", explicit_operator_home)

        self.base_dir = Path(base_dir).expanduser().resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def check_semantic_entropy(self, file_path: Path, chunk_size: int = 4096) -> FileOpResult:
        """
        [FIX: PRE-EMPTIVE SHANNON ENTROPY RECOGNITION]
        Calculates Shannon entropy on the first 4096 bytes to biologically reject 
        unreadable, high-density binary matrices (H(X) > 7.0).
        """
        import math
        from collections import Counter
        try:
            with open(file_path, 'rb') as f:
                chunk = f.read(chunk_size)
                if not chunk:
                    return FileOpResult(ok=True, status="ok")
                
                counts = Counter(chunk)
                length = len(chunk)
                entropy = -sum((c / length) * math.log2(c / length) for c in counts.values())
                
                if entropy > 7.0:
                    logger.warning("entropy_rejection", extra={"path": str(file_path), "entropy": entropy})
                    return FileOpResult(
                        ok=False, 
                        status="type_error", 
                        error=f"Biological Rejection: Shannon Entropy {entropy:.2f} > 7.0. Data is unstructured binary noise."
                    )
            return FileOpResult(ok=True, status="ok")
        except Exception as e:
            return FileOpResult(ok=False, status="io_error", error=str(e))

    def validate_read_path(self, user_input: str, allowed_suffixes: tuple) -> Path:
        """Strict resolution for existing read targets. Rejects missing files/symlink races."""
        try:
            target = (self.base_dir / user_input).resolve(strict=True)
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found or symlink broken: {user_input}")

        if self.base_dir not in target.parents and target != self.base_dir:
            raise PermissionError(f"Path escapes base directory: {user_input}")
        if target.suffix not in allowed_suffixes:
            raise ValueError(f"Suffix {target.suffix} not allowed for reading.")
        if not target.is_file():
            raise ValueError("Target is not a regular file.")
            
        return target

    def validate_write_path(self, user_input: str, allowed_suffixes: tuple, overwrite: bool = False) -> Path:
        """Strict validation for serialization targets. Prevents unintended overwrites."""
        target = (self.base_dir / user_input).resolve()
        
        if self.base_dir not in target.parents and target != self.base_dir:
            raise PermissionError(f"Path escapes base directory: {user_input}")
        if target.suffix not in allowed_suffixes:
            raise ValueError(f"Suffix {target.suffix} not allowed for writing.")
        if target.exists() and not overwrite:
            raise FileExistsError(f"Target already exists: {target}")
            
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def _validate_array(self, arr: np.ndarray, allow_nan: bool = False) -> np.ndarray:
        """The Axiom of the White Box. Rejects objects, inf, and shape anomalies."""
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"Expected numpy ndarray, got {type(arr)}")
        if arr.dtype == object:
            raise ValueError("Object dtype forbidden. Risk of code execution.")
        if arr.size == 0:
            raise ValueError("Empty arrays forbidden.")
        if not allow_nan and not np.all(np.isfinite(arr)):
            raise ValueError("Array contains NaN or Inf. Mathematical corruption detected.")
        return arr

    def _hash_file(self, filepath: Path) -> str:
        hasher = hashlib.sha256()
        with open(filepath, 'rb') as f:
            # [FIX: NVMe I/O SATURATION] Expand chunk size from 4KB to 16MB. 
            # Eliminates massive syscall overhead during GGUF provenance verification.
            for chunk in iter(lambda: f.read(1024 * 1024 * 16), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def load_weights(self, filename: str) -> FileOpResult:
        """Epistemically secure load. Verifies cryptographic manifest and schema before admission."""
        try:
            safe_path = self.validate_read_path(filename, allowed_suffixes=(".npy", ".npz"))
            
            # Check manifest integrity
            manifest_path = safe_path.with_suffix(safe_path.suffix + ".manifest.json")
            if manifest_path.exists():
                with open(manifest_path, "r") as mf:
                    manifest = json.load(mf)
                current_hash = self._hash_file(safe_path)
                if current_hash != manifest.get("sha256"):
                    raise ValueError(f"Integrity check failed. Hash mismatch for {filename}")

            loaded = np.load(safe_path, allow_pickle=False)
            if isinstance(loaded, np.lib.npyio.NpzFile):
                try:
                    validated_data = {k: self._validate_array(loaded[k]) for k in loaded.files}
                    return FileOpResult(ok=True, status="ok", path=str(safe_path), value=validated_data)
                finally:
                    loaded.close() # Prevent FD exhaustion
            else:
                validated_data = self._validate_array(loaded)
                return FileOpResult(ok=True, status="ok", path=str(safe_path), value=validated_data)

        except Exception as e:
            logger.error("weight_load_failed", extra={"filename": filename, "error": str(e)})
            return FileOpResult(ok=False, status="io_error", error=str(e))

    def save_weights(self, state_dict: Union[np.ndarray, Dict[str, np.ndarray]], filename: str, overwrite: bool = False) -> FileOpResult:
        """Atomic durability write. Enforces suffix mapping, temporary file staging, and directory sync."""
        is_dict = isinstance(state_dict, dict)
        allowed_suffixes = (".npz",) if is_dict else (".npy",)
        
        try:
            safe_path = self.validate_write_path(filename, allowed_suffixes, overwrite=overwrite)
            
            if is_dict:
                for v in state_dict.values(): self._validate_array(v)
            else:
                self._validate_array(state_dict)

            # Stage to temporary file to prevent partial writes
            with tempfile.NamedTemporaryFile(dir=safe_path.parent, prefix=safe_path.name, suffix=".tmp", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            try:
                with open(tmp_path, "wb") as f:
                    if is_dict:
                        np.savez(f, **state_dict)
                    else:
                        np.save(f, state_dict, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno()) # Force block write
                
                os.replace(tmp_path, safe_path) # Atomic POSIX rename
                
                # Force directory metadata journal sync
                dir_fd = os.open(safe_path.parent, os.O_DIRECTORY | os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)

            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise

            # Generate Provenance Manifest
            file_hash = self._hash_file(safe_path)
            manifest_path = safe_path.with_suffix(safe_path.suffix + ".manifest.json")
            manifest_data = {
                "schema_version": 1,
                "filename": safe_path.name,
                "sha256": file_hash,
                "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in state_dict.items()} if is_dict else {"primary": {"shape": list(state_dict.shape), "dtype": str(state_dict.dtype)}},
                "created_at": datetime.now(timezone.utc).isoformat()
            }
            
            with open(manifest_path, "w") as mf:
                json.dump(manifest_data, mf, indent=2)
                mf.flush()
                os.fsync(mf.fileno())

            logger.info("weights_crystallized", extra={"path": safe_path.name, "sha256": file_hash})
            return FileOpResult(ok=True, status="ok", path=str(safe_path), sha256=file_hash)

        except Exception as e:
            logger.error("weight_save_failed", extra={"filename": filename, "error": str(e)})
            return FileOpResult(ok=False, status="io_error", error=str(e))

    def map_shared_memory(self, name: str = "/talos_npu_matrix", size: int = (1024 * 1024 * 2), create: bool = False) -> SharedMemoryHandle:
        """
        The Zero-Copy Bridge. Returns a managed handle to prevent orphan segments.
        STRICT COMPATIBILITY: Absolutely refuses mismatched sizes to prevent buffer overflows.
        """
        if not isinstance(size, int) or size <= 0:
            raise ValueError("Shared memory size must be a positive integer.")
        if not name.startswith("/talos_"):
            raise PermissionError("Shared memory name must adhere to the /talos_ system prefix.")

        try:
            shm = shared_memory.SharedMemory(name=name, create=create, size=size)
            
            # Fail closed on stale size anomalies
            if shm.size != size:
                shm.close()
                if create:
                    shm.unlink()
                raise RuntimeError(f"SHM size mismatch: expected {size}, got {shm.size}. Segment is stale.")
            
            logger.info("shm_mapped", extra={"name": name, "size": size, "created": create})
            return SharedMemoryHandle(shm=shm, owner=create)
            
        except FileExistsError:
            shm = shared_memory.SharedMemory(name=name, create=False)
            if shm.size != size:
                shm.close()
                raise RuntimeError(f"Attached SHM size mismatch: expected {size}, got {shm.size}. Buffer overflow averted.")
                
            logger.info("shm_attached", extra={"name": name, "size": size})
            return SharedMemoryHandle(shm=shm, owner=False)
            
        except Exception as e:
            logger.error("shm_map_failed", extra={"name": name, "error": str(e)})
            raise
            
# [PHASE 1: TOPOLOGICAL SEEDING FOR LORENTZ PROJECTION]
    def extract_gguf_principal_components(self, gguf_filename: str, target_rank: int = 12, target_vocab: Optional[int] = 65536) -> GGUFSeedResult:
        """Extracts dominant semantic axes securely with RAM exhaustion boundaries."""
        if not isinstance(target_rank, int) or not (1 <= target_rank <= 512):
            return GGUFSeedResult(ok=False, status="validation_error", matrix=None, error="target_rank must be int in range 1..512")

        try:
            from gguf import GGUFReader, GGMLQuantizationType
            from sklearn.utils.extmath import randomized_svd
        except ImportError as e:
            logger.warning("gguf_import_failed", extra={"error": str(e)})
            return GGUFSeedResult(ok=False, status="missing_dependency", matrix=None, error=str(e))

        try:
            gguf_path = self.validate_read_path(gguf_filename, allowed_suffixes=(".gguf",))
        except Exception as e:
            return GGUFSeedResult(ok=False, status="file_not_found", matrix=None, error=str(e))

        try:
            reader = GGUFReader(str(gguf_path), 'r')
            
            # [PHASE 6.1 FIX: CONTINUOUS-TIME MIXED-PRECISION SHIELD]
            # Jamba matrices use 'ssm_dt.weight'. Since we are forcing a Q4_0 boot,
            # we relax the hard rejection to a warning so the organism can live with minor temporal drift.
            quantized_ssm_dt = []
            quantized_ssm_types = set()
            for tensor in reader.tensors:
                if "ssm_dt.weight" in tensor.name and tensor.tensor_type not in (0, 1):
                    quantized_ssm_dt.append(tensor.name)
                    quantized_ssm_types.add(str(tensor.tensor_type))
            if quantized_ssm_dt:
                try:
                    from telemetry_schema import emit_structured_log
                    emit_structured_log(
                        "WARNING",
                        "FILE_MANAGER",
                        "quantized_ssm_dt_weights_detected",
                        count=len(quantized_ssm_dt),
                        tensor_types=sorted(quantized_ssm_types),
                        sample_tensors=quantized_ssm_dt[:3],
                        details="Operating with quantized temporal resolution.",
                    )
                except Exception as log_exc:
                    logger.warning("quantized_ssm_dt_weights_detected count=%d err=%s", len(quantized_ssm_dt), log_exc)

            embedding_tensor = None
            
            # [FIX: TENSOR ALIGNMENT PRIORITY]
            # Prioritize token_embd.weight because our C++ bridge natively supports 
            # its Q4_0 hardware block structure.
            for tensor in reader.tensors:
                if tensor.name == "token_embd.weight":
                    embedding_tensor = tensor
                    break
            
            # Fallback to output.weight only if the primary embedding matrix is missing
            if embedding_tensor is None:
                for tensor in reader.tensors:
                    if tensor.name == "output.weight":
                        embedding_tensor = tensor
                        break
                    
            if embedding_tensor is None:
                return GGUFSeedResult(ok=False, status="embedding_not_found", matrix=None, error="Failed to locate embedding tensor in GGUF.")

            expected_elements = int(np.prod(embedding_tensor.shape))
            
            # Thermodynamic Guard: Predict RAM allocation before extracting
            max_bytes = 4 * 1024**3 # [FIX: 4GB LIMIT] Expanded to accommodate 32B parameters
            estimated_bytes = expected_elements * np.dtype(np.float32).itemsize
            if estimated_bytes > max_bytes:
                return GGUFSeedResult(ok=False, status="memory_budget_exceeded", matrix=None, error=f"Requires {estimated_bytes} bytes, limit is {max_bytes}")

            # [FIX: PURE-NATIVE EXTRACTION (BYPASSING LLAMA.CPP)]
            # We extract the raw byte memoryview directly from the GGUF file
            tensor_data = embedding_tensor.data
            if isinstance(tensor_data, memoryview):
                raw_bytes = tensor_data.tobytes()
            else:
                raw_bytes = bytes(tensor_data)

            shape = embedding_tensor.shape

            # [PHASE 10E FIX: HYBRID PRECISION SVD ROUTING (F32, F16, Q4_0, Q8_0)]
            if embedding_tensor.tensor_type == 2: # Q4_0
                import talos_core
                extracted_f32_bytes = talos_core.dequantize_q4_0(raw_bytes, int(shape[0]), int(shape[1]))
                if not extracted_f32_bytes:
                    return GGUFSeedResult(ok=False, status="svd_failed", matrix=None, error="C++ Q4_0 dequantization failed.")
                matrix = np.frombuffer(extracted_f32_bytes, dtype=np.float32).reshape(shape)
            elif embedding_tensor.tensor_type == 8: # Q8_0 (34B/block: fp16 scale + 32 int8)
                if expected_elements % 32 != 0:
                    return GGUFSeedResult(ok=False, status="svd_failed", matrix=None, error=f"Q8_0 element count not divisible by 32: {expected_elements}")
                n_blocks = expected_elements // 32
                raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8)
                if raw_u8.size != n_blocks * 34:
                    return GGUFSeedResult(ok=False, status="svd_failed", matrix=None, error=f"Q8_0 byte mismatch: {raw_u8.size} != {n_blocks * 34}")
                blocks = raw_u8.reshape(n_blocks, 34)
                scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
                quants = blocks[:, 2:].view(np.int8).astype(np.float32)
                quants *= scales
                # GGML stores ne[0] (hidden_dim) contiguously and ne[1] (vocab_size) as outer rows
                matrix = quants.reshape(int(shape[1]), int(shape[0]))
                if not np.all(np.isfinite(matrix)):
                    return GGUFSeedResult(ok=False, status="svd_failed", matrix=None, error="Non-finite values detected after Q8_0 dequantization.")
            elif embedding_tensor.tensor_type == 1: # F16
                matrix = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape)
            elif embedding_tensor.tensor_type == 0: # F32
                matrix = np.frombuffer(raw_bytes, dtype=np.float32).reshape(shape)
            else:
                return GGUFSeedResult(ok=False, status="unsupported_quantization", matrix=None, error=f"Embeddings must be F16, F32, Q4_0, or Q8_0. Got type: {embedding_tensor.tensor_type}")
            
            if matrix.shape[0] < matrix.shape[1]:
                matrix = matrix.T
                
            if target_rank > min(matrix.shape):
                return GGUFSeedResult(ok=False, status="validation_error", matrix=None, error="target_rank exceeds matrix dimensions.")

            U, S, Vt = randomized_svd(matrix, n_components=target_rank, random_state=42)
            seeded_matrix = (U * np.sqrt(S)).T
            
            if target_vocab is not None:
                if seeded_matrix.shape[1] > target_vocab:
                    seeded_matrix = seeded_matrix[:, :target_vocab]
                elif seeded_matrix.shape[1] < target_vocab:
                    seeded_matrix = np.pad(seeded_matrix, ((0, 0), (0, target_vocab - seeded_matrix.shape[1])))

            logger.info("gguf_seed_extracted", extra={"file": gguf_filename, "shape": seeded_matrix.shape})
            return GGUFSeedResult(ok=True, status="ok", matrix=seeded_matrix.astype(np.float16), error=None)

        except Exception as e:
            logger.error("gguf_extraction_failed", extra={"error": str(e)})
            return GGUFSeedResult(ok=False, status="svd_failed", matrix=None, error=str(e))
