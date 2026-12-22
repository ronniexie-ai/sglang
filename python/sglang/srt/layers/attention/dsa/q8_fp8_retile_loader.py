# SPDX-License-Identifier: Apache-2.0
"""Load a pinned SM90a FP8 prefill cubin without compiling the reference JIT."""
import hashlib
import importlib
import json
import logging
import threading
from pathlib import Path

import torch
import triton
from triton.compiler.compiler import ASTSource, CompiledKernel
from triton.runtime.cache import get_cache_manager

from .q8_fp8_retile_source import native_fp8_head8_waited_tail_kernel

logger = logging.getLogger(__name__)
_KERNELS = {}
_LOCK = threading.Lock()
_DEFAULT_ARTIFACT = Path(__file__).with_name('q8_fp8_retile_artifact.json')
_SIGNATURE = dict(q_ptr='*fp8e4nv', kv_ptr='*fp8e4nv', idx_ptr='*i32',
                  len_ptr='*i32', o_ptr='*bf16', sm_scale='fp32', topk='i32',
                  H='constexpr', BLOCK_H='constexpr', Q_HEADS_STRIDE='constexpr',
                  D_QK='constexpr', D_V='constexpr', BLOCK_N='constexpr',
                  IDX64='constexpr')
_CONSTANTS = {(7,): 8, (8,): 8, (9,): 64, (10,): 576,
              (11,): 512, (12,): 64, (13,): False}
_ATTRS = {(i,): [['tt.divisibility', 16]] if i in (0, 1, 2, 3, 4, 6) else []
          for i in range(14)}
_RUNTIME_MODULES = ('triton.compiler.compiler', 'triton.backends.nvidia.compiler',
                    'triton.backends.nvidia.driver')
_ARTIFACT_HASHES = {
    'C83': ('bd3980501cde6de2af3e45e71ca35a630dcd18d0a6720b2b648ff2ee7020a658',
            '01b3d4a1673137e7de837a1e13a7c251bb64ed0cfbaf5e8b301737afeb018a21'),
    'C63': ('85cbf991e8201561d32712aa5fdb5dbe93432fe3e8e20fa8954473467e3df465',
            '98c44e5849600700dc369d5dcfdf4f79395c0e469675fa7619eefce5ff683b5d'),
    'C65': ('48839cf0791df02cb29722ed8bd7ee2011c2963d3c525d0ed947dbdcc171a58b',
            '3422b014855a78f5905a62a6d7bc72bb67f1088d356439edd001db8b7ab1efd4'),
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def _require(condition, message):
    if not condition:
        raise RuntimeError('C67 frozen FP8 loader: ' + message)


def _read_artifact(path):
    raw = path.read_bytes()
    artifact = json.loads(raw)
    _require(artifact['schema_version'] == 1, 'unsupported artifact schema')
    _require(artifact['variant'] in ('C63', 'C65', 'C83'), 'unreviewed variant')
    ptx = artifact['ptx'].encode()
    cubin = bytes.fromhex(artifact['cubin_hex'])
    metadata = artifact['metadata']
    expected = artifact['sha256']
    _require(_sha(ptx) == expected['ptx'], 'PTX digest mismatch')
    _require(_sha(cubin) == expected['cubin'], 'cubin digest mismatch')
    _require((expected['ptx'], expected['cubin']) == _ARTIFACT_HASHES[artifact['variant']],
             'artifact differs from reviewed candidate')
    _require(_sha(_canonical(metadata)) == expected['metadata'], 'metadata digest mismatch')
    _require(_sha(_canonical({k: v for k, v in metadata.items() if k != 'hash'})) ==
             'fed0d1eb88d2ac8c370759f99fa13a4cb38c5040da0f21ff72c23358d6ee1924',
             'specialization metadata differs from reviewed original')
    source = Path(__file__).with_name('q8_fp8_retile_source.py').read_bytes()
    _require(_sha(source) == expected['source'] ==
             'e400e71b011bc51d3ed4fc3a514f9dc5baf1fd1b84f4571221a05c91922ff133',
             'reference source digest mismatch')
    _require('.target sm_90a' in artifact['ptx'] and '.reqntid 128' in artifact['ptx']
             and '.maxnreg 168' in artifact['ptx'], 'wrong PTX target or resource contract')
    required = dict(name='native_fp8_head8_waited_tail_kernel', num_warps=4,
                    num_ctas=1, num_stages=1, shared=74240,
                    launch_cooperative_grid=False, launch_pdl=False,
                    global_scratch_size=0, profile_scratch_size=0,
                    instrumentation_mode='', tensordesc_meta=[])
    _require(all(metadata.get(k) == v for k, v in required.items()), 'metadata contract mismatch')
    _require(metadata['target'] == dict(backend='cuda', arch=90, warp_size=32), 'wrong metadata target')
    _require(artifact['expected_resources'] == dict(registers=166 if artifact['variant'] == 'C83' else 168,
              local_bytes=0 if artifact['variant'] == 'C83' else 8, dynamic_shared=74240, max_threads_min=128), 'unreviewed resources')
    return artifact, cubin, _sha(raw)


def _check_runtime(artifact, device):
    runtime = artifact['runtime']
    _require(str(triton.__version__) == runtime['triton'] == '3.8.0', 'Triton version mismatch')
    _require(str(torch.__version__) == runtime['torch'] == '2.14.1+cu130', 'PyTorch version mismatch')
    _require(torch.version.cuda == runtime['cuda'] == '13.0', 'CUDA runtime mismatch')
    _require(torch.cuda.get_device_capability(device) == (9, 0)
             and 'H20' in torch.cuda.get_device_name(device), 'requires reviewed SM90 H20')
    files = runtime['files_sha256']
    _require(set(files) == set(_RUNTIME_MODULES) | {'triton.backends.nvidia.driver.c'},
             'runtime file pin set mismatch')
    for name in _RUNTIME_MODULES:
        module = importlib.import_module(name)
        _require(_sha(Path(module.__file__).read_bytes()) == files[name], name + ' changed')
    driver = importlib.import_module('triton.backends.nvidia.driver')
    _require(_sha(Path(driver.__file__).with_name('driver.c').read_bytes()) ==
             files['triton.backends.nvidia.driver.c'], 'driver.c changed')


def load_kernel(artifact_path=None):
    """Load once per CUDA device/artifact; never calls reference.run or compile."""
    path = Path(artifact_path) if artifact_path is not None else _DEFAULT_ARTIFACT
    path = path.resolve()
    device = torch.cuda.current_device()
    key = (device, str(path))
    if key in _KERNELS:
        return _KERNELS[key]
    with _LOCK:
        if key in _KERNELS:
            return _KERNELS[key]
        _require(not torch.cuda.is_current_stream_capturing(), 'first load cannot run during capture')
        artifact, cubin, digest = _read_artifact(path)
        _check_runtime(artifact, device)
        fn = native_fp8_head8_waited_tail_kernel
        _require(fn.arg_names == list(_SIGNATURE), 'reference ABI differs')
        _require(fn.launch_metadata is None, 'unexpected reference launch hook')
        source = ASTSource(fn, signature=dict(_SIGNATURE),
                           constexprs=dict(_CONSTANTS), attrs=dict(_ATTRS))
        # Only artifact identity changes; the original frozen specialization
        # metadata controls the existing Triton launcher ABI and scratch slots.
        metadata = dict(artifact['metadata'], hash=digest)
        cache = get_cache_manager(digest)
        group = {
            'retile.json': cache.put(json.dumps(metadata), 'retile.json', binary=False),
            'retile.ptx': cache.put(artifact['ptx'], 'retile.ptx', binary=False),
            'retile.cubin': cache.put(cubin, 'retile.cubin', binary=True),
        }
        kernel = CompiledKernel(source, group, digest)
        _require(_sha(kernel.kernel) == artifact['sha256']['cubin'], 'loaded binary digest mismatch')
        kernel._init_handles()
        _require(kernel.n_regs == artifact['expected_resources']['registers']
                 and kernel.n_spills * 4 == artifact['expected_resources']['local_bytes']
                 and kernel.n_max_threads >= 128 and kernel.metadata.shared == 74240,
                 'loaded resource attributes differ')
        _KERNELS[key] = kernel
        logger.info('C67 frozen FP8 loaded variant=%s device=%s registers=%s local_bytes=%s '
                    'dynamic_shared=%s cubin_sha256=%s artifact_sha256=%s',
                    artifact['variant'], device, kernel.n_regs, kernel.n_spills * 4,
                    kernel.metadata.shared, artifact['sha256']['cubin'], digest)
        return kernel


def launch(q, kv, indices, lengths, output, sm_scale, topk, artifact_path=None):
    """Guard the frozen ABI; caller creates full lengths=2048 without host reads."""
    tokens = q.shape[0]
    _require(topk == 2048 and sm_scale == 0.0625 and 8192 <= tokens < 2**31,
             'unsupported scalar/row scope')
    _require(q.ndim == 3 and tuple(q.shape[1:]) == (64, 576)
             and q.dtype == torch.float8_e4m3fn, 'Q layout mismatch')
    _require(kv.ndim == 2 and kv.shape[1] == 576 and kv.dtype == torch.float8_e4m3fn
             and kv.shape[0] > 2048 and kv.shape[0] * 576 < 2**31, 'KV layout/index range mismatch')
    _require(tuple(indices.shape) == (tokens, 2048) and indices.dtype == torch.int32,
             'index layout mismatch')
    _require(tuple(lengths.shape) == (tokens,) and lengths.dtype == torch.int32,
             'length layout mismatch')
    _require(tuple(output.shape) == (tokens, 8, 512) and output.dtype == torch.bfloat16,
             'output layout mismatch')
    _require(q.is_cuda and q.device.index == torch.cuda.current_device(), 'wrong CUDA device')
    _require(all(t.device == q.device and t.is_contiguous() and t.data_ptr() % 16 == 0
                 for t in (q, kv, indices, lengths, output)), 'device/contiguity/alignment mismatch')
    _require(not torch.cuda.is_current_stream_capturing(), 'prefill path excludes CUDA graph capture')
    kernel = load_kernel(artifact_path)
    kernel[(tokens, 1, 1)](q, kv, indices, lengths, output, sm_scale, topk,
                          8, 8, 64, 576, 512, 64, False)
    return output
