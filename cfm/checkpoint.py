"""Strict checkpoint loading/saving for Stage-1 assets and Stage-2 weights."""
import hashlib
import os
import pickle
from copy import deepcopy
from os import path as osp

import torch

from cfm.contracts import VQMetadata
from cfm.config import ConfigError, normalized_config_sha256
from basicsr.utils.dist_util import master_only

_COMPONENTS = ('encoder', 'quant_conv', 'quantize', 'post_quant_conv', 'decoder')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _is_placeholder(value):
    return isinstance(value, str) and value.strip().startswith('__REQUIRED')


def _extract_state_dict(obj, state_dict_key, source):
    if state_dict_key is not None:
        if not isinstance(obj, dict) or state_dict_key not in obj:
            raise ConfigError(
                f'{source}: state_dict_key {state_dict_key!r} was not found in the checkpoint; '
                f'available top-level keys: {sorted(obj) if isinstance(obj, dict) else type(obj).__name__}')
        state = obj[state_dict_key]
    else:
        state = obj
    if not isinstance(state, dict):
        raise ConfigError(f'{source}: expected a state_dict mapping, got {type(state).__name__}')
    return state


def _strip_prefix(state, prefix, ignore_prefixes, source):
    """Apply the allowed-key filter, then the exact prefix strip, then filter again.

    Ignored auxiliary keys are dropped *before* prefix checking: a Lightning
    container may hold ``model.<components>`` next to non-prefixed ``loss.*``
    entries, and the template documents ``strip_prefix`` together with
    ``ignore_prefixes``.
    """
    stripped = {}
    ignored = []
    for key, value in state.items():
        if _is_ignored(key, ignore_prefixes):
            ignored.append(key)
            continue
        out_key = key
        if prefix:
            if not key.startswith(prefix):
                raise ConfigError(
                    f'{source}: key {key!r} does not start with the configured strip_prefix {prefix!r}; '
                    'prefix stripping never guesses')
            out_key = key[len(prefix):]
            if _is_ignored(out_key, ignore_prefixes):
                ignored.append(key)
                continue
        stripped[out_key] = value
    return stripped, ignored


def _torch_load(path):
    """Load a user-supplied asset.

    torch >= 2.6 defaults to ``weights_only=True``, which can reject benign
    Lightning siblings (``hyper_parameters`` and similar) even though only the
    requested state-dict container is needed.  Fall back once, with an
    explicit note, because these are trusted local checkpoints named by the
    user.  A TypeError covers older torch versions without the argument.
    """
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')
    except pickle.UnpicklingError:
        return torch.load(path, map_location='cpu', weights_only=False)


def _is_ignored(key, ignore_prefixes):
    return any(key.startswith(prefix) for prefix in ignore_prefixes)


def load_stage1_state_dict(adapter, checkpoint_spec):
    """Strictly load the five Stage-1 components into ``adapter``.

    Returns the checkpoint SHA256 digest.
    """
    if not isinstance(checkpoint_spec, dict):
        raise ConfigError('stage1.checkpoint must be a mapping')
    path = checkpoint_spec.get('path')
    if _is_placeholder(path) or not isinstance(path, str):
        raise ConfigError(
            'stage1.checkpoint.path is still a placeholder; provide the real Stage-1 checkpoint. '
            'A randomly initialized frozen VQVAE is never used as supervision.')
    path = osp.abspath(osp.expanduser(path))
    if not osp.isfile(path):
        raise ConfigError(f'stage1.checkpoint.path does not exist: {path}')
    actual_sha = sha256_file(path)
    expected_sha = checkpoint_spec.get('expected_sha256')
    if expected_sha is not None and expected_sha != actual_sha:
        raise ConfigError(
            f'stage1.checkpoint.expected_sha256 mismatch: expected {expected_sha}, got {actual_sha}. '
            'Refusing to train against a different Stage-1 asset.')

    state_dict_key = checkpoint_spec.get('state_dict_key', None)
    if 'state_dict_key' not in checkpoint_spec:
        raise ConfigError('stage1.checkpoint.state_dict_key must be explicit (null for a bare state_dict)')
    prefix = checkpoint_spec.get('strip_prefix', '') or ''
    ignore_prefixes = tuple(checkpoint_spec.get('ignore_prefixes', ['loss.']))

    obj = _torch_load(path)
    state = _extract_state_dict(obj, state_dict_key, path)
    state, ignored = _strip_prefix(state, prefix, ignore_prefixes, path)

    expected = adapter.state_dict()
    loaded = {}
    for key, value in state.items():
        if key in expected:
            if not torch.is_tensor(value):
                raise ConfigError(f'{path}: {key!r} is not a tensor')
            if tuple(value.shape) != tuple(expected[key].shape):
                raise ConfigError(
                    f'{path}: shape mismatch for {key!r}: checkpoint {tuple(value.shape)} vs model '
                    f'{tuple(expected[key].shape)}')
            loaded[key] = value
        elif _is_ignored(key, ignore_prefixes):
            ignored.append(key)
        else:
            raise ConfigError(
                f'{path}: unexpected key {key!r} is neither part of the five Stage-1 components nor matched by '
                f'ignore_prefixes {list(ignore_prefixes)}')
    missing = [key for key in expected if key not in loaded]
    if missing:
        raise ConfigError(f'{path}: missing required Stage-1 weights ({len(missing)}), e.g. {missing[:5]}')
    for component in _COMPONENTS:
        if not any(key.startswith(component + '.') or key == component for key in loaded):
            raise ConfigError(f'{path}: component {component!r} has no weights in the checkpoint')

    adapter.load_state_dict(loaded, strict=True)
    return actual_sha, ignored


def load_stage1_adapter(adapter, checkpoint_spec, stage1_spec):
    """Load a frozen adapter and return its :class:`VQMetadata`."""
    from cfm.config import stage1_topology
    actual_sha, ignored = load_stage1_state_dict(adapter, checkpoint_spec)
    topo = stage1_topology(stage1_spec)
    metadata = VQMetadata(
        vocab_size=topo['vocab_size'],
        embed_dim=topo['embed_dim'],
        downsample_factor=topo['downsample_factor'],
        input_range=topo['input_range'],
        checkpoint_sha256=actual_sha,
        config_sha256=normalized_config_sha256(stage1_spec),
    )
    adapter.set_metadata(metadata)
    adapter._stage1_ignored_keys = list(ignored)
    return metadata

_META_KEY = 'cfm_meta'


def build_stage2_meta(metadata, network_opt, geometry_eps, start_probability):
    from dataclasses import asdict
    return {
        'schema_version': 1,
        'method': 'linear_codebook_remaining_displacement',
        'stage1': asdict(metadata),
        'network': deepcopy(network_opt),
        'geometry': {'metric': 'centered_cosine', 'eps': float(geometry_eps)},
        'path': {'start_probability': float(start_probability)},
    }


def load_stage2_checkpoint(net, path, meta):
    if not isinstance(path, str) or _is_placeholder(path):
        raise ConfigError('Provide a valid Stage-2 checkpoint path')
    payload = _torch_load(osp.expanduser(path))
    if not isinstance(payload, dict) or payload.get(_META_KEY) != meta:
        raise ConfigError('Incompatible CFM checkpoint metadata (method, Stage-1, architecture or path)')
    state = payload.get('params')
    if not isinstance(state, dict):
        raise ConfigError('CFM checkpoint must contain params')
    net.load_state_dict(state, strict=True)


def atomic_torch_save(payload, path):
    import tempfile
    directory = osp.dirname(osp.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=directory, suffix='.tmp')
    os.close(fd)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        if osp.exists(temp):
            os.remove(temp)


@master_only
def save_stage2_checkpoint(net, path, meta):
    atomic_torch_save({
        'params': {k: v.detach().cpu() for k, v in net.state_dict().items()},
        _META_KEY: deepcopy(meta),
    }, path)
