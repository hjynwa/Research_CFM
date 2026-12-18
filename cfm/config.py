"""Stage-1 asset specification and Stage-2 option validation.

Relative paths in the YAML files are resolved against the BasicSR project
root, which is the current working directory when commands are launched as
documented in the specification.  All validation is pure (no file downloads,
no imports of Lightning or of the training-only ``VQModel`` wrapper).
"""
import hashlib
import json
import os
from copy import deepcopy
from os import path as osp

import yaml

from cfm.image_ops import INPUT_RANGES


class ConfigError(ValueError):
    """Raised when an option or asset specification is invalid."""


_PLACEHOLDER_PREFIX = '__REQUIRED'
_STAGE1_KEYS = {
    'model_type', 'quantizer_type', 'n_embed', 'embed_dim', 'input_range', 'remap', 'legacy', 'beta',
    'sane_index_shape', 'ddconfig'
}
_DDCONFIG_KEYS = {
    'double_z', 'z_channels', 'resolution', 'in_channels', 'out_ch', 'ch', 'ch_mult', 'num_res_blocks',
    'attn_resolutions', 'dropout', 'resamp_with_conv'
}
_REQUIRED_DDCONFIG_KEYS = tuple(_DDCONFIG_KEYS)

def _is_placeholder(value):
    return isinstance(value, str) and (value.strip().upper().startswith(_PLACEHOLDER_PREFIX)
                                       or value.strip().startswith('__REQUIRED'))


def _reject_placeholder(value, dotted):
    if value is None:
        raise ConfigError(f'{dotted} is required but is null; fill it with the real Stage-1 asset value')
    if _is_placeholder(value):
        raise ConfigError(f'{dotted} still contains the placeholder {value!r}; fill it before running')
    if isinstance(value, str) and not value.strip():
        raise ConfigError(f'{dotted} is required but is empty')


def resolve_path(path):
    """Resolve a project-relative resource path against the current directory.

    Commands are specified to run from the BasicSR project root, so no ad-hoc
    search over YAML parent directories is performed.
    """
    return osp.abspath(osp.expanduser(path))


def _load_yaml(path):
    path = resolve_path(path)
    if not osp.isfile(path):
        raise ConfigError(f'cannot find YAML file: {path}')
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f'{path} must contain a YAML mapping, got {type(data).__name__}')
    return data


def validate_stage1_spec(spec, source='stage1 spec'):
    """Validate the Stage-1 *asset* specification and return a deep copy."""
    if not isinstance(spec, dict):
        raise ConfigError(f'{source} must be a mapping')
    unknown = set(spec) - _STAGE1_KEYS
    if unknown:
        raise ConfigError(f'{source} has unknown keys: {sorted(unknown)}')
    missing = _STAGE1_KEYS - set(spec)
    if missing:
        raise ConfigError(f'{source} is missing required keys: {sorted(missing)}')

    spec = deepcopy(spec)
    _reject_placeholder(spec['model_type'], f'{source}.model_type')
    _reject_placeholder(spec['quantizer_type'], f'{source}.quantizer_type')
    if spec['model_type'] != 'VQModel':
        raise ConfigError(f"{source}.model_type only supports 'VQModel', got {spec['model_type']!r}")
    if spec['quantizer_type'] != 'VectorQuantizer2':
        raise ConfigError(
            f"{source}.quantizer_type only supports 'VectorQuantizer2', got {spec['quantizer_type']!r}; "
            'Gumbel and residual/multi-level quantizers are not supported')
    if spec['remap'] is not None:
        raise ConfigError(f'{source}.remap must be null; index remapping is not supported in v1')
    if not isinstance(spec['legacy'], bool):
        raise ConfigError(f'{source}.legacy must be a boolean')
    if not isinstance(spec['sane_index_shape'], bool):
        raise ConfigError(f'{source}.sane_index_shape must be a boolean')
    for key in ('n_embed', 'embed_dim'):
        _reject_placeholder(spec[key], f'{source}.{key}')
        if not isinstance(spec[key], int) or isinstance(spec[key], bool) or spec[key] <= 0:
            raise ConfigError(f'{source}.{key} must be a positive integer, got {spec[key]!r}')
    if not isinstance(spec['beta'], (int, float)) or isinstance(spec['beta'], bool) or spec['beta'] < 0:
        raise ConfigError(f'{source}.beta must be a non-negative number, got {spec["beta"]!r}')
    if spec['input_range'] is None:
        raise ConfigError(
            f'{source}.input_range is required (explicitly one of {INPUT_RANGES}); it cannot be inferred')
    if spec['input_range'] not in INPUT_RANGES:
        raise ConfigError(f'{source}.input_range must be one of {INPUT_RANGES}, got {spec["input_range"]!r}')

    dd = spec['ddconfig']
    if not isinstance(dd, dict):
        raise ConfigError(f'{source}.ddconfig must be a mapping')
    unknown = set(dd) - _DDCONFIG_KEYS
    if unknown:
        raise ConfigError(f'{source}.ddconfig has unknown keys: {sorted(unknown)}')
    for key in _REQUIRED_DDCONFIG_KEYS:
        _reject_placeholder(dd.get(key), f'{source}.ddconfig.{key}')
    if dd['double_z'] is not False:
        raise ConfigError(f'{source}.ddconfig.double_z must be false, got {dd["double_z"]!r}')
    if dd['in_channels'] != 3 or dd['out_ch'] != 3:
        raise ConfigError(f'{source}.ddconfig.in_channels/out_ch must both be 3')
    for key in ('z_channels', 'resolution', 'ch', 'num_res_blocks'):
        if not isinstance(dd[key], int) or isinstance(dd[key], bool) or dd[key] <= 0:
            raise ConfigError(f'{source}.ddconfig.{key} must be a positive integer, got {dd[key]!r}')
    if not isinstance(dd['ch_mult'], (list, tuple)) or len(dd['ch_mult']) == 0:
        raise ConfigError(f'{source}.ddconfig.ch_mult must be a non-empty list')
    if any((not isinstance(v, int) or isinstance(v, bool) or v <= 0) for v in dd['ch_mult']):
        raise ConfigError(f'{source}.ddconfig.ch_mult must contain positive integers, got {dd["ch_mult"]!r}')
    if not isinstance(dd['attn_resolutions'], (list, tuple)):
        raise ConfigError(
            f'{source}.ddconfig.attn_resolutions must be a list (use [] if the training config had an empty '
            'list); null is not accepted because it would guess the Stage-1 topology')
    if any((not isinstance(v, int) or isinstance(v, bool)) for v in dd['attn_resolutions']):
        raise ConfigError(f'{source}.ddconfig.attn_resolutions must contain integers')
    if not isinstance(dd['dropout'], (int, float)) or isinstance(dd['dropout'], bool) or dd['dropout'] < 0:
        raise ConfigError(f'{source}.ddconfig.dropout must be a non-negative number')
    if not isinstance(dd['resamp_with_conv'], bool):
        raise ConfigError(f'{source}.ddconfig.resamp_with_conv must be a boolean')
    return spec


def load_stage1_spec(path_or_dict):
    """Load and validate a Stage-1 asset specification.

    ``path_or_dict`` may be a YAML path (project-relative) or an already
    loaded mapping, which is useful for tests.
    """
    if isinstance(path_or_dict, dict):
        spec = deepcopy(path_or_dict)
    else:
        _reject_placeholder(path_or_dict, 'stage1.config_path')
        spec = _load_yaml(path_or_dict)
    return validate_stage1_spec(spec, source=f'stage1 spec ({path_or_dict})')


def _normalize_ddconfig(ddconfig):
    """Canonicalize JSON/YAML spelling so identical topologies hash identically.

    ``dropout: 0`` and ``dropout: 0.0`` are the same model; list/tuple and
    int/float spellings of the structural fields must not change the asset
    identity hash.
    """
    dd = deepcopy(ddconfig)
    if dd.get('dropout') is not None:
        dd['dropout'] = float(dd['dropout'])
    for key in ('ch_mult', 'attn_resolutions'):
        if isinstance(dd.get(key), (list, tuple)):
            dd[key] = [int(value) for value in dd[key]]
    for key in ('z_channels', 'resolution', 'ch', 'num_res_blocks'):
        if isinstance(dd.get(key), int):
            dd[key] = int(dd[key])
    return dd


def stage1_topology(spec):
    """Return the resolved topology: K, D, f, ddconfig, input_range."""
    spec = validate_stage1_spec(spec)
    ddconfig = _normalize_ddconfig(spec['ddconfig'])
    downsample_factor = 2 ** (len(ddconfig['ch_mult']) - 1)
    return {
        'vocab_size': int(spec['n_embed']),
        'embed_dim': int(spec['embed_dim']),
        'downsample_factor': int(downsample_factor),
        'ddconfig': ddconfig,
        'input_range': spec['input_range'],
        'beta': float(spec['beta']),
        'legacy': bool(spec['legacy']),
        'sane_index_shape': bool(spec['sane_index_shape']),
    }


def normalized_config_sha256(spec):
    """Stable hash of the normalized Stage-1 topology (comments do not matter)."""
    topo = stage1_topology(spec)
    payload = json.dumps(topo, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def validate_options(opt):
    """Resolve CFM options before constructing the frozen asset and network."""
    if opt.get('scale', 1) != 1:
        raise ConfigError('CFM requires aligned scale=1 image pairs')
    geometry = opt.get('geometry', {})
    if geometry.get('metric', 'centered_cosine') != 'centered_cosine':
        raise ConfigError('Only centered_cosine geometry is supported')
    if geometry.get('center', 'codebook_mean') != 'codebook_mean' or geometry.get('normalize', True) is not True:
        raise ConfigError('CFM uses centered unit vectors')
    flow = opt.get('flow', {})
    for key, expected in (('path_type', 'linear_embedding'), ('source', 'lq_code'), ('target', 'hq_code'),
                          ('prediction_type', 'remaining_displacement'), ('time_sampling', 'uniform')):
        if flow.get(key, expected) != expected:
            raise ConfigError(f'flow.{key} must be {expected}')
    probability = float(flow.get('start_probability', .25))
    if not 0 <= probability <= 1:
        raise ConfigError('flow.start_probability must be in [0,1]')
    sampling = opt.get('sampling', {})
    if sampling.get('update_rule', 'remaining_time') != 'remaining_time' or sampling.get('synchronous', True) is not True:
        raise ConfigError('CFM uses synchronous remaining-time updates')
    retrieval = opt.get('retrieval', {})
    if retrieval.get('type', 'full_codebook') != 'full_codebook' or retrieval.get('precision', 'fp32') != 'fp32':
        raise ConfigError('CFM uses exact full-codebook FP32 retrieval')
    steps = [sampling.get('num_steps', 4)] + list((opt.get('val') or {}).get('compare_steps', []))
    if any(not isinstance(s, int) or isinstance(s, bool) or s < 1 for s in steps):
        raise ConfigError('sampling and validation step counts must be positive integers')
    train = opt.get('train') or {}
    if train.get('loss_type', 'displacement_mse') != 'displacement_mse':
        raise ConfigError('CFM uses displacement MSE')
    _reject_placeholder(opt.get('stage1', {}).get('config_path'), 'stage1.config_path')
    if not opt.get('is_train', False):
        _reject_placeholder(opt.get('path', {}).get('pretrain_network_g'), 'path.pretrain_network_g')


def resolve_network(opt, stage1_spec):
    topo = stage1_topology(stage1_spec)
    network = dict(hidden_size=512, depth=8, num_heads=8, mlp_ratio=4.,
                   time_embed_dim=256, dropout=0.)
    network.update(deepcopy(opt['network_g']))
    if network.get('type') != 'CFMNet':
        raise ConfigError('network_g.type must be CFMNet')
    for k, v in (('code_dim', topo['embed_dim']), ('encoder_config', topo['ddconfig']),
                 ('input_range', topo['input_range'])):
        if k in network and network[k] != v:
            raise ConfigError(f'network_g.{k} must match Stage-1')
        network[k] = v
    return network
