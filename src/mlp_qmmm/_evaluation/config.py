"""Evaluation: config implementation."""
from __future__ import annotations

import copy


from mlp_qmmm.core.schema import schema, schema_defaults, validate_config

DEFAULTS = schema_defaults(schema("tester"))

def merge(base, override):
    out=copy.deepcopy(base)
    for k,v in override.items():
        if k not in base: raise ValueError(f'Unknown testing option: {k}')
        out[k]=merge(base[k],v) if isinstance(base[k],dict) and isinstance(v,dict) and k!='adapter_kwargs' else copy.deepcopy(v)
    return out


def resolve_config(user):
    if not isinstance(user,dict): raise ValueError('Testing YAML must be a mapping')
    c=merge(DEFAULTS,user)
    validate_config("tester", c)
    if c['model_file'] and c['model_source']=='auto': raise ValueError('Explicit model_file requires model_source')
    if c['dataset']['source']=='saved' and isinstance(c['dataset']['path'],list): raise ValueError('Saved test dataset accepts one NPZ path')
    if c['dataset']['source']=='external' and not (c['dataset']['path'] or c['dataset'].get('datasets')): raise ValueError('External dataset requires dataset.path')
    if c['dataset']['source']=='saved' and c['dataset']['adapter_kwargs']: raise ValueError('adapter_kwargs applies only to external datasets')
    if c['dataset']['source']=='saved' and (c['dataset'].get('datasets') or c['dataset'].get('system_id')): raise ValueError('System selection applies only to external datasets')
    if c['dataset'].get('datasets') and c['dataset']['path']: raise ValueError('Choose dataset.path or dataset.datasets')
    if c['bridge_meta'] and c['dataset']['source']!='saved': raise ValueError('Bridge metadata must use the saved test dataset')
    return c
