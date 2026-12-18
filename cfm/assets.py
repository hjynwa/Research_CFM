"""Construction of frozen assets shared by training and diagnostic scripts."""
from cfm.checkpoint import load_stage1_adapter
from cfm.config import load_stage1_spec
from cfm.geometry import make_geometry_codebook
from cfm.retrieval import FullCodebookRetrieval
from cfm.vq_adapter import FrozenVQAdapter


def build_assets(opt, device):
    spec = load_stage1_spec(opt['stage1']['config_path'])
    stage1 = FrozenVQAdapter(spec)
    metadata = load_stage1_adapter(stage1, opt['stage1']['checkpoint'], spec)
    stage1.to(device).eval()
    eps = float(opt.get('geometry', {}).get('eps', 1e-8))
    geometry = make_geometry_codebook(stage1.codebook_weight(), eps)
    config = opt.get('retrieval', {})
    retrieval = FullCodebookRetrieval(geometry, config.get('token_chunk_size', 1024),
                                      config.get('code_chunk_size', 8192))
    return stage1, metadata, spec, retrieval
