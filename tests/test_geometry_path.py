import math

import pytest
import torch

from cfm.analysis import PathDiagnostics, intermediate_available
from cfm.geometry import lookup_geometry, make_geometry_codebook
from cfm.path import LinearCodePath
from cfm.retrieval import FullCodebookRetrieval
from cfm.sampler import CodebookFlowSampler


def circle(angles):
    radians = torch.tensor(angles) * math.pi / 180
    return torch.stack((radians.cos(), radians.sin()), dim=-1)


@pytest.fixture
def retrieval():
    # Exact, nontrivial intermediate states, with antipodal symmetry.
    return FullCodebookRetrieval(circle([0, 24, 48, 72, 180, 204, 228, 252]), 2, 3)


def test_geometry_centering():
    codebook = torch.tensor([[3., 3.], [5., 3.], [4., 6.]])
    e = make_geometry_codebook(codebook)
    ref = torch.nn.functional.normalize(codebook - codebook.mean(0), dim=-1)
    torch.testing.assert_close(e, ref)
    torch.testing.assert_close(e.norm(dim=-1), torch.ones(3))
    assert not e.requires_grad
    with pytest.raises(ValueError, match='zero-length'):
        make_geometry_codebook(torch.tensor([[0., 0.], [1., 0.], [-1., 0.]]))


def test_chunked_search_and_ties():
    torch.manual_seed(1)
    e = make_geometry_codebook(torch.randn(33, 12))
    q = torch.randn(3, 7, 12)
    expected = (q @ e.T).argmax(-1)
    for a, b in [(1, 1), (5, 11), (100, 100)]:
        actual = FullCodebookRetrieval(e, a, b).search(q)
        assert torch.equal(actual, expected)
    bank = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
    r = FullCodebookRetrieval(bank, 1, 1)
    q = torch.tensor([[1., 0.], [0., 0.]])
    assert r.search(q).tolist() == [0, 0]
    assert r.search(q, torch.tensor([2, 1])).tolist() == [2, 1]


def test_path_endpoints_and_monotonicity(retrieval):
    source = torch.tensor([[[0, 1, 2]]])
    target = torch.tensor([[[3, 1, 0]]])
    path = LinearCodePath(retrieval)
    expected = lookup_geometry(target, retrieval.geometry)
    distances = []
    for t in torch.linspace(0, 1, 33):
        sample = path.sample(source, target, t[None])
        distances.append((sample.current - expected).square().sum(-1))
        assert sample.current_indices[0, 0, 1] == 1
        torch.testing.assert_close(sample.target, expected - sample.current)
    assert (torch.diff(torch.stack(distances), dim=0) <= 1e-6).all()
    assert torch.equal(path.sample(source, target, torch.zeros(1)).current_indices, source)
    assert torch.equal(path.sample(source, target, torch.ones(1)).current_indices, target)


def test_midpoint_and_diagnostics(retrieval):
    source = torch.tensor([[[0, 0, 1]]])
    target = torch.tensor([[[3, 1, 1]]])
    has = intermediate_available(source, target, retrieval)
    assert has.tolist() == [[[True, False, False]]]
    diagnostic = PathDiagnostics(8)
    diagnostic.update(LinearCodePath(retrieval), source, target, torch.ones(1, 3, dtype=torch.bool), has)
    result = diagnostic.result()
    assert result['same_code_ratio'] == pytest.approx(1/3)
    assert result['intermediate_available_ratio'] == .5
    assert result['groups']['intermediate']['mean_unique_codes'] > 2
    assert result['oracle_distance_curve'][-1] == 0


def test_oracle_trajectory_and_nfe(retrieval):
    source = torch.tensor([[[0, 1, 3]]])
    target = torch.tensor([[[3, 3, 0]]])
    b = lookup_geometry(target, retrieval.geometry)
    path = LinearCodePath(retrieval)
    for count in (1, 2, 4, 8, 16):
        calls = []
        def oracle(z, a, condition, t, hw):
            calls.append(t.item())
            return b-z
        result = CodebookFlowSampler(retrieval, count).sample(oracle, source, None, True)
        assert result.nfe == count == len(calls)
        assert torch.equal(result.indices, target)
        for j, x in enumerate(result.trajectory):
            teacher = path.sample(source, target, torch.tensor([j/count]))
            # Near a geometric midpoint multiple codes can tie. Compare distance.
            observed = lookup_geometry(x, retrieval.geometry)
            point = torch.lerp(teacher.source, b, j/count)
            torch.testing.assert_close((point-observed).square().sum(-1),
                                       (point-teacher.current).square().sum(-1))


def test_memory_crosses_boundary_and_no_feedback(retrieval):
    source = torch.tensor([[[0]]])
    b = lookup_geometry(torch.tensor([[[1]]]), retrieval.geometry)
    # First update is too small to leave code 0. Accumulation eventually leaves it.
    result = CodebookFlowSampler(retrieval, 8).sample(
        lambda z, *_: b-z, source, None, True)
    assert result.trajectory[1].item() == 0
    assert result.indices.item() == 1
    calls = []
    def predictor(z, a, cond, t, hw):
        calls.append(z.clone())
        return b-z
    without = CodebookFlowSampler(retrieval, 8).sample(predictor, source, None, True, False)
    assert torch.equal(without.indices, result.indices)
    assert all(torch.equal(x, calls[0]) for x in calls)


def test_time_mixture_and_start_only(retrieval):
    random = torch.Generator().manual_seed(4)
    t = LinearCodePath(retrieval).sample_time(40000, 'cpu', random)
    assert (t == 0).float().mean().item() == pytest.approx(.25, abs=.01)
    assert t[t > 0].mean().item() == pytest.approx(.5, abs=.01)
    assert LinearCodePath(retrieval, 1).sample_time(3, 'cpu').tolist() == [0, 0, 0]


def test_zero_displacement_retains_source_and_nonconstant_feedback(retrieval):
    source = torch.tensor([[[0]]])
    sampler = CodebookFlowSampler(retrieval, 4)
    stopped = sampler.sample(lambda z, *_: torch.zeros_like(z), source, None, True)
    assert all(torch.equal(x, source) for x in stopped.trajectory)
    # A known endpoint at each step eventually gives the same final code,
    # while changing the last prediction changes the final code.
    b = lookup_geometry(torch.tensor([[[3]]]), retrieval.geometry)
    c = lookup_geometry(torch.tensor([[[5]]]), retrieval.geometry)
    first = sampler.sample(lambda z, *_: b-z, source, None)
    second = sampler.sample(lambda z, a, cond, t, hw: (c if t.item() == .75 else b)-z,
                            source, None)
    assert first.indices.item() == 3
    assert second.indices.item() == 5


def test_displacement_loss_vector_reduction():
    from losses.displacement_loss import DisplacementLoss
    pred = torch.tensor([[[3., 4.], [100., 100.]]], requires_grad=True)
    target = torch.zeros_like(pred)
    error = DisplacementLoss()(pred, target, torch.tensor([[True, False]]))
    assert error.item() == 25.
    error.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([[[6., 8.], [0., 0.]]]))


def test_full_32k_vocabulary():
    torch.manual_seed(23)
    bank = make_geometry_codebook(torch.randn(32768, 32))
    search = FullCodebookRetrieval(bank, token_chunk_size=5, code_chunk_size=8192)
    ids = torch.tensor([[[0, 32767, 20000, 8192, 100, 30000]]])
    queries = lookup_geometry(ids, bank)
    assert torch.equal(search.search(queries), ids.flatten(1))
