import pytest

from tangent_laplacian.diffusionnet import compute_operators, get_all_operators, get_operators

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tensor_contract_and_spectral_feature_autograd(plane, dtype):
    points, normals, _ = plane
    verts = torch.tensor(points, dtype=dtype)
    frames, mass, L, evals, evecs, gradX, gradY = compute_operators(
        verts, None, k_eig=12, normals=torch.tensor(normals), n_neighbors=14)
    assert frames.shape == (len(points), 3, 3)
    assert mass.shape == (len(points),) and evecs.shape == (len(points), 12)
    for tensor in (frames, mass, L, evals, evecs, gradX, gradY):
        assert tensor.dtype == dtype and tensor.device == verts.device
    for matrix in (L, gradX, gradY):
        assert matrix.layout == torch.sparse_coo and matrix.is_coalesced()
    features = torch.randn(len(points), 3, dtype=dtype, requires_grad=True)
    coefficients = evecs.T @ (mass[:, None] * features)
    diffused = evecs @ (torch.exp(-.1*evals)[:, None] * coefficients)
    loss = diffused.square().mean() + torch.sparse.mm(gradX, diffused).square().mean()
    loss.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()


def test_cache_reuse_corruption_recovery_and_settings(plane, tmp_path, monkeypatch):
    import tangent_laplacian.diffusionnet as adapter

    points, normals, _ = plane
    verts = torch.tensor(points)
    kwargs = dict(k_eig=8, normals=normals, n_neighbors=14, op_cache_dir=tmp_path)
    first = get_operators(verts, **kwargs)
    compute = adapter._compute_numpy
    monkeypatch.setattr(adapter, "_compute_numpy", lambda *a, **k: pytest.fail("cache miss"))
    second = get_operators(verts, **kwargs)
    torch.testing.assert_close(first[4], second[4])
    monkeypatch.setattr(adapter, "_compute_numpy", compute)
    get_operators(verts, **dict(kwargs, alpha=2))
    assert len(list(tmp_path.glob("tangent_*.npz"))) == 2
    for path in tmp_path.glob("tangent_*.npz"):
        path.write_bytes(b"incomplete file")
    recovered = get_operators(verts, **kwargs)
    assert torch.isfinite(recovered[1]).all()
    outputs = get_all_operators([verts], [None], 8, normals=[normals], n_neighbors=14)
    assert len(outputs) == 7 and all(len(output) == 1 for output in outputs)


@pytest.mark.integration
@pytest.mark.parametrize("as_mesh", [False, True])
def test_upstream_diffusionnet_forward_backward(plane, as_mesh):
    pytest.importorskip("diffusion_net")
    from diffusion_net.layers import DiffusionNet

    points, normals, faces = plane
    verts = torch.tensor(points, dtype=torch.float32)
    faces = torch.tensor(faces.copy(), dtype=torch.long) if as_mesh else None
    _, mass, L, evals, evecs, gradX, gradY = compute_operators(
        verts, faces, 12, normals=normals, n_neighbors=14)
    model = DiffusionNet(C_in=3, C_out=2, C_width=16, N_block=1,
                         dropout=False, with_gradient_rotations=False)
    features = verts.clone().requires_grad_()
    output = model(features, mass, L=L, evals=evals, evecs=evecs,
                   gradX=gradX, gradY=gradY, faces=faces)
    assert output.shape == (len(points), 2) and torch.isfinite(output).all()
    output.square().mean().backward()
    assert torch.isfinite(features.grad).all()
    assert all(p.grad is not None for p in model.parameters())
