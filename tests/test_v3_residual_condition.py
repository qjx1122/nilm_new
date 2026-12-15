"""Mode B: tests to execute locally, not evidence of training success."""
from pathlib import Path
import subprocess
import sys
import pytest


def build(mode):
    from nilm.v3_runtime.models.seq_models import TransformerDisaggregator
    model = TransformerDisaggregator(d_model=8, nhead=2, num_layers=1,
        dim_feedforward=16, dropout=0., window=4, adapters_enabled=True,
        state_head_enabled=True, freeze_state_decision=True,
        power_conditional_residual=True, power_residual_condition=mode)
    return model._build_net(3, 1).eval()


def test_condition_mask_preserves_capacity_reference_and_bound():
    torch = pytest.importorskip('torch')
    torch.manual_seed(42)
    full = build('full')
    latent = build('latent_only')
    latent.load_state_dict(full.state_dict(), strict=True)
    assert sum(p.numel() for p in full.parameters()) == sum(p.numel() for p in latent.parameters())
    x = torch.randn(5, 4, 3)
    assert torch.equal(full(x)[0], latent(x)[0])  # exact zero-init residual
    captured = {}
    handle = latent.power_residual.register_forward_pre_hook(
        lambda module, args: captured.update(condition=args[0].detach().clone()))
    with torch.no_grad():
        latent.power_residual[-1].bias.fill_(2.)
    # Match the trainer: freeze BEFORE every reference/candidate forward.
    # Switching requires_grad between forwards can switch Transformer fast paths
    # and introduce rounding differences even with identical frozen weights.
    for name, parameter in latent.named_parameters():
        parameter.requires_grad_(name.startswith('power_residual.'))
    from nilm.v3_runtime.models.task_adapters import parameter_hash
    frozen = ('proj.', 'pos', 'enc.', 'head.', 'state_head.', 'reference_')
    before = parameter_hash(latent, frozen)
    reference = latent.forward_reference(x)
    power, state = latent(x)
    handle.remove()
    c = captured['condition']
    assert c.shape == (5, 12) and torch.count_nonzero(c[:, 8:]) == 0
    assert torch.count_nonzero(c[:, :8]) > 0
    assert torch.all((power-reference[0]).abs() <= .100001)
    assert torch.equal(state, reference[1])
    power.sum().backward()
    assert latent.proj.weight.grad is None
    assert latent.head.weight.grad is None
    assert latent.power_residual[-1].bias.grad is not None
    assert all(torch.equal(a, b) for a, b in zip(reference, latent.forward_reference(x)))
    assert parameter_hash(latent, frozen) == before


def test_unknown_condition_rejected():
    pytest.importorskip('torch')
    with pytest.raises(ValueError, match='power_residual_condition'):
        build('unknown')


@pytest.mark.parametrize('extra', [[], ['--power-profile', 'safe'],
    ['--power-profile','conditional_residual','--stage','final'],
    ['--power-profile','conditional_residual','--stage','loo','--development','d0',
     '--training-selection-groups','s1']])
def test_cli_condition_rejects_non_fixed_research_before_data_access(extra):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root/'scripts/run_v3_group_oof.py'),
        '--residual-condition','latent_only', *extra], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'residual condition requires' in result.stderr
