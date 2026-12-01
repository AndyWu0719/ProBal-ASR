"""Validate real Adam state with stochastic unused parameters, without changing it."""
import torch

def check_optimizer(opt, expected_step):
    counts=[]
    for parameter,state in opt.state.items():
        assert {'step','exp_avg','exp_avg_sq'} <= state.keys()
        count=int(state['step']);assert 0<count<=expected_step,(count,expected_step)
        assert state['exp_avg'].shape==parameter.shape and state['exp_avg_sq'].shape==parameter.shape
        assert bool(torch.isfinite(state['exp_avg']).all()) and bool(torch.isfinite(state['exp_avg_sq']).all())
        counts.append(count)
    assert counts, 'Accepted training state must contain model Adam history'
    return dict(state_count=len(counts),steps=sorted(set(counts)),global_step=expected_step,
        lower_counters_due_to_unused_parameters=sum(c<expected_step for c in counts),
        counter_policy='Adam increments per parameter when grad is present; global_step counts full six-group model.step calls',
        param_groups=[{k:v for k,v in g.items() if k!='params'} for g in opt.param_groups])
