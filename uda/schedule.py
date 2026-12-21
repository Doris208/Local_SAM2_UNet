"""Learning rate for the update following k successful optimizer commits."""
import math

from uda.config import require


WARM = dict(type='LinearWarmupCosine', version=1, warmup_iters=1500, warmup_ratio=1e-6)


def schedule_for(budget, warm):
    return dict(WARM if warm else dict(type='CosineAnnealingLR'), T_max=budget, eta_min=1e-7)


def lr_at(k, lr0, schedule):
    total, minimum = schedule['T_max'], schedule['eta_min']
    require(type(k) is int and 0 <= k <= total, 'Invalid optimizer step')
    base = minimum + (lr0 - minimum) * (1 + math.cos(math.pi * k / total)) / 2
    if schedule['type'] == 'CosineAnnealingLR':
        return base
    require(schedule == schedule_for(total, True), 'Unknown warmup schedule')
    ratio = schedule['warmup_ratio']
    return base * (ratio + (1 - ratio) * min(k / schedule['warmup_iters'], 1.))


def check_rates(row, cfg):
    n, lr0, schedule = row['iter'], cfg['optimizer']['lr'], cfg['lr_scheduler']
    for field, k in (('lr', n-1), ('next_lr', n)):
        expected = lr_at(k, lr0, schedule)
        require(math.isclose(row[field], expected, rel_tol=1e-8, abs_tol=1e-16),
                f'Invalid {field} at step {k}')


class WarmCosine:
    """Closed form only. No recursive use of a previously scaled LR."""
    def __init__(self, optimizer, schedule):
        self.schedule = dict(schedule)
        self.optimizer = optimizer
        group, = optimizer.param_groups
        self.base = group['initial_lr'] = group['lr']
        self.last_epoch = -1
        self.step()

    def step(self):
        self.last_epoch += 1
        self.optimizer.param_groups[0]['lr'] = lr_at(self.last_epoch, self.base, self.schedule)

    def get_last_lr(self):
        return [lr_at(self.last_epoch, self.base, self.schedule)]

    def state_dict(self):
        return dict(self.schedule, base_lrs=[self.base], last_epoch=self.last_epoch,
                    _step_count=self.last_epoch+1, _last_lr=self.get_last_lr())

    def load_state_dict(self, state):
        self.last_epoch = state['last_epoch']
        require(state == self.state_dict(), 'Inconsistent warmup scheduler state')
