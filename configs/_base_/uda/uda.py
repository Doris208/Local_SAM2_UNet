# Li-inspired SRCS and ClassMix with PSSAL-DA/DACS teacher and batch weighting.
teacher_decay_cap = 0.999
pseudo_threshold = 0.968
target_batch_size = None
buffer_policy = 'copy_student'
teacher_pseudo_bn = 'target_batch_no_tracking'
student_bn = 'standard_train'
mix_coefficient = 1.0
srcs = {'t': 0.75, 'r': 0.15, 'temperature': 0.10, 'attempts': 10}
jitter_probability = 0.8
factors = [0.75, 1.25]
blur_probability = 0.5
kernel = 5
sigma = [0.15, 1.15]
